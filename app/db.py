"""SQLite WAL persistence layer with strict non-leakage table separation."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dma_master (
    dma_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone_code TEXT NOT NULL,
    centroid_lat REAL NOT NULL,
    centroid_lon REAL NOT NULL,
    population_est INTEGER NOT NULL,
    pipe_km_est REAL NOT NULL,
    parent_dma_id TEXT
);

-- Strictly NO ground_truth_tag column in inference telemetry table!
CREATE TABLE IF NOT EXISTS dma_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    ts TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    flags_applied_at TEXT,
    metered_consumption_kl REAL,
    night_flow_kl_h REAL NOT NULL,
    inflow_kl REAL,
    data_quality_flags_json TEXT NOT NULL,
    provenance TEXT NOT NULL,
    UNIQUE(dma_id, ts, provenance)
);

-- Isolated offline validation table only (never joined in production inference queries).
CREATE TABLE IF NOT EXISTS eval_ground_truth (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    source_file TEXT NOT NULL,
    ground_truth_tag TEXT
);

CREATE TABLE IF NOT EXISTS citizen_reports (
    report_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    channel TEXT NOT NULL,
    raw_text_redacted TEXT NOT NULL,
    language_tag TEXT NOT NULL,
    landmark TEXT,
    dma_id_hint TEXT,
    resolved_dma_id TEXT,
    geocode_status TEXT NOT NULL,
    candidate_dmas_json TEXT NOT NULL,
    geocode_uncertainty_m REAL,
    lat REAL,
    lon REAL,
    duplicate_of TEXT,
    cluster_id TEXT,
    nlp_labels_json TEXT NOT NULL,
    nlp_uncertainty REAL NOT NULL,
    negation_notes TEXT NOT NULL,
    reporter_hash TEXT
);

CREATE TABLE IF NOT EXISTS work_orders (
    wo_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    opened_at TEXT NOT NULL,
    type TEXT NOT NULL,
    status TEXT NOT NULL,
    priority_hint TEXT,
    sla_hours_remaining REAL,
    assignee_role TEXT,
    sent_to TEXT,
    next_step TEXT,
    closed_at TEXT,
    resolution_code TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS case_audit_archives (
    id INTEGER PRIMARY KEY,
    archived_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wo_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT,
    assignee_role TEXT,
    sent_to TEXT,
    notes TEXT,
    prev_sha256 TEXT NOT NULL DEFAULT '',
    receipt_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pressure_events (
    event_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    ts_start TEXT NOT NULL,
    ts_end TEXT,
    severity TEXT NOT NULL,
    pressure_kpa REAL NOT NULL,
    sensor_id TEXT,
    feed_status TEXT NOT NULL,
    provenance TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pressure_baseline (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    ts TEXT NOT NULL,
    pressure_kpa REAL NOT NULL,
    provenance TEXT NOT NULL,
    UNIQUE(dma_id, ts)
);

CREATE TABLE IF NOT EXISTS pressure_feed_status (
    sensor_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    feed_status TEXT NOT NULL,
    last_live_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS critical_sites (
    site_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    site_type TEXT NOT NULL,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS crews (
    crew_id TEXT PRIMARY KEY,
    crew_name TEXT NOT NULL,
    crew_type TEXT NOT NULL,
    assignee_role TEXT,
    shift TEXT NOT NULL,
    shift_start TEXT NOT NULL,
    shift_end TEXT NOT NULL,
    status TEXT NOT NULL,
    base_zone_code TEXT,
    max_jobs_per_shift INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS landmark_gazetteer (
    landmark_id TEXT PRIMARY KEY,
    landmark TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    dma_id TEXT NOT NULL REFERENCES dma_master(dma_id),
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS dma_boundaries (
    dma_id TEXT PRIMARY KEY REFERENCES dma_master(dma_id),
    name TEXT NOT NULL,
    geojson_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ingest_rejections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    source_file TEXT NOT NULL,
    row_num INTEGER NOT NULL,
    raw_row_json TEXT NOT NULL,
    error_code TEXT NOT NULL,
    error_detail TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);
"""


class Database:
    """SQLite WAL connection wrapper and state utilities."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self.session() as conn:
            conn.executescript(SCHEMA_SQL)
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(case_audit_log)").fetchall()}
            report_cols = {r["name"] for r in conn.execute("PRAGMA table_info(citizen_reports)")}
            if "source_label" not in report_cols:
                conn.execute("ALTER TABLE citizen_reports ADD COLUMN source_label TEXT")
            if "prev_sha256" not in cols:
                conn.execute("ALTER TABLE case_audit_log ADD COLUMN prev_sha256 TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def clear_all_data(self) -> None:
        """Reset all tables cleanly before baseline load."""
        tables = [
            "case_audit_log",
            "ingest_rejections",
            "eval_ground_truth",
            "pressure_feed_status",
            "pressure_baseline",
            "pressure_events",
            "citizen_reports",
            "work_orders",
            "dma_metrics",
            "dma_boundaries",
            "landmark_gazetteer",
            "crews",
            "critical_sites",
            "dma_master",
            "app_state",
        ]
        with self.session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            audit = [dict(row) for row in conn.execute("SELECT * FROM case_audit_log ORDER BY id")]
            if audit:
                cases = [dict(row) for row in conn.execute("SELECT * FROM work_orders ORDER BY wo_id")]
                snapshot = json.dumps({"work_orders": cases, "audit_trail": audit}, ensure_ascii=False)
                conn.execute("INSERT INTO case_audit_archives(payload) VALUES (?)", (snapshot,))
            for tbl in tables:
                conn.execute(f"DELETE FROM {tbl};")

    def get_state(self, key: str, default: Any = None) -> Any:
        with self.session() as conn:
            row = conn.execute("SELECT value_json FROM app_state WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            return json.loads(row["value_json"])

    def set_state(self, key: str, value: Any) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        with self.session() as conn:
            conn.execute(
                """
                INSERT INTO app_state(key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (key, payload),
            )
