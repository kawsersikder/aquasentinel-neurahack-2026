"""Data_Pack loader, schema-validated ingest, invalid-row logger, and Scenario A-E / B+C replay."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.baseline_generator import extend_dma_baselines
from app.cases import GENESIS_SHA256, _latest_wo_hash, compute_chained_receipt
from app.config import Settings
from app.db import Database
from app.guardrails import redact_pii
from app.intelligence.role3_citizen_nlp import Role3CitizenNLPEngine
from app.observability import obs
from app.schemas_validator import SchemaRegistry


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _known_dmas(db: Database) -> set[str]:
    with db.session() as conn:
        return {r["dma_id"] for r in conn.execute("SELECT dma_id FROM dma_master").fetchall()}


def _dma_centroids(db: Database) -> dict[str, tuple[float, float]]:
    with db.session() as conn:
        return {
            r["dma_id"]: (float(r["centroid_lat"]), float(r["centroid_lon"]))
            for r in conn.execute("SELECT dma_id, centroid_lat, centroid_lon FROM dma_master").fetchall()
        }


def load_baseline(
    db: Database,
    schemas: SchemaRegistry,
    role3: Role3CitizenNLPEngine,
    settings: Settings,
) -> dict[str, Any]:
    """Reset SQLite cleanly and load all 8 Data_Pack CSVs, GeoJSON, and 28-day extended baseline."""
    samples = settings.data_pack_dir / "samples"
    db.clear_all_data()
    role3.ensure_trained()

    counts: dict[str, int] = {}

    # 1. dma_master.csv
    dma_rows = _read_csv(samples / "dma_master.csv")
    known: set[str] = set()
    with db.session() as conn:
        for idx, raw in enumerate(dma_rows, start=1):
            clean, err = schemas.validate_csv_row("dma_master", raw)
            if err:
                _log_rejection(conn, "dma_master.csv", idx, raw, err[0], err[1])
                continue
            assert clean is not None
            known.add(clean["dma_id"])
            conn.execute(
                """
                INSERT INTO dma_master(dma_id, name, zone_code, centroid_lat, centroid_lon, population_est, pipe_km_est, parent_dma_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean["dma_id"],
                    clean["name"],
                    clean["zone_code"],
                    clean["centroid_lat"],
                    clean["centroid_lon"],
                    clean.get("population_est", 0),
                    clean.get("pipe_km_est", 0.0),
                    clean.get("parent_dma_id"),
                ),
            )
    counts["dma_master"] = len(known)

    # 2. dma_boundaries.geojson (polygons for 2 of 8 DMAs)
    geo = json.loads((samples / "dma_boundaries.geojson").read_text(encoding="utf-8"))
    with db.session() as conn:
        for feat in geo.get("features", []):
            props = feat.get("properties", {})
            did = props.get("dma_id")
            if did in known:
                conn.execute(
                    "INSERT INTO dma_boundaries(dma_id, name, geojson_json) VALUES (?, ?, ?)",
                    (did, props.get("name", did), json.dumps(feat)),
                )
    counts["dma_boundaries"] = len(geo.get("features", []))

    # 3. landmark_gazetteer.csv
    gaz_rows: list[dict[str, Any]] = []
    with db.session() as conn:
        for idx, raw in enumerate(_read_csv(samples / "landmark_gazetteer.csv"), start=1):
            clean, err = schemas.validate_csv_row("landmark_gazetteer", raw, known)
            if err or clean is None:
                continue
            aliases = [a.strip() for a in str(clean["aliases"]).split("|") if a.strip()]
            clean["aliases"] = aliases
            gaz_rows.append(clean)
            conn.execute(
                "INSERT INTO landmark_gazetteer(landmark_id, landmark, aliases_json, dma_id, lat, lon) VALUES (?, ?, ?, ?, ?, ?)",
                (clean["landmark_id"], clean["landmark"], json.dumps(aliases, ensure_ascii=False), clean["dma_id"], clean["lat"], clean["lon"]),
            )
    role3.load_gazetteer(gaz_rows)
    counts["landmark_gazetteer"] = len(gaz_rows)

    # 4. critical_sites.csv & crews.csv
    with db.session() as conn:
        cs_cnt = 0
        for idx, raw in enumerate(_read_csv(samples / "critical_sites.csv"), start=1):
            clean, err = schemas.validate_csv_row("critical_sites", raw, known)
            if clean and not err:
                conn.execute(
                    "INSERT INTO critical_sites(site_id, name, site_type, dma_id, lat, lon) VALUES (?, ?, ?, ?, ?, ?)",
                    (clean["site_id"], clean["name"], clean["site_type"], clean["dma_id"], clean["lat"], clean["lon"]),
                )
                cs_cnt += 1
        cr_cnt = 0
        for idx, raw in enumerate(_read_csv(samples / "crews.csv"), start=1):
            clean, err = schemas.validate_csv_row("crews", raw)
            if clean and not err:
                conn.execute(
                    """
                    INSERT INTO crews(crew_id, crew_name, crew_type, assignee_role, shift, shift_start, shift_end, status, base_zone_code, max_jobs_per_shift)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean["crew_id"],
                        clean["crew_name"],
                        clean["crew_type"],
                        clean.get("assignee_role"),
                        clean["shift"],
                        clean["shift_start"],
                        clean["shift_end"],
                        clean["status"],
                        clean.get("base_zone_code"),
                        clean.get("max_jobs_per_shift", 1),
                    ),
                )
                cr_cnt += 1
    counts["critical_sites"] = cs_cnt
    counts["crews"] = cr_cnt

    # 5. pressure_events.csv
    pe_list: list[dict[str, Any]] = []
    with db.session() as conn:
        for idx, raw in enumerate(_read_csv(samples / "pressure_events.csv"), start=1):
            clean, err = schemas.validate_csv_row("pressure_events", raw, known)
            if clean and not err:
                pe_list.append(clean)
                conn.execute(
                    """
                    INSERT INTO pressure_events(event_id, dma_id, ts_start, ts_end, severity, pressure_kpa, sensor_id, feed_status, provenance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'real_sample')
                    """,
                    (
                        clean["event_id"],
                        clean["dma_id"],
                        clean["ts_start"],
                        clean.get("ts_end"),
                        clean["severity"],
                        clean["pressure_kpa"],
                        clean.get("sensor_id"),
                        clean.get("feed_status", "live"),
                    ),
                )
                if clean.get("sensor_id"):
                    conn.execute(
                        """
                        INSERT INTO pressure_feed_status(sensor_id, dma_id, feed_status, last_live_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(sensor_id) DO UPDATE SET feed_status = excluded.feed_status, last_live_at = excluded.last_live_at
                        """,
                        (
                            clean["sensor_id"],
                            clean["dma_id"],
                            clean.get("feed_status", "live"),
                            clean.get("ts_end") or clean["ts_start"],
                            clean.get("ts_end") or clean["ts_start"],
                        ),
                    )
    counts["pressure_events"] = len(pe_list)

    # 6. dma_metrics.csv (strictly strip ground_truth_tag into eval_ground_truth ONLY)
    starter_metrics: list[dict[str, Any]] = []
    with db.session() as conn:
        for idx, raw in enumerate(_read_csv(samples / "dma_metrics.csv"), start=1):
            gt_tag = raw.get("ground_truth_tag") or None
            clean, err = schemas.validate_csv_row("dma_metrics", raw, known)
            if err or clean is None:
                _log_rejection(conn, "dma_metrics.csv", idx, raw, err[0] if err else "ERR", err[1] if err else "")
                continue
            starter_metrics.append(clean)
            conn.execute(
                """
                INSERT INTO dma_metrics(dma_id, ts, observed_at, flags_applied_at, metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags_json, provenance)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'real_sample')
                """,
                (
                    clean["dma_id"],
                    clean["ts"],
                    clean["ts"],
                    None,
                    clean.get("metered_consumption_kl"),
                    clean["night_flow_kl_h"],
                    clean.get("inflow_kl"),
                    json.dumps(clean["data_quality_flags"]),
                ),
            )
            conn.execute(
                "INSERT INTO eval_ground_truth(dma_id, ts, source_file, ground_truth_tag) VALUES (?, ?, ?, ?)",
                (clean["dma_id"], clean["ts"], "samples/dma_metrics.csv", gt_tag),
            )

        # Extend 28-day baseline cleanly without altering any starter row
        gen_metrics, gen_pressures, realism = extend_dma_baselines(starter_metrics, pe_list, n_days=28)
        for gm in gen_metrics:
            conn.execute(
                """
                INSERT INTO dma_metrics(dma_id, ts, observed_at, flags_applied_at, metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags_json, provenance)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'generated_baseline_v1')
                """,
                (
                    gm["dma_id"],
                    gm["ts"],
                    gm["observed_at"],
                    None,
                    gm["metered_consumption_kl"],
                    gm["night_flow_kl_h"],
                    gm["inflow_kl"],
                    json.dumps(gm["data_quality_flags"]),
                ),
            )
        for gp in gen_pressures:
            conn.execute(
                "INSERT INTO pressure_baseline(dma_id, ts, pressure_kpa, provenance) VALUES (?, ?, ?, ?)",
                (gp["dma_id"], gp["ts"], gp["pressure_kpa"], gp["provenance"]),
            )
    counts["dma_metrics_starter"] = len(starter_metrics)
    counts["dma_metrics_generated_28d"] = len(gen_metrics)

    # 7. citizen_reports.csv
    centroids = _dma_centroids(db)
    cr_loaded = 0
    with db.session() as conn:
        for idx, raw in enumerate(_read_csv(samples / "citizen_reports.csv"), start=1):
            clean, err = schemas.validate_csv_row("citizen_reports", raw, known)
            if err or clean is None:
                _log_rejection(conn, "citizen_reports.csv", idx, raw, err[0] if err else "ERR", err[1] if err else "")
                continue
            proc = role3.process_report(clean, centroids)
            _insert_citizen_report(conn, proc, "samples/citizen_reports.csv")
            cr_loaded += 1
    counts["citizen_reports"] = cr_loaded

    # 8. work_orders.csv (with mandatory ownership metadata on WO-8831)
    wo_loaded = 0
    with db.session() as conn:
        for idx, raw in enumerate(_read_csv(samples / "work_orders.csv"), start=1):
            clean, err = schemas.validate_csv_row("work_orders", raw, known)
            if err or clean is None:
                _log_rejection(conn, "work_orders.csv", idx, raw, err[0] if err else "ERR", err[1] if err else "")
                continue
            sent_to = None
            next_step = None
            if clean["wo_id"] == "WO-8831":
                sent_to = "CREW-N1 · Night Acoustic Crew 1"
                next_step = "Acoustic survey verification before excavation (clinic SITE-001 within 400m)"
            elif clean["wo_id"] == "WO-9012":
                sent_to = "CREW-D2 · Mirpur Pressure Survey Team"
                next_step = "Pressure survey & night-flow verification at Mirpur-10"
            elif clean["wo_id"] == "WO-9100":
                next_step = "Schedule meter/billing audit review (next day shift)"
            elif clean["wo_id"] == "WO-9155":
                next_step = "Assign daytime verification check"

            conn.execute(
                """
                INSERT INTO work_orders(wo_id, dma_id, opened_at, type, status, priority_hint, sla_hours_remaining, assignee_role, sent_to, next_step, closed_at, resolution_code, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean["wo_id"],
                    clean["dma_id"],
                    clean["opened_at"],
                    clean["type"],
                    clean["status"],
                    clean.get("priority_hint"),
                    clean.get("sla_hours_remaining"),
                    clean.get("assignee_role"),
                    sent_to,
                    next_step,
                    clean.get("closed_at"),
                    clean.get("resolution_code"),
                    clean.get("notes"),
                ),
            )
            audit_notes = "Initial ingest from samples/work_orders.csv"
            prev_hash = GENESIS_SHA256
            rec = compute_chained_receipt(
                prev_hash,
                {
                    "wo_id": clean["wo_id"],
                    "ts": clean["opened_at"],
                    "actor": "system_ingest",
                    "action": "baseline_ingested",
                    "from_status": None,
                    "to_status": clean["status"],
                    "assignee_role": clean.get("assignee_role"),
                    "sent_to": sent_to,
                    "notes": audit_notes,
                },
            )
            conn.execute(
                """
                INSERT INTO case_audit_log(wo_id, ts, actor, action, from_status, to_status, assignee_role, sent_to, notes, prev_sha256, receipt_sha256)
                VALUES (?, ?, 'system_ingest', 'baseline_ingested', NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean["wo_id"],
                    clean["opened_at"],
                    clean["status"],
                    clean.get("assignee_role"),
                    sent_to,
                    audit_notes,
                    prev_hash,
                    rec,
                ),
            )
            wo_loaded += 1
    counts["work_orders"] = wo_loaded

    db.set_state("global_ingest_status", "ok")
    db.set_state("active_scenarios", [])
    db.set_state("sim_now_utc", settings.default_now_utc)
    db.set_state("baseline_realism", realism)
    db.set_state("state_revision", 1)

    obs.inc("aquasentinel_ingest_rows_accepted_total", sum(counts.values()))
    obs.log_event("ingest", "baseline_loaded", counts=counts)
    return {"status": "ok", "counts": counts, "realism": realism}


def _insert_citizen_report(conn: Any, proc: dict[str, Any], source_label: str) -> None:
    conn.execute(
        """
        INSERT INTO citizen_reports(
            report_id, ts, channel, raw_text_redacted, language_tag, landmark,
            dma_id_hint, resolved_dma_id, geocode_status, candidate_dmas_json,
            geocode_uncertainty_m, lat, lon, duplicate_of, cluster_id,
            nlp_labels_json, nlp_uncertainty, negation_notes, reporter_hash, source_label
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
        ON CONFLICT(report_id) DO UPDATE SET
            ts = excluded.ts, channel = excluded.channel, raw_text_redacted = excluded.raw_text_redacted,
            language_tag = excluded.language_tag, landmark = excluded.landmark, dma_id_hint = excluded.dma_id_hint,
            geocode_uncertainty_m = excluded.geocode_uncertainty_m, lat = excluded.lat, lon = excluded.lon,
            duplicate_of = excluded.duplicate_of, reporter_hash = excluded.reporter_hash, source_label = excluded.source_label,
            resolved_dma_id = excluded.resolved_dma_id,
            geocode_status = excluded.geocode_status,
            candidate_dmas_json = excluded.candidate_dmas_json,
            nlp_labels_json = excluded.nlp_labels_json,
            nlp_uncertainty = excluded.nlp_uncertainty,
            negation_notes = excluded.negation_notes
        """,
        (
            proc["report_id"],
            proc["ts"],
            proc["channel"],
            proc["raw_text_redacted"],
            proc["language_tag"],
            proc.get("landmark"),
            proc.get("dma_id_hint"),
            proc["resolved_dma_id"],
            proc["geocode_status"],
            json.dumps(proc["candidate_dmas"]),
            proc["geocode_uncertainty_m"],
            proc.get("lat"),
            proc.get("lon"),
            proc.get("duplicate_of"),
            json.dumps(proc["nlp_labels"]),
            proc["nlp_uncertainty"],
            proc["negation_notes"],
            proc.get("reporter_hash"),
            redact_pii(source_label),
        ),
    )


def _log_rejection(conn: Any, source_file: str, row_num: int, raw: dict[str, Any], code: str, detail: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_raw = {k: redact_pii(str(v)) if isinstance(v, str) else v for k, v in raw.items()}
    conn.execute(
        """
        INSERT INTO ingest_rejections(ts, source_file, row_num, raw_row_json, error_code, error_detail)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (ts, source_file, row_num, json.dumps(safe_raw, ensure_ascii=False), code, redact_pii(detail)),
    )


def _bump_revision(db: Database) -> int:
    rev = int(db.get_state("state_revision", 1)) + 1
    db.set_state("state_revision", rev)
    return rev


def ingest_csv_rows(
    db: Database,
    schemas: SchemaRegistry,
    role3: Role3CitizenNLPEngine,
    dataset: str,
    rows: list[dict[str, Any]],
    source_label: str,
) -> dict[str, Any]:
    """Validate and ingest external rows cleanly, rejecting & logging bad rows without crashing."""
    known = _known_dmas(db)
    centroids = _dma_centroids(db)
    accepted = 0
    rejected: list[dict[str, Any]] = []

    with db.session() as conn:
        for idx, raw in enumerate(rows, start=1):
            gt_tag = raw.get("ground_truth_tag")
            clean, err = schemas.validate_csv_row(dataset, raw, known)
            if clean is not None and dataset == "work_orders" and clean["status"] == "assigned":
                current = conn.execute("SELECT assignee_role, sent_to FROM work_orders WHERE wo_id = ?", (clean["wo_id"],)).fetchone()
                owner = clean.get("assignee_role") or (current["assignee_role"] if current else None)
                recipient = clean.get("sent_to") or (current["sent_to"] if current else None) or owner
                if not all(isinstance(v, str) and v.strip() for v in (owner, recipient)):
                    err = ("MISSING_OWNER", "Assigned work requires a responsible role and recipient")
                clean.update(assignee_role=owner, sent_to=recipient)
            if err or clean is None:
                code, detail = err or ("UNKNOWN_ERROR", "Validation failed")
                _log_rejection(conn, source_label, idx, raw, code, detail)
                rejected.append({"row_num": idx, "error_code": code, "error_detail": detail})
                continue

            if dataset == "dma_metrics":
                conn.execute(
                    """
                    INSERT INTO dma_metrics(dma_id, ts, observed_at, flags_applied_at, metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags_json, provenance)
                    VALUES (?, ?, ?, NULL, ?, ?, ?, ?, 'scenario_overlay')
                    ON CONFLICT(dma_id, ts, provenance) DO UPDATE SET
                        observed_at = excluded.observed_at,
                        metered_consumption_kl = excluded.metered_consumption_kl,
                        night_flow_kl_h = excluded.night_flow_kl_h,
                        inflow_kl = excluded.inflow_kl,
                        data_quality_flags_json = excluded.data_quality_flags_json
                    """,
                    (
                        clean["dma_id"],
                        clean["ts"],
                        clean["ts"],
                        clean.get("metered_consumption_kl"),
                        clean["night_flow_kl_h"],
                        clean.get("inflow_kl"),
                        json.dumps(clean["data_quality_flags"]),
                    ),
                )
                if gt_tag:
                    conn.execute(
                        "INSERT INTO eval_ground_truth(dma_id, ts, source_file, ground_truth_tag) VALUES (?, ?, ?, ?)",
                        (clean["dma_id"], clean["ts"], source_label, gt_tag),
                    )
            elif dataset == "citizen_reports":
                proc = role3.process_report(clean, centroids)
                _insert_citizen_report(conn, proc, source_label)
            elif dataset == "work_orders":
                conn.execute(
                    """
                    INSERT INTO work_orders(wo_id, dma_id, opened_at, type, status, priority_hint, sla_hours_remaining, assignee_role, sent_to, next_step, closed_at, resolution_code, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'New intake — awaiting coordinator review', ?, ?, ?)
                    ON CONFLICT(wo_id) DO UPDATE SET status = excluded.status, sla_hours_remaining = excluded.sla_hours_remaining,
                        assignee_role = COALESCE(excluded.assignee_role, work_orders.assignee_role),
                        sent_to = COALESCE(excluded.sent_to, work_orders.sent_to)
                    """,
                    (
                        clean["wo_id"],
                        clean["dma_id"],
                        clean["opened_at"],
                        clean["type"],
                        clean["status"],
                        clean.get("priority_hint"),
                        clean.get("sla_hours_remaining"),
                        clean.get("assignee_role"),
                        clean.get("sent_to"),
                        clean.get("closed_at"),
                        clean.get("resolution_code"),
                        clean.get("notes"),
                    ),
                )
            elif dataset == "pressure_events":
                conn.execute(
                    """
                    INSERT INTO pressure_events(event_id, dma_id, ts_start, ts_end, severity, pressure_kpa, sensor_id, feed_status, provenance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'scenario_overlay')
                    ON CONFLICT(event_id) DO UPDATE SET pressure_kpa = excluded.pressure_kpa,
                        ts_start = excluded.ts_start, ts_end = excluded.ts_end, severity = excluded.severity,
                        sensor_id = excluded.sensor_id, feed_status = excluded.feed_status
                    """,
                    (
                        clean["event_id"],
                        clean["dma_id"],
                        clean["ts_start"],
                        clean.get("ts_end"),
                        clean["severity"],
                        clean["pressure_kpa"],
                        clean.get("sensor_id"),
                        clean.get("feed_status", "live"),
                    ),
                )
                if clean.get("sensor_id") and clean.get("feed_status", "live") == "live":
                    contact = clean.get("ts_end") or clean["ts_start"]
                    conn.execute("""
                        INSERT INTO pressure_feed_status(sensor_id, dma_id, feed_status, last_live_at, updated_at)
                        VALUES (?, ?, 'live', ?, ?)
                        ON CONFLICT(sensor_id) DO UPDATE SET feed_status = 'live',
                            last_live_at = excluded.last_live_at, updated_at = excluded.updated_at
                        WHERE excluded.last_live_at > pressure_feed_status.updated_at
                    """, (clean["sensor_id"], clean["dma_id"], contact, contact))
                elif clean.get("sensor_id"):
                    conn.execute("""
                        UPDATE pressure_feed_status SET feed_status = ?, updated_at = ?
                        WHERE sensor_id = ? AND updated_at <= ?
                    """, (clean["feed_status"], clean["ts_start"], clean["sensor_id"], clean["ts_start"]))
            accepted += 1

    obs.inc("aquasentinel_ingest_rows_accepted_total", accepted)
    obs.inc("aquasentinel_ingest_rows_rejected_total", len(rejected))
    obs.log_event("ingest", "batch_processed", source=source_label, dataset=dataset, accepted=accepted, rejected=len(rejected))
    if accepted > 0:
        _bump_revision(db)
    return {"source": source_label, "dataset": dataset, "accepted": accepted, "rejected_count": len(rejected), "rejections": rejected}


def ingest_invalid_sample(db: Database, schemas: SchemaRegistry, role3: Role3CitizenNLPEngine, settings: Settings) -> dict[str, Any]:
    """Run samples/invalid_ingest.csv separately and log all 6 invalid row rejections."""
    rows = _read_csv(settings.data_pack_dir / "samples" / "invalid_ingest.csv")
    return ingest_csv_rows(db, schemas, role3, "dma_metrics", rows, "samples/invalid_ingest.csv")


def ingest_holdout_sample(db: Database, schemas: SchemaRegistry, role3: Role3CitizenNLPEngine, settings: Settings) -> dict[str, Any]:
    """Run samples/holdout_injection.csv (partial MNF-only self-test) safely through ingest."""
    raw_rows = _read_csv(settings.data_pack_dir / "samples" / "holdout_injection.csv")
    known = _known_dmas(db)
    accepted = 0
    rejected: list[dict[str, Any]] = []
    with db.session() as conn:
        for idx, raw in enumerate(raw_rows, start=1):
            did = (raw.get("dma_id") or "").strip()
            ts = (raw.get("ts") or "").strip()
            try:
                nf = float(raw["night_flow_kl_h"])
                if did not in known or nf < 0 or not ts.endswith("Z"):
                    raise ValueError("Invalid partial holdout fields")
            except Exception as exc:
                _log_rejection(conn, "samples/holdout_injection.csv", idx, raw, "HOLDOUT_SCHEMA_ERROR", str(exc))
                rejected.append({"row_num": idx, "error_detail": str(exc)})
                continue
            conn.execute(
                """
                INSERT INTO dma_metrics(dma_id, ts, observed_at, flags_applied_at, metered_consumption_kl, night_flow_kl_h, inflow_kl, data_quality_flags_json, provenance)
                VALUES (?, ?, ?, NULL, NULL, ?, NULL, '["ok"]', 'scenario_overlay')
                ON CONFLICT(dma_id, ts, provenance) DO UPDATE SET night_flow_kl_h = excluded.night_flow_kl_h
                """,
                (did, ts, ts, nf),
            )
            if raw.get("ground_truth_tag"):
                conn.execute(
                    "INSERT INTO eval_ground_truth(dma_id, ts, source_file, ground_truth_tag) VALUES (?, ?, ?, ?)",
                    (did, ts, "samples/holdout_injection.csv", raw["ground_truth_tag"]),
                )
            accepted += 1
    _bump_revision(db)
    db.set_state("sim_now_utc", "2025-12-02T06:00:00Z")
    return {"source": "samples/holdout_injection.csv", "dataset": "dma_metrics_partial_holdout", "accepted": accepted, "rejected_count": len(rejected), "rejections": rejected}


def replay_scenario(
    db: Database,
    schemas: SchemaRegistry,
    role3: Role3CitizenNLPEngine,
    settings: Settings,
    scenario: str,
    reset_first: bool = False,
) -> dict[str, Any]:
    """Replay Scenarios A, B, C, B+C (tie-breaker), D, or E idempotently onto current state."""
    sc = scenario.lower().strip()
    valid_map = {"a", "b", "c", "bc", "b+c", "d", "e"}
    if sc not in valid_map:
        raise ValueError(f"Unsupported scenario '{scenario}'. Choose from a, b, c, b+c, d, e.")

    if reset_first or sc in {"bc", "b+c"}:
        load_baseline(db, schemas, role3, settings)

    if sc in {"bc", "b+c"}:
        res_b = replay_scenario(db, schemas, role3, settings, "b", reset_first=False)
        res_c = replay_scenario(db, schemas, role3, settings, "c", reset_first=False)
        return {"scenario": "b+c", "results": [res_b, res_c], "revision": _bump_revision(db)}

    scen_root = settings.data_pack_dir / "scenarios"
    details: dict[str, Any] = {}

    if sc == "a":
        rows = _read_csv(scen_root / "scenario_a_billing_spike" / "dma_metrics_overlay.csv")
        details = ingest_csv_rows(db, schemas, role3, "dma_metrics", rows, "scenario_a/dma_metrics_overlay.csv")
        db.set_state("sim_now_utc", "2025-12-02T06:00:00Z")

    elif sc == "b":
        burst_rows = _read_csv(scen_root / "scenario_b_report_flood" / "citizen_reports_burst.csv")
        ov_rows = _read_csv(scen_root / "scenario_b_report_flood" / "dma_metrics_overlay.csv")
        r_rep = ingest_csv_rows(db, schemas, role3, "citizen_reports", burst_rows, "scenario_b/citizen_reports_burst.csv")
        r_ov = ingest_csv_rows(db, schemas, role3, "dma_metrics", ov_rows, "scenario_b/dma_metrics_overlay.csv")
        details = {"reports": r_rep, "metrics_overlay": r_ov}

    elif sc == "c":
        payload = json.loads((scen_root / "scenario_c_stale_pressure" / "pressure_feed_status.json").read_text(encoding="utf-8"))
        err = schemas.validate_json_payload("pressure_feed_status", payload)
        if err:
            raise ValueError(f"Scenario C JSON failed validation: {err}")

        db.set_state("global_ingest_status", payload["global_ingest_status"])
        with db.session() as conn:
            for s in payload["sensors"]:
                conn.execute(
                    """
                    INSERT INTO pressure_feed_status(sensor_id, dma_id, feed_status, last_live_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(sensor_id) DO UPDATE SET
                        dma_id = excluded.dma_id,
                        feed_status = excluded.feed_status,
                        last_live_at = excluded.last_live_at,
                        updated_at = excluded.updated_at
                    """,
                    (s["sensor_id"], s["dma_id"], s["feed_status"], s["last_live_at"], settings.default_now_utc),
                )
            # Apply flag-only overlay strictly preserving last known metric values & original observed_at!
            for ov in payload["dma_metric_overlay"]:
                latest_row = conn.execute(
                    """
                    SELECT id, observed_at FROM dma_metrics
                    WHERE dma_id = ?
                    ORDER BY ts DESC, id DESC LIMIT 1
                    """,
                    (ov["dma_id"],),
                ).fetchone()
                if latest_row:
                    conn.execute(
                        """
                        UPDATE dma_metrics
                        SET data_quality_flags_json = ?, flags_applied_at = ?
                        WHERE id = ?
                        """,
                        (json.dumps(ov["data_quality_flags"]), ov["ts"], latest_row["id"]),
                    )
        details = {"global_ingest_status": payload["global_ingest_status"], "sensors_updated": len(payload["sensors"])}

    elif sc == "d":
        rows = _read_csv(scen_root / "scenario_d_combined_stress" / "dma_metrics_overlay.csv")
        details = ingest_csv_rows(db, schemas, role3, "dma_metrics", rows, "scenario_d/dma_metrics_overlay.csv")
        db.set_state("sim_now_utc", "2025-12-03T06:00:00Z")

    elif sc == "e":
        wo_upd = json.loads((scen_root / "scenario_e_case_closure" / "work_order_update.json").read_text(encoding="utf-8"))
        err = schemas.validate_json_payload("work_order_update", wo_upd)
        if err:
            raise ValueError(f"Scenario E work_order_update failed validation: {err}")

        with db.session() as conn:
            cur = conn.execute("SELECT * FROM work_orders WHERE wo_id = ?", (wo_upd["wo_id"],)).fetchone()
            if cur is None:
                raise ValueError(f"Work order {wo_upd['wo_id']} not found")
            # Merge partial update strictly preserving assignee_role and sent_to!
            conn.execute(
                """
                UPDATE work_orders
                SET status = ?, closed_at = ?, resolution_code = ?, notes = ?, next_step = 'Closed — verify normalized metrics'
                WHERE wo_id = ?
                """,
                (
                    wo_upd["status"],
                    wo_upd.get("closed_at"),
                    wo_upd.get("resolution_code"),
                    wo_upd.get("notes"),
                    wo_upd["wo_id"],
                ),
            )
            closed_ts = wo_upd.get("closed_at") or settings.default_now_utc
            # Close any ongoing pressure event in this DMA upon leak_repaired closure
            if wo_upd.get("resolution_code") == "leak_repaired":
                conn.execute(
                    "UPDATE pressure_events SET ts_end = ? WHERE dma_id = ? AND ts_end IS NULL",
                    (closed_ts, cur["dma_id"]),
                )
            prev_hash = _latest_wo_hash(conn, wo_upd["wo_id"])
            audit_notes = f"[{wo_upd.get('resolution_code')}] {wo_upd.get('notes', '')}"
            rec = compute_chained_receipt(
                prev_hash,
                {
                    "wo_id": wo_upd["wo_id"],
                    "ts": closed_ts,
                    "actor": "field_crew_update",
                    "action": "scenario_e_closure",
                    "from_status": cur["status"],
                    "to_status": wo_upd["status"],
                    "assignee_role": cur["assignee_role"],
                    "sent_to": cur["sent_to"],
                    "notes": audit_notes,
                },
            )
            conn.execute(
                """
                INSERT INTO case_audit_log(wo_id, ts, actor, action, from_status, to_status, assignee_role, sent_to, notes, prev_sha256, receipt_sha256)
                VALUES (?, ?, 'field_crew_update', 'scenario_e_closure', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wo_upd["wo_id"],
                    closed_ts,
                    cur["status"],
                    wo_upd["status"],
                    cur["assignee_role"],
                    cur["sent_to"],
                    audit_notes,
                    prev_hash,
                    rec,
                ),
            )
        norm_rows = _read_csv(scen_root / "scenario_e_case_closure" / "dma_metrics_normalize.csv")
        r_norm = ingest_csv_rows(db, schemas, role3, "dma_metrics", norm_rows, "scenario_e/dma_metrics_normalize.csv")
        db.set_state("sim_now_utc", "2025-12-02T06:00:00Z")
        details = {"work_order_merged": wo_upd["wo_id"], "preserved_assignee_role": cur["assignee_role"], "metrics": r_norm}

    active = list(db.get_state("active_scenarios", []))
    if sc.upper() not in active:
        active.append(sc.upper())
    db.set_state("active_scenarios", active)
    rev = _bump_revision(db)
    obs.log_event("scenario", f"replayed_{sc}", active_scenarios=active, details=details)
    return {"scenario": sc.upper(), "active_scenarios": active, "details": details, "revision": rev}
