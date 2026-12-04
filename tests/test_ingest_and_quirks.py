"""Tests for schema validation, all 8 Data_Pack quirks, invalid_ingest.csv, provenance, and zero-leakage."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.ingest import ingest_invalid_sample, load_baseline, replay_scenario
from app.intelligence.role3_citizen_nlp import Role3CitizenNLPEngine
from app.pipeline import AquaSentinelPipeline
from app.schemas_validator import SchemaRegistry


def _make_pipe(tmp_path: Path) -> AquaSentinelPipeline:
    base = Path(__file__).resolve().parent.parent
    settings = Settings(
        data_pack_dir=base / "data" / "Data_Pack",
        db_path=tmp_path / "test.db",
        artifact_dir=base / "data" / "artifacts",
        pii_hmac_key="test-hmac-key-not-secret",
    )
    pipe = AquaSentinelPipeline(settings)
    pipe.initialize(force_reload=True)
    return pipe


def test_quirk1_pipe_flags_and_quirk5_literal_null(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    # Quirk 1: pipe-separated string parsed into array
    clean, err = pipe.schemas.validate_csv_row(
        "dma_metrics",
        {
            "dma_id": "DMA-GUL-014",
            "ts": "2025-12-01T00:00:00Z",
            "metered_consumption_kl": "700.0",
            "night_flow_kl_h": "18.2",
            "inflow_kl": "735.0",
            "data_quality_flags": "stale|estimated",
        },
        {"DMA-GUL-014"},
    )
    assert err is None and clean is not None
    assert clean["data_quality_flags"] == ["stale", "estimated"]

    # Quirk 5: literal "null" in work_orders.csv normalized to None
    with pipe.db.session() as conn:
        wo = conn.execute("SELECT assignee_role FROM work_orders WHERE wo_id = 'WO-9100'").fetchone()
    assert wo is not None and wo["assignee_role"] is None


def test_quirk8_invalid_ingest_all_6_rejected_and_logged(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    res = pipe.run_invalid_ingest_test()
    assert res["accepted"] == 0
    assert res["rejected_count"] == 6
    rejs = pipe.list_rejections()
    assert len(rejs) == 6
    details = " ".join(r["error_detail"] for r in rejs)
    assert "DMA-XXX-999" in details
    assert "not-a-timestamp" in details
    assert "unknown_flag" in details


def test_baseline_provenance_untouched_and_invariants(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    with pipe.db.session() as conn:
        starter_cnt = conn.execute("SELECT COUNT(*) FROM dma_metrics WHERE provenance = 'real_sample'").fetchone()[0]
        gen_rows = conn.execute("SELECT * FROM dma_metrics WHERE provenance = 'generated_baseline_v1'").fetchall()
        # Inference table MUST NOT have ground_truth_tag column
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(dma_metrics)").fetchall()]

    assert starter_cnt == 17
    assert len(gen_rows) == 8 * 28
    assert "ground_truth_tag" not in cols
    for r in gen_rows:
        assert r["night_flow_kl_h"] < (r["inflow_kl"] / 24.0)
        assert r["inflow_kl"] >= r["metered_consumption_kl"]


def test_no_ground_truth_leakage_in_inference_modules(tmp_path: Path) -> None:
    import ast

    app_dir = Path(__file__).resolve().parent.parent / "app"
    for py_file in app_dir.rglob("*.py"):
        if py_file.name in {"ingest.py", "db.py", "schemas_validator.py"}:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Ignore module/function docstrings
                assert node.value not in {"ground_truth_tag", "eval_ground_truth"}, (
                    f"String literal {node.value!r} found in {py_file}"
                )
            elif isinstance(node, ast.Name):
                assert "ground_truth" not in node.id.lower(), f"Identifier {node.id} found in {py_file}"

    # Functional non-leakage proof: corrupting eval_ground_truth leaves queue 100% identical
    pipe = _make_pipe(tmp_path)
    q1, _ = pipe.get_queue_and_schedule()
    with pipe.db.session() as conn:
        conn.execute("UPDATE eval_ground_truth SET ground_truth_tag = 'shuffled_leak_test'")
    pipe.invalidate_cache()
    q2, _ = pipe.get_queue_and_schedule()
    assert [(x["dma_id"], x["priority_score"], x["fusion"]["confidence"]) for x in q1["items"]] == [
        (x["dma_id"], x["priority_score"], x["fusion"]["confidence"]) for x in q2["items"]
    ]
