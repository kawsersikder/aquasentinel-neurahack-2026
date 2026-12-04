"""Tests for C_dir conflict math and all Scenarios (A, B, C, B+C tie-breaker, D, E, What-If)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.config import Settings
from app.intelligence.fusion_policy import directional_jsd_conflict
from app.pipeline import AquaSentinelPipeline


def _make_pipe(tmp_path: Path) -> AquaSentinelPipeline:
    base = Path(__file__).resolve().parent.parent
    settings = Settings(
        data_pack_dir=base / "data" / "Data_Pack",
        db_path=tmp_path / "test.db",
        artifact_dir=base / "data" / "artifacts",
        pii_hmac_key="test-hmac-key",
    )
    pipe = AquaSentinelPipeline(settings)
    pipe.initialize(force_reload=True)
    return pipe


def test_c_dir_conflict_fixes_excess_conflict_bug() -> None:
    a_strong = np.array([21.0, 1.0, 1.0, 1.0])
    a_weak = np.array([1.5, 1.0, 1.0, 1.0])
    assert directional_jsd_conflict(a_strong, a_weak) < 1e-6

    a_vac = np.array([1.0, 1.0, 1.0, 1.0])
    assert directional_jsd_conflict(a_strong, a_vac) == 0.0

    a_norm = np.array([1.2, 1.0, 1.0, 11.0])
    a_cit = np.array([4.5, 1.0, 1.0, 1.0])
    assert directional_jsd_conflict(a_norm, a_cit) > 0.25


def test_scenario_a_billing_spike_suppresses_leak(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("a", reset_first=True)
    q, _ = pipe.get_queue_and_schedule()
    jtr = next(x for x in q["items"] if x["dma_id"] == "DMA-JTR-002")
    assert jtr["role1"]["top_pattern"] == "billing_batch_artifact"
    assert jtr["role1"]["estimated_surge_m3_day"] == 0.0
    assert jtr["fusion"]["billing_artifact_suppressed"] is True
    assert jtr["fusion"]["act_allowed"] is False


def test_scenario_b_report_flood_verification_first_not_buried(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b", reset_first=True)
    q, _ = pipe.get_queue_and_schedule()
    dhn = next(x for x in q["items"] if x["dma_id"] == "DMA-DHN-003")
    assert dhn["rank"] <= 3
    assert dhn["fusion"]["action_tier"] == "VERIFICATION_FIRST"
    assert dhn["fusion"]["review_required"] is True
    assert dhn["fusion"]["act_allowed"] is False
    assert dhn["fusion"]["c_flow_citizen"] >= 0.15


def test_scenario_c_degraded_timestamps_and_whatif(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("c", reset_first=True)
    q, _ = pipe.get_queue_and_schedule()
    by_id = {x["dma_id"]: x for x in q["items"]}

    gul = by_id["DMA-GUL-014"]
    mdp = by_id["DMA-MDP-007"]
    dhn = by_id["DMA-DHN-003"]

    assert q["global_ingest_status"] == "degraded"
    assert gul["fusion"]["confidence"] <= 0.59
    assert gul["fusion"]["degraded_mode"] is True
    assert gul["fusion"]["act_allowed"] is False
    assert gul["role1"]["observed_at"] == "2025-12-01T00:00:00Z"
    assert gul["role1"]["flags_applied_at"] == "2025-12-01T18:00:00Z"
    assert gul["role2"]["last_live_at"] == "2025-12-01T14:32:00Z"

    assert mdp["role2"]["feed_status"] == "offline"
    assert mdp["fusion"]["confidence"] <= 0.59
    assert dhn["role2"]["feed_status"] == "live"

    # Both GUL-014 and MDP-007 cleanly flip back to DISPATCH_REPAIR on What-If Live!
    wi_gul = pipe.compute_whatif("DMA-GUL-014", force_live_feeds=True)
    wi_mdp = pipe.compute_whatif("DMA-MDP-007", force_live_feeds=True)
    assert wi_gul["whatif_live"]["confidence"] > 0.80 and wi_gul["whatif_live"]["act_allowed"] is True
    assert wi_mdp["whatif_live"]["confidence"] > 0.80 and wi_mdp["whatif_live"]["act_allowed"] is True


def test_scenario_bc_tiebreaker_order_independent(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b", reset_first=True)
    pipe.run_scenario("c", reset_first=False)
    q_bc, _ = pipe.get_queue_and_schedule()

    pipe.run_scenario("c", reset_first=True)
    pipe.run_scenario("b", reset_first=False)
    q_cb, _ = pipe.get_queue_and_schedule()

    for it_bc, it_cb in zip(q_bc["items"], q_cb["items"]):
        assert it_bc["dma_id"] == it_cb["dma_id"]
        assert abs(it_bc["fusion"]["confidence"] - it_cb["fusion"]["confidence"]) < 1e-4
        assert it_bc["fusion"]["action_tier"] == it_cb["fusion"]["action_tier"]

    by_id = {x["dma_id"]: x for x in q_bc["items"]}
    assert by_id["DMA-GUL-014"]["fusion"]["degraded_mode"] is True
    assert by_id["DMA-MDP-007"]["role2"]["feed_status"] == "offline"
    assert by_id["DMA-DHN-003"]["role3"]["raw_report_count"] == 10
    assert by_id["DMA-DHN-003"]["fusion"]["action_tier"] == "VERIFICATION_FIRST"


def test_scenario_d_combined_and_e_recovery_preserves_owner(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("d", reset_first=True)
    q_d, _ = pipe.get_queue_and_schedule()
    mdp_d = next(x for x in q_d["items"] if x["dma_id"] == "DMA-MDP-007")
    assert mdp_d["role1"]["top_pattern"] == "leak_plus_surge"
    assert mdp_d["role1"]["estimated_loss_m3_day"] <= (mdp_d["role1"]["inflow_kl"] - mdp_d["role1"]["metered_consumption_kl"] + 1e-6)
    assert mdp_d["role1"]["estimated_loss_m3_day"] > 120.0
    assert mdp_d["role1"]["estimated_surge_m3_day"] > 60.0
    assert mdp_d["fusion"]["mu_predicates"]["G5_residual"] is True

    # Scenario E: WO-8831 merges cleanly preserving assignee_role, closes PE-4401 & suppresses pre-repair reports with normal flow and stale pressure.
    pipe.run_scenario("e", reset_first=True)
    q_e, _ = pipe.get_queue_and_schedule()
    gul_e = next(x for x in q_e["items"] if x["dma_id"] == "DMA-GUL-014")
    assert gul_e["role1"]["top_pattern"] == "normal"
    assert gul_e["fusion"]["action_tier"] == "HUMAN_REVIEW_REQUIRED"
    assert gul_e["role2"]["feed_status"] == "stale"
    assert not gul_e["fusion"]["act_allowed"]
    assert gul_e["role3"]["raw_report_count"] == 0
    assert gul_e["rank"] > 2

    with pipe.db.session() as conn:
        wo = conn.execute("SELECT * FROM work_orders WHERE wo_id = 'WO-8831'").fetchone()
        aud = conn.execute("SELECT * FROM case_audit_log WHERE wo_id = 'WO-8831' ORDER BY id DESC LIMIT 1").fetchone()
    assert wo["status"] == "closed"
    assert wo["assignee_role"] == "crew_lead_night"
    assert wo["resolution_code"] == "leak_repaired"
    assert aud is not None and len(aud["receipt_sha256"]) == 64
