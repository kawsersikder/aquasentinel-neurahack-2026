"""Unit & integration tests verifying Roles 1, 2, 3, and 4 + every caught ML/math/NLP bug fix."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.cases import create_case
from app.config import Settings
from app.intelligence.role3_citizen_nlp import aggregate_dma_citizen_signals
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


def test_role1_disentangles_billing_heat_leak_recovery_and_holdout(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    q, _ = pipe.get_queue_and_schedule()
    by_id = {x["dma_id"]: x for x in q["items"]}

    # Baseline DMA-GUL-014 & DMA-MDP-007 must both pass G5_residual & mass-conservation!
    assert by_id["DMA-GUL-014"]["role1"]["top_pattern"] in {"physical_leak", "leak_plus_surge"}
    assert by_id["DMA-GUL-014"]["fusion"]["act_allowed"] is True
    mdp = by_id["DMA-MDP-007"]
    assert mdp["role1"]["top_pattern"] == "leak_plus_surge"
    assert mdp["fusion"]["mu_predicates"]["G5_residual"] is True
    assert mdp["role1"]["estimated_loss_m3_day"] <= (mdp["role1"]["inflow_kl"] - mdp["role1"]["metered_consumption_kl"] + 1e-6)
    assert mdp["role2"]["pressure_age_h"] == 20.0
    assert mdp["role2"]["last_live_at"] == "2025-11-30T22:00:00Z"
    assert mdp["role2"]["pressure_observed_at"] == "2025-11-30T18:00:00Z"
    assert mdp["fusion"]["confidence"] <= 0.59
    assert not mdp["fusion"]["act_allowed"]

    # Partial-channel holdout_injection.csv (DMA-BRD-005 night_flow only = 14.2 vs ~8.5)
    hist_brd = pipe.get_dma_history("DMA-BRD-005")["history"]
    hist_brd.append(
        {
            "dma_id": "DMA-BRD-005",
            "ts": "2025-12-02T00:00:00Z",
            "observed_at": "2025-12-02T00:00:00Z",
            "flags_applied_at": None,
            "metered_consumption_kl": None,
            "night_flow_kl_h": 14.2,
            "inflow_kl": None,
            "data_quality_flags": ["ok"],
            "provenance": "holdout",
        }
    )
    pred_brd = pipe.role1.predict_dma(hist_brd, pipe._dma_baselines["DMA-BRD-005"], datetime(2025, 12, 2, 6, 0, tzinfo=timezone.utc))
    assert pred_brd["p_leak_family"] > 0.65
    assert pred_brd["estimated_loss_m3_day"] > 50.0


def test_role2_pe4402_recency_and_illegal_review_guardrail(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    # Create an illegal_connection_review case -> MUST be flagged review-only & never inflate hydraulic WOs or wording
    created = create_case(
        pipe.db,
        {
            "wo_id": "WO-9991",
            "dma_id": "DMA-BRD-005",
            "type": "illegal_connection_review",
            "status": "open",
            "priority_hint": "low",
            "sla_hours_remaining": 96.0,
            "notes": "Unusual night meter pattern; needs verification review only.",
        },
    )
    assert created["is_review_category_only"] is True
    assert "Review Category Only" in created["type_label"]

    pipe.invalidate_cache()
    q, _ = pipe.get_queue_and_schedule()
    by_id = {x["dma_id"]: x for x in q["items"]}

    assert by_id["DMA-MDP-007"]["role2"]["event_severity_decayed"] > 0.45
    assert by_id["DMA-MDP-007"]["role2"]["hydraulic_stress_score"] > 0.25
    assert by_id["DMA-UTT-011"]["role2"]["feed_status"] == "unmonitored"
    assert by_id["DMA-UTT-011"]["role2"]["hydraulic_reliability"] == 0.0

    brd = by_id["DMA-BRD-005"]
    assert brd["role2"]["illegal_review_flag"] is True
    assert brd["role2"]["open_hydraulic_wo_count"] == 0  # illegal_connection_review never inflates hydraulic count!
    assert "Review Category Only" in (brd["role2"]["illegal_review_notice"] or "")


def test_role3_adversarial_negation_dedup_geocoder_and_pii(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b", reset_first=True)
    q, _ = pipe.get_queue_and_schedule()
    dhn = next(x for x in q["items"] if x["dma_id"] == "DMA-DHN-003")

    assert dhn["role3"]["raw_report_count"] == 10
    assert "RPT-B-0006" in dhn["role3"]["report_ids"]
    assert dhn["role3"]["unique_clusters"] == 6
    assert dhn["role3"]["viral_burst_flag"] is True

    # Reverse-DoS spam test
    with pipe.db.session() as conn:
        reps = [
            {**dict(r), "candidate_dmas": json.loads(r["candidate_dmas_json"]), "nlp_labels": json.loads(r["nlp_labels_json"])}
            for r in conn.execute("SELECT * FROM citizen_reports").fetchall()
        ]
    now = datetime(2025, 12, 1, 18, 0, tzinfo=timezone.utc)
    base_e = dhn["role3"]["e_citizen_leak"]
    dhn_reps = [r for r in reps if r["resolved_dma_id"] == "DMA-DHN-003"]
    template_spam = dhn_reps[0]
    flooded = list(dhn_reps) + [{**template_spam, "report_id": f"SPAM-{i}", "duplicate_of": template_spam["report_id"]} for i in range(50)]
    res_flood = aggregate_dma_citizen_signals(flooded, "DMA-DHN-003", now, window_hours=72.0)
    assert abs(res_flood["e_citizen_leak"] - base_e) < 1e-6

    centroids = {d["dma_id"]: (d["centroid_lat"], d["centroid_lon"]) for d in pipe.get_map_payload()["dmas"]}

    # Adversarial #1: Bangla double negation ("পানি নেই না এখন পানি আসছে ঠিক হয়ে গেছে") -> NOT outage!
    r_dn = pipe.role3.process_report(
        {"report_id": "ADV-1", "ts": "2025-12-01T17:30:00Z", "channel": "app", "text": "পানি নেই না, এখন পানি আসছে ঠিক হয়ে গেছে", "language": "bn"},
        centroids,
    )
    assert r_dn["nlp_labels"]["no_water"] <= 0.05
    assert r_dn["nlp_labels"]["restored_or_non_issue"] >= 0.90

    # Adversarial #2: Negated leak in Bangla & English -> NOT visible_leak!
    r_nl_bn = pipe.role3.process_report(
        {"report_id": "ADV-2", "ts": "2025-12-01T17:30:00Z", "channel": "app", "text": "মিরপুর ১০ এ পানির লাইন ফাটা না শুধু চাপ কম", "language": "bn"},
        centroids,
    )
    assert r_nl_bn["nlp_labels"]["visible_leak"] <= 0.05
    assert r_nl_bn["nlp_labels"]["low_pressure"] >= 0.90
    assert r_nl_bn["resolved_dma_id"] == "DMA-MDP-007"

    r_nl_en = pipe.role3.process_report(
        {"report_id": "ADV-3", "ts": "2025-12-01T17:30:00Z", "channel": "app", "text": "no leak just low pressure near Johnson Rd", "language": "en"},
        centroids,
    )
    assert r_nl_en["nlp_labels"]["visible_leak"] <= 0.05
    assert r_nl_en["resolved_dma_id"] == "DMA-BRD-005"

    # Adversarial #3: Typo landmark ("Mripur 12 pallbi") -> DMA-MDP-019, Unknown ("Gulshan 2 road 45") -> [], Ambiguous ("Mirpur") -> 2 DMAs
    r_typo = pipe.role3.process_report(
        {"report_id": "ADV-4", "ts": "2025-12-01T17:30:00Z", "channel": "social", "text": "Mripur 12 pallbi te pani ashena", "language": "mixed"},
        centroids,
    )
    assert r_typo["resolved_dma_id"] == "DMA-MDP-019"

    r_unk = pipe.role3.process_report(
        {"report_id": "ADV-5", "ts": "2025-12-01T17:30:00Z", "channel": "social", "text": "Gulshan 2 road 45 e pani nei 01712345678", "language": "mixed"},
        centroids,
    )
    assert r_unk["geocode_status"] == "ambiguous_review"
    assert r_unk["resolved_dma_id"] is None
    assert r_unk["candidate_dmas"] == []
    assert "[REDACTED_PHONE]" in r_unk["raw_text_redacted"]

    r_amb = pipe.role3.process_report(
        {"report_id": "ADV-6", "ts": "2025-12-01T17:30:00Z", "channel": "app", "text": "Mirpur e pani nai", "language": "en"},
        centroids,
    )
    assert r_amb["geocode_status"] == "ambiguous_review"
    assert set(r_amb["candidate_dmas"]) == {"DMA-MDP-007", "DMA-MDP-019"}

    # Adversarial #4: Cross-script dedup merges same-channel BN + Banglish + EN within 30m
    cross = [
        pipe.role3.process_report({"report_id": "CS-1", "ts": "2025-12-01T17:00:00Z", "channel": "social", "text": "ধানমন্ডি ২৭-এ পানি নেই", "language": "bn", "dma_id_hint": "DMA-DHN-003"}, centroids),
        pipe.role3.process_report({"report_id": "CS-2", "ts": "2025-12-01T17:05:00Z", "channel": "social", "text": "Dhanmondi 27 e pani nei", "language": "mixed", "dma_id_hint": "DMA-DHN-003"}, centroids),
        pipe.role3.process_report({"report_id": "CS-3", "ts": "2025-12-01T17:10:00Z", "channel": "social", "text": "No water in Dhanmondi 27", "language": "en", "dma_id_hint": "DMA-DHN-003"}, centroids),
    ]
    agg_cs = aggregate_dma_citizen_signals(cross, "DMA-DHN-003", now, window_hours=24.0)
    assert agg_cs["unique_clusters"] == 1


def test_role4_all_4_roles_shift_rank_milp_and_additive_fidelity(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b+c", reset_first=True)
    q_full, sched = pipe.get_queue_and_schedule()

    for item in q_full["items"]:
        assert abs(item["role4"]["additive_delta_check"]) < 1e-9

    # MILP assigns CREW-N1 to #1 and #2 (GUL-014 & MDP-007), and CREW-D1 (DHN) to #3 DHN-003!
    assert sched["solver_status"] == "optimal"
    night_dmas = {x["dma_id"] for x in sched["immediate_night_shift"]}
    assert night_dmas == {"DMA-GUL-014", "DMA-MDP-007"}
    assert all(x["crew_id"] == "CREW-N1" and x["task"] for x in sched["immediate_night_shift"])
    dhn_handoff = next((x for x in sched["next_shift_handoff"] if x["dma_id"] == "DMA-DHN-003"), None)
    assert dhn_handoff is not None and dhn_handoff["crew_id"] == "CREW-D1"

    # ALL 4 intelligence roles must cause real integer rank shifts on Scenario B+C ablation!
    base_ranks = {x["dma_id"]: x["rank"] for x in q_full["items"]}
    base_scores = {x["dma_id"]: x["priority_score"] for x in q_full["items"]}
    for r in ("role1", "role2", "role3", "role4"):
        q_ab, _ = pipe.get_queue_and_schedule(ablate_role=r)
        ab_ranks = {x["dma_id"]: x["rank"] for x in q_ab["items"]}
        ab_scores = {x["dma_id"]: x["priority_score"] for x in q_ab["items"]}
        rank_shifts = sum(1 for d in base_ranks if base_ranks[d] != ab_ranks[d])
        max_delta = max(abs(base_scores[d] - ab_scores[d]) for d in base_scores)
        assert rank_shifts >= 2, f"Ablating {r} caused {rank_shifts} rank shifts (expected >= 2)"
        assert max_delta > 0.05
