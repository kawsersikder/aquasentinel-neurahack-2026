"""Tests for Case FSM, hash-chain tamper detection, 409 block, resilience faults, safe wording & PII redaction."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.cases import (
    LowConfidenceDispatchBlockedError,
    export_cases_audit,
    get_case,
    get_case_audit,
    record_operator_override,
    transition_case,
    verify_audit_chain,
)
from app.config import Settings
from app.guardrails import assert_safe_language
from app.observability import obs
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


def test_case_ownership_fsm_override_and_hash_chain_tamper(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    wo = get_case(pipe.db, "WO-8831")
    assert wo["assignee_role"] == "crew_lead_night"
    assert "CREW-N1" in (wo["sent_to"] or "")
    assert wo["status"] == "open"

    with pytest.raises(LowConfidenceDispatchBlockedError):
        transition_case(pipe.db, "WO-8831", "assigned", auto_dispatch=True, dma_act_allowed=False)

    wo2 = transition_case(
        pipe.db,
        "WO-8831",
        "acknowledged",
        actor="night_coordinator",
        notes="Confirmed acoustic verification sweep for CREW-N1",
    )
    assert wo2["status"] == "acknowledged"
    assert wo2["assignee_role"] == "crew_lead_night"

    wo3 = record_operator_override(
        pipe.db,
        "WO-8831",
        override_action="approve_verification_dispatch",
        override_reason="Clinic proximity requires immediate acoustic verification",
    )
    assert wo3["status"] == "assigned"

    # Ascending order & unbroken cryptographic SHA-256 chain
    audit = get_case_audit(pipe.db, "WO-8831")
    assert len(audit) >= 3
    for i in range(1, len(audit)):
        assert audit[i]["prev_sha256"] == audit[i - 1]["receipt_sha256"]

    ver_ok = verify_audit_chain(pipe.db)
    assert ver_ok["chain_valid"] is True and ver_ok["entries_checked"] >= 6

    # Simulate DB tampering -> verify_audit_chain MUST catch it!
    with pipe.db.session() as conn:
        conn.execute("UPDATE case_audit_log SET notes = 'TAMPERED' WHERE id = ?", (audit[0]["id"],))
    ver_bad = verify_audit_chain(pipe.db)
    assert ver_bad["chain_valid"] is False and len(ver_bad["tampered_entries"]) >= 1

    mime_csv, csv_body = export_cases_audit(pipe.db, fmt="csv")
    assert mime_csv == "text/csv"
    assert "prev_sha256" in csv_body and "WO-8831" in csv_body


def test_all_4_resilience_faults_behave_safely(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b+c", reset_first=True)
    q_live, _ = pipe.get_queue_and_schedule()
    assert q_live["fallback_mode"] is False

    # Fault 1: Model service down -> fallback ranker MUST cap confidence <= 0.59, force review_required & lock act_allowed!
    pipe.resilience.update_faults(model_service_down=True)
    q_fb, _ = pipe.get_queue_and_schedule()
    assert q_fb["fallback_mode"] is True
    assert all(x["fusion"]["confidence"] <= 0.59 for x in q_fb["items"])
    assert all(x["fusion"]["act_allowed"] is False for x in q_fb["items"])
    assert all(x["fusion"]["review_required"] is True for x in q_fb["items"])
    assert any("fallback" in b.lower() for b in q_fb["resilience_banners"])

    # Fault 2: Role 3 NLP down -> surfaces gap cleanly
    pipe.resilience.update_faults(model_service_down=False, role3_nlp_down=True)
    q_r3, _ = pipe.get_queue_and_schedule()
    assert q_r3["role3_enabled"] is False
    assert all(x["role3"]["raw_report_count"] == 0 for x in q_r3["items"])

    # Fault 3: DB read-only snapshot -> serves cached snapshot instantaneously
    pipe.resilience.update_faults(role3_nlp_down=False, db_readonly_snapshot=True)
    q_snap, _ = pipe.get_queue_and_schedule()
    assert q_snap["served_from_cached_snapshot"] is True

    # Fault 4: Force low confidence -> caps <= 0.45 & blocks act_allowed globally
    pipe.resilience.update_faults(db_readonly_snapshot=False, force_low_confidence=True)
    q_lc, _ = pipe.get_queue_and_schedule()
    assert all(x["fusion"]["confidence"] <= 0.45 for x in q_lc["items"])
    assert all(x["fusion"]["act_allowed"] is False for x in q_lc["items"])


def test_safe_wording_and_pii_log_redaction(tmp_path: Path) -> None:
    pipe = _make_pipe(tmp_path)
    pipe.run_scenario("b+c", reset_first=True)
    q, sched = pipe.get_queue_and_schedule()
    assert_safe_language(q)
    assert_safe_language(sched)

    entry = obs.log_event("test", "pii_probe", phone="01712345678", msg="Call me at user@example.com from Flat 4B")
    assert "01712345678" not in str(entry)
    assert "user@example.com" not in str(entry)
    assert "[REDACTED" in str(entry)
