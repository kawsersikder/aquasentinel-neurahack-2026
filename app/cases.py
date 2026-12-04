"""Case workflow FSM, ownership tracking, tamper-evident SHA-256 hash chain, human overrides & export."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from app.db import Database
from app.guardrails import assert_safe_language, format_wo_type_label, redact_pii
from app.observability import obs

ALLOWED_STATUSES = {"open", "assigned", "acknowledged", "in_progress", "escalated", "closed"}
ALLOWED_WO_TYPES = {"suspected_leak", "meter_audit", "pressure_survey", "illegal_connection_review"}
GENESIS_SHA256 = "0" * 64

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "open": {"assigned", "acknowledged", "in_progress", "escalated", "closed"},
    "assigned": {"acknowledged", "in_progress", "escalated", "closed", "open"},
    "acknowledged": {"in_progress", "escalated", "closed"},
    "in_progress": {"escalated", "closed"},
    "escalated": {"assigned", "in_progress", "closed"},
    "closed": {"open"},
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_chained_receipt(prev_sha256: str, entry: dict[str, Any]) -> str:
    """Compute canonical 64-char SHA-256 receipt linked to the preceding entry's hash."""
    canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{prev_sha256}|{canonical}".encode("utf-8")).hexdigest()


def _latest_wo_hash(conn: sqlite3.Connection, wo_id: str) -> str:
    row = conn.execute(
        "SELECT receipt_sha256 FROM case_audit_log WHERE wo_id = ? ORDER BY id DESC LIMIT 1",
        (wo_id,),
    ).fetchone()
    return str(row["receipt_sha256"]) if row else GENESIS_SHA256


class LowConfidenceDispatchBlockedError(Exception):
    """Raised when auto_dispatch=True is attempted while act_allowed=False (HTTP 409)."""


class InvalidTransitionError(Exception):
    """Raised on invalid state transition, bad payload, or missing case."""


def require_assignment(status: str, owner: str | None, recipient: str | None) -> None:
    if status == "assigned" and not all((value or "").strip() for value in (owner, recipient)):
        raise InvalidTransitionError("Choose an owner and a recipient before assigning this case.")


def list_cases(db: Database) -> list[dict[str, Any]]:
    with db.session() as conn:
        rows = conn.execute("SELECT * FROM work_orders ORDER BY opened_at ASC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["type_label"] = format_wo_type_label(d["type"])
            d["is_review_category_only"] = d["type"] == "illegal_connection_review"
            out.append(d)
        return out


def create_case(db: Database, payload: dict[str, Any]) -> dict[str, Any]:
    wo_id = str(payload["wo_id"]).strip()
    dma_id = str(payload["dma_id"]).strip()
    wo_type = str(payload.get("type", "suspected_leak")).strip()
    status = str(payload.get("status", "open")).strip()
    if wo_type not in ALLOWED_WO_TYPES:
        raise InvalidTransitionError(f"Unsupported work-order type '{wo_type}'")
    if status not in ALLOWED_STATUSES:
        raise InvalidTransitionError(f"Unsupported status '{status}'")

    require_assignment(status, payload.get("assignee_role"), payload.get("sent_to"))
    ts = payload.get("opened_at") or _now_iso()
    notes = redact_pii(str(payload.get("notes") or ""))
    assert_safe_language({"notes": notes, "next_step": payload.get("next_step", "")})

    try:
        with db.session() as conn:
            dma_ok = conn.execute("SELECT 1 FROM dma_master WHERE dma_id = ?", (dma_id,)).fetchone()
            if dma_ok is None:
                raise InvalidTransitionError(f"Unknown dma_id '{dma_id}'")

            conn.execute(
                """
                INSERT INTO work_orders(wo_id, dma_id, opened_at, type, status, priority_hint, sla_hours_remaining, assignee_role, sent_to, next_step, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wo_id,
                    dma_id,
                    ts,
                    wo_type,
                    status,
                    payload.get("priority_hint", "medium"),
                    payload.get("sla_hours_remaining", 48.0),
                    payload.get("assignee_role"),
                    payload.get("sent_to"),
                    payload.get("next_step", "Field verification pending coordinator confirmation"),
                    notes or None,
                ),
            )
            prev_hash = _latest_wo_hash(conn, wo_id)
            actor = payload.get("actor", "control_room_coordinator")
            audit_notes = notes or "Work order created"
            rec = compute_chained_receipt(
                prev_hash,
                {
                    "wo_id": wo_id,
                    "ts": ts,
                    "actor": actor,
                    "action": "create_case",
                    "from_status": None,
                    "to_status": status,
                    "assignee_role": payload.get("assignee_role"),
                    "sent_to": payload.get("sent_to"),
                    "notes": audit_notes,
                },
            )
            conn.execute(
                """
                INSERT INTO case_audit_log(wo_id, ts, actor, action, from_status, to_status, assignee_role, sent_to, notes, prev_sha256, receipt_sha256)
                VALUES (?, ?, ?, 'create_case', NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wo_id,
                    ts,
                    actor,
                    status,
                    payload.get("assignee_role"),
                    payload.get("sent_to"),
                    audit_notes,
                    prev_hash,
                    rec,
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise InvalidTransitionError(f"Work order '{wo_id}' conflict or constraint error: {exc}") from exc

    db.set_state("state_revision", int(db.get_state("state_revision", 1)) + 1)
    obs.inc("aquasentinel_case_transitions_total", action="create")
    obs.log_event("case", "created", wo_id=wo_id, dma_id=dma_id, wo_type=wo_type)
    return get_case(db, wo_id)


def get_case(db: Database, wo_id: str) -> dict[str, Any]:
    with db.session() as conn:
        row = conn.execute("SELECT * FROM work_orders WHERE wo_id = ?", (wo_id,)).fetchone()
        if row is None:
            raise KeyError(f"Work order {wo_id} not found")
        d = dict(row)
        d["type_label"] = format_wo_type_label(d["type"])
        d["is_review_category_only"] = d["type"] == "illegal_connection_review"
        return d


def transition_case(
    db: Database,
    wo_id: str,
    to_status: str,
    actor: str = "control_room_coordinator",
    assignee_role: str | None = None,
    sent_to: str | None = None,
    next_step: str | None = None,
    resolution_code: str | None = None,
    notes: str | None = None,
    auto_dispatch: bool = False,
    dma_act_allowed: bool = True,
) -> dict[str, Any]:
    """Execute validated FSM transition preserving existing ownership unless explicitly updated."""
    if auto_dispatch and not dma_act_allowed:
        obs.inc("aquasentinel_auto_dispatch_blocked_total")
        obs.log_event("case", "auto_dispatch_blocked", level="WARNING", wo_id=wo_id)
        raise LowConfidenceDispatchBlockedError(
            "Auto-dispatch blocked: DMA is in low-confidence or verification-first mode (human override with reason required)."
        )

    if to_status not in ALLOWED_STATUSES:
        raise InvalidTransitionError(f"Unsupported status '{to_status}'")

    safe_notes = redact_pii(notes) if notes else None
    assert_safe_language({"notes": safe_notes, "next_step": next_step, "resolution_code": resolution_code})

    ts = _now_iso()
    with db.session() as conn:
        cur = conn.execute("SELECT * FROM work_orders WHERE wo_id = ?", (wo_id,)).fetchone()
        if cur is None:
            raise InvalidTransitionError(f"Work order {wo_id} not found")
        from_status = cur["status"]
        if to_status != from_status and to_status not in ALLOWED_TRANSITIONS.get(from_status, set()):
            raise InvalidTransitionError(f"Transition {from_status} -> {to_status} is not allowed")

        new_owner = assignee_role if assignee_role is not None else cur["assignee_role"]
        new_sent = sent_to if sent_to is not None else cur["sent_to"]
        require_assignment(to_status, new_owner, new_sent)
        new_next = next_step if next_step is not None else cur["next_step"]
        new_closed = ts if to_status == "closed" else cur["closed_at"]
        new_res = resolution_code if resolution_code is not None else cur["resolution_code"]
        new_notes = safe_notes if safe_notes is not None else cur["notes"]

        conn.execute(
            """
            UPDATE work_orders
            SET status = ?, assignee_role = ?, sent_to = ?, next_step = ?, closed_at = ?, resolution_code = ?, notes = ?
            WHERE wo_id = ?
            """,
            (to_status, new_owner, new_sent, new_next, new_closed, new_res, new_notes, wo_id),
        )
        prev_hash = _latest_wo_hash(conn, wo_id)
        audit_notes = safe_notes or f"Transition to {to_status}"
        rec = compute_chained_receipt(
            prev_hash,
            {
                "wo_id": wo_id,
                "ts": ts,
                "actor": actor,
                "action": "transition",
                "from_status": from_status,
                "to_status": to_status,
                "assignee_role": new_owner,
                "sent_to": new_sent,
                "notes": audit_notes,
            },
        )
        conn.execute(
            """
            INSERT INTO case_audit_log(wo_id, ts, actor, action, from_status, to_status, assignee_role, sent_to, notes, prev_sha256, receipt_sha256)
            VALUES (?, ?, ?, 'transition', ?, ?, ?, ?, ?, ?, ?)
            """,
            (wo_id, ts, actor, from_status, to_status, new_owner, new_sent, audit_notes, prev_hash, rec),
        )

    db.set_state("state_revision", int(db.get_state("state_revision", 1)) + 1)
    obs.inc("aquasentinel_case_transitions_total", action=to_status)
    obs.log_event("case", "transitioned", wo_id=wo_id, from_status=from_status, to_status=to_status, owner=new_owner)
    return get_case(db, wo_id)


def record_operator_override(
    db: Database,
    wo_id: str,
    override_action: str,
    override_reason: str,
    actor: str = "control_room_coordinator",
    assignee_role: str | None = None,
    sent_to: str | None = None,
) -> dict[str, Any]:
    """Persist an explicit human-in-the-loop override with mandatory chained audit reason."""
    reason_clean = redact_pii(override_reason.strip())
    if len(reason_clean) < 5:
        raise InvalidTransitionError("Operator override requires a documented reason (>= 5 characters).")
    assert_safe_language({"reason": reason_clean, "action": override_action})

    ts = _now_iso()
    with db.session() as conn:
        cur = conn.execute("SELECT * FROM work_orders WHERE wo_id = ?", (wo_id,)).fetchone()
        if cur is None:
            raise InvalidTransitionError(f"Work order {wo_id} not found")
        new_owner = assignee_role if assignee_role is not None else cur["assignee_role"]
        new_sent = sent_to if sent_to is not None else cur["sent_to"]
        if cur["status"] == "closed":
            raise InvalidTransitionError("Reopen the case before recording an override.")
        new_status = "assigned" if override_action == "approve_verification_dispatch" else cur["status"]
        require_assignment(new_status, new_owner, new_sent)

        conn.execute(
            "UPDATE work_orders SET status = ?, assignee_role = ?, sent_to = ?, next_step = ? WHERE wo_id = ?",
            (new_status, new_owner, new_sent, f"Human override: {override_action}", wo_id),
        )
        prev_hash = _latest_wo_hash(conn, wo_id)
        action_name = f"human_override:{override_action}"
        rec = compute_chained_receipt(
            prev_hash,
            {
                "wo_id": wo_id,
                "ts": ts,
                "actor": actor,
                "action": action_name,
                "from_status": cur["status"],
                "to_status": new_status,
                "assignee_role": new_owner,
                "sent_to": new_sent,
                "notes": reason_clean,
            },
        )
        conn.execute(
            """
            INSERT INTO case_audit_log(wo_id, ts, actor, action, from_status, to_status, assignee_role, sent_to, notes, prev_sha256, receipt_sha256)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                wo_id,
                ts,
                actor,
                action_name,
                cur["status"],
                new_status,
                new_owner,
                new_sent,
                reason_clean,
                prev_hash,
                rec,
            ),
        )

    db.set_state("state_revision", int(db.get_state("state_revision", 1)) + 1)
    obs.inc("aquasentinel_case_transitions_total", action="human_override")
    obs.log_event("case", "human_override", wo_id=wo_id, override_action=override_action, actor=actor)
    return get_case(db, wo_id)


def get_case_audit(db: Database, wo_id: str | None = None) -> list[dict[str, Any]]:
    """Return chronological ascending audit history (matching frontend hash-chain check)."""
    with db.session() as conn:
        if wo_id:
            rows = conn.execute("SELECT * FROM case_audit_log WHERE wo_id = ? ORDER BY id ASC", (wo_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM case_audit_log ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]


def verify_audit_chain(db: Database) -> dict[str, Any]:
    """Recompute every receipt_sha256 and prev_sha256 link per work order to detect any tampering."""
    rows = get_case_audit(db)
    expected_prev: dict[str, str] = {}
    tampered: list[dict[str, Any]] = []

    for r in rows:
        wid = r["wo_id"]
        exp_p = expected_prev.get(wid, GENESIS_SHA256)
        exp_rec = compute_chained_receipt(
            exp_p,
            {
                "wo_id": wid,
                "ts": r["ts"],
                "actor": r["actor"],
                "action": r["action"],
                "from_status": r["from_status"],
                "to_status": r["to_status"],
                "assignee_role": r["assignee_role"],
                "sent_to": r["sent_to"],
                "notes": r["notes"],
            },
        )
        if r.get("prev_sha256") != exp_p or r.get("receipt_sha256") != exp_rec:
            tampered.append({"id": r["id"], "wo_id": wid, "reason": "hash_chain_mismatch"})
        expected_prev[wid] = str(r["receipt_sha256"])

    return {
        "chain_valid": len(tampered) == 0,
        "entries_checked": len(rows),
        "work_orders_verified": len(expected_prev),
        "tampered_entries": tampered,
    }


def export_cases_audit(db: Database, fmt: str = "json") -> tuple[str, str]:
    """Export all work orders + append-only chained SHA-256 audit trail in JSON or CSV."""
    cases = list_cases(db)
    audit = get_case_audit(db)
    chain_check = verify_audit_chain(db)
    if fmt.lower() == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "id", "wo_id", "ts", "actor", "action", "from_status", "to_status",
                "assignee_role", "sent_to", "notes", "prev_sha256", "receipt_sha256",
            ],
        )
        writer.writeheader()
        for row in audit:
            writer.writerow(row)
        return "text/csv", buf.getvalue()
    payload = {
        "exported_at": _now_iso(),
        "chain_verification": chain_check,
        "work_orders": cases,
        "audit_trail": audit,
    }
    return "application/json", json.dumps(payload, indent=2, ensure_ascii=False)
