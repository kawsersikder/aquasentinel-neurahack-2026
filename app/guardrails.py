"""Privacy, PII redaction, safe-wording enforcement, and review-category guards."""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any

# Regexes tuned for Bangladesh phone numbers, emails, NIDs, and unit addresses.
_RE_BD_PHONE_EN = re.compile(r"(?:\+?88[-\s]?)?01[3-9]\d{2}[-\s]?\d{6}\b")
_RE_BD_PHONE_BN = re.compile(r"(?:\+?৮৮[-\s]?)?০১[৩-৯][০-৯]{2}[-\s]?[০-৯]{6}")
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_NID = re.compile(r"\b(?:\d{10}|\d{13}|\d{17})\b")
_RE_ADDR = re.compile(
    r"\b(?:house|flat|apt|বাসা|ফ্ল্যাট)\s*(?:no\.?|#|:)?\s*[A-Za-z0-9\u09E6-\u09EF/-]+",
    flags=re.IGNORECASE,
)

# Forbidden accusatory / autonomous-action claims (PDF Sec. 3, Sec. 15).
BANNED_PHRASES: tuple[str, ...] = (
    "theft proven",
    "theft confirmed",
    "illegal use proven",
    "illegal connection confirmed",
    "fraud confirmed",
    "fraud proven",
    "water thief",
    "shutoff triggered",
    "supply shut off automatically",
    "valve closed automatically",
    "billing adjusted automatically",
    "auto-billing applied",
)


def redact_pii(text: str) -> str:
    """Redact personal identifiers while preserving operational water/landmark context."""
    if not text:
        return text
    cleaned = _RE_EMAIL.sub("[REDACTED_EMAIL]", text)
    cleaned = _RE_BD_PHONE_EN.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _RE_BD_PHONE_BN.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _RE_NID.sub("[REDACTED_ID]", cleaned)
    cleaned = _RE_ADDR.sub("[REDACTED_UNIT]", cleaned)
    return cleaned


def redact_structure(obj: Any) -> Any:
    """Recursively redact strings in dicts/lists for safe structured logging."""
    if isinstance(obj, str):
        return redact_pii(obj)
    if isinstance(obj, list):
        return [redact_structure(v) for v in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in {"phone", "mobile", "reporter_name", "email", "nid", "reporter_id"} and v:
                out[k] = "[REDACTED_FIELD]"
            else:
                out[k] = redact_structure(v)
        return out
    return obj


def pseudonymize_identifier(value: str, hmac_key: str) -> str:
    """Convert optional reporter identifier into a salted non-reversible HMAC token."""
    digest = hmac.new(
        hmac_key.encode("utf-8"),
        value.strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"anon_{digest[:16]}"


def find_unsafe_phrases(text: str) -> list[str]:
    """Return any banned accusatory or autonomous-action phrases present in text."""
    low = (text or "").lower()
    return [phrase for phrase in BANNED_PHRASES if phrase in low]


def assert_safe_language(payload: Any) -> None:
    """Raise ValueError if any string inside payload contains banned wording."""
    hits: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, str):
            hits.extend(find_unsafe_phrases(node))
        elif isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            for val in node.values():
                _walk(val)

    _walk(payload)
    if hits:
        raise ValueError(f"Unsafe wording violation detected: {sorted(set(hits))}")


def format_wo_type_label(wo_type: str) -> str:
    """Format work-order types cleanly with mandatory non-verdict disclaimer."""
    mapping = {
        "suspected_leak": "Suspected Leak Verification",
        "meter_audit": "Meter / Billing Audit",
        "pressure_survey": "Pressure Survey",
        "illegal_connection_review": "Illegal Connection Review (Review Category Only — Not a Finding)",
    }
    return mapping.get(wo_type, wo_type)
