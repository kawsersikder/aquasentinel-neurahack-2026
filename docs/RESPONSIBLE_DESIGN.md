# Responsible Design & Human Review Boundaries — AquaSentinel

> Compliant with NSUCEC NeuraHack 2026 Problem Statement Sections 3, 5, 7, 11, and 15.

## 1. Strict Prohibitions Enforced in Code & UI

1. **No Theft / Illegal-Use Verdicts:**
   - The system NEVER outputs `"theft proven"`, `"illegal connection confirmed"`, or any criminal/fraud accusation.
   - `work_orders.type = "illegal_connection_review"` is formatted everywhere as **"Illegal Connection Review (Review Category Only — Not a Finding)"** via `app/guardrails.py`.
2. **No Autonomous Valve Control, Shutoffs, or Billing Modifications:**
   - AquaSentinel is strictly decision-support advisory software. It has zero SCADA write/actuation paths and recommends only non-invasive verification steps (`acoustic_survey`, `pressure_survey`, `meter_audit`).
3. **Hard Gate Against Auto-Dispatch on Stale, Conflicting, or Low-Confidence Data:**
   - Any DMA with `stale` / `offline` deciding telemetry has its diagnostic confidence hard-capped at `<= 0.59` (`Mu G6_safety = False`, `act_allowed = False`, `review_required = True`).
   - Attempting `auto_dispatch = True` on a gated DMA returns **HTTP `409 Conflict`** (`LowConfidenceDispatchBlockedError`). Proceeding requires an explicit **Human Override** with a mandatory documented reason (>= 5 chars) persisted with a SHA-256 receipt in `case_audit_log`.
4. **Decoupled Impact Priority vs. Diagnostic Confidence:**
   - Stale telemetry lowers *certainty* (`confidence <= 0.59`) but NEVER suppresses critical-site service urgency (`clinic`, `hospital`, `school` burden remains high in the ranked queue).
5. **Ambiguous Geolocation Review Gate:**
   - Reports mentioning multi-DMA prefixes without block granularity (e.g., `"Mirpur"` alone across `DMA-MDP-007` and `DMA-MDP-019`) are routed to `geocode_status = "ambiguous_review"` instead of guessing.
6. **Evidence-Locked Explanations & Safe Language Linter:**
   - Every metric, cost, and Bangla/English alert string is strictly bound to computed DB records (`evidence_refs`), checked at runtime by `assert_safe_language()`.
7. **PII Privacy & Security Hygiene:**
   - Regex scrubbing strips BD mobile numbers, emails, NIDs, and flat/house numbers from citizen reports and structured JSON logs before persistence.
   - Optional reporter identifiers are HMAC-SHA256 pseudonymized using an environment-supplied key (`AQUASENTINEL_PII_HMAC_KEY`), with zero hard-coded production secrets.

## 2. Explicit Human-in-the-Loop Decision Boundaries

| Stage | Automated Intelligence Role | Mandatory Human Operator Responsibility |
|---|---|---|
| Ingestion & Geocoding | Flags schema violations; marks ambiguous landmarks (`"Mirpur"`) | Reviews rejected rows and resolves multi-DMA citizen hints |
| Conflict & Staleness | Detects citizen-SCADA `C_dir` conflict; caps degraded confidence `<= 0.59` | Approves `VERIFICATION_FIRST` dispatch or overrides with written rationale |
| Excavation vs. Survey | Separates physical leak, billing artifact, heat surge; blocks `excavation_repair` unless `G1..G6` pass | Authorizes physical street excavation only after acoustic confirmation |
| Billing & Meter Review | Suppresses leak dispatch on negative apparent loss (`inflow < metered`) | Conducts CIS/meter batch reconciliation (system never edits bills) |
