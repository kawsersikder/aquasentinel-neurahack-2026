# Live Judge 5-Minute Demo Runbook — AquaSentinel

## Quick Launch
```bash
cd aquasentinel
./run.sh
# Wait for Uvicorn startup on http://127.0.0.1:8000 (serves Daylight Command Deck UI from app/static/)
```

## CLI Quick Commands
- `.venv/bin/python -m app.cli load-baseline` — Reset DB & seed 28-day extended baseline
- `.venv/bin/python -m app.cli replay --scenario {a|b|c|b+c|d|e} --reset` — Replay any organizer scenario
- `.venv/bin/python -m app.cli test-invalid` — Verify `6/6` malformed rows in `invalid_ingest.csv` are rejected & logged
- `.venv/bin/python -m app.cli test-holdout` — Verify `samples/holdout_injection.csv` (`2/2` partial holdout rows) predictions
- `.venv/bin/python -m app.cli verify-audit` — Verify full 64-char per-`wo_id` SHA-256 case audit hash chain
- `.venv/bin/python -m app.cli export-audit --format csv` — Export tamper-evident audit log

## Step-by-Step Judge Flow
1. **Health, Baseline & Offline Validation (`0:00 – 0:45`):**
   - Show `/health`, `/ready` (`models_loaded: true`), `/metrics`, and `/api/v1/validation/summary` (empirical validation metrics & conformal coverage).
   - Open the ranked queue. Inspect the rank, loss estimate and pattern returned for this run. On the starter baseline, Mirpur’s last pressure contact is 20 hours old. Open the decision card to see its flow pattern, capped confidence and required verification.
   - Point out `DMA-DHN-003` Nov 30 row identified cleanly as `billing_batch_artifact` (`I - M < 0`, no false leak dispatch).
2. **Scenario B — Report Flood Without Over-Certainty (`0:45 – 1:45`):**
   - Choose **Demo & Faults → Scenario B**. The browser switches to the separate judge database. Use **Return to operations** to inspect the original cases. In a scripted demo, send `X-Aqua-Workspace: replay` on every API request.
   - Show **10/10** `RPT-B-*` reports retained — including `RPT-B-0006` (`"ধানমন্ডি ২৭ জলাবদ্ধতা না পানি নেই"`), handled via Nukta canonicalization + clause-scoped Bangla negation parsing!
   - Show dedup into `6` clusters across `3` channels (`exp(H)=4.47`, reverse-DoS capped `n_eff_w`), **Directional JSD Conflict (`C_dir >= 0.30`)**, lowered hydraulic confidence, and `DMA-DHN-003` surfaced cleanly as **`VERIFICATION_FIRST`** near `SITE-003` with positive verification **EVPI/VoV**.
3. **Scenario C & Combined B+C Tie-Breaker (`1:45 – 2:45`):**
   - Trigger `POST /api/v1/scenarios/replay/c?reset=true` and inspect `DMA-GUL-014` (`stale|estimated`, `last_live_at=14:32Z`) and `DMA-MDP-007` (`offline`, `10:05Z`).
   - Point out separate `observed_at` vs `flags_applied_at`, confidence hard-capped `<= 0.59`, `G6_safety = False`, and `act_allowed = False`.
   - Trigger **"If Feeds Were Live"** (`POST /api/v1/whatif`) on `DMA-GUL-014` and `DMA-MDP-007` -> both jump cleanly back to `DISPATCH_REPAIR` (`confidence > 0.80`), proving abstention is driven by degraded telemetry.
   - Replay B+C in the judge workspace. Inspect Dhanmondi’s deduplicated reports and the independent stale/offline warnings for Mohammadpur and Mirpur. The crew board proposes a shift plan. Assignment requires a human decision.
4. **Case Workflow, Audit Chain Verification & Recovery (`2:45 – 3:45`):**
   - Attempt `auto_dispatch=True` on degraded `WO-8831` -> **HTTP `409 Conflict`**.
   - Show `GET /api/v1/cases/audit/verify` (`chain_valid: true`) and Scenario E recovery (`POST /api/v1/scenarios/replay/e?reset=true`) -> `WO-8831` closes with `assignee_role = "crew_lead_night"` preserved, `PE-4401` closed, pre-repair reports suppressed, and `DMA-GUL-014` returns to normal flow. The case stays closed while the stale pressure feed remains flagged for review.
5. **Partial Holdout, Invalid Ingest, Ambiguity & Fault Resilience (`3:45 – 5:00`):**
   - Trigger `POST /api/v1/ingest/test-holdout` -> `2/2` partial holdout rows ingested (`DMA-BRD-005` `103.05 kL/d` `physical_leak`; `DMA-UTT-011` `normal`).
   - Trigger `POST /api/v1/ingest/test-invalid` -> all `6` malformed rows rejected & logged in `ingest_rejections`.
   - Submit `"Mirpur e pani nai 01712345678"` -> phone redacted `[REDACTED_PHONE]`, routed to `/api/v1/reports/ambiguous` (`DMA-MDP-007` vs `DMA-MDP-019`).
   - Toggle resilience faults: `model_service_down=true` engages fallback ranker (`review_required=True`); `db_readonly_snapshot=true` serves cached queue safely via reentrant `RLock` (`0` deadlocks) while write/scenario/override endpoints return HTTP `503`.
