# AquaSentinel — Water Loss & Leak Prioritization Command Platform

> **NSUCEC NeuraHack 2026 Final** · CPU-Only Hybrid ML, LODO-OOF Stacking, Mass-Balance Physics, Strictly 1D-Monotone Hydraulic Risk, Multilingual Das–Chen NLP, Empirical RAPS Conformal Uncertainty & HiGHS MILP Dispatch Engine.

---

## 1. Quick Start (Clean Machine)

### Option A — Native Launch (Apple Silicon / macOS / Linux Python 3.12–3.13)
```bash
cd aquasentinel
./run.sh
```
`./run.sh` creates `.venv` if absent, seeds `data/Data_Pack/` (with 28-day extended baselines), trains/caches v3 CPU models & conformal artifacts in `data/artifacts/`, and starts FastAPI + the Daylight Command Deck UI at `http://127.0.0.1:8000`.

### Option B — Docker Compose (Production / Clean Container)
```bash
cd aquasentinel
cp .env.example .env
docker compose up --build -d
# Optional Prometheus scraper profile:
# docker compose --profile observability up --build -d
```

### Confirm Health, Readiness, Audit & Metrics
```bash
curl -s http://127.0.0.1:8000/health                   # {"status":"ok",...}
curl -s http://127.0.0.1:8000/ready                    # {"ready":true,"models_loaded":true,...}
curl -s http://127.0.0.1:8000/api/v1/cases/audit/verify # {"chain_valid":true,...}
curl -s http://127.0.0.1:8000/api/v1/validation/summary # Empirical & OOD benchmark summary
curl -s http://127.0.0.1:8000/metrics                  # Prometheus metrics exposition
```

---

## 2. CLI Commands (Documented Scenario & Data_Pack Replay)

```bash
cd aquasentinel
.venv/bin/python -m app.cli load-baseline            # Reset DB & load baseline CSVs + GeoJSON + 28d history
.venv/bin/python -m app.cli replay --scenario b      # Replay Scenario B (Report Flood)
.venv/bin/python -m app.cli replay --scenario c --reset
.venv/bin/python -m app.cli replay --scenario b+c    # Mandatory tie-breaker (B+C combined)
.venv/bin/python -m app.cli replay --scenario a --reset
.venv/bin/python -m app.cli replay --scenario d --reset
.venv/bin/python -m app.cli replay --scenario e --reset
.venv/bin/python -m app.cli test-invalid             # Reject & log all 6 rows in invalid_ingest.csv
.venv/bin/python -m app.cli test-holdout             # Ingest & score samples/holdout_injection.csv (2/2)
.venv/bin/python -m app.cli verify-audit             # Verify SHA-256 hash chain across all work orders
.venv/bin/python -m app.cli export-audit --format csv
```

---

## 3. Observed Benchmark Highlights (v3.1 Stack — `scripts/eval_validation.py` & `pytest`)

| Benchmark | Observed Result |
|---|---|
| **Pytest Verification Suite (`tests/`)** | **`18 / 18` PASSED** (`0` failures, `0` skipped; AST anti-leakage verified) |
| **Synthetic organizer records (`24` unseen rows)** | **`23 / 24` (`95.83%`)** exact-class and family-aware matches (`0` non-ramp errors), **`24/24` mass-balance conserved**, **`24/24` `G5_residual=True`**, `DMA-UTT-011` `p_leak = 0.0046` |
| **Role 1 Clean / Shifted / Unseen-DMA (`n = 1,200`)** | Clean: **`96.92%`**, ECE **`0.0070`** · Shifted `1.5x`: **`96.33%`**, ECE **`0.0112`** · **Unseen-DMA (`8` new DMAs, `1.25x`): `97.17%`**, ECE **`0.0045`**, `billing_batch_artifact` F1 **`1.0000`**, incipient recall **`0.9906`**, steady recall **`1.0000`** |
| **Role 2 Hydraulic & Asset (`n = 1,000`)** | Clean: ROC-AUC **`0.8654`**, PR-AUC **`0.9033`**, ECE **`0.0323`** · Shifted `1.5x`: ROC-AUC **`0.8610`**, ECE **`0.0337`** · **1D Monotonicity: `1.0000` (`1,716 / 1,716`)** |
| **Role 3 Paraphrase-Clustered CV (`124` clusters, Nested OOF)** | Macro-F1 **`0.9004`** (`no_water` F1 **`0.8158`**), Micro-F1 **`0.8945`**, Macro ROC-AUC **`0.9774`**, Leave-One-Script-Out AUC `0.9751–0.9882`, Unseen Slang AUC **`0.9875`**, Adversarial **`10/10` PASSED**, Canary AUC **`0.4866`** |
| **OOF Randomized RAPS Conflict-Split Mondrian (`alpha = 0.09`)** | Held-out coverage `0.8900` / `0.9467` / `0.9933` / `0.9867` / `0.9500` (`0..3` + `conflict`), monotone agreeing sizes (`1.590 -> 1.097 -> 1.053 -> 1.017`), conflict widens (`1.650`), **`0%` empty sets** |
| **4-Role Scenario B+C Ablation** | All 4 roles shift integer ranks (`role1`: `3`, `role2`: `6`, `role3`: `2`, `role4`: `6` shifts) |
| **2-Phase Live Load Test (`400` read + `150` write/recompute)** | **`0` errors (`0.0%`)** across both phases; Phase A `165.99 RPS` (`p50 = 84.62 ms`, `p95 = 380.06 ms`), Phase B `p95 = 10737.65 ms` |

---

## 4. API Routes & Frontend (`app/static/`)

OpenAPI docs are served at `http://127.0.0.1:8000/docs`, and the enterprise operator console runs from `app/static/` (`index.html`, `styles.css`, `app.js`, `assets/`):

- **Queue, Analysis & Validation:** `GET /api/v1/queue`, `GET /api/v1/dmas/{dma_id}/analysis`, `GET /api/v1/dmas/{dma_id}/history`, `POST /api/v1/whatif`, `GET /api/v1/validation/summary`
- **Dispatch & Geo Map:** `GET /api/v1/dispatch/schedule`, `GET /api/v1/map`
- **Ingest & Scenarios:** `POST /api/v1/scenarios/reset`, `POST /api/v1/scenarios/replay/{a|b|c|bc|d|e}`, `POST /api/v1/ingest/{dataset_type}`, `POST /api/v1/ingest/test-invalid`, `POST /api/v1/ingest/test-holdout`, `GET /api/v1/ingest/rejections`, `GET /api/v1/reports/ambiguous`
- **Case Workflow & Audit Chain:** `GET /api/v1/cases`, `POST /api/v1/cases`, `PATCH /api/v1/cases/{wo_id}/transition`, `POST /api/v1/cases/{wo_id}/override`, `GET /api/v1/cases/{wo_id}/audit`, `GET /api/v1/cases/audit/verify`, `GET /api/v1/cases/export`
- **Resilience & Observability:** `GET /api/v1/resilience/status`, `POST /api/v1/resilience/faults`, `GET /api/v1/observability/summary`, `GET /api/v1/docs/metadata`, `GET /metrics`

---

## 5. CI, Verification & Documentation Suite

- **CI Pipeline:** [`.github/workflows/ci.yml`](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/.github/workflows/ci.yml) runs `pytest -v tests/` across push/PR.
- **Automated Test Suite (`18/18`):** `.venv/bin/pytest -v tests/`
- **Offline Validation Harness:** `.venv/bin/python scripts/eval_validation.py`
- **2-Phase Load Test Runner:** `.venv/bin/python scripts/load_test.py --url http://127.0.0.1:8000 --requests 400 --write-requests 150 --concurrency 25 --write-concurrency 15`
- **Deliverable Docs:**
  - [Architecture Diagram](docs/ARCHITECTURE.md)
  - [Data Note & Baseline Generator](docs/DATA_NOTE.md)
  - [Model Card & Validation Results](docs/MODEL_CARD.md)
  - [Responsible Design & Guardrails](docs/RESPONSIBLE_DESIGN.md)
  - [Observability Evidence](docs/OBSERVABILITY.md)
  - [Load Test Report](docs/LOAD_TEST_REPORT.md)
  - [5-Minute Demo Runbook](docs/DEMO_RUNBOOK.md)
