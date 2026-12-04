# AquaSentinel (`v3.1`) — Solo 5-Minute Machine Learning Cheat Sheet

## 1. Architecture (Left to Right, 45 Seconds)

```mermaid
flowchart LR
    A["1. Ingest and Guardrails (4 data sources, schema check, personal info redacted)"] --> B["2. Four Decoupled Intelligence Roles (Flow, Hydraulic, Multilingual Text, Dispatch)"]
    B --> C["3. Cross-Modal Fusion and Safety Gates (Dirichlet fusion, Conflict-split Conformal, Gates 1 to 6)"]
    C --> D["4. FastAPI Backend and Operations (Isolated Replay Database, Audit Chain, 4 Fault Fallbacks)"]
```

1. **Ingest and Guardrails:** Validates all 4 data sources (`6/6` corrupted rows rejected), redacts personal phone/email/ID info (`[REDACTED_PHONE]`), isolates the evaluation label column (`ground_truth_tag`) from inference (checked by automated code scan), and generates 28-day baselines.
2. **Four Decoupled CPU-Only Intelligence Roles** *(removing any single role changes zone rankings in ablation)*:
   - **Role 1 (Water Flow and Non-Revenue Water):** Water mass-balance physics solver (`leak loss <= Inflow - Metered`) plus a zero-parameter statistical test comparing billing spikes versus heat surges, feeding an 8-fold Leave-One-Zone-Out ensemble (`Histogram Gradient Boosting + Extra Trees + Logistic Regression`).
   - **Role 2 (Hydraulic and Asset Risk):** Strictly masks offline or unmonitored pressure sensors before scoring and enforces **100% single-feature monotonicity** (`Monotone Logistic Regression + Monotone Histogram Gradient Boosting`), so worse pressure drops can never lower risk.
   - **Role 3 (Multilingual Citizen Complaints):** Strips neighborhood names from classifier input (zero location memorization), applies clause-level negation scoping (`"পানি নেই না"`), uses 7 script-agnostic water/pressure binding features, classifies with 3 text models (`Logistic Regression + calibrated Linear Support Vector Classifier + Complement Naive Bayes`), and deduplicates/geocodes bursts.
   - **Role 4 (Priority Ranking and Crew Dispatch):** Ranks zones via hybrid multi-criteria scoring (`70%` utility weights + `30%` data-driven CRITIC weights), 2,000-draw rank-stability bootstrap, Value of Verification analysis, and optimal crew scheduling with the HiGHS Mixed-Integer Linear Programming solver.
3. **Fusion and Safety Gates:** Separates **Priority (impact)** from **Confidence (certainty)** using Dirichlet Dempster-Shafer fusion, routes high directional conflict (`C_dir > 0.20`) into a dedicated `"conflict"` **Randomized Conformal (RAPS)** stratum, and enforces Governance Gates 1–6 plus the `0.59` stale-feed confidence cap.
4. **Serving and Resilience:** Single-flight cached FastAPI server + **isolated Replay database** + **SHA-256 hash-chained work-order audit log** + 4 live fault fallback switches.

> **One-liner:** *Physics constrains machine learning (mass balance + monotonicity), machine learning never hides uncertainty (conflict-split conformal sets), and decoupled roles degrade safely.*

---

## 2. Four Bugs I Caught and Fixed

- **Role 1 (Mass-Balance Physics Bug):** My billing-versus-heat statistical test exposed that simulated billing spikes were raising inflow 1-to-1 with metered billing; fixing water conservation (`inflow` stays flat) lifted **Unseen-Zone accuracy (`8` brand-new zones) from `93.25%` to `97.17%`** (Expected Calibration Error **`0.0045`**).
- **Role 2 (Non-Monotonic Risk):** Masked offline sensors before scoring and constrained model weight signs so pressure drops never decrease predicted risk (**`1,716 / 1,716` = `100%` monotonic**; Area Under ROC Curve **`0.8654` -> `0.8610`** at `1.5x` sensor noise).
- **Role 3 (Location Leakage and Bangla Negation):** Stripped zone names, added clause-level negation and 7 word-to-head binding features (**Macro-F1 `0.9004`**, `no_water` F1 **`0.8158`**, Leave-One-Script-Out Area Under Curve **`0.9751–0.9882`**, random-label canary **`0.4866`**).
- **Fusion (Inverted Uncertainty Sets):** Moved conflicting reports (`C_dir > 0.20`) into a separate 5th Randomized Conformal `"conflict"` group, making agreeing sets shrink monotonically (**`1.59 -> 1.10 -> 1.05 -> 1.02`**) and widen only under conflict (**`1.65`**; **`0%`** empty sets).

---

## 3. Final Accuracy and Metrics (`v3.1`)

| Component | Key Verified Numbers |
|---|---|
| **24 Organizer Records** | **`23 / 24` (`95.83%`)** exact and leak-family matches · **`0`** non-ramp errors · **`24/24`** mass balance & residual gate pass · `DMA-UTT-011` false leak probability `0.0046` |
| **Role 1 (`1,200` episodes each)** | Clean **`96.92%`** (Calibration Error `0.0070`) · `1.5x` Noise Shift **`96.33%`** (Calibration Error `0.0112`) · **Unseen Zones `97.17%`** (Calibration Error **`0.0045`**, `billing` F1 `1.000`, `heat` F1 `0.9539`) |
| **Role 2 (`1,000` samples)** | Clean ROC-AUC **`0.8654`** (Precision-Recall `0.9033`) · `1.5x` Noise Shift **`0.8610`** (Calibration Error `0.0337`) · 1D Monotonicity **`100%` (`1,716 / 1,716`)** |
| **Role 3 (`124` paraphrase clusters)** | Macro-F1 **`0.9004`** (`no_water` **`0.8158`**) · ROC-AUC **`0.9774`** · Held-out Script AUC **`0.9751–0.9882`** · Unseen Slang **`0.9875`** · Random Canary **`0.4866`** · Adversarial **`10 / 10`** |
| **Conformal RAPS (`alpha = 0.09`)** | **`0%`** empty sets · Agreeing set sizes **`1.59 -> 1.10 -> 1.05 -> 1.02`** · Conflict **`1.65`** · Coverages `0.890 / 0.947 / 0.993 / 0.987 / 0.950` |
| **4-Role Ablation (Scenario B+C)** | All **`4 / 4`** roles change integer zone ranks: Role 1 (**`3`**), Role 2 (**`6`**), Role 3 (**`2`**), Role 4 (**`6`**) rank changes |
| **Engineering and Operations** | **`18 / 18`** automated tests passed · **`0%`** errors in load test (Read phase `165.99` requests/sec, `p95 = 380.06 ms`; Write phase `p95 = 10,737.65 ms`) · `invalid_ingest.csv` **`6 / 6`** rejected · zero `ground_truth_tag` leakage |

---

## 4. Quick Judge Answers

- **"Overfit at 97.17%?"** -> *"Unseen zones (`97.17%`) beat clean seen zones (`96.92%`), our billing-versus-heat test has zero learned weights, `1.5x` sensor noise holds `96.33%`, and Role 3's shuffled-label canary is `0.4866`."*
- **"Why `VERIFICATION_FIRST` on Scenario B `DMA-DHN-003`?"** -> *"10 citizen reports collapsed into 6 clusters conflict with flat flow and pressure telemetry (`C_dir = 0.572 > 0.20`), placing it into the `conflict` conformal group (`['normal', 'physical_leak']`) and blocking excavation."*
- **"Any automatic shutoffs or theft claims?"** -> *"Never — human-in-the-loop only, no valve control, and every override or transition logs to a SHA-256 hash-chained audit trail."*
- **"What is the Fallback Ranker?"** -> *"When `model_service_down` is active, inference bypasses the trained machine learning models and falls back to deterministic water mass-balance physics in Role 1 plus `50%` work-order deadline urgency and `50%` pressure severity (offline sensors still masked) in Role 2, capping confidence at `0.59`, locking auto-dispatch, and requiring human review."*
- **"How much synthetic data?"** -> *"The live database adds `308` labelled 28-day baseline rows (`224` flow + `84` pressure) alongside untouched starter rows (`17` flow, `3` pressure, `5` citizen reports, `4` work orders) with zero fabricated pipe properties. Offline training (zero `ground_truth_tag` access) uses `3,600` Role 1 trajectories, `2,200` Role 2 samples, `131` Role 3 utterances, and `4,000` conformal calibration episodes (`800` per stratum)."*
- **"Do you have logs?"** -> *"Yes — 4 live trails: personal-info-redacted structured JSON runtime logs on standard output, SHA-256 hash-chained case audit logs (`/api/v1/cases/audit/verify`), ingest rejection logs (`6/6` in `invalid_ingest.csv`, `/api/v1/ingest/rejections`), and live Prometheus `/metrics`, `/health`, and `/ready` endpoints."*
- **"What database do you use?"** -> *"SQLite in Write-Ahead Logging mode (`data/aquasentinel.db`) with `ground_truth_tag` physically excluded from the inference metrics table, plus an isolated Replay database (`*.db.replay`) so judge demos never overwrite operations audit logs and require zero external credentials."*
- **"How is Bangla generated and understood?"** -> *"Outbound Bangla alerts use deterministic, evidence-locked templates in `explanations.py` verified by `assert_safe_language()` (zero Large Language Model hallucination, under 1 millisecond on CPU). Inbound Bangla and Banglish complaints use Unicode normalization, clause negation scoping, 7 script-agnostic head-binding features, and a CPU text ensemble (`0.9751` held-out Bangla Area Under Curve)."*
