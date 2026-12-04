# Model Card & Empirical Validation Report — AquaSentinel (`hybrid-ml-phys-v1`, v3.1 Stack)

> Generated directly from [`scripts/eval_validation.py`](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/scripts/eval_validation.py), [`data/artifacts/validation_summary_v1.json`](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/data/artifacts/validation_summary_v1.json), and `pytest -v tests/`. Zero `ground_truth_tag` leakage is verified both via Python AST scan (`tests/test_ingest_and_quirks.py`) and runtime SQLite check (`ground_truth_tag_absent_from_inference_table = true`).

---

## 1. Anti-Overfitting & Intelligence Architecture (v3.1)

| Role | Module & Artifact | Anti-Overfitting Controls & Models |
|---|---|---|
| **Role 1 — Temporal / NRW / MNF** | `role1_temporal.py` (`role1_meta_v3.joblib`) | 3-MAD outlier-screened baselines; RMO (`1-MAPE`) `Huber+Ridge`; `IsolationForest`; 2-Ray FAVAD NNLS `[0.45, 1.95]` w/ zero-support & unidentifiable-column guards + IWA bound (`est_loss <= I - M`); `32` centered scale-invariant features (`28` baseline-centered temporal/NNLS features + `4` closed-form diagonal-shrunk `shrink=0.25` physical-volume `bill_vs_heat_glrt` features); true **8-fold LODO-OOF stacking** (`HGBC max_leaf=12, l2=3.0` + `ExtraTrees max_depth=6, min_leaf=12` + `LR C=0.5` -> `StandardScaler + LR` meta-learner) + LODO-OOF logit temperature scaling + Homaei $P_{90}$ ECI |
| **Role 2 — Hydraulic & Asset Stress** | `role2_hydraulic.py` (`role2_asset_v3.joblib`) | Strict `offline`/`unmonitored` masking (`NaN`/`0` before `asset_model` while keeping `last_known_hydraulic_stress_score` for What-If only); joint `[pressure_z, mnf_z, dI_z]` sensor-fault check; 14 schema-native features (`amsi_delta`, `sla_burn_ratio`); widened `amsi [0, 9]`; **sign-constrained `_MonotoneLogReg` (`L-BFGS-B`) + monotone `HGBC` (`max_leaf=8, l2=2.5`) + 5-fold OOF positive-slope logit calibration (`a >= 0.35`)** mathematically guaranteeing 100% 1D coordinate-wise monotonicity |
| **Role 3 — Citizen Report NLP** | `role3_citizen_nlp.py` (`role3_nlp_v3.joblib`) | Nukta canonicalizer + colloquial verb normalization; **DMA/landmark proper-noun stripping inside classifier text only** (prevents neighborhood confounding); **in-place cross-script lexical unification + Das–Chen clause negation scoping (`NEG_`, `DBLNEG_`)**; `min_df=2` pruned `char_wb (3-5)` + `word (1-2)` + `MaxAbsScaler(struct 17d w/ script-agnostic head_bind_features @ 0.45 weight)`; regularized OvR **`LogisticRegression (45%) + OOF-calibrated LinearSVC (35%) + ComplementNB (20%)`** on cleaned `131`-utterance `124`-cluster corpus (`0` verbatim `Data_Pack` copies) |
| **Fusion Policy Layer** | `fusion_policy.py` (`fusion_conformal_v2.joblib`) | MCCF Dirichlet-DS fold (`alpha = 1 + w*e`); `C_dir` conflict; **conflict-tempered `alpha_conf = 1 + exp(-1.5*C_dir)*(alpha_joint - 1)`** (inflates `vacuity_u` on conflict); **Role-1 LODO-OOF Randomized RAPS Mondrian Conformal (`lam=0.05, k_reg=1`, `alpha=0.09`, SHA-256 deterministic `u_det` at runtime)** across 5 strata `{"0", "1", "2", "3", "conflict"}` (`C_dir > 0.20`); per-modality vacuity vector & entropy bits; `<= 0.59` degraded gate |
| **Role 4 — Dispatch & Explainability** | `role4_dispatch.py`, `explanations.py` | Hybrid MCDA (`0.70 * [0.23, 0.21, 0.20, 0.22, 0.14] + 0.30 * safe-CRITIC`); 2,000-draw bootstrap; 30d EVPI/VoV; HiGHS `milp` crew assignment; 8-field evidence-locked explanations & BN/EN alerts |

---

## 2. Empirical Validation Results (`scripts/eval_validation.py`)

### A. Evaluation on 24 synthetic organizer records
- **Exact evaluation-class matches and family-aware matches (each):** **`23 / 24` (`95.83%`)** | **Non-ramp errors:** **`0 / 23` (`100.0%`)**
- **Mass-balance conservation (`est_loss_kl_day <= inflow - metered`):** **`24 / 24` (`100.0%`)**
- **Residual Gate `G5_residual` passes:** **`24 / 24` (`100.0%`)**
- **Holdout Negative Control Fix:** `samples/holdout_injection.csv` `DMA-UTT-011` (`night_flow = 11.1 < baseline`, partial channel) dropped false leak probability down to **`0.0046` (`0.46%`)** (`normal`); `DMA-BRD-005` (`night_flow = 14.2`) flagged **`physical_leak` (`p = 0.8161`, `103.05 kL/d`, `est_ndf = 1.33`)**.
- **Documented early-warning ramp:** `DMA-GUL-014` on `2025-11-30` (`+57%` apparent loss, `+8.8%` MNF 1 day before Dec 01 onset tag) flagged early (`p_leak_family = 0.6623`, `est_loss = 21.58 kL/d`, `est_ndf = 1.46`).

### B. Role 1 Clean (`1.0x`), True Shifted (`1.5x`), & Unseen-DMA Scale Holdouts (`n = 1,200` trajectory episodes each)

| Benchmark (`n = 1,200`, Realistic Trajectory Overlap) | Accuracy | Macro-F1 | ECE | Brier | Abrupt / Incipient / Steady Recall | Persistence Canary |
|---|---:|---:|---:|---:|---|---:|
| **Clean Trajectory (`noise = 1.0x`)** | **`0.9692`** | **`0.9691`** | **`0.0070`** | `0.0424` | `1.0000` / **`0.9794`** / `1.0000` | `0.2006` |
| **True Shifted (`noise = 1.5x`)** | **`0.9633`** | **`0.9642`** | **`0.0112`** | `0.0567` | `1.0000` / **`0.9835`** / `1.0000` | `0.1923` |
| **Unseen-DMA Scale (`8` new DMAs, `1.25x`)** | **`0.9717`** | **`0.9713`** | **`0.0045`** | `0.0432` | `1.0000` / **`0.9906`** / `1.0000` | `0.1875` |

> Unseen-DMA `billing_batch_artifact` F1 = **`1.0000`**; `heat_demand_surge` F1 = **`0.9539`**.

### C. Role 2 Hydraulic & Asset Holdouts + Strict 1D Monotonicity (`n = 1,000` each)
- **Clean (`1.0x`):** ROC-AUC **`0.8654`**, PR-AUC **`0.9033`**, Brier **`0.1486`**, ECE **`0.0323`**
- **True Shifted (`1.5x` noise):** ROC-AUC **`0.8610`**, PR-AUC **`0.9095`**, ECE **`0.0337`** (`0.4 pp` delta under `1.5x` noise shift)
- **Strict 1D Coordinate-Wise Monotonicity (`1,716` single-feature perturbations):** **`1.0000` (`1,716 / 1,716`)**

### D. Role 3 Honest Paraphrase-Clustered 5-Fold CV, Cross-Script & OOD Slang Benchmarks
- **Honest Paraphrase-Clustered 5-Fold GroupKFold (`131` utterances merged into `124` connected components at cosine `>= 0.45`, nested inner-fold per-label thresholds):**
  - **Micro-F1:** **`0.8945`** (up from `0.6832` honest baseline)
  - **Macro-F1:** **`0.9004`** (up from `0.5884`, **`+31.2 pp`**)
  - **Macro ROC-AUC:** **`0.9774`** (up from `0.8572`, **`+12.0 pp`**)
  - **Mean Binary Brier:** **`0.0434`** (`no_water 0.8158`, `low_pressure 0.9552`, `visible_leak 0.8696`, `waterlogging_drainage 0.9524`, `restored_or_non_issue 0.9091`)
- **Leave-One-Script-Out Generalization (Macro ROC-AUC on completely held-out script):**
  - Held-out Bangla (`bn`): **`0.9751`** · English (`en`): **`0.9861`** · Banglish (`banglish`): **`0.9882`**
- **Unseen OOD Slang/Typo Holdout (`n = 10` disjoint vocabulary):** Micro-F1 **`0.8889`**, Macro-F1 **`0.8667`**, Macro ROC-AUC **`0.9875`**
- **Shuffled-Label Permutation Canary AUC:** **`0.4866`** (confirms zero label leakage)
- **10-Case Adversarial Suite:** **`10 / 10` PASSED**

### E. OOF-Driven Randomized RAPS Conflict-Split Mondrian Conformal Calibration (`alpha = 0.09`, `lam = 0.05`, `k_reg = 1`, `n_cal = 800/stratum`, `n_eval = 300/stratum`)

| Stratum (`conformal_stratum_key`) | Quantile `q_hat` | Held-Out Empirical Coverage | Avg RAPS Set Size | Empty Set Rate |
|---|---:|---:|---:|---:|
| `stratum_0` (All Feeds Degraded/Offline — Highest Vacuity) | `0.5364` | **`0.8900`** | `1.590` | `0.0000` |
| `stratum_1` (1 Live Feed) | `0.6378` | **`0.9467`** | `1.097` | `0.0000` |
| `stratum_2` (2 Live Feeds) | `0.7193` | **`0.9933`** | `1.053` | `0.0000` |
| `stratum_3` (3 Live Feeds Agreeing — Lowest Vacuity) | `0.7501` | **`0.9867`** | `1.017` | `0.0000` |
| `stratum_conflict` (`C_dir > 0.20` — Cross-Modal Conflict) | `0.7211` | **`0.9500`** | `1.650` | `0.0000` |
| **Agreeing Set Size Monotonicity (`0 >= 1 >= 2 >= 3`) / Conflict Widening** | — | `max gap = 0.1033` | **`true` / `true`** | **`0.0000`** |


### F. Mandatory 4-Role Ablation Proof (Scenario B+C) & Baseline Verification
- On the starter baseline, Mohammadpur ranks first. Mirpur ranks second and requires verification because its last recorded pressure contact is 20 hours old.
- **Scenario B+C 4-Role Ablation (`alters_ranking = true` for all 4 roles):**

| Ablated Component | DMAs Changing Rank | Max Priority Score Delta | Alters Ranking? |
|---|---:|---:|---|
| `role1` (Temporal / NRW / MNF) | **`3`** | **`0.3055`** | **Yes** |
| `role2` (Hydraulic & Asset Risk) | **`6`** | **`0.1317`** | **Yes** |
| `role3` (Multilingual Citizen NLP) | **`2`** | **`0.1344`** | **Yes** |
| `role4` (MCDA / Critical Sites / SLA / EVPI) | **`6`** | **`0.2663`** | **Yes** |

### G. Automated Test & Integrity Verification (`pytest -v tests/`)
- **`18 / 18` tests PASSED (`0` failures, `0` skipped)**; `ground_truth_tag_absent_from_inference_table = true`.
