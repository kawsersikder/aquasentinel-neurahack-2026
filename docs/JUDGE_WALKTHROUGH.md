# AquaSentinel — Live Judge Walkthrough (`v3.1`)

> **CPU-Only Hybrid Physics + ML Water-Loss Command Platform (`NSUCEC NeuraHack 2026 Final`)**  
> Built for honest generalization on unseen DMAs, noisy telemetry, multilingual Bangla/Banglish/English reports, cross-modal conflict detection, and human-in-the-loop dispatch governance.

---

## 1. Executive Scorecard (Verified `scripts/eval_validation.py` + `pytest`)

| Benchmark | Observed Result | What It Proves |
|---|---|---|
| **Role 1 — Unseen-DMA (`8` new DMAs, `1.25x` noise)** | **`97.17%`** Acc · **ECE `0.0045`** | Generalizes to brand-new DMAs *without* memorizing DMA scale |
| **Role 1 — Clean (`1.0x`) / Shifted (`1.5x`)** | **`96.92%`** (`ECE 0.0070`) / **`96.33%`** (`ECE 0.0112`) | Only `0.59 pp` drop under `1.5x` sensor noise shift |
| **24 Synthetic Organizer Records** | **`23 / 24` (`95.83%`)** · **`0` non-ramp errors** | **`24/24`** mass-balance conserved · **`24/24`** `G5_residual` passes |
| **Role 2 — Hydraulic & Asset Risk (`n = 1,000`)** | ROC-AUC **`0.8654` -> `0.8610`** (`1.5x`) | **`1,716 / 1,716` (`100%`)** strict 1D coordinate-wise monotonicity |
| **Role 3 — Paraphrase-Clustered 5-Fold CV (`124` clusters)** | Macro-F1 **`0.9004`** · ROC-AUC **`0.9774`** | `no_water` F1 **`0.8158`** · LOSO script AUC **`0.975–0.988`** · Canary **`0.4866`** |
| **Conformal Uncertainty (RAPS Conflict-Split)** | **`0%` empty sets** · Monotone **`1.59 -> 1.10 -> 1.05 -> 1.02`** | Widens under conflict (**`1.650`**); tightens when feeds agree |
| **Automated Test & Resilience Proof** | **`18 / 18` pytest PASSED** · **`0%` load-test errors** | Zero `ground_truth_tag` leakage (AST + runtime SQLite verified) |

---

## 2. Engineering Audits: What Went Wrong -> Root Cause -> Fix -> Proof

### Story 1 — Billing vs. Heat-Surge Confusion & A Hidden Physics Bug (`Role 1`)
- **What went wrong:** On unseen DMAs (`1.25x` noise), unflagged `billing_batch_artifact` days collided with `heat_demand_surge` (`93.25%` unseen-DMA accuracy; `28` billing-vs-heat confusions). Worse, real record `DMA-DHN-003 2025-11-30` (`billing_batch`) was pulled toward `heat_demand_surge` by linear features.
- **Root cause uncovered:** Adding our closed-form physical-volume GLRT (`H_bill = [0, 1]` vs `H_heat = [1, 1]`) immediately exposed a physics bug in `generate_offline_role1_corpus`: `m_traj[-1]` was scaled *before* `i_traj = m_traj + al_traj`, accidentally raising simulated inflow 1:1 with metered billing (`vol_ratio = 1.0`)—violating water balance.
- **How we fixed it:**
  1. Fixed [baseline_generator.py](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/app/baseline_generator.py#L228-L234) so billing jumps are absorbed into `al_traj[-1]` while physical `inflow_kl` stays flat.
  2. Added **4 closed-form shrunk-covariance GLRT features** (`shrink = 0.25`, `signed_sqrt_lam`, `cos_diff`, `z_dL`, `vol_ratio`) in [role1_temporal.py](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/app/intelligence/role1_temporal.py) (`28 -> 32` scale-invariant features; true 8-fold Leave-One-DMA-Out stacking).
- **Proof:** Unseen-DMA accuracy jumped **`93.25% -> 97.17%`** (ECE **`0.0045`**), `billing_batch_artifact` F1 **`1.0000`**, `heat_demand_surge` F1 **`0.9539`**, `DMA-DHN-003 2025-11-30` classified accurately, and holdout negative control `DMA-UTT-011` leak probability dropped to **`0.0046` (`0.46%`)**. (`DMA-GUL-014 2025-11-30` flagged 1 day before the Dec 01 onset tag because `+57%` apparent loss and `+8.8%` MNF were already present — true early-warning ramp, `est_loss = 21.58 kL/d`).

### Story 2 — Non-Monotonic Risk & Offline Sensor Contamination (`Role 2`)
- **What went wrong:** Unconstrained models can score lower risk when pressure drops or SLA burns, and `offline`/`unmonitored` feeds can distort asset stress rankings.
- **How we fixed it ([role2_hydraulic.py](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/app/intelligence/role2_hydraulic.py)):**
  - Strict `offline`/`unmonitored` masking (`NaN`/`0`) before inference + joint `[pressure_z, mnf_z, dI_z]` sensor-fault guard.
  - Sign-constrained `_MonotoneLogReg` (`L-BFGS-B`) + monotone `HGBC` + positive-slope OOF logit calibration (`a >= 0.35`).
- **Proof:** **`1,716 / 1,716` (`100.0%`)** strict 1D coordinate-wise monotonicity pass rate, holding **`0.8654 -> 0.8610`** ROC-AUC under `1.5x` noise shift (`0.4 pp` delta).

### Story 3 — Bangla/Banglish Negation Traps & Location Memorization (`Role 3`)
- **What went wrong:** Citizens write mixed Bangla, Banglish, and English with tricky negations (`"পানি নেই না"`, `"পাইপ ফাটা না"`, `"চাপ কম"`). Naive bag-of-words memorized neighborhood names and struggled on `no_water` (`0.7529` F1).
- **How we fixed it ([role3_citizen_nlp.py](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/app/intelligence/role3_citizen_nlp.py)):**
  - Stripped DMA/landmark names from classifier inputs (retained strictly for 3-tier geocoding).
  - Added Das–Chen clause negation scoping + **7 script-agnostic `head_bind_features`** (`±3`-token nearest-head `exp(-d)` binding with compound privative collapse `__PRIV__` and double-negation skipping) at `"struct"` weight `0.45`.
- **Proof:** Nested OOF 5-fold CV over `124` paraphrase clusters reached **Macro-F1 `0.9004`** (`no_water` **`0.8158`**, `+6.29 pp`), Leave-One-Script-Out AUC **`0.9751` (bn) / `0.9861` (en) / `0.9882` (banglish)**, disjoint OOD slang AUC **`0.9875`**, **`10 / 10` adversarial tests**, and shuffled-label canary AUC **`0.4866`**.

### Story 4 — Conformal Set Inversion Under Cross-Modal Rumors (`Fusion`)
- **What went wrong:** Under APS Mondrian conformal calibration, mixing Scenario-B citizen rumors into the 3-modality stratum caused set sizes to paradoxically *grow* as more feeds came online (`1.947 -> 2.960`).
- **How we fixed it ([fusion_policy.py](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/app/intelligence/fusion_policy.py)):**
  - Separated cross-modal conflict (`C_dir > 0.20`) into a dedicated **5th Mondrian stratum (`"conflict"`)**.
  - Switched to **Randomized RAPS** (`lam=0.05, k_reg=1, alpha=0.09`) with deterministic SHA-256 tie-breaking (`u_det`) at runtime.
- **Proof:** **`0.0000`** empty-set rate, strictly monotone agreeing set sizes (**`1.590 -> 1.097 -> 1.053 -> 1.017`** across strata `0 -> 3`), and automatic widening only on conflict (**`1.650`**). In Scenario B, `DMA-DHN-003` lands cleanly in `conformal_stratum_key = "conflict"` with `action_tier = "VERIFICATION_FIRST"` and `conformal_set = ['normal', 'physical_leak']`.

---

## 3. Anti-Overfitting Proof & Honest Caveats

- **Zero learned parameters in new domain features:** `bill_vs_heat_glrt` uses closed-form statistics on each DMA's own 28-day baseline covariance; `head_bind_features` uses bounded `[0, 1]` structural syntax flags with zero neighborhood names or phrase lists.
- **Out-of-sample checks:** Unseen-DMA (`97.17%`, ECE `0.0045`) slightly exceeds seen-DMA Clean (`96.92%`); `1.5x` shifted holds `96.33%`; Role 3 shuffled-label canary is **`0.4866`** (~`0.50` chance); AST + runtime SQLite tests confirm `ground_truth_tag` never touches inference.
- **Honest limitations:**
  - `billing_batch_artifact` unseen-DMA F1 is `1.0000` because pure billing (`dI ≈ 0, dM > 0`) and pure heat surges (`dI ≈ dM > 0`) are physically disjoint in the single-event simulator; a compound day combining a real leak + billing batch simultaneously isn't a separate 6th class (though elevated MNF would surface leak risk).
  - Degraded `stratum_0` coverage measured `0.8900` (`267/300` on `n_eval=300`) due to finite-sample variance near `1 - alpha`, while `stratum_2`/`3` sit at `0.9933`/`0.9867` due to the non-empty rank-1 guarantee.

---

## 4. Mandatory 4-Role Ablation Proof (Scenario B+C)

Removing *any* of the four roles alters final DMA dispatch rankings:

| Ablated Role | DMAs Changing Rank | Max Priority Score Delta | Alters Ranking? |
|---|---:|---:|---|
| `role1` (Temporal / NRW / MNF) | **`3`** | **`0.3055`** | **Yes** |
| `role2` (Hydraulic & Asset Risk) | **`6`** | **`0.1317`** | **Yes** |
| `role3` (Multilingual Citizen NLP) | **`2`** | **`0.1344`** | **Yes** |
| `role4` (MCDA / Critical Sites / SLA / EVPI) | **`6`** | **`0.2663`** | **Yes** |

---

## 5. Governance, Safety & Live Demo Guardrails

- **Human-in-the-loop only:** Never accuses commercial theft, never controls field valves, and never triggers automatic supply shutoffs.
- **Auditability & fail-safes:** Tamper-evident SHA-256 hash-chained work-order logs, evidence-locked explanations, degraded/stale feeds capped at `confidence <= 0.59` with human review, isolated replay database (preserving audit history across judge demos), and read-only fail-safe on backend disconnect.

### Rapid-Fire Judge Q&A
- **"Why 97.17% — is it overfit?"** -> *"Unseen DMAs (`97.17%`) match seen DMAs (`96.92%`), `1.5x` noise holds `96.33%`, GLRT has zero learned parameters, and the Role 3 label-permutation canary is `0.4866`."*
- **"Why `VERIFICATION_FIRST` on Scenario B `DMA-DHN-003`?"** -> *"Flow + pressure say `normal`, citizen burst pushes leak -> directional conflict `C_dir = 0.572 > 0.20` routes it into the `"conflict"` stratum (`['normal', 'physical_leak']`) and blocks truck dispatch until field verification."*
- **"How do we know every subsystem actually matters?"** -> *"Our Scenario B+C 4-role ablation shifts `2` to `6` integer DMA ranks when any single role is turned off (`alters_ranking = true` for all 4)."*
