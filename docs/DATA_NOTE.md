# Data Note & Baseline Extension Specification — AquaSentinel

> **Required Deliverable (NeuraHack 2026 PDF Sec. 12 & 13, pp. 6–8):** Documents starter data conventions, the 28-day baseline history extension, v3 offline trajectory & anti-overfitting training assumptions, economic constants, partial-record holdout ingestion, and known limitations.

---

## 1. Data Sources & Provenance Tiers

All data is synthetic (zone codes such as `GUL`, `MDP`, `DHN` are invented identifiers and do **not** map to real utility assets). Original organizer rows from `Data_Pack/samples/` are kept strictly unaltered under `provenance = "real_sample"`.

| Tier / Tag | Scope | Persistence | Purpose |
|---|---|---|---|
| `real_sample` | 17 starter `dma_metrics.csv` rows (4 days for 3 DMAs; 1 day for 5 DMAs), 3 `pressure_events.csv` rows, 5 `citizen_reports.csv` rows, 4 `work_orders.csv` rows | Live SQLite (`dma_metrics`, etc.) | Untouched organizer baseline |
| `generated_baseline_v1` | 224 daily flow/NRW rows (`28` preceding days × `8` DMAs) + `84` pressure baseline rows (`28` days × `3` monitored DMAs) | Live SQLite (`provenance = 'generated_baseline_v1'`) | Per-DMA unsupervised cold-start baselines |
| `scenario_overlay` | Scenario A–E replay overlays & incremental API / partial-holdout ingest | Live SQLite | Live judge demo / replay |
| `synthetic_training_v3` | Domain-randomized Role 1 4-day trajectory LODO corpus (`ndf in [0.45, 1.85]`, `domain_scale in [0.85, 1.35]`), Role 2 14-feature corpus (`amsi in [0, 9]`, `stale` + `offline`), Role 3 cleaned 131-utterance / 124-cluster corpus, Role-1 LODO-OOF APS conformal calibration (`400/stratum`) | Offline only (`app/baseline_generator.py`, `role2_hydraulic.py`, `role3_citizen_nlp.py`, `fusion_policy.py`) | Fit calibrated CPU models without reading starter tags or leaking DMA identities |
| `eval_ground_truth` | Quarantined `ground_truth_tag` strings from starter & scenario files | Sealed `eval_ground_truth` table | Offline validation only (`scripts/eval_validation.py`); **never** read in inference |

---

## 2. 28-Day Clean Baseline Generator (`app/baseline_generator.py`)

Because 5 of 8 DMAs have only 1 starter day (`2025-12-01`) and 3 DMAs have 4 days (`Nov 28–Dec 01`), AquaSentinel extends each DMA backward by **28 days**:

1. **Leakage-Free Anchor Selection + 3-MAD Outlier Clipping:** Selects the earliest clean starter row per DMA; `fit_dma_unsupervised_baseline()` applies a 3.5-MAD screen before fitting variance floors and RMO-weighted `Huber+Ridge`.
2. **Tapered Log-Normal AR(1) Process:**
   $$M_t = M_0 \cdot s_{\text{dow}}(t) \cdot \exp(\tilde{e}_{m,t}), \qquad A_t = A_0 \cdot \exp(\tilde{e}_{a,t}), \qquad I_t = M_t + A_t$$
   $$N_t = \min\!\left(N_0 \cdot \exp(\tilde{e}_{n,t}),\; 0.94 \cdot \frac{I_t}{24}\right)$$
   Errors $\tilde{e}_t = e_t - e_{-1}\exp(-(n-1-t)/2.2)$ preserve stationary AR(1) dispersion ($\sigma_m = 0.015$, $\sigma_a = 0.08$, $\sigma_n = 0.022$).
3. **Baseline Structural Invariants Verified on Load:**
   - `pct_nf_below_inflow_div_24 = 100.0%` (`night_flow_kl_h < inflow_kl / 24` in all 224 rows)
   - `pct_inflow_ge_metered = 100.0%` (`inflow_kl >= metered_consumption_kl` in all 224 rows)
4. **Nominal Pressure Baseline:** For the 3 sensor-equipped DMAs (`DMA-GUL-014`, `DMA-MDP-007`, `DMA-DHN-003`), generates 28 daily nominal readings around `164 kPa` coupled to daily flow via Hazen–Williams scaling. **Zero** pipe age, diameter, or material columns are fabricated.

---

## 3. Anti-Overfitting Training, Physics & Partial Holdout Assumptions (v3)

- **4-Day Trajectory LODO Generation (`baseline_generator.py`):** Simulates full 4-day trajectories across abrupt step leaks, EPyT-Flow multi-day incipient ramps (down to `+4%`), steady ongoing leaks (`slope ≈ 0`), subtle billing spikes (`+6%..+65%`), Giudicianni proportional hot-night surges (`0..8%`), all 7 weekdays (`dow in 0..6`), and Gilbert–Elliott missing channels across classes — eliminating sequence/missingness shortcuts while indexing true Leave-One-DMA-Out `groups = dma_idx`.
- **2-Ray FAVAD NDF Cone & Mass-Conservation Bound (`role1_temporal.py`):** Models Night-to-Day Factor (`ndf`) across `[0.45, 1.95]` via 2-ray NNLS constrained by `est_loss <= max(0, inflow - metered)`, with unidentifiable-column & zero-support guards (`24/24` mass-balance conserved; `DMA-UTT-011` partial holdout `p_leak_family = 0.0051`).
- **Offline Sensor Masking & Widened AMSI (`role2_hydraulic.py`):** Masks `offline`/`unmonitored` telemetry strictly to `NaN`/`0` before the monotone model (retaining `last_known_hydraulic_stress_score` for What-If only), widens `amsi` to `[0, 9.0]`, and adds schema-native `amsi_delta` and `sla_burn_ratio`.
- **Zero-Leakage Citizen Corpus & Strip (`role3_citizen_nlp.py`):** Strips DMA names during text classification (while retaining raw text for the geocoder), excludes verbatim `Data_Pack` rows from training, and clusters paraphrases via cosine `>= 0.45` during CV.
- **Partial Holdout Adapter (`app/ingest.py:ingest_holdout_sample`):** Accepts `samples/holdout_injection.csv` (`metered_consumption_kl` omitted) cleanly via `POST /api/v1/ingest/test-holdout` and CLI `test-holdout`.
- **OOF-Driven APS Mondrian Conformal Calibration (`fusion_policy.py`):** Samples Role-1 LODO-OOF probabilities paired with multi-modal Dirichlet-DS + conflict math across live-modality strata `|s| in {0, 1, 2, 3}` (`alpha = 0.10`, `400/stratum`).
- **Economics & EVPI Constants (`role4_dispatch.py`):** Marginal water cost `BDT 30/m³` (`$0.25/m³`, `120 BDT/USD`) over a 30-day undiscovered horizon; `hospital = 25,000 BDT`, `clinic = 12,000 BDT`, `school = 6,000 BDT`; `C_exc = 45,000 BDT`, `C_ver = 4,500 BDT` (`eta_info = 0.85`); urban crew travel `20 km/h` + `10 min` setup.

---

## 4. Documented False Positives & Honest Limitations

1. **`billing_batch_artifact` (`DMA-DHN-003` Nov 30, Scenario A `DMA-JTR-002`):** Raises metered consumption without raising inflow (`inflow - metered < 0`). Blocked cleanly via mass-conservation check; subtle unflagged `+6%` batches near noise floor can overlap `heat_demand_surge` until consecutive readings settle.
2. **`heat_demand_surge` (`DMA-MDP-007` Nov 29):** Raises consumption and inflow together while night flow stays near baseline; separated via RMO `Huber+Ridge` causal residual and FAVAD NNLS.
3. **Real Label Scarcity & Synthetic Calibration:** Only `24` real organizer/scenario/holdout rows exist (`17` starter + `5` overlays + `2` holdout). No real field pipe repair outcome log exists in `Data_Pack`, so APS conformal quantiles (`alpha = 0.10`) remain empirical OOF-calibrated operational priors rather than field-exchangeable guarantees.

### Pressure time and assignment provenance

For starter pressure events the observation is recorded at `ts_start`. The latest event boundary (`ts_end`, or `ts_start` for an ongoing event) is the available contact evidence. Scenario C supplies its own per-sensor `last_live_at`. In this prototype, six hours without a new contact marks a previously live sensor stale. This is a prototype assumption used by the model. Scenario E records a work-order closure independently of sensor recovery.

Incoming assigned work orders can name a recipient with the optional `sent_to` extension. For a role-addressed import, the supplied responsible role is the recipient when no separate team is supplied. Redacted citizen-report records retain the ingest source label. Older stored reports may have an unknown source.
