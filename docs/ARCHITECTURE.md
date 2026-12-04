# AquaSentinel Architecture (`ingest -> roles -> fusion -> app -> monitoring`)

## System Overview

AquaSentinel is a CPU-only, small-data-native Water Loss & Leak Prioritization Command Platform built for **NSUCEC NeuraHack 2026 Final**. All 4 intelligence roles explicitly drive the final prioritization rank and flow into a single deterministic Fusion Policy Layer with strict schema validation, PII redaction, degraded-mode telemetry handling, OOF APS Mondrian conformal uncertainty, and operator-in-the-loop governance.

```mermaid
flowchart LR
    subgraph Ingest["1. Schema-Strict Ingest & Baseline"]
        DP["Data_Pack CSVs + GeoJSON + Scenarios A-E + Holdout"] --> VAL["JSON Schema Draft 2020-12 + 8 Quirks Parser"]
        VAL -->|Bad rows| REJ["ingest_rejections + Structured Log"]
        VAL -->|Valid starter rows| DB[("SQLite WAL\n(zero inference leakage)")]
        VAL -->|eval tags quarantined| GT[("eval_ground_truth\n(Offline Validation Only)")]
        DB --> BL["28d Tapered AR(1) Baseline\n(provenance=generated_baseline_v1)"]
    end

    subgraph Roles["2. Four Distinct CPU Intelligence Roles (v3)"]
        BL --> R1["Role 1: Temporal / NRW / MNF\n3-MAD + RMO Huber+Ridge + IsoForest,\n2-Ray FAVAD NNLS + LODO-OOF Stacking"]
        DB --> R2["Role 2: Hydraulic & Asset Stress\nHazen-Williams + Steins CUSUM,\n1D-Monotone HGBC+MLR + Logit Cal"]
        DB --> R3["Role 3: Citizen Report NLP\nDMA-Stripped Das-Chen Scoping,\nLR+SVC+NB Ensemble, Dedup & Gazetteer"]
    end

    subgraph Fusion["3. Dedicated Cross-Modal Fusion Policy Layer"]
        R1 & R2 & R3 --> FUS["MCCF Dirichlet-DS Fold\n+ Directional JSD Conflict (C_dir)\n+ Conflict-Tempered Vacuity & APS Sets\n+ Mu G1-G6 Gates + Counterfactual"]
    end

    subgraph Dispatch["4. Constrained Prioritization & Explainability"]
        FUS --> R4["Role 4: Hybrid MCDA + 2000-Draw Bootstrap\n+ 30d NRW EVPI/VoV + HiGHS MILP Crews"]
        R4 --> EXP["8-Field Evidence-Locked Decision Card\n+ Safe-Language & EN/BN Alerts"]
    end

    subgraph App["5. Operator Command Deck & Observability"]
        EXP --> API["FastAPI REST API (Single-Flight RLock Cache)\n+ Case FSM + SHA-256 Hash Chain"]
        API --> UI["Daylight Command Deck UI + Pan/Zoom Map + Audit"]
        API --> OBS["/health, /ready, /metrics, /validation/summary\n+ PII-Redacted JSON Logs"]
    end
```

## Module Map

| Layer | File | Core Responsibility |
|---|---|---|
| Config & Hygiene | `app/config.py`, `app/guardrails.py` | Env config, BD/EN PII regex redaction, HMAC pseudonymization, banned-phrase linter |
| Storage & Schema | `app/db.py`, `app/schemas_validator.py` | SQLite WAL (zero inference leakage), Draft 2020-12 validation, 8 Data Quirks |
| Baseline & Ingest | `app/baseline_generator.py`, `app/ingest.py` | 28-day tapered AR(1), trajectory LODO generator, Scenarios A–E, `invalid_ingest.csv`, partial `holdout_injection.csv` |
| Role 1 | `app/intelligence/role1_temporal.py` | 3-MAD + RMO Huber/Ridge + IsolationForest, 2-ray FAVAD NNLS + IWA bound, 8-fold LODO-OOF stacking (`role1_meta_v3.joblib`) |
| Role 2 | `app/intelligence/role2_hydraulic.py` | Steins adaptive CUSUM, `PE-4402` recency decay, `AMSI_delta`, strict offline masking, 1D-monotone HGBC+MLR (`role2_asset_v3.joblib`) |
| Role 3 | `app/intelligence/role3_citizen_nlp.py` | Nukta + Das-Chen negation scoping, DMA-stripped cross-script TF-IDF, LR+SVC+NB (`role3_nlp_v3.joblib`), Connected-Component dedup, 3-tier gazetteer |
| Fusion Layer | `app/intelligence/fusion_policy.py` | MCCF DS fold, `C_dir` conflict, conflict-tempered vacuity, `<=0.59` stale cap, Mu G1-G6, OOF APS Mondrian conformal (`fusion_conformal_v2.joblib`), counterfactual |
| Role 4 & Explain | `app/intelligence/role4_dispatch.py`, `explanations.py` | Policy-CRITIC MCDA, 2000-draw bootstrap, 30d EVPI/VoV, HiGHS MILP, 8-field grounded cards + EN/BN alerts |
| Ops & API | `app/cases.py`, `app/resilience.py`, `app/pipeline.py`, `app/main.py` | Case FSM, SHA-256 chain verify, `409` low-conf gate, 4 live faults, `RLock` single-flight & map cache, Prometheus |
