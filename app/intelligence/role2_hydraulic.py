"""Role 2: Hydraulic / Pressure Stress (Steins CUSUM + AMSI_delta) & 1D-Monotone WO Risk (v3).

Upgrades:
  1. Strict offline/unmonitored masking before asset_model (eliminates stale pressure leakage
     while preserving last_known_hydraulic_stress_score separately for What-If Live).
  2. Sign-constrained _MonotoneLogReg (SciPy L-BFGS-B bounds) + monotone HistGBDT + OOF logit
     temperature scaling (a >= 0.35 > 0) guaranteeing 100% 1D coordinate-wise monotonicity.
  3. 14 strictly schema-native features adding baseline-relative amsi_delta and sla_burn_ratio,
     widened AMSI range [0, 9], stale-feed training regime, and noise_scale shift evaluation.
  4. Joint [pressure_z, mnf_z, dI_z] sensor-fault discrimination guard (SICAMS / Li et al.).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from app.guardrails import format_wo_type_label

_SEV_SCORE = {"low": 0.30, "medium": 0.60, "high": 1.00}
_PRIO_SCORE = {"low": 0.25, "medium": 0.60, "high": 1.00}

# 14 schema-native features: [p_drop, cusum, ev_sev, ev_on, amsi, wo_cnt, wo_age, sla_rem, wo_prio, unassigned, pipe_km, pop_per_km, amsi_delta, sla_burn_ratio]
ROLE2_MONO_CST: tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, -1, 1, 0, 1, 0, 1, 1)


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


class _MonotoneLogReg:
    """L2-regularized sign-constrained logistic regression via L-BFGS-B guaranteeing exact 1D monotonicity."""

    def __init__(self, mono_cst: tuple[int, ...], l2_reg: float = 2.0) -> None:
        self.mono_cst = tuple(mono_cst)
        self.l2_reg = float(l2_reg)
        self.med_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0

    def _transform(self, X: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.scale_ is not None
        X_imp = np.where(np.isnan(X), self.med_[None, :], X)
        return (X_imp - self.med_[None, :]) / self.scale_[None, :]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_MonotoneLogReg":
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        X_imp = np.where(np.isnan(X), med[None, :], X)
        scale = np.maximum(np.std(X_imp, axis=0), 1e-4)
        self.med_ = med
        self.scale_ = scale

        Xs = (X_imp - med[None, :]) / scale[None, :]
        yf = y.astype(float)
        n, d = Xs.shape
        reg = self.l2_reg / max(n, 1)

        def _obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:d]
            b = theta[d]
            z = np.clip(Xs @ w + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-7
            loss = -float(np.mean(yf * np.log(p + eps) + (1.0 - yf) * np.log(1.0 - p + eps)))
            loss += 0.5 * reg * float(np.dot(w, w))
            diff = (p - yf) / float(n)
            grad_w = Xs.T @ diff + reg * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        bounds = []
        for c in self.mono_cst:
            if c > 0:
                bounds.append((0.0, None))
            elif c < 0:
                bounds.append((None, 0.0))
            else:
                bounds.append((None, None))
        bounds.append((None, None))  # intercept b

        res = minimize(_obj, np.zeros(d + 1, dtype=float), jac=True, method="L-BFGS-B", bounds=bounds)
        self.w_ = res.x[:d].copy()
        self.b_ = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.w_ is not None
        Xs = self._transform(X)
        p1 = _sigmoid_arr(Xs @ self.w_ + self.b_)
        return np.column_stack([1.0 - p1, p1])


class _MonotoneCalibratedEnsemble:
    """Blends monotone HGBC + sign-constrained _MonotoneLogReg with OOF positive-slope logit calibration."""

    def __init__(self, hgbc: Any, mlr: _MonotoneLogReg, a_cal: float, b_cal: float) -> None:
        self.hgbc = hgbc
        self.mlr = mlr
        self.a_cal = max(0.35, float(a_cal))
        self.b_cal = float(b_cal)

    def raw_blend(self, X: np.ndarray) -> np.ndarray:
        p_h = self.hgbc.predict_proba(X)[:, 1]
        p_l = self.mlr.predict_proba(X)[:, 1]
        return np.clip(0.65 * p_h + 0.35 * p_l, 1e-5, 1.0 - 1e-5)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_b = self.raw_blend(X)
        logits = np.log(p_b / (1.0 - p_b))
        p_cal = _sigmoid_arr(self.a_cal * logits + self.b_cal)
        return np.column_stack([1.0 - p_cal, p_cal])


def generate_offline_role2_corpus(
    n_samples: int = 2200,
    seed: int = 7741,
    noise_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate offline smooth latent-risk 14-feature hydraulic + work-order training examples."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 14), dtype=float)
    y = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        u_feed = rng.random()
        # 52% live monitored, 14% stale monitored, 34% offline/unmonitored
        if u_feed < 0.52:
            feed_regime = "live"
        elif u_feed < 0.66:
            feed_regime = "stale"
        else:
            feed_regime = "offline"

        tier = rng.random()
        if feed_regime != "offline":
            if tier < 0.45:
                p_drop = float(max(0.0, rng.normal(2.2, 3.0 * noise_scale)))
                cusum = float(np.clip(rng.uniform(0.0, 0.28) * noise_scale, 0.0, 1.0))
                ev_sev = float(rng.choice([0.0, 0.25], p=[0.80, 0.20]))
                ev_on = 0.0
            else:
                p_drop = float(np.clip(rng.uniform(7.5, 42.0) + rng.normal(0.0, 2.5 * (noise_scale - 1.0)), 0.0, 60.0))
                cusum = float(np.clip(rng.uniform(0.22, 1.0), 0.0, 1.0))
                ev_sev = float(rng.uniform(0.28, 1.0))
                ev_on = float(rng.random() < 0.55)
            rel_scale = float(rng.uniform(0.30, 0.65)) if feed_regime == "stale" else 1.0
            p_drop_feat = p_drop * rel_scale
            cusum_feat = cusum * rel_scale
            ev_sev_feat = ev_sev * rel_scale
            ev_on_feat = ev_on if feed_regime == "live" else 0.0
        else:
            p_drop_feat = np.nan
            cusum_feat = np.nan
            ev_sev_feat = 0.0
            ev_on_feat = 0.0
            rel_scale = 0.0

        amsi_base = float(rng.uniform(0.3, 1.8))
        amsi = float(rng.uniform(amsi_base, 8.8)) if (tier >= 0.45 and rng.random() < 0.70) else float(rng.uniform(0.0, 3.5))
        amsi_delta = float(amsi - amsi_base)

        has_wo = rng.random() < 0.64
        wo_cnt = float(rng.integers(1, 3)) if has_wo else 0.0
        wo_age = float(rng.uniform(0.5, 22.0)) if has_wo else 0.0
        sla_rem = float(rng.uniform(8.0, 180.0)) if has_wo else 240.0
        wo_prio = float(rng.choice([0.25, 0.60, 1.00], p=[0.30, 0.40, 0.30])) if has_wo else 0.0
        unassigned = float(has_wo and rng.random() < 0.45)
        sla_burn = float(wo_age / max(wo_age + sla_rem / 24.0, 1e-6)) if has_wo else 0.0
        pipe_km = float(rng.uniform(8.0, 25.0))
        pop_per_km = float(rng.uniform(1400.0, 3200.0))

        hyd_term = (
            (0.050 * p_drop_feat + 1.35 * cusum_feat + 1.10 * ev_sev_feat + 0.50 * ev_on_feat)
            if feed_regime != "offline"
            else 0.35
        )
        wo_term = (
            0.30 * wo_cnt
            + 0.065 * wo_age
            + 1.05 * max(0.0, (120.0 - sla_rem) / 120.0) * float(has_wo)
            + 0.85 * sla_burn
            + 0.80 * wo_prio
        )
        asset_term = 0.22 * amsi + 0.32 * max(0.0, amsi_delta) + 0.035 * (pipe_km - 15.0)
        logit = -3.45 + hyd_term + wo_term + asset_term + float(rng.normal(0.0, 0.62 * noise_scale))
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        y[i] = int(rng.random() < prob)

        X[i] = [
            p_drop_feat,
            cusum_feat,
            ev_sev_feat,
            ev_on_feat,
            amsi,
            wo_cnt,
            wo_age,
            sla_rem,
            wo_prio,
            unassigned,
            pipe_km,
            pop_per_km,
            amsi_delta,
            sla_burn,
        ]
    return X, y


class Role2HydraulicEngine:
    """Steins adaptive CUSUM + Hazen-Williams residual + 1D-monotone WO/asset risk."""

    MODEL_FILENAME = "role2_asset_v3.joblib"

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.asset_model: Any = None

    def ensure_trained(self, force_retrain: bool = False) -> None:
        if self.asset_model is not None and not force_retrain:
            return
        cache_path = self.artifact_dir / self.MODEL_FILENAME
        if cache_path.exists() and not force_retrain:
            self.asset_model = joblib.load(cache_path)
            return

        X, y = generate_offline_role2_corpus(n_samples=2200, seed=7741, noise_scale=1.0)
        hgbc_tmpl = HistGradientBoostingClassifier(
            monotonic_cst=list(ROLE2_MONO_CST),
            max_iter=100,
            max_depth=3,
            max_leaf_nodes=8,
            min_samples_leaf=25,
            l2_regularization=2.5,
            random_state=42,
        )
        mlr_tmpl = _MonotoneLogReg(mono_cst=ROLE2_MONO_CST, l2_reg=2.0)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p_oof = np.zeros(len(y), dtype=float)
        for tr_idx, va_idx in skf.split(X, y):
            h_f = clone(hgbc_tmpl).fit(X[tr_idx], y[tr_idx])
            m_f = _MonotoneLogReg(mono_cst=ROLE2_MONO_CST, l2_reg=2.0).fit(X[tr_idx], y[tr_idx])
            p_oof[va_idx] = np.clip(0.65 * h_f.predict_proba(X[va_idx])[:, 1] + 0.35 * m_f.predict_proba(X[va_idx])[:, 1], 1e-5, 1.0 - 1e-5)

        logits_oof = np.log(p_oof / (1.0 - p_oof))
        yf = y.astype(float)

        def _cal_loss(ab: np.ndarray) -> float:
            p_c = _sigmoid_arr(ab[0] * logits_oof + ab[1])
            eps = 1e-7
            return -float(np.mean(yf * np.log(p_c + eps) + (1.0 - yf) * np.log(1.0 - p_c + eps)))

        res_cal = minimize(_cal_loss, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.35, 3.0), (-2.0, 2.0)])
        a_cal, b_cal = float(res_cal.x[0]), float(res_cal.x[1])

        hgbc_final = clone(hgbc_tmpl).fit(X, y)
        mlr_final = _MonotoneLogReg(mono_cst=ROLE2_MONO_CST, l2_reg=2.0).fit(X, y)
        self.asset_model = _MonotoneCalibratedEnsemble(hgbc_final, mlr_final, a_cal, b_cal)
        joblib.dump(self.asset_model, cache_path)

    def evaluate_dma(
        self,
        dma_info: dict[str, Any],
        pressure_baseline: list[dict[str, Any]],
        pressure_events: list[dict[str, Any]],
        feed_status_row: dict[str, Any] | None,
        work_orders: list[dict[str, Any]],
        role1_out: dict[str, Any],
        now_utc: datetime,
        fallback_mode: bool = False,
    ) -> dict[str, Any]:
        """Compute physical hydraulic corroboration AND monotone schema-native WO asset risk."""
        dma_id = dma_info["dma_id"]
        pipe_km = max(float(dma_info.get("pipe_km_est") or 10.0), 1.0)
        pop_est = float(dma_info.get("population_est") or 30000.0)
        pop_per_km = pop_est / pipe_km

        if feed_status_row is not None:
            feed_status = str(feed_status_row["feed_status"])
            last_live_at = str(feed_status_row["last_live_at"])
            sensor_id = str(feed_status_row["sensor_id"])
            age_h = max(0.0, (now_utc - _parse_utc(last_live_at)).total_seconds() / 3600.0)
        elif pressure_events:
            latest_pe = sorted(pressure_events, key=lambda e: e["ts_start"])[-1]
            feed_status = str(latest_pe.get("feed_status") or "live")
            last_live_at = str(latest_pe.get("ts_end") or latest_pe["ts_start"])
            sensor_id = latest_pe.get("sensor_id")
            age_h = max(0.0, (now_utc - _parse_utc(last_live_at)).total_seconds() / 3600.0)
        else:
            feed_status = "unmonitored"
            last_live_at = None
            sensor_id = None
            age_h = None

        if feed_status == "live" and age_h is not None and age_h > 6.0:
            feed_status = "stale"

        if feed_status in {"offline", "unmonitored"}:
            hydraulic_reliability = 0.0
        elif feed_status == "stale":
            hydraulic_reliability = round(0.55 * math.exp(-max(0.0, age_h or 0.0) / 4.0), 3)
        else:
            hydraulic_reliability = round(math.exp(-max(0.0, (age_h or 0.0) - 0.5) / 3.0), 3)

        p_nom = 164.0
        sig_p = 3.2
        if pressure_baseline:
            base_vals = np.array([float(r["pressure_kpa"]) for r in pressure_baseline], dtype=float)
            p_nom = float(np.median(base_vals))
            sig_p = max(1.4826 * float(np.median(np.abs(base_vals - p_nom))), 2.5)

        inflow_now = role1_out.get("inflow_kl") or role1_out["baseline_inflow_kl"]
        inflow_base = max(float(role1_out["baseline_inflow_kl"]), 1.0)
        metered_base = float(role1_out.get("baseline_metered_kl", inflow_base * 0.96))
        p_expected = p_nom - 18.0 * ((float(inflow_now) / inflow_base) ** 1.852 - 1.0)

        ev_sev_decayed = 0.0
        ev_ongoing = 0
        latest_pe_kpa: float | None = None
        if pressure_events:
            ordered_pe = sorted(pressure_events, key=lambda e: e["ts_start"])
            latest_pe = ordered_pe[-1]
            latest_pe_kpa = float(latest_pe["pressure_kpa"])
            for ev in ordered_pe:
                sev_base = _SEV_SCORE.get(ev["severity"], 0.3)
                if ev.get("ts_end") is None:
                    w_rec = 1.0
                    ev_ongoing = 1
                else:
                    h_since = max(0.0, (now_utc - _parse_utc(ev["ts_end"])).total_seconds() / 3600.0)
                    w_rec = math.exp(-h_since / 36.0)
                ev_sev_decayed = max(ev_sev_decayed, sev_base * w_rec)

        if feed_status != "unmonitored" and latest_pe_kpa is not None:
            p_drop_kpa = max(0.0, p_expected - latest_pe_kpa)
            c_stat = 0.0
            for r in pressure_baseline[-7:]:
                z_base = (p_nom - float(r["pressure_kpa"])) / sig_p
                c_stat = max(0.0, c_stat + (z_base - 0.5))
            z_ev = (p_drop_kpa / sig_p) * max(0.45, ev_sev_decayed)
            c_stat = max(0.0, c_stat + (z_ev - 0.5))
            cusum_norm = float(min(1.0, c_stat / 6.0))
        else:
            p_drop_kpa = np.nan
            cusum_norm = np.nan

        inflow_eff = role1_out.get("inflow_kl")
        metered_eff = role1_out.get("metered_consumption_kl")
        if inflow_eff is not None and metered_eff is not None:
            app_loss = max(0.0, float(inflow_eff) - float(metered_eff))
        else:
            app_loss = float(role1_out.get("estimated_loss_m3_day") or 0.0)
        p_for_amsi = latest_pe_kpa if (latest_pe_kpa is not None and feed_status != "offline") else p_nom
        amsi_stress = (app_loss / pipe_km) / max(p_for_amsi / 100.0, 0.5)
        amsi_base = (max(0.0, inflow_base - metered_base) / pipe_km) / max(p_nom / 100.0, 0.5)
        amsi_delta = float(amsi_stress - amsi_base)

        last_known_hydraulic_stress = float(
            np.clip(0.50 * (0.0 if np.isnan(cusum_norm) else cusum_norm) + 0.35 * ev_sev_decayed + 0.15 * min(amsi_stress / 4.0, 1.0), 0.0, 1.0)
        )

        # Joint [pressure_z, mnf_z, dI_z] sensor-fault discrimination guard (Li et al. / SICAMS)
        possible_pressure_sensor_fault = False
        if (
            feed_status == "live"
            and not np.isnan(p_drop_kpa)
            and (p_drop_kpa / sig_p) > 4.0
            and abs(float(role1_out.get("mnf_zscore") or 0.0)) < 1.0
            and abs(float(inflow_now) - inflow_base) / max(0.02 * inflow_base, 1.0) < 1.5
        ):
            possible_pressure_sensor_fault = True

        if feed_status in {"offline", "unmonitored"} or np.isnan(cusum_norm):
            hydraulic_stress_score = 0.0
            p_drop_feat = np.nan
            cusum_feat = np.nan
            ev_sev_feat = 0.0
            ev_on_feat = 0.0
        elif feed_status == "stale":
            rel_w = max(0.30, hydraulic_reliability)
            hydraulic_stress_score = last_known_hydraulic_stress
            p_drop_feat = p_drop_kpa * rel_w
            cusum_feat = cusum_norm * rel_w
            ev_sev_feat = ev_sev_decayed * rel_w
            ev_on_feat = 0.0
        else:
            hydraulic_stress_score = last_known_hydraulic_stress * (0.45 if possible_pressure_sensor_fault else 1.0)
            p_drop_feat = p_drop_kpa
            cusum_feat = cusum_norm
            ev_sev_feat = ev_sev_decayed
            ev_on_feat = float(ev_ongoing)

        active_wos = [w for w in work_orders if w["status"] != "closed"]
        hydraulic_wos = [w for w in active_wos if w["type"] in {"suspected_leak", "pressure_survey"}]
        illegal_review_wos = [w for w in active_wos if w["type"] == "illegal_connection_review"]

        open_hydraulic_wo_count = len(hydraulic_wos)
        max_wo_age_days = 0.0
        min_sla_hours = 240.0
        wo_priority_score = 0.0
        unassigned_flag = 0

        for w in active_wos:
            age_d = max(0.0, (now_utc - _parse_utc(w["opened_at"])).total_seconds() / 86400.0)
            max_wo_age_days = max(max_wo_age_days, age_d)
            if w.get("sla_hours_remaining") is not None:
                min_sla_hours = min(min_sla_hours, float(w["sla_hours_remaining"]))
            if w["type"] in {"suspected_leak", "pressure_survey"}:
                wo_priority_score = max(wo_priority_score, _PRIO_SCORE.get(w.get("priority_hint") or "low", 0.25))
            if not w.get("assignee_role"):
                unassigned_flag = 1

        sla_burn_ratio = float(max_wo_age_days / max(max_wo_age_days + min_sla_hours / 24.0, 1e-6)) if active_wos else 0.0

        if fallback_mode or self.asset_model is None:
            sla_fallback = (1.0 / (1.0 + min_sla_hours / 24.0)) if active_wos else 0.0
            ev_fb = 0.0 if feed_status in {"offline", "unmonitored"} else ev_sev_decayed
            wo_asset_risk_score = float(np.clip(0.5 * sla_fallback + 0.5 * ev_fb, 0.0, 1.0))
        else:
            X_row = np.array(
                [
                    [
                        p_drop_feat,
                        cusum_feat,
                        ev_sev_feat,
                        ev_on_feat,
                        amsi_stress,
                        float(open_hydraulic_wo_count),
                        max_wo_age_days,
                        min_sla_hours,
                        wo_priority_score,
                        float(unassigned_flag),
                        pipe_km,
                        pop_per_km,
                        amsi_delta,
                        sla_burn_ratio,
                    ]
                ],
                dtype=float,
            )
            wo_asset_risk_score = float(self.asset_model.predict_proba(X_row)[0, 1])

        return {
            "dma_id": dma_id,
            "hydraulic_stress_score": round(hydraulic_stress_score, 4),
            "last_known_hydraulic_stress_score": round(last_known_hydraulic_stress, 4),
            "wo_asset_risk_score": round(wo_asset_risk_score, 4),
            "role2_combined_risk": round(
                0.55 * (hydraulic_stress_score if hydraulic_reliability > 0 else wo_asset_risk_score)
                + 0.45 * wo_asset_risk_score,
                4,
            ),
            "pressure_kpa": None if feed_status == "offline" else (round(latest_pe_kpa, 1) if latest_pe_kpa is not None else None),
            "expected_pressure_kpa": round(p_expected, 1),
            "pressure_drop_kpa": None if np.isnan(p_drop_feat) else round(float(p_drop_feat), 2),
            "pressure_cusum": None if np.isnan(cusum_feat) else round(float(cusum_feat), 3),
            "event_severity_decayed": round(ev_sev_decayed, 3),
            "amsi_stress_index": round(amsi_stress, 3),
            "amsi_delta": round(amsi_delta, 3),
            "possible_pressure_sensor_fault": possible_pressure_sensor_fault,
            "sensor_id": sensor_id,
            "feed_status": feed_status,
            "pressure_observed_at": latest_pe["ts_start"] if pressure_events else None,
            "last_live_at": last_live_at,
            "pressure_age_h": round(age_h, 2) if age_h is not None else None,
            "hydraulic_reliability": hydraulic_reliability,
            "open_wo_ids": [w["wo_id"] for w in active_wos],
            "open_hydraulic_wo_count": open_hydraulic_wo_count,
            "max_wo_age_days": round(max_wo_age_days, 2),
            "min_sla_hours_remaining": round(min_sla_hours, 1) if active_wos else None,
            "unassigned_wo_flag": bool(unassigned_flag),
            "illegal_review_flag": bool(illegal_review_wos),
            "illegal_review_notice": format_wo_type_label("illegal_connection_review") if illegal_review_wos else None,
            "pressure_event_ids": [e["event_id"] for e in pressure_events],
        }
