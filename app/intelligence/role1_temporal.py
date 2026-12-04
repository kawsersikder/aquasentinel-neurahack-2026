"""Role 1: Temporal / NRW / MNF Anomaly Detection & 3-Way Artifact Disentanglement.

Upgraded Anti-Overfitting 3-Layer CPU Hybrid Architecture (v3):
  Layer 1A: Per-DMA unsupervised baselines fit on 3-MAD outlier-screened 28-day history
            (RMO-weighted HuberRegressor + Ridge causal consumption->supply, IsolationForest,
             conformal MNF baseline residuals, MAD floors).
  Layer 1B: 2-Ray FAVAD Bounded-NDF Cone NNLS [0.45, 1.95] + Giudicianni proportional surge +
            unidentifiable/zero-support suppression + IWA Mass-Conservation Bound (real_loss <= I - M)
            + Katitou (2026) mismatch + Mu Occam BIC & G1/G3/G4/G5 predicates.
  Layer 1C: 28 baseline-centered scale-invariant features trained via 8-fold Leave-One-DMA-Out
            (LODO-OOF) stacking (regularized HistGradientBoosting + ExtraTrees + LogisticRegression
            -> L2 LogisticRegression meta-learner) + LODO-OOF scalar logit temperature scaling
            + Homaei P90 adaptive ensemble ECI.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar, nnls
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.baseline_generator import generate_offline_role1_corpus

CLASSES: tuple[str, ...] = (
    "normal",
    "physical_leak",
    "billing_batch_artifact",
    "heat_demand_surge",
    "leak_plus_surge",
)
LEAK_FAMILY: frozenset[str] = frozenset({"physical_leak", "leak_plus_surge"})

# 2-Ray FAVAD bounded-NDF convex cone [0.45, 1.95] + Giudicianni proportional night demand on surge (0.05)
_NDF_LO, _NDF_HI = 0.45, 1.95
_NNLS_HYPOTHESES: tuple[tuple[str, float, tuple[tuple[float, float, float], ...]], ...] = (
    ("normal", 0.0, ()),
    ("physical_leak", 1.5, ((1.0, 0.0, _NDF_LO), (1.0, 0.0, _NDF_HI))),
    ("heat_demand_surge", 1.0, ((1.0, 1.0, 0.05),)),
    ("billing_batch_artifact", 1.0, ((0.0, 1.0, 0.0),)),
    ("sensor_fault_inflow", 1.0, ((1.0, 0.0, 0.0),)),
    ("leak_plus_surge", 2.5, ((1.0, 0.0, _NDF_LO), (1.0, 0.0, _NDF_HI), (1.0, 1.0, 0.05))),
)


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _mad_stats(vals: np.ndarray, floor_frac: float) -> tuple[float, float]:
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sig = max(1.4826 * mad, floor_frac * abs(med), 1e-3)
    return med, sig


def _softmax_dict(scores: dict[str, float]) -> dict[str, float]:
    mx = max(scores.values())
    exps = {k: math.exp(max(-40.0, v - mx)) for k, v in scores.items()}
    tot = sum(exps.values()) or 1.0
    return {k: v / tot for k, v in exps.items()}


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    """Apply scalar temperature scaling in log-probability space."""
    log_p = np.log(np.clip(probs, 1e-7, 1.0))
    scaled = log_p / max(0.05, float(temp))
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=1, keepdims=True)


def fit_dma_unsupervised_baseline(clean_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Fit 3-MAD outlier-screened per-DMA Layer 1A stats, RMO Huber+Ridge regressor, and IsolationForest."""
    rows = sorted(clean_rows, key=lambda r: r["ts"])
    m_all = np.array([float(r["metered_consumption_kl"]) for r in rows], dtype=float)
    i_all = np.array([float(r["inflow_kl"]) for r in rows], dtype=float)
    n_all = np.array([float(r["night_flow_kl_h"]) for r in rows], dtype=float)
    al_all = i_all - m_all
    dows_all = np.array([_parse_utc(r["ts"]).weekday() for r in rows], dtype=float)

    # 3-MAD clean screening (protects baselines against stray unflagged billing/noise outliers)
    m_med, m_sig0 = _mad_stats(m_all, floor_frac=0.015)
    i_med, i_sig0 = _mad_stats(i_all, floor_frac=0.015)
    n_med, n_sig0 = _mad_stats(n_all, floor_frac=0.030)
    keep = (
        (np.abs(m_all - m_med) <= 3.5 * m_sig0)
        & (np.abs(i_all - i_med) <= 3.5 * i_sig0)
        & (np.abs(n_all - n_med) <= 3.5 * n_sig0)
        & (al_all >= -1e-6)
    )
    if int(np.sum(keep)) >= 12:
        m_arr, i_arr, n_arr, dows = m_all[keep], i_all[keep], n_all[keep], dows_all[keep]
    else:
        m_arr, i_arr, n_arr, dows = m_all, i_all, n_all, dows_all
    al_arr = i_arr - m_arr

    dow_sin = np.sin(2.0 * np.pi * dows / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dows / 7.0)

    m0, sig_m = _mad_stats(m_arr, floor_frac=0.015)
    i0, sig_i = _mad_stats(i_arr, floor_frac=0.015)
    n0, sig_n = _mad_stats(n_arr, floor_frac=0.030)
    al0 = float(np.median(al_arr))
    sig_al = max(1.4826 * float(np.median(np.abs(al_arr - al0))), 0.012 * abs(i0), 1e-3)

    X_reg = np.column_stack([m_arr, dow_sin, dow_cos])
    huber = HuberRegressor(epsilon=1.35, max_iter=300, alpha=1e-2).fit(X_reg, i_arr)
    ridge = Ridge(alpha=2.0).fit(X_reg, i_arr)

    # RMO (1 - MAPE) adaptive blend bounded in [0.25, 0.75]
    mape_h = float(np.mean(np.abs(i_arr - huber.predict(X_reg)) / np.maximum(i_arr, 1.0)))
    mape_r = float(np.mean(np.abs(i_arr - ridge.predict(X_reg)) / np.maximum(i_arr, 1.0)))
    rmo_h = max(0.05, 1.0 - mape_h)
    rmo_r = max(0.05, 1.0 - mape_r)
    w_huber = float(np.clip(rmo_h / (rmo_h + rmo_r), 0.25, 0.75))
    w_ridge = 1.0 - w_huber

    pred_i = w_huber * huber.predict(X_reg) + w_ridge * ridge.predict(X_reg)
    resid = i_arr - pred_i
    sig_e = max(1.4826 * float(np.median(np.abs(resid - np.median(resid)))), 0.015 * abs(i0), 1e-3)

    mnf_ratio = (24.0 * n_arr) / np.maximum(i_arr, 1e-6)
    nrw_frac = al_arr / np.maximum(i_arr, 1e-6)
    X_if = np.column_stack([n_arr, mnf_ratio, nrw_frac, dow_sin, dow_cos])
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42).fit(X_if)
    raw_if = -iso.decision_function(X_if)
    if_lo = float(np.percentile(raw_if, 5))
    if_hi = float(np.percentile(raw_if, 95)) + 0.15

    X_im0 = np.column_stack([i_arr - float(np.median(i_arr)), m_arr - float(np.median(m_arr))])
    S_im_raw = np.cov(X_im0, rowvar=False)
    S_im_shrunk, S_im_inv = _shrink_im_covariance(S_im_raw)

    return {
        "m0": m0,
        "sig_m": sig_m,
        "i0": i0,
        "sig_i": sig_i,
        "n0": n0,
        "sig_n": sig_n,
        "al0": al0,
        "sig_al": sig_al,
        "sig_e": sig_e,
        "huber": huber,
        "ridge": ridge,
        "w_huber": w_huber,
        "w_ridge": w_ridge,
        "iso": iso,
        "if_lo": if_lo,
        "if_hi": max(if_hi, if_lo + 1e-3),
        "mnf_abs_resids": np.abs(n_arr - n0),
        "S_im_shrunk": S_im_shrunk,
        "S_im_inv": S_im_inv,
    }


def _shrink_im_covariance(
    S_im: np.ndarray,
    shrink: float = 0.25,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Ledoit-Wolf / diagonal-shrunk 2x2 covariance for physical volume deviations [dI, dM]."""
    S_arr = np.asarray(S_im, dtype=float)
    S_shrunk = (1.0 - shrink) * S_arr + shrink * np.diag(np.diag(S_arr)) + eps * np.eye(2)
    return S_shrunk, np.linalg.inv(S_shrunk)


def _bill_vs_heat_glrt(
    dI: float | None,
    dM: float | None,
    base: dict[str, Any],
    eps: float = 1e-6,
) -> tuple[float, float, float, float]:
    """Closed-form constrained bivariate GLRT separating H_bill=[0,1] vs H_heat=[1,1]."""
    if dI is None or dM is None:
        return (np.nan, np.nan, np.nan, np.nan)
    S_shrunk = base.get("S_im_shrunk")
    S_inv = base.get("S_im_inv")
    if S_shrunk is None or S_inv is None:
        sig_i = float(base.get("sig_i", 1.0))
        sig_m = float(base.get("sig_m", 1.0))
        sig_al = float(base.get("sig_al", 1.0))
        cov_im = float(np.clip(0.5 * (sig_i**2 + sig_m**2 - sig_al**2), -0.92 * sig_i * sig_m, 0.92 * sig_i * sig_m))
        S_shrunk, S_inv = _shrink_im_covariance(np.array([[sig_i**2, cov_im], [cov_im, sig_m**2]], dtype=float), eps=eps)
    x = np.array([float(dI), float(dM)], dtype=float)
    u_b = np.array([0.0, 1.0], dtype=float)
    u_h = np.array([1.0, 1.0], dtype=float)
    num_b, den_b = float(u_b @ S_inv @ x), max(float(u_b @ S_inv @ u_b), eps)
    num_h, den_h = float(u_h @ S_inv @ x), max(float(u_h @ S_inv @ u_h), eps)
    lam = (max(0.0, num_b) ** 2 / den_b) - (max(0.0, num_h) ** 2 / den_h)
    signed_sqrt_lam = float(math.copysign(math.sqrt(abs(lam)), lam)) if lam != 0.0 else 0.0
    norm_x = math.sqrt(max(float(x @ S_inv @ x), eps))
    cos_diff = float((num_b / math.sqrt(den_b) - num_h / math.sqrt(den_h)) / norm_x)
    var_dL = max(float(S_shrunk[0, 0] + S_shrunk[1, 1] - 2.0 * S_shrunk[0, 1]), eps)
    z_dL = float((x[0] - x[1]) / math.sqrt(var_dL))
    vol_ratio = float(np.clip(x[0] / max(x[1], math.sqrt(max(float(S_shrunk[1, 1]), eps))), -0.5, 2.0))
    return (signed_sqrt_lam, cos_diff, z_dL, vol_ratio)


def _solve_nnls_bic(
    dI: float | None,
    dM: float | None,
    dN24: float | None,
    sig_I: float,
    sig_M: float,
    sig_N24: float,
    flags: list[str],
    m0: float,
    i0: float,
) -> dict[str, Any]:
    """2-Ray FAVAD cone mass-balance NNLS decomposition + identifiability/zero-support guards."""
    obs_vals: list[float] = []
    sigs: list[float] = []
    idxs: list[int] = []

    if dI is not None:
        obs_vals.append(dI)
        sigs.append(sig_I)
        idxs.append(0)
    if dM is not None:
        obs_vals.append(dM)
        sigs.append(sig_M)
        idxs.append(1)
    if dN24 is not None:
        obs_vals.append(dN24)
        sigs.append(sig_N24)
        idxs.append(2)

    m_chan = len(obs_vals)
    y = np.array(obs_vals, dtype=float)
    w = 1.0 / np.maximum(np.array(sigs, dtype=float), 1e-6)
    yw = w * y

    log_m = math.log(max(m_chan, 1) + 1.0)
    raw_scores: dict[str, float] = {}
    q_solutions: dict[str, np.ndarray] = {}
    rhos: dict[str, float] = {}

    small_surge_deadband = dM is not None and (dM / max(m0, 1.0)) < 0.035

    for name, k_eff, cols in _NNLS_HYPOTHESES:
        if k_eff == 0:
            res = yw
            q_hat = np.zeros(0, dtype=float)
            rss = float(np.dot(res, res))
            rhos[name] = float(math.sqrt(rss / max(m_chan, 1)))
            score = -0.5 * rss
        else:
            A = np.array([[col[j] for col in cols] for j in idxs], dtype=float)
            k_obs = int(np.sum(np.any(np.abs(A) > 1e-9, axis=0)))
            if k_obs == 0:
                q_hat = np.zeros(A.shape[1], dtype=float)
                rss = float(np.dot(yw, yw))
                rhos[name] = float(math.sqrt(rss / max(m_chan, 1)))
                score = -0.5 * rss - 25.0
            else:
                Aw = w[:, None] * A
                q_hat, _ = nnls(Aw, yw)
                res = yw - Aw @ q_hat
                rss = float(np.dot(res, res))
                rhos[name] = float(math.sqrt(rss / max(m_chan, 1)))
                k_active = min(k_eff, float(m_chan))
                score = -0.5 * rss - 0.5 * k_active * (log_m + 1.4)
                # Zero-support guard: prevent non-null models winning mass when q_hat collapses to 0 (e.g. dN < 0)
                if float(np.sum(q_hat)) <= 1e-6:
                    score -= 4.5
        if name == "billing_batch_artifact" and "billing_batch" in flags and m_chan >= 2:
            score += 4.5
        if name in {"heat_demand_surge", "leak_plus_surge"} and small_surge_deadband:
            score -= 6.0
        if name == "sensor_fault_inflow":
            score -= 1.5
        raw_scores[name] = score
        q_solutions[name] = q_hat

    probs = _softmax_dict(raw_scores)
    top_name = max(probs, key=lambda k: probs[k])
    p_leak_family = probs["physical_leak"] + probs["leak_plus_surge"]

    non_leak_rivals = {k: v for k, v in probs.items() if k not in LEAK_FAMILY}
    if top_name in LEAK_FAMILY:
        rival_name = max(non_leak_rivals, key=lambda k: non_leak_rivals[k])
        p_top_group = p_leak_family
        p_rival_group = non_leak_rivals[rival_name]
    else:
        others = {k: v for k, v in probs.items() if k != top_name}
        rival_name = max(others, key=lambda k: others[k])
        p_top_group = probs[top_name]
        p_rival_group = others[rival_name]

    # Exact cone volume extraction + strict IWA conservation-of-mass bound (Real Loss <= I - M)
    if dI is not None:
        if probs["leak_plus_surge"] > probs["physical_leak"]:
            q_leak_raw = float(q_solutions["leak_plus_surge"][0] + q_solutions["leak_plus_surge"][1])
            q_surge_raw = float(q_solutions["leak_plus_surge"][2])
        else:
            q_leak_raw = float(q_solutions["physical_leak"][0] + q_solutions["physical_leak"][1])
            q_surge_raw = float(q_solutions["heat_demand_surge"][0]) if top_name == "heat_demand_surge" else 0.0

        if dM is not None:
            curr_apparent_loss = max(0.0, (i0 + dI) - (m0 + dM))
            q_leak = min(max(0.0, q_leak_raw), curr_apparent_loss)
        else:
            q_leak = max(0.0, q_leak_raw)
        q_surge = max(0.0, q_surge_raw) if top_name in {"heat_demand_surge", "leak_plus_surge"} else 0.0
    elif dN24 is not None:
        q_leak = 0.75 * max(0.0, dN24)
        q_surge = 0.0
    else:
        q_leak, q_surge = 0.0, 0.0

    physics_billing_violation = False
    if dI is not None and dM is not None:
        raw_al = (i0 + dI) - (m0 + dM)
        if raw_al < -2.0 * math.hypot(sig_I, sig_M):
            physics_billing_violation = True

    intermittent_supply_flag = (
        dI is not None and dN24 is not None and (dI < -2.8 * sig_I) and (dN24 < -2.0 * sig_N24)
    )

    return {
        "probs": probs,
        "p_leak_family": p_leak_family,
        "top_hyp": top_name,
        "rival_hyp": rival_name,
        "p_top_group": p_top_group,
        "p_rival_group": p_rival_group,
        "nnls_rho": rhos[top_name],
        "est_leak_kl_day": max(0.0, q_leak),
        "est_surge_kl_day": max(0.0, q_surge),
        "physics_billing_violation": physics_billing_violation,
        "intermittent_supply_flag": intermittent_supply_flag,
        "m_channels": m_chan,
    }


def _extract_feature_row(
    row: dict[str, Any],
    base: dict[str, Any],
    slope_3d_z: float,
    consec_elev: int,
    cusum_mnf: float = 0.0,
    mnf_snr_3d: float = 0.0,
    dow_override: int | None = None,
    precomputed_reg_if: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build 28 baseline-centered scale-invariant features + physics summary (zero target leakage)."""
    m_val = row.get("metered_consumption_kl")
    i_val = row.get("inflow_kl")
    n_val = row.get("night_flow_kl_h")
    flags = row.get("data_quality_flags", [])

    m0, sig_m = base["m0"], base["sig_m"]
    i0, sig_i = base["i0"], base["sig_i"]
    n0, sig_n = base["n0"], base["sig_n"]
    al0, sig_al = base["al0"], base["sig_al"]

    dM = (float(m_val) - m0) if m_val is not None else None
    dI = (float(i_val) - i0) if i_val is not None else None
    dN = (float(n_val) - n0) if n_val is not None else None
    dN24 = (24.0 * dN) if dN is not None else None

    nnls_info = _solve_nnls_bic(dI, dM, dN24, sig_i, sig_m, 24.0 * sig_n, flags, m0, i0)

    dI_z = (dI / sig_i) if dI is not None else np.nan
    dM_z = (dM / sig_m) if dM is not None else np.nan
    mnf_z = (dN / sig_n) if dN is not None else np.nan

    dI_pct = (dI / max(i0, 1.0)) if dI is not None else np.nan
    dM_pct = (dM / max(m0, 1.0)) if dM is not None else np.nan

    mnf_res_pool = base.get("mnf_abs_resids")
    if dN is not None and mnf_res_pool is not None and len(mnf_res_pool) > 0:
        p_conf_mnf = (1.0 + float(np.sum(mnf_res_pool >= abs(dN)))) / (len(mnf_res_pool) + 1.0)
    else:
        p_conf_mnf = 0.5

    if i_val is not None and m_val is not None:
        i_f, m_f, n_f = float(i_val), float(m_val), float(n_val)
        al = i_f - m_f
        al_delta_z = (al - al0) / sig_al
        bal_delta_pct = (al - al0) / max(i0, 1.0)
        # Centered relative to DMA's own baseline (eliminates DMA baseline identity leakage!)
        nrw_fraction_delta = (al / max(i_f, 1e-6)) - (al0 / max(i0, 1e-6))
        nrw_frac_raw = al / max(i_f, 1e-6)
        mnf_ratio_delta = (24.0 * n_f / max(i_f, 1e-6)) - (24.0 * n0 / max(i0, 1e-6))
        co_move_gap = abs(dI_z - dM_z)
        p_mis = 0.5 * math.erfc(abs(dI - dM) / max(math.sqrt(2.0 * (sig_i**2 + 4.0 * sig_m**2)), 1e-6))

        if precomputed_reg_if is not None:
            supply_resid_kl, if_score = precomputed_reg_if
        else:
            ts = row.get("ts")
            dow = dow_override if dow_override is not None else (_parse_utc(ts).weekday() if ts else 0)
            s_d, c_d = math.sin(2.0 * math.pi * dow / 7.0), math.cos(2.0 * math.pi * dow / 7.0)
            X_reg = np.array([[m_f, s_d, c_d]])
            w_h = float(base.get("w_huber", 0.5))
            w_r = float(base.get("w_ridge", 0.5))
            i_hat = w_h * float(base["huber"].predict(X_reg)[0]) + w_r * float(base["ridge"].predict(X_reg)[0])
            supply_resid_kl = i_f - i_hat
            if_raw = float(
                -base["iso"].decision_function(
                    np.array([[n_f, 24.0 * n_f / max(i_f, 1e-6), nrw_frac_raw, s_d, c_d]])
                )[0]
            )
            if_score = float(np.clip((if_raw - base["if_lo"]) / (base["if_hi"] - base["if_lo"]), 0.0, 1.0))
        supply_resid_z = supply_resid_kl / base["sig_e"]
        nrw_m3_hr = al / 24.0
    else:
        al_delta_z = np.nan
        bal_delta_pct = np.nan
        nrw_fraction_delta = np.nan
        mnf_ratio_delta = np.nan
        co_move_gap = np.nan
        p_mis = np.nan
        supply_resid_kl = np.nan
        supply_resid_z = np.nan
        if_score = float(np.clip((abs(mnf_z) - 1.5) / 4.0, 0.0, 1.0)) if not np.isnan(mnf_z) else 0.0
        nrw_m3_hr = (nnls_info["est_leak_kl_day"] / 24.0) if nnls_info["est_leak_kl_day"] > 0 else np.nan

    dM_to_dI_ratio = (
        float(np.clip(dM / max(abs(dI), sig_i), -3.0, 3.0))
        if (dM is not None and dI is not None)
        else np.nan
    )
    q_leak_pct = nnls_info["est_leak_kl_day"] / max(i0, 1.0)
    q_surge_pct = nnls_info["est_surge_kl_day"] / max(m0, 1.0)

    signed_sqrt_lam, cos_diff, z_dL, vol_ratio = _bill_vs_heat_glrt(dI, dM, base)
    p = nnls_info["probs"]
    feat = np.array(
        [
            dI_z,
            dM_z,
            mnf_z,
            al_delta_z,
            nrw_fraction_delta,
            supply_resid_z,
            if_score,
            float(slope_3d_z),
            float(consec_elev),
            dM_to_dI_ratio,
            p["physical_leak"],
            p["billing_batch_artifact"],
            p["heat_demand_surge"],
            p["leak_plus_surge"],
            nnls_info["nnls_rho"],
            nnls_info["m_channels"] / 3.0,
            1.0 if "billing_batch" in flags else 0.0,
            dI_pct,
            dM_pct,
            bal_delta_pct,
            mnf_ratio_delta,
            co_move_gap,
            q_leak_pct,
            q_surge_pct,
            p_mis,
            float(cusum_mnf),
            float(mnf_snr_3d),
            float(p_conf_mnf),
            signed_sqrt_lam,
            cos_diff,
            z_dL,
            vol_ratio,
        ],
        dtype=float,
    )

    extra = {
        "nnls": nnls_info,
        "mnf_zscore": 0.0 if np.isnan(mnf_z) else float(mnf_z),
        "dI_z": None if np.isnan(dI_z) else float(dI_z),
        "dM_z": None if np.isnan(dM_z) else float(dM_z),
        "al_delta_z": None if np.isnan(al_delta_z) else float(al_delta_z),
        "supply_resid_kl": None if np.isnan(supply_resid_kl) else float(supply_resid_kl),
        "supply_resid_z": None if np.isnan(supply_resid_z) else float(supply_resid_z),
        "if_anomaly_score": float(if_score),
        "nrw_m3_hr": None if np.isnan(nrw_m3_hr) else float(nrw_m3_hr),
        "dN24": dN24,
        "cusum_mnf": float(cusum_mnf),
        "mnf_snr_3d": float(mnf_snr_3d),
        "p_conf_mnf": float(p_conf_mnf),
    }
    return feat, extra


def _synth_baseline_from_scale(scale: dict[str, float]) -> dict[str, Any]:
    """Create a scale-consistent synthetic DMA baseline wrapper for unseen-DMA LODO evaluation."""
    m0 = float(scale["m0"])
    n0 = float(scale["n0"])
    i0 = float(scale.get("i0", m0 + float(scale.get("al0", 0.03 * m0))))
    al0 = float(scale.get("al0", max(i0 - m0, 0.0)))
    sig_m = max(0.015 * m0, 1e-3)
    sig_i = max(0.015 * i0, 1e-3)
    sig_al = max(0.012 * i0, 1e-3)
    cov_im = float(np.clip(0.5 * (sig_i**2 + sig_m**2 - sig_al**2), -0.92 * sig_i * sig_m, 0.92 * sig_i * sig_m))
    S_im_shrunk, S_im_inv = _shrink_im_covariance(np.array([[sig_i**2, cov_im], [cov_im, sig_m**2]], dtype=float))
    return {
        "m0": m0,
        "sig_m": sig_m,
        "i0": i0,
        "sig_i": sig_i,
        "n0": n0,
        "sig_n": max(0.030 * n0, 1e-3),
        "al0": al0,
        "sig_al": sig_al,
        "sig_e": max(0.018 * i0, 1e-3),
        "huber": None,
        "ridge": None,
        "w_huber": 0.5,
        "w_ridge": 0.5,
        "iso": None,
        "if_lo": -0.1,
        "if_hi": 0.25,
        "mnf_abs_resids": np.linspace(0.0, 0.045 * n0, 28),
        "S_im_shrunk": S_im_shrunk,
        "S_im_inv": S_im_inv,
    }


def _batch_extract_corpus(episodes: list[dict[str, Any]], dma_baselines: dict[str, dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized weekday-accurate RMO Hub/Ridge & IsolationForest evaluation per DMA (<4s total)."""
    by_dma_idx: dict[str, list[int]] = {}
    for idx, ep in enumerate(episodes):
        if ep["inflow_kl"] is not None and ep["metered_consumption_kl"] is not None:
            by_dma_idx.setdefault(ep["dma_id"], []).append(idx)

    precomp: dict[int, tuple[float, float]] = {}
    for did, idxs in by_dma_idx.items():
        base = dma_baselines.get(did)
        if base is None or base.get("huber") is None or base.get("iso") is None:
            # Unseen synthetic DMA evaluation path (diagonal residual approximation cleanly, zero leakage!)
            for ep_idx in idxs:
                ep = episodes[ep_idx]
                m_f = float(ep["metered_consumption_kl"])
                i_f = float(ep["inflow_kl"])
                n_f = float(ep["night_flow_kl_h"])
                i0, m0, al0 = float(ep["i0"]), float(ep["m0"]), float(ep["i0"]) - float(ep["m0"])
                dow = int(ep.get("dow", 0))
                dow_f = [1.00, 1.01, 1.01, 1.00, 0.99, 0.96, 0.97][dow % 7]
                pred_i = m_f + al0 * dow_f
                resid_kl = i_f - pred_i
                z_approx = np.hypot((i_f - i0) / ep["sig_i"], (n_f - ep["n0"]) / ep["sig_n"])
                precomp[ep_idx] = (float(resid_kl), float(np.clip((z_approx - 1.2) / 4.5, 0.0, 1.0)))
            continue

        dows = np.array([int(episodes[i].get("dow", 0)) for i in idxs], dtype=float)
        d_sin = np.sin(2.0 * np.pi * dows / 7.0)
        d_cos = np.cos(2.0 * np.pi * dows / 7.0)
        m_arr = np.array([float(episodes[i]["metered_consumption_kl"]) for i in idxs], dtype=float)
        i_arr = np.array([float(episodes[i]["inflow_kl"]) for i in idxs], dtype=float)
        n_arr = np.array([float(episodes[i]["night_flow_kl_h"]) for i in idxs], dtype=float)
        X_reg = np.column_stack([m_arr, d_sin, d_cos])
        w_h = float(base.get("w_huber", 0.5))
        w_r = float(base.get("w_ridge", 0.5))
        i_hat = w_h * base["huber"].predict(X_reg) + w_r * base["ridge"].predict(X_reg)
        resids = i_arr - i_hat
        mnf_ratio = (24.0 * n_arr) / np.maximum(i_arr, 1e-6)
        nrw_frac = (i_arr - m_arr) / np.maximum(i_arr, 1e-6)
        X_if = np.column_stack([n_arr, mnf_ratio, nrw_frac, d_sin, d_cos])
        raw_if = -base["iso"].decision_function(X_if)
        if_scores = np.clip((raw_if - base["if_lo"]) / (base["if_hi"] - base["if_lo"]), 0.0, 1.0)
        for pos, ep_idx in enumerate(idxs):
            precomp[ep_idx] = (float(resids[pos]), float(if_scores[pos]))

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    for idx, ep in enumerate(episodes):
        did = ep["dma_id"]
        base = dma_baselines.get(did) or _synth_baseline_from_scale(ep)
        feat, _ = _extract_feature_row(
            {
                "ts": "2025-11-15T00:00:00Z",
                "metered_consumption_kl": ep["metered_consumption_kl"],
                "night_flow_kl_h": ep["night_flow_kl_h"],
                "inflow_kl": ep["inflow_kl"],
                "data_quality_flags": ep["data_quality_flags"],
            },
            base,
            slope_3d_z=ep["slope_3d_z"],
            consec_elev=ep["consec_elev"],
            cusum_mnf=ep.get("cusum_mnf", 0.0),
            mnf_snr_3d=ep.get("mnf_snr_3d", 0.0),
            dow_override=int(ep.get("dow", 0)),
            precomputed_reg_if=precomp.get(idx),
        )
        X_rows.append(feat)
        y_rows.append(ep["label"])
    return np.vstack(X_rows), np.array(y_rows, dtype=int)


def _make_base_learners() -> list[tuple[str, Any]]:
    hgbc = HistGradientBoostingClassifier(
        max_iter=140,
        max_depth=4,
        max_leaf_nodes=12,
        min_samples_leaf=24,
        l2_regularization=3.0,
        learning_rate=0.06,
        random_state=42,
    )
    et = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("clf", ExtraTreesClassifier(n_estimators=120, max_depth=6, min_samples_leaf=12, max_features="sqrt", class_weight="balanced", random_state=42)),
        ]
    )
    lr = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=600)),
        ]
    )
    return [("hgbc", hgbc), ("et", et), ("lr", lr)]


class _StackedCalibratedEnsemble:
    """Regularized LODO-OOF Stacking Ensemble + Logit Temperature Scaling + Adaptive Homaei ECI."""

    def __init__(
        self,
        base_estimators: list[tuple[str, Any]],
        meta_lr: LogisticRegression,
        temperature: float,
        sigma_base: float,
    ) -> None:
        self.base_estimators = base_estimators
        self.meta_lr = meta_lr
        self.temperature = float(temperature)
        self.sigma_base = max(0.05, float(sigma_base))

    def _meta_features(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        member_probs = [est.predict_proba(X) for _, est in self.base_estimators]
        stacked_log = np.hstack([np.log(np.clip(p, 1e-5, 1.0)) for p in member_probs])
        return stacked_log, np.stack(member_probs, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        meta_X, _ = self._meta_features(X)
        raw = self.meta_lr.predict_proba(meta_X)
        return _apply_temperature(raw, self.temperature)

    def ensemble_eci(self, X: np.ndarray) -> float:
        """Homaei (2026) adaptive P90-normalized spread + normalized Shannon vote disagreement."""
        _, members = self._meta_features(X)  # (n, M, K)
        m_probs = members[0]  # (M, K)
        spread = float(np.mean(np.std(m_probs, axis=0)))
        top_votes = np.argmax(m_probs, axis=1)
        counts = np.bincount(top_votes, minlength=len(CLASSES))
        p_vote = counts / max(1, len(top_votes))
        nz = p_vote[p_vote > 0]
        disagree = float(-np.sum(nz * np.log(nz)) / math.log(max(2, len(top_votes))))
        return float(round(math.exp(-(spread / self.sigma_base) * (1.0 + disagree)), 4))


class Role1TemporalEngine:
    """Trained CPU Role 1 LODO-OOF stacking + Layer 1A/1B per-DMA inference engine."""

    MODEL_FILENAME = "role1_meta_v3.joblib"

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.meta_model: Any = None
        self.last_lodo_summary: dict[str, Any] | None = None

    def ensure_trained(self, dma_baselines: dict[str, dict[str, Any]], force_retrain: bool = False) -> None:
        """Load cached Role 1 v3 stacking ensemble or fit via true 8-fold LODO-OOF CV."""
        if self.meta_model is not None and not force_retrain:
            return
        cache_path = self.artifact_dir / self.MODEL_FILENAME
        if cache_path.exists() and not force_retrain:
            bundle = joblib.load(cache_path)
            if isinstance(bundle, dict) and "model" in bundle:
                self.meta_model = bundle["model"]
                self.last_lodo_summary = bundle.get("lodo_summary")
            else:
                self.meta_model = bundle
            return

        scales = [
            {
                "dma_id": dma_id,
                "m0": b["m0"],
                "n0": b["n0"],
                "al0": max(b["al0"], 0.015 * b["i0"]),
            }
            for dma_id, b in sorted(dma_baselines.items())
        ]
        episodes, groups = generate_offline_role1_corpus(
            scales, n_episodes=3600, seed=9901, noise_scale=1.0, randomize_domain=True
        )
        X, y = _batch_extract_corpus(episodes, dma_baselines)

        n_splits = min(8, len(np.unique(groups)))
        gkf = GroupKFold(n_splits=n_splits)
        folds = list(gkf.split(X, y, groups))

        template_learners = _make_base_learners()
        n_learners = len(template_learners)
        n_cls = len(CLASSES)
        oof_members = np.zeros((len(y), n_learners, n_cls), dtype=float)

        for tr_idx, va_idx in folds:
            for k, (_, est_tmpl) in enumerate(template_learners):
                est_f = clone(est_tmpl)
                est_f.fit(X[tr_idx], y[tr_idx])
                oof_members[va_idx, k, :] = est_f.predict_proba(X[va_idx])

        M_oof = np.hstack([np.log(np.clip(oof_members[:, k, :], 1e-5, 1.0)) for k in range(n_learners)])
        oof_meta_probs = np.zeros((len(y), n_cls), dtype=float)
        for tr_idx, va_idx in folds:
            mlr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000))])
            mlr.fit(M_oof[tr_idx], y[tr_idx])
            oof_meta_probs[va_idx] = mlr.predict_proba(M_oof[va_idx])

        opt = minimize_scalar(
            lambda t: log_loss(y, _apply_temperature(oof_meta_probs, t)),
            bounds=(0.45, 2.50),
            method="bounded",
        )
        best_temp = float(opt.x) if opt.success else 1.0
        oof_cal_probs = _apply_temperature(oof_meta_probs, best_temp)

        oof_spreads = np.mean(np.std(oof_members, axis=1), axis=1)
        sigma_base = max(0.05, float(np.percentile(oof_spreads, 90)))

        final_bases = [(name, clone(tmpl).fit(X, y)) for name, tmpl in template_learners]
        final_meta = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=1000))]).fit(M_oof, y)

        self.meta_model = _StackedCalibratedEnsemble(final_bases, final_meta, best_temp, sigma_base)
        self.last_lodo_summary = {
            "oof_probs": oof_cal_probs,
            "oof_y": y,
            "temperature": round(best_temp, 4),
            "sigma_base": round(sigma_base, 4),
        }
        joblib.dump({"model": self.meta_model, "lodo_summary": self.last_lodo_summary}, cache_path)

    def predict_dma(
        self,
        dma_history: list[dict[str, Any]],
        baseline: dict[str, Any],
        now_utc: datetime,
        fallback_mode: bool = False,
    ) -> dict[str, Any]:
        """Score latest observation for a DMA using Layer 1A + Layer 1B + Layer 1C (or deterministic fallback)."""
        ordered = sorted(dma_history, key=lambda r: (r["ts"], 1 if r.get("provenance") == "scenario_overlay" else 0))
        latest = ordered[-1]

        recent = ordered[-4:]
        mnf_zs = [(float(r["night_flow_kl_h"]) - baseline["n0"]) / baseline["sig_n"] for r in recent]
        slope_3d_z = float((mnf_zs[-1] - mnf_zs[0]) / max(1, len(mnf_zs) - 1)) if len(mnf_zs) >= 2 else 0.0
        consec = 0
        for z_val in reversed(mnf_zs):
            if z_val >= 2.0:
                consec += 1
            else:
                break
        cusum_mnf = 0.0
        for z_val in mnf_zs:
            cusum_mnf = max(0.0, cusum_mnf + (float(z_val) - 0.5))
        tail3 = mnf_zs[-min(3, len(mnf_zs)):]
        mnf_snr_3d = float(np.mean(tail3) * math.sqrt(len(tail3))) if tail3 else 0.0

        feat, extra = _extract_feature_row(
            latest,
            baseline,
            slope_3d_z=slope_3d_z,
            consec_elev=consec,
            cusum_mnf=cusum_mnf,
            mnf_snr_3d=mnf_snr_3d,
        )
        nnls_info = extra["nnls"]
        flags = latest.get("data_quality_flags", [])

        if fallback_mode or self.meta_model is None:
            class_probs = {cls: float(nnls_info["probs"].get(cls, 0.0)) for cls in CLASSES}
            eci = 0.0
        else:
            raw_probs = self.meta_model.predict_proba(feat.reshape(1, -1))[0]
            class_probs = {cls: float(raw_probs[i]) for i, cls in enumerate(CLASSES)}
            eci = (
                self.meta_model.ensemble_eci(feat.reshape(1, -1))
                if hasattr(self.meta_model, "ensemble_eci")
                else 1.0
            )
            if nnls_info["m_channels"] < 3:
                p_nn = nnls_info["probs"]
                for cls in CLASSES:
                    class_probs[cls] = 0.45 * class_probs[cls] + 0.55 * p_nn.get(cls, 0.0)

        is_degraded = (
            nnls_info["m_channels"] < 3
            or any(f in {"stale", "estimated", "interpolated"} for f in flags)
        )

        # Hard conservation-of-mass billing-artifact guard
        if nnls_info["physics_billing_violation"] or "billing_batch" in flags:
            leak_mass = class_probs["physical_leak"] + class_probs["leak_plus_surge"]
            if leak_mass > 0.05:
                shift = leak_mass - 0.03
                class_probs["billing_batch_artifact"] += shift
                scale = 0.03 / max(leak_mass, 1e-6)
                class_probs["physical_leak"] *= scale
                class_probs["leak_plus_surge"] *= scale

        tot = sum(class_probs.values()) or 1.0
        class_probs = {k: v / tot for k, v in class_probs.items()}

        p_leak_total = class_probs["physical_leak"] + class_probs["leak_plus_surge"]
        est_loss = nnls_info["est_leak_kl_day"] if p_leak_total >= 0.25 else 0.0
        top_5cls = max(class_probs, key=lambda k: class_probs[k])
        est_surge = nnls_info["est_surge_kl_day"] if top_5cls in {"heat_demand_surge", "leak_plus_surge"} else 0.0
        band_half = (0.35 if nnls_info["m_channels"] < 3 else 0.20) * est_loss

        obs_dt = _parse_utc(latest["observed_at"])
        flow_age_h = max(0.0, (now_utc - obs_dt).total_seconds() / 3600.0)

        non_leak_max = max(v for k, v in class_probs.items() if k not in LEAK_FAMILY)
        p_group_top = p_leak_total if top_5cls in LEAK_FAMILY else class_probs[top_5cls]
        p_group_rival = (
            non_leak_max
            if top_5cls in LEAK_FAMILY
            else max(v for k, v in class_probs.items() if k != top_5cls)
        )

        dN24 = extra["dN24"]
        est_ndf = round(dN24 / est_loss, 2) if (est_loss > 1.0 and dN24 is not None) else None

        drivers = [
            {"feature": "mnf_zscore", "value": round(extra["mnf_zscore"], 2), "detail": f"Night flow {latest['night_flow_kl_h']:.1f} vs {baseline['n0']:.1f} kL/h baseline"},
            {"feature": "supply_residual_kl", "value": round(extra["supply_resid_kl"], 1) if extra["supply_resid_kl"] is not None else None, "detail": "RMO Huber+Ridge demand-predicted inflow residual"},
            {"feature": "isolation_forest_score", "value": round(extra["if_anomaly_score"], 2), "detail": "Unsupervised DMF anomaly score"},
            {"feature": "mnf_cusum_snr", "value": round(cusum_mnf, 2), "detail": f"MNF CUSUM={cusum_mnf:.2f}, 3d SNR={mnf_snr_3d:.2f}"},
        ]

        return {
            "p_physical_leak": round(class_probs["physical_leak"], 4),
            "p_billing_artifact": round(class_probs["billing_batch_artifact"], 4),
            "p_heat_surge": round(class_probs["heat_demand_surge"], 4),
            "p_leak_plus_surge": round(class_probs["leak_plus_surge"], 4),
            "p_normal": round(class_probs["normal"], 4),
            "p_leak_family": round(p_leak_total, 4),
            "top_pattern": top_5cls if p_group_top >= 0.40 else "normal",
            "mnf_zscore": round(extra["mnf_zscore"], 3),
            "mnf_kl_h": float(latest["night_flow_kl_h"]),
            "baseline_mnf_kl_h": round(baseline["n0"], 2),
            "inflow_kl": latest.get("inflow_kl"),
            "baseline_inflow_kl": round(baseline["i0"], 2),
            "metered_consumption_kl": latest.get("metered_consumption_kl"),
            "baseline_metered_kl": round(baseline["m0"], 2),
            "nrw_m3_hr": round(extra["nrw_m3_hr"], 3) if extra["nrw_m3_hr"] is not None else None,
            "estimated_loss_m3_day": round(est_loss, 2),
            "loss_band_kl_day": [round(max(0.0, est_loss - band_half), 1), round(est_loss + band_half, 1)],
            "estimated_surge_m3_day": round(est_surge, 2),
            "estimated_ndf": est_ndf,
            "supply_residual_m3_day": round(extra["supply_resid_kl"], 2) if extra["supply_resid_kl"] is not None else None,
            "if_anomaly_score": round(extra["if_anomaly_score"], 3),
            "mnf_slope_3d_z": round(slope_3d_z, 3),
            "consec_mnf_elev": int(consec),
            "cusum_mnf": round(cusum_mnf, 3),
            "mnf_snr_3d": round(mnf_snr_3d, 3),
            "p_conf_mnf": round(extra["p_conf_mnf"], 4),
            "nnls_rho": round(nnls_info["nnls_rho"], 3),
            "ensemble_eci": eci,
            "mu_flow_predicates": {
                "G1_existence": bool(p_leak_total >= 0.50),
                "G3_margin": bool((p_group_top - p_group_rival) >= 0.10),
                "G4_alternatives": bool(p_group_rival <= 0.30),
                "G5_residual": bool(nnls_info["nnls_rho"] <= 3.0),
                "no_physics_billing_violation": not nnls_info["physics_billing_violation"],
            },
            "intermittent_supply_flag": bool(nnls_info["intermittent_supply_flag"]),
            "physics_billing_violation": bool(nnls_info["physics_billing_violation"]),
            "m_channels": int(nnls_info["m_channels"]),
            "data_quality_flags": list(flags),
            "observed_at": latest["observed_at"],
            "flags_applied_at": latest.get("flags_applied_at"),
            "flow_age_h": round(flow_age_h, 2),
            "degraded_telemetry": bool(is_degraded),
            "top_feature_drivers": drivers,
        }
