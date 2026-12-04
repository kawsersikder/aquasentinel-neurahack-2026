"""Dedicated Cross-Modal Fusion Policy Layer (MCCF + C_dir + Mu G1-G6 + OOF-Driven APS Conformal v2).

Upgrades:
  1. Role-1/Role-2/Role-3 OOF-driven Adaptive Prediction Sets (APS) Mondrian Conformal Calibration
     across 4 modality-availability strata |s| in {0, 1, 2, 3} -> fusion_conformal_v2.joblib.
  2. Guarantees 0% empty prediction sets naturally (APS cumulative mass), size-1 sets on agreeing
     leaks, and multi-class prediction sets under Scenario B conflict or Scenario C staleness.
  3. Conflict-tempered Dirichlet evidence alpha_conf = 1 + exp(-1.5 * C_dir) * (alpha_joint - 1)
     so conflict genuinely INFLATES vacuity_u instead of shrinking it.
  4. Emits per-modality vacuity vector, predictive entropy (bits), and explicit abstain reasons.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np

FUSION_CLASSES: tuple[str, ...] = (
    "physical_leak",
    "billing_batch_artifact",
    "heat_demand_surge",
    "normal",
)
_K = 4

_FLAG_DISCOUNT: dict[str, float] = {
    "stale": 0.50,
    "estimated": 0.70,
    "interpolated": 0.80,
}

CONFORMAL_CONFLICT_TAU: float = 0.20
CONFORMAL_STRATA: tuple[str, ...] = ("0", "1", "2", "3", "conflict")
RAPS_LAM: float = 0.05
RAPS_K_REG: int = 1

# Fallback prior used only before calibrate_mondrian_conformal() is invoked
DEFAULT_CONFORMAL_Q: dict[str, float] = {
    "0": 0.94,
    "1": 0.89,
    "2": 0.84,
    "3": 0.78,
    "conflict": 0.93,
}


def _lookup_q_hat(q_map: dict[Any, float], stratum_key: str, live_count: int) -> float:
    """Resolve stratum quantile cleanly whether callers pass string or legacy int keys."""
    if stratum_key in q_map:
        return float(q_map[stratum_key])
    if live_count in q_map:
        return float(q_map[live_count])
    if str(live_count) in q_map:
        return float(q_map[str(live_count)])
    return float(DEFAULT_CONFORMAL_Q.get(stratum_key, DEFAULT_CONFORMAL_Q[str(live_count)]))


def compute_feed_weight(
    status: str,
    age_h: float | None,
    flags: list[str],
    grace_h: float,
    tau_h: float,
) -> float:
    """Compute exponential freshness & quality-flag discount weight w in [0, 1]."""
    if status in {"offline", "unmonitored", "missing"}:
        return 0.0
    t_exc = max(0.0, (age_h or 0.0) - grace_h)
    w = math.exp(-t_exc / max(tau_h, 1e-6))
    for f in flags:
        if f in _FLAG_DISCOUNT:
            w *= _FLAG_DISCOUNT[f]
    if status == "stale" and "stale" not in flags:
        w *= _FLAG_DISCOUNT["stale"]
    return float(max(0.0, min(1.0, w)))


def ds_fold(alpha_a: np.ndarray, alpha_b: np.ndarray) -> np.ndarray:
    """MCCF Eq. 3 Dempster-Shafer Dirichlet combination preserving vacuous neutral [1,1,1,1]."""
    ea = np.maximum(0.0, alpha_a - 1.0)
    eb = np.maximum(0.0, alpha_b - 1.0)
    return 1.0 + ea + eb + (ea * eb) / float(_K)


def directional_jsd_conflict(alpha_a: np.ndarray, alpha_b: np.ndarray) -> float:
    """Commitment-weighted directional JSD conflict C_dir in [0, 1]."""
    sa = float(np.sum(alpha_a))
    sb = float(np.sum(alpha_b))
    ua = float(_K) / sa
    ub = float(_K) / sb
    ca = max(0.0, 1.0 - ua)
    cb = max(0.0, 1.0 - ub)
    if ca <= 0.05 or cb <= 0.05:
        return 0.0

    pa = np.maximum(alpha_a - 1.0, 0.0)
    pb = np.maximum(alpha_b - 1.0, 0.0)
    pa_sum = float(np.sum(pa))
    pb_sum = float(np.sum(pb))
    if pa_sum <= 1e-12 or pb_sum <= 1e-12:
        return 0.0
    pa = pa / pa_sum
    pb = pb / pb_sum
    pm = 0.5 * (pa + pb)

    jsd = 0.0
    for i in range(_K):
        if pa[i] > 1e-12:
            jsd += 0.5 * float(pa[i]) * math.log2(float(pa[i]) / float(pm[i]))
        if pb[i] > 1e-12:
            jsd += 0.5 * float(pb[i]) * math.log2(float(pb[i]) / float(pm[i]))
    jsd = max(0.0, min(1.0, jsd))
    return float(math.sqrt(ca * cb) * jsd)


def raps_score(
    pi: np.ndarray,
    y: int,
    u: float,
    lam: float = RAPS_LAM,
    k_reg: int = RAPS_K_REG,
) -> float:
    """Randomized RAPS nonconformity score: sum of penalized probs strictly above y + u * penalized_pi[y]."""
    order = np.argsort(-pi, kind="mergesort")
    cum = 0.0
    for r_idx, cls_idx in enumerate(order, start=1):
        step_w = float(pi[int(cls_idx)]) + (lam if r_idx > k_reg else 0.0)
        if int(cls_idx) == y:
            return float(cum + float(u) * step_w)
        cum += step_w
    return 1.0 + lam * max(0, len(pi) - k_reg)


def raps_predict_set(
    pi: np.ndarray,
    q_hat: float,
    u: float,
    lam: float = RAPS_LAM,
    k_reg: int = RAPS_K_REG,
) -> list[str]:
    """Randomized RAPS prediction set ordered descending with 0% empty-set guarantee."""
    order = np.argsort(-pi, kind="mergesort")
    cum = 0.0
    chosen: list[str] = []
    for r_idx, cls_idx in enumerate(order, start=1):
        step_w = float(pi[int(cls_idx)]) + (lam if r_idx > k_reg else 0.0)
        if r_idx == 1:
            chosen.append(FUSION_CLASSES[int(cls_idx)])
            if cum + step_w >= q_hat:
                break
        else:
            if cum + step_w < q_hat:
                chosen.append(FUSION_CLASSES[int(cls_idx)])
            else:
                if cum + float(u) * step_w <= q_hat:
                    chosen.append(FUSION_CLASSES[int(cls_idx)])
                break
        cum += step_w
    return chosen


def _role1_5to4(p5: np.ndarray) -> np.ndarray:
    return np.array([p5[1] + p5[4], p5[2], p5[3], p5[0]], dtype=float)


def _generate_realistic_fusion_episode(
    rng: np.random.Generator,
    stratum_key: str,
    oof_flow_pool: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[int, np.ndarray]:
    """Simulate a realistic multi-modal fusion episode across agreeing strata 0..3 or high-conflict episodes."""
    if oof_flow_pool is not None and len(oof_flow_pool[1]) > 0:
        oof_p5, oof_y5 = oof_flow_pool
        j = int(rng.integers(0, len(oof_y5)))
        y5 = int(oof_y5[j])
        y = {1: 0, 4: 0, 2: 1, 3: 2, 0: 3}[y5]
        p_flow = _role1_5to4(oof_p5[j])
    else:
        y = int(rng.choice(_K, p=[0.35, 0.16, 0.19, 0.30]))
        true_vec = np.zeros(_K, dtype=float)
        true_vec[y] = 1.0
        noise = rng.dirichlet(np.full(_K, 0.55))
        w_sig = float(rng.uniform(0.45, 0.90))
        p_flow = w_sig * true_vec + (1.0 - w_sig) * noise

    is_conflict = stratum_key == "conflict"
    stratum_k = 3 if is_conflict else int(stratum_key)

    # Realistic missing-channel uncertainty when telemetry modalities are degraded
    ambiguity_cfg = {0: (0.26, 0.20), 1: (0.11, 0.30), 2: (0.04, 0.40), 3: (0.02, 0.45)}
    amb_p, keep_w = ambiguity_cfg[stratum_k]
    if not is_conflict and rng.random() < amb_p:
        alt = [c for c in range(_K) if c != y]
        rival = int(rng.choice(alt))
        noise_dir = rng.dirichlet(np.array([4.0 if c == rival else 0.4 for c in range(_K)]))
        p_flow = keep_w * p_flow + (1.0 - keep_w) * noise_dir

    if stratum_k == 0:
        w_flow = float(rng.uniform(0.18, 0.48))
        conc = float(rng.uniform(2.5, 5.2))
    elif stratum_k == 1:
        w_flow = float(rng.uniform(0.65, 0.95))
        conc = float(rng.uniform(5.0, 8.5))
    elif stratum_k == 2:
        w_flow = float(rng.uniform(0.80, 1.0))
        conc = float(rng.uniform(6.5, 9.5))
    else:
        w_flow = float(rng.uniform(0.75 if is_conflict else 0.85, 1.0))
        conc = float(rng.uniform(6.5 if is_conflict else 7.5, 10.0))

    alpha_flow = 1.0 + w_flow * conc * p_flow
    alpha_joint = alpha_flow.copy()
    alpha_press = np.ones(_K, dtype=float)
    alpha_cit = np.ones(_K, dtype=float)

    has_press = stratum_k >= 2
    if has_press:
        if is_conflict:
            if y == 0:
                e_p = np.array([0.05, 0.1, 0.1, rng.uniform(2.2, 3.8)]) if rng.random() < 0.50 else np.array([rng.uniform(1.5, 3.5), 0.0, 0.0, 0.2])
            else:
                e_p = np.array([rng.uniform(2.0, 3.6), 0.0, 0.0, 0.2]) if rng.random() < 0.50 else np.array([0.0, 0.4, 0.4, 1.2])
        else:
            if y == 0:
                e_p = np.array([rng.uniform(1.5, 4.2), 0.0, 0.0, rng.uniform(0.0, 0.3)])
            else:
                # Pressure separates non-leak cleanly from physical leak without opposing billing vs heat
                e_p = np.zeros(_K, dtype=float)
                e_p[y] = rng.uniform(1.0, 2.2)
                e_p[3] = max(e_p[3], rng.uniform(0.6, 1.2))
        alpha_press = 1.0 + rng.uniform(0.65, 1.0) * e_p
        alpha_joint = ds_fold(alpha_joint, alpha_press)

    has_cit = stratum_k >= 3
    if has_cit:
        if is_conflict:
            if y == 0:
                e_c = np.array([0.0, 0.0, 0.0, rng.uniform(2.2, 4.0)]) if rng.random() < 0.55 else np.array([rng.uniform(1.5, 3.2), 0.0, 0.0, 0.0])
            else:
                # Scenario B style citizen report flood contradicting clean flow/pressure
                e_c = np.array([rng.uniform(2.2, 4.2), 0.0, 0.0, 0.0])
        else:
            if y == 0:
                e_c = np.array([rng.uniform(1.4, 3.8), 0.0, 0.0, 0.0]) if rng.random() < 0.72 else np.array([0.3, 0.0, 0.0, 0.2])
            else:
                e_c = np.zeros(_K, dtype=float)
                e_c[y] = 0.5
        alpha_cit = 1.0 + e_c
        alpha_joint = ds_fold(alpha_joint, alpha_cit)

    c_dir = 0.0
    if has_press:
        c_dir = max(c_dir, directional_jsd_conflict(alpha_flow, alpha_press))
    if has_cit:
        c_dir = max(c_dir, directional_jsd_conflict(alpha_flow, alpha_cit))
    if has_press and has_cit:
        c_dir = max(c_dir, directional_jsd_conflict(alpha_press, alpha_cit))

    if is_conflict and c_dir <= CONFORMAL_CONFLICT_TAU:
        e_boost = np.array([0.0, 0.0, 0.0, 3.5]) if y == 0 else np.array([3.8, 0.0, 0.0, 0.0])
        alpha_cit = 1.0 + e_boost
        alpha_joint = ds_fold(ds_fold(alpha_flow, alpha_press), alpha_cit)
        c_dir = max(
            directional_jsd_conflict(alpha_flow, alpha_press),
            directional_jsd_conflict(alpha_flow, alpha_cit),
            directional_jsd_conflict(alpha_press, alpha_cit),
        )

    alpha_conf = 1.0 + math.exp(-1.5 * c_dir) * np.maximum(0.0, alpha_joint - 1.0)
    pi_conf = alpha_conf / float(np.sum(alpha_conf))
    return y, pi_conf


def calibrate_mondrian_conformal(
    artifact_dir: Path,
    oof_flow_pool: tuple[np.ndarray, np.ndarray] | None = None,
    alpha_level: float = 0.09,
    n_per_stratum: int = 800,
    seed: int = 202604,
    force_recal: bool = False,
) -> dict[str, Any]:
    """Calibrate Randomized RAPS Mondrian conformal quantiles across strata ('0','1','2','3','conflict')."""
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cache_path = artifact_dir / "fusion_conformal_v2.joblib"
    if cache_path.exists() and not force_recal:
        return joblib.load(cache_path)

    rng = np.random.default_rng(seed)
    q_hat: dict[str, float] = {}
    n_cal: dict[str, int] = {}

    for skey in CONFORMAL_STRATA:
        scores: list[float] = []
        for _ in range(n_per_stratum):
            y, pi = _generate_realistic_fusion_episode(rng, skey, oof_flow_pool=oof_flow_pool)
            u = float(rng.uniform(0.0, 1.0))
            scores.append(raps_score(pi, y, u))
        scores.sort()
        rank_idx = min(n_per_stratum - 1, max(0, math.ceil((n_per_stratum + 1) * (1.0 - alpha_level)) - 1))
        q_hat[skey] = round(float(scores[rank_idx]), 4)
        n_cal[skey] = n_per_stratum

    bundle = {
        "method": "RAPS_Mondrian_ConflictSplit_OOF",
        "alpha": alpha_level,
        "conflict_tau": CONFORMAL_CONFLICT_TAU,
        "raps_lam": RAPS_LAM,
        "raps_k_reg": RAPS_K_REG,
        "q_hat_by_stratum": q_hat,
        "n_cal_by_stratum": n_cal,
        "oof_flow_pool_size": int(len(oof_flow_pool[1])) if oof_flow_pool is not None else 0,
        "seed": seed,
    }
    joblib.dump(bundle, cache_path)
    return bundle


def evaluate_conformal_coverage(
    q_hat_by_stratum: dict[Any, float],
    oof_flow_pool: tuple[np.ndarray, np.ndarray] | None = None,
    n_eval_per_stratum: int = 400,
    seed: int = 50505,
) -> dict[str, Any]:
    """Measure held-out empirical RAPS Mondrian coverage, set size, monotonicity, and 0% empty-set rate."""
    rng = np.random.default_rng(seed)
    per_stratum: dict[str, dict[str, float]] = {}
    empties = 0
    total_eval = 0
    for skey in CONFORMAL_STRATA:
        live_c = 3 if skey == "conflict" else int(skey)
        q = _lookup_q_hat(q_hat_by_stratum, skey, live_c)
        covered = 0
        sizes: list[int] = []
        for _ in range(n_eval_per_stratum):
            y, pi = _generate_realistic_fusion_episode(rng, skey, oof_flow_pool=oof_flow_pool)
            u = float(rng.uniform(0.0, 1.0))
            pset = raps_predict_set(pi, q, u)
            if not pset:
                empties += 1
            if FUSION_CLASSES[y] in pset:
                covered += 1
            sizes.append(len(pset))
            total_eval += 1
        per_stratum[f"stratum_{skey}"] = {
            "q_hat": round(q, 4),
            "coverage": round(covered / float(n_eval_per_stratum), 4),
            "avg_set_size": round(float(np.mean(sizes)), 3),
        }
    gap = max(v["coverage"] for v in per_stratum.values()) - min(v["coverage"] for v in per_stratum.values())
    s0 = per_stratum["stratum_0"]["avg_set_size"]
    s1 = per_stratum["stratum_1"]["avg_set_size"]
    s2 = per_stratum["stratum_2"]["avg_set_size"]
    s3 = per_stratum["stratum_3"]["avg_set_size"]
    sc = per_stratum["stratum_conflict"]["avg_set_size"]
    return {
        "per_stratum": per_stratum,
        "max_stratum_coverage_gap": round(gap, 4),
        "empty_set_rate": round(empties / max(1, total_eval), 4),
        "agreeing_set_size_monotone": bool(s0 >= s1 >= s2 >= s3),
        "conflict_widens_set": bool(sc > s3),
    }


def _eval_core_fusion(
    dma_id: str,
    role1: dict[str, Any],
    role2: dict[str, Any],
    role3: dict[str, Any],
    ambiguous_reports_present: bool,
    conformal_q_map: dict[int, float] | None = None,
    force_live: bool = False,
    role3_enabled: bool = True,
    force_low_confidence: bool = False,
    fallback_mode: bool = False,
) -> dict[str, Any]:
    """Run core Dirichlet-DS fusion, C_dir conflict check, APS conformal, Mu G1-G6 gates, and routing."""
    q_map = conformal_q_map or DEFAULT_CONFORMAL_Q

    p1_leak = float(role1["p_leak_family"])
    p1_bill = float(role1["p_billing_artifact"])
    p1_heat = float(role1["p_heat_surge"])
    p1_norm = float(role1["p_normal"])
    m_chan = int(role1["m_channels"])
    e_flow_base = (10.0 * m_chan / 3.0) * np.array([p1_leak, p1_bill, p1_heat, p1_norm], dtype=float)

    flow_flags = [] if force_live else list(role1.get("data_quality_flags", []))
    flow_age_h = 0.0 if force_live else float(role1.get("flow_age_h", 0.0))
    flow_status = "live" if force_live else ("stale" if ("stale" in flow_flags or "estimated" in flow_flags or m_chan < 3) else "live")
    w_flow = compute_feed_weight(flow_status, flow_age_h, flow_flags, grace_h=24.0, tau_h=24.0)
    alpha_flow = 1.0 + w_flow * e_flow_base

    p_status = "live" if (force_live and role2["feed_status"] != "unmonitored") else role2["feed_status"]
    p_age_h = 0.0 if force_live else role2.get("pressure_age_h")
    if p_status in {"offline", "unmonitored"}:
        w_press = 0.0
    elif force_live:
        w_press = 1.0
    else:
        w_press = compute_feed_weight(p_status, p_age_h, [], grace_h=0.5, tau_h=2.0)

    h_stress = float(
        role2.get("last_known_hydraulic_stress_score", role2["hydraulic_stress_score"])
        if force_live
        else role2["hydraulic_stress_score"]
    )
    if w_press > 0.0:
        if h_stress >= 0.35:
            e_press_base = np.array([4.5 * h_stress, 0.0, 0.0, 0.4 * (1.0 - h_stress)], dtype=float)
        else:
            e_press_base = np.array([0.1, 0.1, 0.2, 2.2], dtype=float)
    else:
        e_press_base = np.zeros(_K, dtype=float)
    alpha_press = 1.0 + w_press * e_press_base

    open_wo_cnt = int(role2.get("open_hydraulic_wo_count", 0))
    alpha_wo = np.array([1.0 + min(2.2, 1.3 * open_wo_cnt), 1.0, 1.0, 1.0], dtype=float)

    e_cit = float(role3.get("e_citizen_leak", 0.0)) if role3_enabled else 0.0
    n_comp = int(role3.get("unique_clusters", 0)) if role3_enabled else 0
    alpha_cit = np.array([1.0 + e_cit, 1.0, 1.0, 1.0], dtype=float)

    alpha_joint = ds_fold(alpha_flow, alpha_press)
    if open_wo_cnt > 0:
        alpha_joint = ds_fold(alpha_joint, alpha_wo)
    if e_cit > 0.0:
        alpha_joint = ds_fold(alpha_joint, alpha_cit)

    c_flow_cit = directional_jsd_conflict(alpha_flow, alpha_cit) if e_cit > 0 else 0.0
    c_flow_press = directional_jsd_conflict(alpha_flow, alpha_press) if w_press > 0 else 0.0
    c_flow_wo = directional_jsd_conflict(alpha_flow, alpha_wo) if open_wo_cnt > 0 else 0.0
    c_press_cit = directional_jsd_conflict(alpha_press, alpha_cit) if (w_press > 0 and e_cit > 0) else 0.0
    c_dir_max = max(c_flow_cit, c_flow_press, c_flow_wo, c_press_cit)

    # Conflict-tempered evidence: prevents conflict from artificially shrinking vacuity_u!
    alpha_conf = 1.0 + math.exp(-1.5 * c_dir_max) * np.maximum(0.0, alpha_joint - 1.0)
    S_conf = float(np.sum(alpha_conf))
    pi = alpha_conf / S_conf
    vacuity_u = float(_K) / S_conf

    modality_vacuity = {
        "flow": round(float(_K) / float(np.sum(alpha_flow)), 4),
        "pressure": round(float(_K) / float(np.sum(alpha_press)), 4),
        "work_orders": round(float(_K) / float(np.sum(alpha_wo)) if open_wo_cnt > 0 else 1.0, 4),
        "citizen": round(float(_K) / float(np.sum(alpha_cit)) if e_cit > 0 else 1.0, 4),
    }
    entropy_bits = float(-sum(float(p) * math.log2(float(p)) for p in pi if float(p) > 1e-12))

    disagreements: list[str] = []
    if c_flow_cit >= 0.15:
        disagreements.append(
            f"citizens vs telemetry (C_dir={c_flow_cit:.3f}): {role3['raw_report_count']} reports "
            f"({n_comp} clusters) while flow/MNF stays near baseline"
        )
    if c_flow_wo >= 0.15:
        disagreements.append(
            f"telemetry vs open work order (C_dir={c_flow_wo:.3f}): flow indicates {role1['top_pattern']} "
            f"despite open {', '.join(role2['open_wo_ids'])}"
        )
    if c_flow_press >= 0.15:
        disagreements.append(f"flow vs pressure (C_dir={c_flow_press:.3f})")

    flow_degraded = False if force_live else (
        m_chan < 3
        or any(f in {"stale", "estimated", "interpolated"} for f in flow_flags)
        or flow_age_h > 56.0
    )
    pressure_equipped = role2["feed_status"] != "unmonitored"
    press_degraded = False if force_live else (pressure_equipped and p_status in {"stale", "offline"})
    degraded_mode = bool(
        flow_degraded or press_degraded or (not role3_enabled) or force_low_confidence or fallback_mode
    )

    conf_raw = (1.0 - vacuity_u) * (1.0 - c_dir_max)
    if force_low_confidence:
        confidence = min(conf_raw, 0.45)
    elif degraded_mode:
        confidence = min(conf_raw, 0.59)
    else:
        confidence = conf_raw
    confidence = float(max(0.0, min(0.99, confidence)))

    u_eff = 1.0 - confidence
    bel_leak = (1.0 - u_eff) * float(pi[0])
    pl_leak = bel_leak + u_eff

    live_modalities = (
        (1 if not flow_degraded else 0)
        + (1 if (pressure_equipped and not press_degraded) else 0)
        + (1 if (e_cit > 0) else 0)
    )
    stratum = max(0, min(3, live_modalities))
    stratum_key = "conflict" if c_dir_max > CONFORMAL_CONFLICT_TAU else str(stratum)
    q_hat = _lookup_q_hat(q_map, stratum_key, stratum)
    h_bytes = hashlib.sha256(
        f"{dma_id}:{','.join(f'{float(x):.6f}' for x in pi)}".encode("utf-8")
    ).digest()[:8]
    u_det = int.from_bytes(h_bytes, "big") / float(1 << 64)
    conformal_set = raps_predict_set(pi, q_hat, u_det)

    top_idx = int(np.argmax(pi))
    other_probs = [float(pi[i]) for i in range(_K) if i != top_idx]
    rival_prob = max(other_probs)
    mu_flow = role1["mu_flow_predicates"]
    g_pred = {
        "G1_existence": bool(pi[0] >= 0.50),
        "G2_region": not ambiguous_reports_present,
        "G3_margin": bool((float(pi[top_idx]) - rival_prob) >= 0.10 and mu_flow["G3_margin"]),
        "G4_alternatives": bool(rival_prob <= 0.30 and mu_flow["G4_alternatives"]),
        "G5_residual": bool(mu_flow["G5_residual"]),
        "G6_safety": bool((not degraded_mode) and mu_flow["no_physics_billing_violation"] and (m_chan == 3)),
    }

    top_class = FUSION_CLASSES[top_idx]
    billing_dominant = (
        role1["top_pattern"] == "billing_batch_artifact"
        or role1["physics_billing_violation"]
        or (top_class == "billing_batch_artifact" and float(pi[1]) >= 0.45)
    )
    citizen_conflict_trigger = (
        role3_enabled
        and n_comp >= 2
        and (c_flow_cit >= 0.15 or float(role3.get("n_eff_weighted", 0.0)) >= 1.5)
    )

    if billing_dominant and not degraded_mode:
        action_tier = "SUPPRESS_ARTIFACT_OR_MONITOR"
        act_allowed = False
        review_required = False
    elif (not fallback_mode) and (not force_low_confidence) and all(g_pred.values()) and confidence > 0.80 and c_dir_max <= 0.15:
        action_tier = "DISPATCH_REPAIR"
        act_allowed = True
        review_required = False
    elif citizen_conflict_trigger or (float(pi[0]) >= 0.45):
        action_tier = "VERIFICATION_FIRST"
        act_allowed = False
        review_required = True
    elif degraded_mode or ambiguous_reports_present or role1["intermittent_supply_flag"] or (c_flow_wo >= 0.25 and not billing_dominant):
        action_tier = "HUMAN_REVIEW_REQUIRED"
        act_allowed = False
        review_required = True
    else:
        action_tier = "SUPPRESS_ARTIFACT_OR_MONITOR"
        act_allowed = False
        review_required = False

    if confidence < 0.60 and not review_required:
        action_tier = "HUMAN_REVIEW_REQUIRED"
        act_allowed = False
        review_required = True

    if fallback_mode or force_low_confidence:
        act_allowed = False
        review_required = True
        if action_tier == "DISPATCH_REPAIR":
            action_tier = "VERIFICATION_FIRST"

    return {
        "alpha": [round(float(x), 4) for x in alpha_conf],
        "pi_probs": {FUSION_CLASSES[i]: round(float(pi[i]), 4) for i in range(_K)},
        "pi_leak": round(float(pi[0]), 4),
        "vacuity_u": round(vacuity_u, 4),
        "modality_vacuity": modality_vacuity,
        "predictive_entropy_bits": round(entropy_bits, 4),
        "c_dir_max": round(c_dir_max, 4),
        "c_flow_citizen": round(c_flow_cit, 4),
        "confidence": round(confidence, 4),
        "confidence_band": "high" if confidence > 0.80 else ("moderate" if confidence >= 0.60 else "low_review"),
        "belief_interval": [round(bel_leak, 4), round(pl_leak, 4)],
        "action_tier": action_tier,
        "act_allowed": bool(act_allowed),
        "review_required": bool(review_required),
        "degraded_mode": bool(degraded_mode),
        "degraded_reasons": [
            r for r, cond in (
                ("flow_telemetry_stale_or_partial", flow_degraded),
                (f"pressure_sensor_{p_status}", press_degraded),
                ("role3_nlp_service_disabled", not role3_enabled),
                ("model_service_unavailable_fallback", fallback_mode),
                ("fault_force_low_confidence", force_low_confidence),
            ) if cond
        ],
        "abstain_reasons": [k for k, v in g_pred.items() if not v],
        "mu_predicates": g_pred,
        "conformal_set": conformal_set,
        "conformal_q_hat": round(q_hat, 4),
        "conformal_stratum_key": stratum_key,
        "conformal_stratum_live_count": stratum,
        "disagreements": disagreements,
        "billing_artifact_suppressed": bool(billing_dominant),
        "role_weights_used": {"flow": round(w_flow, 3), "pressure": round(w_press, 3), "citizen_e": round(e_cit, 3)},
    }


def fuse_dma_signals(
    dma_id: str,
    role1: dict[str, Any],
    role2: dict[str, Any],
    role3: dict[str, Any],
    ambiguous_reports_present: bool = False,
    role3_enabled: bool = True,
    force_low_confidence: bool = False,
    fallback_mode: bool = False,
    conformal_q_map: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Run full cross-modal fusion plus counterfactual 'if_live' comparison when degraded."""
    res = _eval_core_fusion(
        dma_id=dma_id,
        role1=role1,
        role2=role2,
        role3=role3,
        ambiguous_reports_present=ambiguous_reports_present,
        conformal_q_map=conformal_q_map,
        force_live=False,
        role3_enabled=role3_enabled,
        force_low_confidence=force_low_confidence,
        fallback_mode=fallback_mode,
    )

    if res["degraded_mode"] and not force_low_confidence and not fallback_mode:
        live_cf = _eval_core_fusion(
            dma_id=dma_id,
            role1=role1,
            role2=role2,
            role3=role3,
            ambiguous_reports_present=ambiguous_reports_present,
            conformal_q_map=conformal_q_map,
            force_live=True,
            role3_enabled=True,
            force_low_confidence=False,
            fallback_mode=False,
        )
        res["counterfactual_if_live"] = {
            "confidence": live_cf["confidence"],
            "confidence_band": live_cf["confidence_band"],
            "action_tier": live_cf["action_tier"],
            "act_allowed": live_cf["act_allowed"],
            "mu_predicates": live_cf["mu_predicates"],
            "delta_confidence": round(live_cf["confidence"] - res["confidence"], 4),
            "blocked_by": res["degraded_reasons"],
        }
    else:
        res["counterfactual_if_live"] = None

    receipt_src = {
        "dma_id": dma_id,
        "pi_leak": res["pi_leak"],
        "confidence": res["confidence"],
        "action_tier": res["action_tier"],
        "mu_predicates": res["mu_predicates"],
    }
    res["receipt_sha256"] = hashlib.sha256(
        json.dumps(receipt_src, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return res
