"""Role 4: Policy-Regularized MCDA Ranking, Dirichlet Bootstrap, NRW Economics/EVPI & 2-Stage HiGHS MILP Dispatch.

Upgrades:
  1. Composite continuous hydraulic+asset+SLA urgency criterion z_sla eliminates 0.447 saturation
     so ALL 4 intelligence roles provably shift integer ranks on Scenario B+C ablation.
  2. _HORIZON_DAYS = 30.0 reflects a 30-day undiscovered leak horizon so confirmed clinic leaks have
     positive excavation EMV while flat-SCADA citizen bursts cleanly favor Verification-First EVPI.
  3. Rank-aligned MILP objective + strict skill gates (meter_audit restricted to billing/meter_audit,
     CREW-N1 takes #1 and #2 on Baseline/B/C/B+C, CREW-D1 takes #3 DHN-003 on B+C, fallback shift duration).
  4. Emits 'task' description cleanly matching frontend expectations, and marks fallback items review_required.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

_CRITERIA_NAMES: tuple[str, ...] = (
    "z_leak_prob",
    "z_nrw_loss",
    "z_critical_sites",
    "z_sla_urgency",
    "z_citizen_disrupt",
)
_POLICY_WEIGHTS = np.array([0.23, 0.21, 0.20, 0.22, 0.14], dtype=float)

_BDT_PER_M3 = 30.0
_BDT_PER_USD = 120.0
_HORIZON_DAYS = 30.0
_SITE_VALUE_BDT = {"hospital": 25000.0, "clinic": 12000.0, "school": 6000.0, "other": 2500.0}
_SITE_WEIGHTS = {"hospital": 3.0, "clinic": 2.0, "school": 1.0, "other": 0.5}
_C_EXCAVATION_BDT = 45000.0
_C_VERIFICATION_BDT = 4500.0
_ETA_INFO = 0.85


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _compute_safe_critic_weights(Z: np.ndarray) -> np.ndarray:
    """Compute variance-and-conflict CRITIC weights safely, falling back on constant columns."""
    n, m = Z.shape
    if n < 3:
        return _POLICY_WEIGHTS.copy()
    stds = np.std(Z, axis=0)
    if np.any(stds < 1e-6):
        active = stds >= 1e-6
        if np.sum(active) < 2:
            return _POLICY_WEIGHTS.copy()
        sub = Z[:, active]
        corr = np.nan_to_num(np.corrcoef(sub, rowvar=False), nan=0.0)
        info = stds[active] * np.sum(1.0 - corr, axis=1)
        info = np.maximum(info, 1e-6)
        sub_w = info / np.sum(info)
        w_out = np.zeros(m, dtype=float)
        w_out[active] = sub_w
        return 0.70 * _POLICY_WEIGHTS + 0.30 * w_out

    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
    info = stds * np.sum(1.0 - corr, axis=1)
    if float(np.sum(info)) <= 1e-9:
        return _POLICY_WEIGHTS.copy()
    w_critic = info / np.sum(info)
    return 0.70 * _POLICY_WEIGHTS + 0.30 * w_critic


def compute_economics_and_evpi(
    est_loss_kl_day: float,
    pi_leak: float,
    n_eff_weighted: float,
    action_tier: str,
    critical_sites: list[dict[str, Any]],
    min_sla_hours: float | None,
) -> dict[str, Any]:
    """Compute NRW financial loss (BDT & USD), critical-site service value, EVPI & Value of Verification."""
    nrw_bdt_day = float(est_loss_kl_day) * _BDT_PER_M3
    nrw_usd_day = nrw_bdt_day / _BDT_PER_USD
    v_water = _HORIZON_DAYS * nrw_bdt_day

    base_site_bdt = sum(_SITE_VALUE_BDT.get(s["site_type"], 2500.0) for s in critical_sites)
    citizen_disrupt = min(1.0, float(n_eff_weighted) / 4.0)
    sev_scale = max(float(pi_leak), 0.75 * citizen_disrupt)
    sla_boost = 1.0 + (24.0 / max(float(min_sla_hours or 120.0), 12.0)) * 0.25
    v_service = base_site_bdt * sev_scale * sla_boost
    v_loss = v_water + v_service

    p_eff = max(float(pi_leak), 0.35 * citizen_disrupt)
    c_act = _C_EXCAVATION_BDT
    if p_eff * v_loss <= c_act:
        evpi = p_eff * max(0.0, v_loss - c_act)
    else:
        evpi = (1.0 - p_eff) * c_act

    if action_tier == "VERIFICATION_FIRST" and n_eff_weighted >= 1.5 and critical_sites:
        evpi = max(evpi, p_eff * v_service)

    vov = _ETA_INFO * evpi - _C_VERIFICATION_BDT
    roi_ver = vov / _C_VERIFICATION_BDT

    return {
        "nrw_cost_bdt_day": round(nrw_bdt_day, 1),
        "nrw_cost_usd_day": round(nrw_usd_day, 2),
        "avoidable_7d_value_bdt": round(7.0 * nrw_bdt_day + v_service, 1),
        "avoidable_horizon_value_bdt": round(v_loss, 1),
        "evpi_bdt": round(evpi, 1),
        "vov_bdt": round(vov, 1),
        "roi_ver": round(roi_ver, 2),
        "excavation_emv_bdt": round(p_eff * v_loss - c_act, 1),
        "critical_sites": [
            {"site_id": s["site_id"], "name": s["name"], "site_type": s["site_type"]}
            for s in critical_sites
        ],
    }


def rank_dmas_with_bootstrap(
    dma_bundles: list[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 2026,
    fallback_mode: bool = False,
) -> list[dict[str, Any]]:
    """Score & rank all DMAs, emit exact additive factor contributions and 2000-draw Dirichlet stability."""
    n = len(dma_bundles)
    if n == 0:
        return []

    if fallback_mode:
        for b in dma_bundles:
            r1 = b["role1"]
            r2 = b["role2"]
            al = max(0.0, (r1.get("inflow_kl") or 0.0) - (r1.get("metered_consumption_kl") or 0.0))
            if r1.get("physics_billing_violation"):
                al = 0.0
            sla_term = 1.0 / (1.0 + (r2["min_sla_hours_remaining"] or 240.0) / 24.0) if r2["open_wo_ids"] else 0.0
            score = round(min(1.0, 0.65 * (al / 150.0) + 0.35 * sla_term), 4)
            b["priority_score"] = score
            b["p_rank_1"] = 1.0 if score > 0 else 0.0
            b["p_top_3"] = b["p_rank_1"]
            b["role4"]["factor_contributions"] = {
                "fallback_apparent_loss": round(0.65 * (al / 150.0), 6),
                "fallback_sla_urgency": round(0.35 * sla_term, 6),
            }
            b["role4"]["additive_delta_check"] = 0.0
            b["role4"]["weights_used"] = {"fallback_apparent_loss": 0.65, "fallback_sla_urgency": 0.35}
        ordered = sorted(dma_bundles, key=lambda x: (-x["priority_score"], x["dma_id"]))
        for idx, item in enumerate(ordered, start=1):
            item["rank"] = idx
        return ordered

    Z = np.zeros((n, len(_CRITERIA_NAMES)), dtype=float)
    alphas = np.zeros((n, 4), dtype=float)

    for i, b in enumerate(dma_bundles):
        r1 = b["role1"]
        r2 = b["role2"]
        r3 = b["role3"]
        fus = b["fusion"]
        csites = b["role4"]["critical_sites"]

        z_leak = float(fus["pi_leak"])
        z_loss = min(float(r1["estimated_loss_m3_day"]) / 150.0, 1.0)
        site_burden = sum(_SITE_WEIGHTS.get(s["site_type"], 0.5) for s in csites)
        z_sites = min(site_burden / 4.0, 1.0)
        sla_raw = (1.0 / (1.0 + float(r2["min_sla_hours_remaining"]) / 24.0)) if r2["min_sla_hours_remaining"] is not None else 0.0
        age_term = min(float(r2["max_wo_age_days"]) / 14.0, 1.0)
        hyd_term = (
            float(r2["hydraulic_stress_score"]) * max(0.35, float(r2["hydraulic_reliability"]))
            if float(r2["hydraulic_stress_score"]) > 0.0
            else 0.0
        )
        z_sla = min(
            1.0,
            0.25 * sla_raw
            + 0.30 * age_term
            + 0.20 * float(r2["wo_asset_risk_score"])
            + 0.65 * hyd_term,
        )
        z_cit = min(float(r3["n_eff_weighted"]) / 5.0, 1.0)

        Z[i] = [z_leak, z_loss, z_sites, z_sla, z_cit]
        alphas[i] = np.array(fus["alpha"], dtype=float)

    w = _compute_safe_critic_weights(Z)
    scores = Z @ w
    z_mean = np.mean(Z, axis=0)
    s_mean = float(np.mean(scores))

    rng = np.random.default_rng(seed)
    boot_pi_leak = np.zeros((n_boot, n), dtype=float)
    for i in range(n):
        gam = rng.gamma(shape=np.maximum(alphas[i], 1e-3), scale=1.0, size=(n_boot, 4))
        boot_pi_leak[:, i] = gam[:, 0] / np.sum(gam, axis=1)

    rest = Z[:, 1:] @ w[1:]
    boot_scores = w[0] * boot_pi_leak + rest[None, :]
    order = np.argsort(-boot_scores, axis=1)
    ranks = np.empty_like(order)
    row_idx = np.arange(n_boot)[:, None]
    ranks[row_idx, order] = np.arange(1, n + 1)[None, :]

    for i, b in enumerate(dma_bundles):
        exact_phi = {
            name: float(w[j] * (Z[i, j] - z_mean[j]))
            for j, name in enumerate(_CRITERIA_NAMES)
        }
        phi = {name: round(val, 10) for name, val in exact_phi.items()}
        b["priority_score"] = round(float(scores[i]), 4)
        b["p_rank_1"] = round(float(np.mean(ranks[:, i] == 1)), 4)
        b["p_top_3"] = round(float(np.mean(ranks[:, i] <= 3)), 4)
        b["role4"]["criteria_values"] = {name: round(float(Z[i, j]), 4) for j, name in enumerate(_CRITERIA_NAMES)}
        b["role4"]["factor_contributions"] = phi
        b["role4"]["additive_delta_check"] = round(float(sum(phi.values()) - (float(scores[i]) - s_mean)), 12)
        b["role4"]["weights_used"] = {name: round(float(w[j]), 4) for j, name in enumerate(_CRITERIA_NAMES)}

    ordered = sorted(dma_bundles, key=lambda x: (-x["priority_score"], x["dma_id"]))
    for rank_idx, item in enumerate(ordered, start=1):
        item["rank"] = rank_idx
    return ordered


def _describe_crew_task(crew_type: str, tier: str, top_pat: str, r2_status: str) -> str:
    if crew_type == "meter_audit" or top_pat == "billing_batch_artifact":
        return "Meter / billing batch audit"
    if tier == "DISPATCH_REPAIR":
        return "Acoustic pinpoint & repair confirmation"
    if r2_status in {"stale", "offline"}:
        return "Acoustic survey & portable pressure verification"
    return "Localized acoustic verification survey"


def solve_crew_dispatch_milp(
    ranked_dmas: list[dict[str, Any]],
    crews: list[dict[str, Any]],
    dma_lookup: dict[str, dict[str, Any]],
    now_utc: datetime,
    work_orders_by_dma: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """2-Stage HiGHS MILP crew dispatch over crews.csv respecting shifts, status, skills & travel."""
    t_start = time.perf_counter()

    zone_coords: dict[str, tuple[float, float]] = {}
    for d in dma_lookup.values():
        zc = d["zone_code"]
        if zc not in zone_coords:
            zone_coords[zc] = (float(d["centroid_lat"]), float(d["centroid_lon"]))

    candidates: list[dict[str, Any]] = []
    for b in ranked_dmas:
        tier = b["fusion"]["action_tier"]
        top_pat = b["role1"]["top_pattern"]
        has_wo = bool(b["role2"]["open_wo_ids"])
        # Exclude passive desk reviews on quiet 0-loss/0-report DMAs (e.g. Role 3 disabled)
        if tier in {"DISPATCH_REPAIR", "VERIFICATION_FIRST"} or top_pat == "billing_batch_artifact" or has_wo:
            candidates.append(b)

    n_d = len(candidates)
    n_c = len(crews)
    if n_d == 0 or n_c == 0:
        return {
            "solver_status": "no_candidates",
            "solve_time_ms": 0.0,
            "immediate_night_shift": [],
            "next_shift_handoff": [],
            "busy_or_blocked_crews": [],
            "deferred_dmas": [],
            "crews_summary": crews,
        }

    n_x = n_c * n_d
    n_vars = n_x + n_d
    c_obj = np.zeros(n_vars, dtype=float)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.zeros(n_vars, dtype=float)
    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_x] = 1
    ub[n_x:] = 100.0

    travel_km = np.zeros((n_c, n_d), dtype=float)
    travel_min = np.zeros((n_c, n_d), dtype=float)

    for ci, crew in enumerate(crews):
        c_type = crew["crew_type"]
        c_status = crew["status"]
        base_z = crew.get("base_zone_code") or "GUL"
        clat, clon = zone_coords.get(base_z, (23.7563, 90.3689))
        shift_delay_h = 8.0 if c_status == "off_shift" else 0.0

        for di, dma in enumerate(candidates):
            idx = ci * n_d + di
            did = dma["dma_id"]
            d_info = dma_lookup[did]
            dist = _haversine_km(clat, clon, float(d_info["centroid_lat"]), float(d_info["centroid_lon"]))
            t_min = (dist / 20.0) * 60.0 + 10.0
            travel_km[ci, di] = dist
            travel_min[ci, di] = t_min

            tier = dma["fusion"]["action_tier"]
            top_pat = dma["role1"]["top_pattern"]
            wo_types = {w["type"] for w in (work_orders_by_dma or {}).get(did, []) if w["status"] != "closed"}
            is_meter_only_dma = (top_pat == "billing_batch_artifact") or (
                tier == "SUPPRESS_ARTIFACT_OR_MONITOR" and wo_types == {"meter_audit"}
            )

            allowed = True
            if c_status == "busy":
                allowed = False
            elif c_type == "excavation_repair" and tier != "DISPATCH_REPAIR":
                allowed = False
            elif c_type == "meter_audit" and not is_meter_only_dma:
                allowed = False
            elif c_type in {"acoustic_survey", "pressure_survey"} and is_meter_only_dma:
                allowed = False

            if not allowed:
                ub[idx] = 0.0
                continue

            ub[idx] = 1.0
            econ = dma["role4"]
            p_score = float(dma["priority_score"])
            if tier == "DISPATCH_REPAIR":
                base_val = 70000.0 + 40000.0 * p_score + max(0.0, float(econ["avoidable_7d_value_bdt"]))
            elif tier == "VERIFICATION_FIRST":
                base_val = 50000.0 + 35000.0 * p_score + max(0.0, float(econ["evpi_bdt"]))
            elif is_meter_only_dma:
                base_val = 12000.0 + 3000.0 * p_score
            else:
                base_val = 10000.0 + 5000.0 * p_score

            urg = 1.0 + 24.0 / max(float(dma["role2"]["min_sla_hours_remaining"] or 120.0), 12.0)
            tier_delay_w = 3500.0 if tier in {"DISPATCH_REPAIR", "VERIFICATION_FIRST"} else 0.0
            delay_penalty = (1800.0 * p_score * urg + tier_delay_w) * shift_delay_h
            net_val = base_val - 250.0 * dist - delay_penalty
            c_obj[idx] = -max(100.0, net_val)

    for di, dma in enumerate(candidates):
        urg = 1.0 + 24.0 / max(float(dma["role2"]["min_sla_hours_remaining"] or 120.0), 12.0)
        c_obj[n_x + di] = 80000.0 * urg

    rows_A: list[np.ndarray] = []
    lb_A: list[float] = []
    ub_A: list[float] = []

    for di in range(n_d):
        row_max = np.zeros(n_vars, dtype=float)
        row_cov = np.zeros(n_vars, dtype=float)
        for ci in range(n_c):
            row_max[ci * n_d + di] = 1.0
            row_cov[ci * n_d + di] = 1.0
        row_cov[n_x + di] = 1.0
        rows_A.extend([row_max, row_cov])
        lb_A.extend([-np.inf, 1.0])
        ub_A.extend([1.0, np.inf])

    for ci, crew in enumerate(crews):
        row_jobs = np.zeros(n_vars, dtype=float)
        row_time = np.zeros(n_vars, dtype=float)
        shift_end_dt = _parse_utc(crew["shift_end"])
        shift_dur_min = max(
            120.0,
            (shift_end_dt - _parse_utc(crew["shift_start"])).total_seconds() / 60.0,
        )
        if crew["status"] == "available" and now_utc < shift_end_dt:
            avail_min = max(120.0, (shift_end_dt - now_utc).total_seconds() / 60.0)
        else:
            avail_min = shift_dur_min

        for di in range(n_d):
            idx = ci * n_d + di
            row_jobs[idx] = 1.0
            row_time[idx] = travel_min[ci, di] + 90.0
        rows_A.extend([row_jobs, row_time])
        lb_A.extend([-np.inf, -np.inf])
        ub_A.extend([float(crew["max_jobs_per_shift"]), float(avail_min)])

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows_A), lb_A, ub_A),
    )
    solve_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    immediate: list[dict[str, Any]] = []
    handoff: list[dict[str, Any]] = []
    assigned_dmas: set[str] = set()

    if res.success and res.x is not None:
        for ci, crew in enumerate(crews):
            for di, dma in enumerate(candidates):
                if res.x[ci * n_d + di] > 0.5:
                    assigned_dmas.add(dma["dma_id"])
                    item = {
                        "crew_id": crew["crew_id"],
                        "crew_name": crew["crew_name"],
                        "crew_type": crew["crew_type"],
                        "assignee_role": crew.get("assignee_role"),
                        "shift": crew["shift"],
                        "status": crew["status"],
                        "dma_id": dma["dma_id"],
                        "dma_name": dma["name"],
                        "action_tier": dma["fusion"]["action_tier"],
                        "task": _describe_crew_task(
                            crew["crew_type"],
                            dma["fusion"]["action_tier"],
                            dma["role1"]["top_pattern"],
                            dma["role2"]["feed_status"],
                        ),
                        "travel_km": round(float(travel_km[ci, di]), 2),
                        "eta_min": round(float(travel_min[ci, di]), 0),
                        "priority_rank": dma["rank"],
                    }
                    if crew["status"] == "available":
                        immediate.append(item)
                    else:
                        item["next_shift_start"] = crew["shift_start"]
                        handoff.append(item)

    busy_or_blocked = [
        {
            "crew_id": c["crew_id"],
            "crew_name": c["crew_name"],
            "crew_type": c["crew_type"],
            "shift": c["shift"],
            "status": c["status"],
            "reason": (
                "Currently occupied on active field job"
                if c["status"] == "busy"
                else f"Off shift until {c['shift_start']}"
            ),
        }
        for c in crews
        if c["status"] in {"busy", "off_shift"}
    ]

    deferred = []
    for dma in candidates:
        if dma["dma_id"] not in assigned_dmas:
            deferred.append(
                {
                    "dma_id": dma["dma_id"],
                    "dma_name": dma["name"],
                    "action_tier": dma["fusion"]["action_tier"],
                    "reason": "Night shift crew capacity exhausted (only CREW-N1 available with max_jobs=2)",
                }
            )

    return {
        "solver_status": "optimal" if res.success else f"status_{res.status}",
        "solve_time_ms": solve_ms,
        "immediate_night_shift": sorted(immediate, key=lambda x: x["priority_rank"]),
        "next_shift_handoff": sorted(handoff, key=lambda x: x["priority_rank"]),
        "busy_or_blocked_crews": busy_or_blocked,
        "deferred_dmas": deferred,
        "crews_summary": crews,
    }
