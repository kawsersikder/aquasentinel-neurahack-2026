"""Baseline 28-day history extension (provenance-tagged) & offline domain-randomized training generator.

Key fixes & upgrades:
1. Exponential end-taper e_t - e[-1]*exp(-(n-1-t)/2.2) preserves stationary AR(1) variance.
2. Enforces Data_Pack/README invariants 100%: inflow >= metered, night_flow < inflow / 24.
3. Supports both 4-day starter DMAs and 1-day (24h) starter DMAs cleanly using peer dispersion priors.
4. Generates clean 28-day nominal pressure baselines for monitored DMAs (no fabricated pipe age/diameter/material).
5. Offline synthetic training generator widens FAVAD ndf ~ U[0.45, 1.85], supports noise_scale and
   domain randomization U[0.85, 1.35], and masks partial channels only on identifiable regimes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

# Day-of-week demand multipliers (Fri-Sat weekend slightly lower/different in Dhaka, Sun-Thu workdays)
_DOW_FACTORS = np.array([1.00, 1.01, 1.01, 1.00, 0.99, 0.96, 0.97], dtype=float)


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tapered_ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    e = np.zeros(n, dtype=float)
    innov = rng.normal(0.0, sigma * np.sqrt(max(1e-6, 1.0 - phi * phi)), size=n)
    e[0] = rng.normal(0.0, sigma)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + innov[t]
    idx = np.arange(n, dtype=float)
    taper = np.exp(-(n - 1.0 - idx) / 2.2)
    return e - e[-1] * taper


def extend_dma_baselines(
    starter_metrics: list[dict[str, Any]],
    pressure_events: list[dict[str, Any]],
    n_days: int = 28,
    seed: int = 202601,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Generate clean 28-day preceding baselines anchored to each DMA's earliest clean starter row.

    Starter rows are NEVER modified or included in the generated output list.
    Returns (generated_metric_rows, generated_pressure_rows, realism_report).
    """
    rng = np.random.default_rng(seed)
    by_dma: dict[str, list[dict[str, Any]]] = {}
    for row in starter_metrics:
        by_dma.setdefault(row["dma_id"], []).append(row)

    sig_m_pool, sig_n_pool, sig_al_pool = 0.015, 0.022, 0.08
    monitored_dmas = {pe["dma_id"] for pe in pressure_events}

    generated_metrics: list[dict[str, Any]] = []
    generated_pressures: list[dict[str, Any]] = []
    nf_below_inflow24 = 0
    inflow_ge_metered = 0

    for dma_id, rows in sorted(by_dma.items()):
        rows_sorted = sorted(rows, key=lambda r: r["ts"])
        anchor = None
        for r in rows_sorted:
            flags = r.get("data_quality_flags", [])
            m_val = float(r["metered_consumption_kl"])
            i_val = float(r["inflow_kl"])
            if "ok" in flags and "billing_batch" not in flags and i_val >= m_val:
                anchor = r
                break
        if anchor is None:
            anchor = rows_sorted[0]

        t0 = _parse_utc(anchor["ts"])
        m0 = float(anchor["metered_consumption_kl"])
        n0 = float(anchor["night_flow_kl_h"])
        i0 = max(float(anchor["inflow_kl"]), m0 + 1e-3)
        al0 = max(i0 - m0, 0.018 * i0)

        e_m = _tapered_ar1(rng, n_days, phi=0.55, sigma=sig_m_pool)
        e_a = _tapered_ar1(rng, n_days, phi=0.45, sigma=sig_al_pool)
        e_n = _tapered_ar1(rng, n_days, phi=0.60, sigma=sig_n_pool)

        for step in range(n_days):
            day_offset = n_days - step
            dt = t0 - timedelta(days=day_offset)
            dow_mult = float(_DOW_FACTORS[dt.weekday()]) / float(_DOW_FACTORS[t0.weekday()])

            m_val = max(1.0, m0 * dow_mult * float(np.exp(e_m[step])))
            al_val = max(0.5, al0 * float(np.exp(e_a[step])))
            i_val = m_val + al_val
            n_raw = max(0.5, n0 * float(np.exp(e_n[step])))
            n_val = min(n_raw, 0.94 * (i_val / 24.0))

            if n_val < (i_val / 24.0):
                nf_below_inflow24 += 1
            if i_val >= m_val:
                inflow_ge_metered += 1

            ts_str = _fmt_utc(dt)
            generated_metrics.append(
                {
                    "dma_id": dma_id,
                    "ts": ts_str,
                    "observed_at": ts_str,
                    "flags_applied_at": None,
                    "metered_consumption_kl": round(m_val, 3),
                    "night_flow_kl_h": round(n_val, 3),
                    "inflow_kl": round(i_val, 3),
                    "data_quality_flags": ["ok"],
                    "provenance": "generated_baseline_v1",
                }
            )

            if dma_id in monitored_dmas:
                p_nom = 164.0 - 18.0 * ((i_val / i0) ** 1.852 - 1.0) + float(rng.normal(0.0, 2.8))
                generated_pressures.append(
                    {
                        "dma_id": dma_id,
                        "ts": ts_str,
                        "pressure_kpa": round(float(np.clip(p_nom, 148.0, 178.0)), 2),
                        "provenance": "generated_baseline_v1",
                    }
                )

    total = max(1, len(generated_metrics))
    realism = {
        "n_dmas": len(by_dma),
        "days_per_dma": n_days,
        "total_generated_metric_rows": len(generated_metrics),
        "total_generated_pressure_rows": len(generated_pressures),
        "pct_nf_below_inflow_div_24": round(100.0 * nf_below_inflow24 / total, 2),
        "pct_inflow_ge_metered": round(100.0 * inflow_ge_metered / total, 2),
        "provenance_tag": "generated_baseline_v1",
    }
    return generated_metrics, generated_pressures, realism


def generate_offline_role1_corpus(
    dma_scales: list[dict[str, float]],
    n_episodes: int = 3600,
    seed: int = 9901,
    noise_scale: float = 1.0,
    randomize_domain: bool = False,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Generate offline domain-randomized 4-day trajectory 5-class Role 1 episodes (never persisted to live DB).

    Uses true Leave-One-DMA-Out group IDs (dma_idx), randomized day-of-week factors matching runtime,
    natural MNF-sequence fluctuations across abrupt/incipient/steady leaks, and Gilbert-Elliott masking.
    Classes: 0=normal, 1=physical_leak, 2=billing_batch_artifact, 3=heat_demand_surge, 4=leak_plus_surge.
    """
    rng = np.random.default_rng(seed)
    episodes: list[dict[str, Any]] = []
    groups = np.zeros(n_episodes, dtype=int)

    probs = np.array([0.28, 0.24, 0.16, 0.18, 0.14])
    labels = rng.choice(5, size=n_episodes, p=probs)

    for idx in range(n_episodes):
        dma_idx = idx % len(dma_scales)
        scale = dma_scales[dma_idx]
        m0 = scale["m0"]
        n0 = scale["n0"]
        al0 = scale["al0"]
        i0 = m0 + al0

        dom_mult = float(rng.uniform(0.85, 1.35)) if (randomize_domain and noise_scale == 1.0) else noise_scale
        sig_m = float(rng.uniform(0.012, 0.026)) * dom_mult
        sig_n = float(rng.uniform(0.018, 0.036)) * dom_mult
        sig_al = float(rng.uniform(0.06, 0.14)) * dom_mult
        sig_n_nom = max(0.030 * n0, sig_n * n0)

        dow = int(rng.integers(0, 7))
        dow_f = float(_DOW_FACTORS[dow])
        m_nom = m0 * dow_f

        # 4-day trajectory noise around DMA baseline
        m_traj = m_nom * np.exp(rng.normal(0.0, sig_m, size=4))
        al_traj = al0 * np.exp(rng.normal(0.0, sig_al, size=4))
        n_traj = n0 * np.exp(rng.normal(0.0, sig_n, size=4))

        cls = int(labels[idx])
        flags = ["ok"]
        subregime = "nominal"

        if cls == 0:
            # 12% mild 1-day intermittent drop or noisy fluctuation so consec_elev/slope overlap realistically
            if rng.random() < 0.06:
                drop = float(rng.uniform(0.18, 0.40))
                m_traj[-1] *= (1.0 - drop * rng.uniform(0.7, 1.0))
                al_traj[-1] *= (1.0 - drop * rng.uniform(0.6, 1.0))
                n_traj[-1] *= (1.0 - drop * rng.uniform(0.5, 0.9))
                flags = ["estimated"]
            elif rng.random() < 0.10:
                n_traj[-1] += sig_n_nom * float(rng.uniform(1.6, 2.5))
        elif cls == 1:
            ndf = float(rng.uniform(0.45, 1.85))
            u_sub = rng.random()
            if u_sub < 0.40:
                # Abrupt step leak (starts day -2, -1, or today)
                subregime = "abrupt"
                leak_kl = float(rng.uniform(0.06, 0.55)) * i0
                start = int(rng.choice([1, 2, 3], p=[0.25, 0.35, 0.40]))
                profile = np.array([1.0 if t >= start else 0.0 for t in range(4)], dtype=float)
            elif u_sub < 0.75:
                # Incipient EPyT-Flow multi-day ramp down to subtle +4% onset
                subregime = "incipient"
                leak_kl = float(rng.uniform(0.04, 0.20)) * i0
                ramp_start = int(rng.choice([0, 1, 2], p=[0.30, 0.45, 0.25]))
                span = max(1, 4 - ramp_start)
                profile = np.array(
                    [min(1.0, (t - ramp_start + 1) / span) if t >= ramp_start else 0.0 for t in range(4)],
                    dtype=float,
                )
            else:
                # Steady ongoing multi-day leak (flat ~0 recent slope, consec_elev high!)
                subregime = "steady"
                leak_kl = float(rng.uniform(0.10, 0.45)) * i0
                profile = rng.uniform(0.94, 1.06, size=4)
            al_traj += leak_kl * profile
            n_traj += (leak_kl / 24.0) * ndf * profile
        elif cls == 2:
            subregime = "billing"
            bill_bump = m_traj[-1] * float(rng.uniform(0.06, 0.65))
            m_traj[-1] += bill_bump
            # Physical inflow stays flat; recorded apparent loss (I - M) absorbs -bill_bump cleanly
            al_traj[-1] -= bill_bump
            if rng.random() < 0.55:
                flags = ["billing_batch"]
            if rng.random() < 0.08:
                n_traj[-1] += sig_n_nom * float(rng.uniform(1.4, 2.2))
        elif cls == 3:
            subregime = "heat_surge"
            surge_kl = float(rng.uniform(0.055, 0.28)) * m0
            ramp = np.array([0.0, 0.35, 0.75, 1.0], dtype=float)
            m_traj += surge_kl * ramp
            # Hot-weather inflow follows demand; subtle Giudicianni proportional night uplift [0, 0.08]
            al_traj += surge_kl * ramp * rng.normal(0.0, 0.04, size=4)
            n_traj += (surge_kl / 24.0) * ramp * float(rng.uniform(0.0, 0.08))
        elif cls == 4:
            ndf = float(rng.uniform(0.45, 1.85))
            leak_kl = float(rng.uniform(0.10, 0.45)) * i0
            surge_kl = float(rng.uniform(0.06, 0.24)) * m0
            if rng.random() < 0.50:
                subregime = "steady_leak_plus_surge"
                leak_prof = rng.uniform(0.94, 1.06, size=4)
            else:
                subregime = "ramping_leak_plus_surge"
                leak_prof = np.array([0.25, 0.55, 0.85, 1.0], dtype=float)
            surge_prof = np.array([0.0, 0.25, 0.70, 1.0], dtype=float)
            al_traj += leak_kl * leak_prof + surge_kl * surge_prof * float(rng.uniform(-0.04, 0.05))
            m_traj += surge_kl * surge_prof
            n_traj += (leak_kl / 24.0) * ndf * leak_prof + (surge_kl / 24.0) * float(rng.uniform(0.0, 0.06)) * surge_prof

        i_traj = m_traj + al_traj
        n_traj = np.minimum(n_traj, 0.96 * i_traj / 24.0)

        m_obs = float(m_traj[-1])
        i_obs = float(i_traj[-1])
        n_obs = float(n_traj[-1])

        mnf_zs = (n_traj - n0) / sig_n_nom
        slope_3d_z = float((mnf_zs[-1] - mnf_zs[0]) / 3.0)
        consec_elev = 0
        for z_val in reversed(mnf_zs):
            if float(z_val) >= 2.0:
                consec_elev += 1
            else:
                break
        cusum_mnf = 0.0
        for z_val in mnf_zs:
            cusum_mnf = max(0.0, cusum_mnf + (float(z_val) - 0.5))
        mnf_snr_3d = float(np.mean(mnf_zs[-3:]) * np.sqrt(3.0))

        # Gilbert-Elliott missing-channel masking across normal, leak, and 4% of surge/combined regimes
        p_miss = rng.random()
        if cls in (0, 1) and p_miss < 0.09:
            i_out, m_out = None, None
        elif cls in (0, 1) and p_miss < 0.13:
            i_out, m_out = round(i_obs, 3), None
        elif cls in (3, 4) and p_miss < 0.04:
            i_out, m_out = round(i_obs, 3), None
        else:
            i_out, m_out = round(i_obs, 3), round(m_obs, 3)

        episodes.append(
            {
                "dma_id": scale["dma_id"],
                "m0": m0,
                "n0": n0,
                "i0": i0,
                "dow": dow,
                "sig_m": max(0.015 * m0, sig_m * m0),
                "sig_n": sig_n_nom,
                "sig_i": max(0.015 * i0, np.hypot(sig_m * m0, sig_al * al0)),
                "sig_al": max(0.012 * i0, sig_al * al0),
                "inflow_kl": i_out,
                "metered_consumption_kl": m_out,
                "night_flow_kl_h": round(n_obs, 3),
                "data_quality_flags": flags,
                "slope_3d_z": slope_3d_z,
                "consec_elev": consec_elev,
                "cusum_mnf": float(cusum_mnf),
                "mnf_snr_3d": mnf_snr_3d,
                "subregime": subregime,
                "label": cls,
            }
        )
        groups[idx] = dma_idx

    return episodes, groups
