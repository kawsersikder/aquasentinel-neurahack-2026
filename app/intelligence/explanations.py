"""Evidence-locked 8-field decision explanations + Bangla/English grounded alerts (PDF Sec. 8)."""

from __future__ import annotations

from typing import Any

from app.guardrails import assert_safe_language, format_wo_type_label


def build_dma_explanation(
    bundle: dict[str, Any],
    work_orders: list[dict[str, Any]],
    assigned_crew: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct all 8 mandatory explanation fields strictly bound to computed DB/model metrics."""
    dma_id = bundle["dma_id"]
    name = bundle["name"]
    r1 = bundle["role1"]
    r2 = bundle["role2"]
    r3 = bundle["role3"]
    fus = bundle["fusion"]
    r4 = bundle["role4"]

    evidence_refs: list[str] = []
    if r2.get("sensor_id"):
        evidence_refs.append(str(r2["sensor_id"]))
    evidence_refs.extend(str(e) for e in r2.get("pressure_event_ids", []))
    evidence_refs.extend(str(w["wo_id"]) for w in work_orders)
    evidence_refs.extend(str(r) for r in r3.get("report_ids", [])[:5])
    evidence_refs.extend(str(s["site_id"]) for s in r4.get("critical_sites", []))
    if assigned_crew:
        evidence_refs.append(str(assigned_crew["crew_id"]))

    top_pat = r1["top_pattern"]
    if top_pat == "leak_plus_surge":
        pattern_label = "Combined Heat Demand Surge + Physical Leak Onset"
    elif top_pat == "physical_leak":
        pattern_label = "Suspected Physical Leak (Night-Flow & Balance Uplift)"
    elif top_pat == "billing_batch_artifact":
        pattern_label = "Billing-Batch Accounting Artifact (Not a Physical Leak)"
    elif top_pat == "heat_demand_surge":
        pattern_label = "Heat Demand Surge (Co-Moving Supply & Consumption)"
    elif r3["raw_report_count"] > 0 and fus["c_flow_citizen"] >= 0.15:
        pattern_label = "Citizen Outage Report Cluster vs. Flat SCADA Telemetry"
    else:
        pattern_label = "Normal Operating Regime"

    if r3["raw_report_count"] > 0 and "Citizen" not in pattern_label:
        pattern_label += f" + Citizen Reports ({r3['unique_clusters']} cluster(s))"

    inflow_str = f"{r1['inflow_kl']:.1f}" if r1["inflow_kl"] is not None else "N/A"
    metered_str = f"{r1['metered_consumption_kl']:.1f}" if r1["metered_consumption_kl"] is not None else "N/A"
    wo_summary = (
        "; ".join(f"{w['wo_id']} ({w['status']}, {format_wo_type_label(w['type'])})" for w in work_orders)
        if work_orders
        else "No active work orders"
    )
    quantified = (
        f"MNF {r1['mnf_kl_h']:.1f} vs {r1['baseline_mnf_kl_h']:.1f} kL/h baseline (z={r1['mnf_zscore']:+.2f}); "
        f"Inflow {inflow_str} vs {r1['baseline_inflow_kl']:.1f} kL/d; "
        f"Metered {metered_str} vs {r1['baseline_metered_kl']:.1f} kL/d; "
        f"Reports: {r3['raw_report_count']} raw -> {r3['unique_clusters']} cluster(s) "
        f"(n_eff_w={r3['n_eff_weighted']:.2f}, exp(H)={r3['witness_diversity_exp_h']:.2f}); "
        f"Work orders: {wo_summary}."
    )
    if top_pat == "leak_plus_surge":
        quantified += (
            f" Decomposed loss={r1['estimated_loss_m3_day']:.1f} kL/d + "
            f"demand surge={r1['estimated_surge_m3_day']:.1f} kL/d."
        )

    site_names = ", ".join(f"{s['name']} ({s['site_type']})" for s in r4["critical_sites"]) or "None mapped in DMA"
    lo_b, hi_b = r1["loss_band_kl_day"]
    impact = (
        f"Estimated NRW loss {r1['estimated_loss_m3_day']:.1f} kL/day (band {lo_b:.1f}-{hi_b:.1f} kL/day; "
        f"BDT {r4['nrw_cost_bdt_day']:,.0f}/day / ${r4['nrw_cost_usd_day']:.2f}/day); "
        f"Verification EVPI BDT {r4['evpi_bdt']:,.0f} (Net VoV BDT {r4['vov_bdt']:,.0f}); "
        f"Critical sites: {site_names}."
    )

    tier = fus["action_tier"]
    crew_hint = f"{assigned_crew['crew_id']} ({assigned_crew['crew_name']})" if assigned_crew else "Next available crew"
    if tier == "DISPATCH_REPAIR":
        next_step = f"Dispatch {crew_hint} for acoustic pinpoint & repair confirmation (human-approved)."
    elif tier == "VERIFICATION_FIRST":
        if r3["raw_report_count"] >= 3 and fus["c_flow_citizen"] >= 0.15:
            next_step = (
                f"Verification-first: send {crew_hint} for localized acoustic/pressure check — "
                f"do NOT excavate without field confirmation."
            )
        elif fus["degraded_mode"]:
            next_step = (
                f"Verification-first: assign {crew_hint} for acoustic survey & live pressure gauge check "
                f"while degraded feeds recover."
            )
        else:
            next_step = (
                f"Verification-first: assign {crew_hint} for acoustic survey & sub-zone check "
                f"to confirm multi-cause leak profile before excavation."
            )
    elif top_pat == "billing_batch_artifact":
        next_step = "Suppress physical leak dispatch; schedule meter/billing audit review (no auto-billing change)."
    elif tier == "HUMAN_REVIEW_REQUIRED":
        next_step = "Route to control-room analyst for manual telemetry & location verification (no auto-dispatch)."
    else:
        next_step = "Continue routine baseline monitoring; no immediate field dispatch required."

    caveats = (
        f"Flow observed_at={r1['observed_at']} (flags={','.join(r1['data_quality_flags']) or 'none'}"
        + (f"; overlay flags_applied_at={r1['flags_applied_at']}" if r1.get("flags_applied_at") else "")
        + f"); Pressure sensor={r2.get('sensor_id') or 'none'} status={r2['feed_status']}"
        + (f" last_live_at={r2['last_live_at']} (age={r2['pressure_age_h']}h)" if r2.get("last_live_at") else "")
        + f"; Diagnostic confidence={fus['confidence']:.2f} ({fus['confidence_band']})"
        + (f" [CAPPED <=0.59 due to degraded telemetry; if live -> {fus['counterfactual_if_live']['confidence']:.2f}]" if fus.get("counterfactual_if_live") else "")
        + "."
    )

    disagree = (
        "; ".join(fus["disagreements"])
        if fus["disagreements"]
        else "No cross-modal disagreement (active feeds agree within directional JSD bounds)."
    )

    sorted_pi = sorted(fus["pi_probs"].items(), key=lambda kv: kv[1], reverse=True)
    alt_str = ", ".join(f"{k}: {v:.2f}" for k, v in sorted_pi)
    alternatives = f"Posterior across hypotheses -> {alt_str}. Conformal set (alpha=0.10): {fus['conformal_set']}."

    human_decisions = (
        "Control room & field lead must authorize dispatch, verify localized street isolation before excavation, "
        "resolve any ambiguous location hints, and review billing/meter audits (system never controls valves or billing)."
    )

    alert_en = (
        f"[{dma_id} · {name}] Pattern: {pattern_label}. "
        f"Est. loss {r1['estimated_loss_m3_day']:.1f} kL/day (MNF z={r1['mnf_zscore']:+.2f}); "
        f"Action: {tier} (Conf {fus['confidence']:.2f}). Next step: {next_step}"
    )

    if top_pat == "billing_batch_artifact":
        bn_step = "সন্দেহজনক লিক নয় (বিলিং ব্যাচ অসঙ্গতি) — মিটার/বিলিং অডিট পর্যালোচনা; কোনো খনন বা অটো-বিল পরিবর্তন নয়।"
    elif tier in {"DISPATCH_REPAIR", "VERIFICATION_FIRST"}:
        bn_step = f"{crew_hint} দ্বারা মাঠ পর্যায়ে অ্যাকোস্টিক যাচাই (অপারেটর অনুমোদন সাপেক্ষ)।"
    elif tier == "HUMAN_REVIEW_REQUIRED":
        bn_step = "কন্ট্রোল-রুম অ্যানালিস্ট দ্বারা ম্যানুয়াল পর্যালোচনা প্রয়োজন (অটো-ডিসপ্যাচ বন্ধ)।"
    else:
        bn_step = "স্বাভাবিক পর্যবেক্ষণ চালু রাখুন; তাৎক্ষণিক ডিসপ্যাচের প্রয়োজন নেই।"

    alert_bn = (
        f"[{dma_id} · {name}] সতর্কতা (যন্ত্র-সহায়তা, চূড়ান্ত সিদ্ধান্ত অপারেটরের): {pattern_label}। "
        f"নাইট ফ্লো {r1['mnf_kl_h']:.1f} kL/h (বেসলাইন {r1['baseline_mnf_kl_h']:.1f}), "
        f"সম্ভাব্য ক্ষতি {r1['estimated_loss_m3_day']:.1f} kL/দিন (BDT {r4['nrw_cost_bdt_day']:,.0f}/দিন)। "
        f"নাগরিক রিপোর্ট: {r3['raw_report_count']}টি ({r3['unique_clusters']} ক্লাস্টার)। "
        f"কনফিডেন্স: {fus['confidence']:.2f} — পরবর্তী ধাপ: {bn_step}"
    )

    out = {
        "detected_pattern": pattern_label,
        "quantified_evidence": quantified,
        "impact_and_critical_sites": impact,
        "safe_next_step": next_step,
        "caveats_and_freshness": caveats,
        "signal_disagreements": disagree,
        "alternatives_considered": alternatives,
        "human_decisions_required": human_decisions,
        "evidence_refs": sorted(set(evidence_refs)),
        "alert_en": alert_en,
        "alert_bn": alert_bn,
    }
    assert_safe_language(out)
    return out
