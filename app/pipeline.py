"""End-to-end intelligence pipeline orchestrator with single-flight caching & ablation support."""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime, timezone
from typing import Any

from app.config import Settings, get_settings
from app.db import Database
from app.ingest import ingest_holdout_sample, ingest_invalid_sample, load_baseline, replay_scenario
from app.intelligence.explanations import build_dma_explanation
from app.intelligence.fusion_policy import calibrate_mondrian_conformal, fuse_dma_signals
from app.intelligence.role1_temporal import Role1TemporalEngine, fit_dma_unsupervised_baseline
from app.intelligence.role2_hydraulic import Role2HydraulicEngine
from app.intelligence.role3_citizen_nlp import Role3CitizenNLPEngine, aggregate_dma_citizen_signals
from app.intelligence.role4_dispatch import (
    compute_economics_and_evpi,
    rank_dmas_with_bootstrap,
    solve_crew_dispatch_milp,
)
from app.observability import obs
from app.resilience import ResilienceController
from app.schemas_validator import SchemaRegistry


def _parse_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)


class AquaSentinelPipeline:
    """Coordinates ingest, Roles 1-4, fusion policy, MILP crew dispatch, and single-flight caching."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db = Database(self.settings.db_path)
        self.schemas = SchemaRegistry(self.settings.data_pack_dir / "schemas")
        self.role1 = Role1TemporalEngine(self.settings.artifact_dir)
        self.role2 = Role2HydraulicEngine(self.settings.artifact_dir)
        self.role3 = Role3CitizenNLPEngine(self.settings.artifact_dir, self.settings.pii_hmac_key)
        self.resilience = ResilienceController()

        self._lock = threading.RLock()
        self._dma_baselines: dict[str, dict[str, Any]] = {}
        self._conformal_q_map: dict[int, float] = {}
        self._cache_key: tuple[Any, ...] | None = None
        self._cached_queue: dict[str, Any] | None = None
        self._cached_schedule: dict[str, Any] | None = None
        self._map_cache_key: tuple[Any, ...] | None = None
        self._cached_map: dict[str, Any] | None = None

    def initialize(self, force_reload: bool = False) -> dict[str, Any]:
        """Ensure DB is seeded with Data_Pack baseline and all ML/conformal models are loaded."""
        with self.db.session() as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM dma_master").fetchone()[0])

        # Older baseline loads stamped event sensors with the replay clock.
        # Scenario C supplies authoritative heartbeats and must retain its timestamps.
        if cnt and not force_reload and "C" not in self.db.get_state("active_scenarios", []):
            samples = self.settings.data_pack_dir / "samples" / "pressure_events.csv"
            with samples.open(encoding="utf-8-sig", newline="") as source, self.db.session() as conn:
                for event in csv.DictReader(source):
                    contact = event.get("ts_end") or event["ts_start"]
                    conn.execute("""
                        UPDATE pressure_feed_status SET last_live_at = ?, updated_at = ?
                        WHERE sensor_id = ? AND last_live_at = ? AND updated_at = ?
                    """, (contact, contact, event["sensor_id"], self.settings.default_now_utc,
                          self.settings.default_now_utc))
        if cnt == 0 or force_reload:
            res = load_baseline(self.db, self.schemas, self.role3, self.settings)
        else:
            self.role3.ensure_trained()
            with self.db.session() as conn:
                gaz_rows = [
                    {
                        "landmark_id": r["landmark_id"],
                        "landmark": r["landmark"],
                        "aliases": json.loads(r["aliases_json"]),
                        "dma_id": r["dma_id"],
                        "lat": r["lat"],
                        "lon": r["lon"],
                    }
                    for r in conn.execute("SELECT * FROM landmark_gazetteer").fetchall()
                ]
            self.role3.load_gazetteer(gaz_rows)
            res = {"status": "ok", "reused_existing_db": True}

        self._fit_baselines_and_models()
        self.invalidate_cache()
        self.get_queue_and_schedule()
        return res

    def _fit_baselines_and_models(self) -> None:
        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT dma_id, ts, observed_at, flags_applied_at, metered_consumption_kl,
                       night_flow_kl_h, inflow_kl, data_quality_flags_json, provenance
                FROM dma_metrics
                WHERE provenance = 'generated_baseline_v1'
                ORDER BY dma_id, ts
                """
            ).fetchall()

        by_dma: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            d["data_quality_flags"] = json.loads(d["data_quality_flags_json"])
            by_dma.setdefault(d["dma_id"], []).append(d)

        self._dma_baselines = {dma_id: fit_dma_unsupervised_baseline(d_rows) for dma_id, d_rows in by_dma.items()}
        self.role1.ensure_trained(self._dma_baselines)
        self.role2.ensure_trained()
        self.role3.ensure_trained()
        oof_pool = None
        if self.role1.last_lodo_summary is not None:
            oof_pool = (
                self.role1.last_lodo_summary["oof_probs"],
                self.role1.last_lodo_summary["oof_y"],
            )
        conf_bundle = calibrate_mondrian_conformal(self.settings.artifact_dir, oof_flow_pool=oof_pool)
        self._conformal_q_map = {str(k): float(v) for k, v in conf_bundle["q_hat_by_stratum"].items()}

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache_key = None
            self._map_cache_key = None

    def get_queue_and_schedule(self, ablate_role: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return full ranked 8-DMA queue + MILP crew schedule (single-flight revision cache)."""
        fault_stat = self.resilience.status()
        if fault_stat["faults"]["db_readonly_snapshot"] and ablate_role is None:
            cq = self.resilience.get_cached_queue()
            cs = self.resilience.get_cached_schedule()
            if cq is not None and cs is not None:
                return cq, cs

        rev = int(self.db.get_state("state_revision", 1))
        key = (rev, tuple(fault_stat["active_faults"]), ablate_role or "")
        with self._lock:
            if self._cache_key == key and self._cached_queue is not None and self._cached_schedule is not None:
                return self._cached_queue, self._cached_schedule

            queue_payload, sched_payload = self._compute_live(ablate_role=ablate_role)
            if ablate_role is None and not fault_stat["faults"]["db_readonly_snapshot"]:
                self.resilience.save_snapshots(queue_payload, sched_payload)
            self._cache_key = key
            self._cached_queue = queue_payload
            self._cached_schedule = sched_payload
            return queue_payload, sched_payload

    def _compute_live(self, ablate_role: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        faults = self.resilience.faults
        fallback_mode = bool(faults.model_service_down)
        role3_enabled = bool((not faults.role3_nlp_down) and ablate_role != "role3")

        now_str = str(self.db.get_state("sim_now_utc", self.settings.default_now_utc))
        now_utc = _parse_utc(now_str)
        global_ingest_status = str(self.db.get_state("global_ingest_status", "ok"))
        active_scenarios = list(self.db.get_state("active_scenarios", []))

        with self.db.session() as conn:
            dmas = [dict(r) for r in conn.execute("SELECT * FROM dma_master ORDER BY dma_id").fetchall()]
            metric_rows = [
                {**dict(r), "data_quality_flags": json.loads(r["data_quality_flags_json"])}
                for r in conn.execute("SELECT * FROM dma_metrics ORDER BY ts ASC, id ASC").fetchall()
            ]
            p_base_rows = [dict(r) for r in conn.execute("SELECT * FROM pressure_baseline ORDER BY ts ASC").fetchall()]
            pe_rows = [dict(r) for r in conn.execute("SELECT * FROM pressure_events ORDER BY ts_start ASC").fetchall()]
            feed_rows = [dict(r) for r in conn.execute("SELECT * FROM pressure_feed_status").fetchall()]
            wo_rows = [dict(r) for r in conn.execute("SELECT * FROM work_orders ORDER BY opened_at ASC").fetchall()]
            site_rows = [dict(r) for r in conn.execute("SELECT * FROM critical_sites ORDER BY site_id ASC").fetchall()]
            crew_rows = [dict(r) for r in conn.execute("SELECT * FROM crews ORDER BY crew_id ASC").fetchall()]
            rep_rows = [
                {
                    **dict(r),
                    "candidate_dmas": json.loads(r["candidate_dmas_json"]),
                    "nlp_labels": json.loads(r["nlp_labels_json"]),
                }
                for r in conn.execute("SELECT * FROM citizen_reports ORDER BY ts ASC").fetchall()
            ]

        dma_lookup = {d["dma_id"]: d for d in dmas}
        metrics_by_dma: dict[str, list[dict[str, Any]]] = {}
        for m in metric_rows:
            metrics_by_dma.setdefault(m["dma_id"], []).append(m)
        pb_by_dma: dict[str, list[dict[str, Any]]] = {}
        for pb in p_base_rows:
            pb_by_dma.setdefault(pb["dma_id"], []).append(pb)
        pe_by_dma: dict[str, list[dict[str, Any]]] = {}
        for pe in pe_rows:
            pe_by_dma.setdefault(pe["dma_id"], []).append(pe)
        feed_by_dma = {f["dma_id"]: f for f in feed_rows}
        wo_by_dma: dict[str, list[dict[str, Any]]] = {}
        repaired_cutoff_by_dma: dict[str, str] = {}
        for w in wo_rows:
            wo_by_dma.setdefault(w["dma_id"], []).append(w)
            if w["status"] == "closed" and w.get("resolution_code") == "leak_repaired" and w.get("closed_at"):
                prev_cut = repaired_cutoff_by_dma.get(w["dma_id"])
                if prev_cut is None or w["closed_at"] > prev_cut:
                    repaired_cutoff_by_dma[w["dma_id"]] = w["closed_at"]
        sites_by_dma: dict[str, list[dict[str, Any]]] = {}
        for s in site_rows:
            sites_by_dma.setdefault(s["dma_id"], []).append(s)

        ambiguous_reports = [r for r in rep_rows if r["geocode_status"] == "ambiguous_review"]
        ambiguous_candidates = {d for r in ambiguous_reports for d in r.get("candidate_dmas", [])}

        bundles: list[dict[str, Any]] = []
        degraded_count = 0

        for d in dmas:
            did = d["dma_id"]
            if did not in self._dma_baselines:
                continue

            if ablate_role == "role1":
                latest_m = metrics_by_dma[did][-1]
                r1 = {
                    "p_physical_leak": 0.05,
                    "p_billing_artifact": 0.05,
                    "p_heat_surge": 0.05,
                    "p_leak_plus_surge": 0.0,
                    "p_normal": 0.85,
                    "p_leak_family": 0.05,
                    "top_pattern": "normal",
                    "mnf_zscore": 0.0,
                    "mnf_kl_h": float(latest_m["night_flow_kl_h"]),
                    "baseline_mnf_kl_h": self._dma_baselines[did]["n0"],
                    "inflow_kl": latest_m.get("inflow_kl"),
                    "baseline_inflow_kl": self._dma_baselines[did]["i0"],
                    "metered_consumption_kl": latest_m.get("metered_consumption_kl"),
                    "baseline_metered_kl": self._dma_baselines[did]["m0"],
                    "nrw_m3_hr": 0.0,
                    "estimated_loss_m3_day": 0.0,
                    "loss_band_kl_day": [0.0, 0.0],
                    "estimated_surge_m3_day": 0.0,
                    "estimated_ndf": None,
                    "supply_residual_m3_day": 0.0,
                    "if_anomaly_score": 0.0,
                    "mnf_slope_3d_z": 0.0,
                    "consec_mnf_elev": 0,
                    "nnls_rho": 0.0,
                    "ensemble_eci": 0.0,
                    "mu_flow_predicates": {"G1_existence": False, "G3_margin": False, "G4_alternatives": True, "G5_residual": True, "no_physics_billing_violation": True},
                    "intermittent_supply_flag": False,
                    "physics_billing_violation": False,
                    "m_channels": 3,
                    "data_quality_flags": latest_m["data_quality_flags"],
                    "observed_at": latest_m["observed_at"],
                    "flags_applied_at": latest_m.get("flags_applied_at"),
                    "flow_age_h": 0.0,
                    "degraded_telemetry": False,
                    "top_feature_drivers": [],
                }
            else:
                r1 = self.role1.predict_dma(
                    metrics_by_dma[did],
                    self._dma_baselines[did],
                    now_utc,
                    fallback_mode=fallback_mode,
                )

            if ablate_role == "role2":
                r2 = {
                    "dma_id": did,
                    "hydraulic_stress_score": 0.0,
                    "wo_asset_risk_score": 0.0,
                    "role2_combined_risk": 0.0,
                    "pressure_kpa": None,
                    "expected_pressure_kpa": 164.0,
                    "pressure_drop_kpa": None,
                    "pressure_cusum": None,
                    "event_severity_decayed": 0.0,
                    "amsi_stress_index": 0.0,
                    "sensor_id": None,
                    "feed_status": "unmonitored",
                    "last_live_at": None,
                    "pressure_age_h": None,
                    "hydraulic_reliability": 0.0,
                    "open_wo_ids": [],
                    "open_hydraulic_wo_count": 0,
                    "max_wo_age_days": 0.0,
                    "min_sla_hours_remaining": None,
                    "unassigned_wo_flag": False,
                    "illegal_review_flag": False,
                    "illegal_review_notice": None,
                    "pressure_event_ids": [],
                }
            else:
                r2 = self.role2.evaluate_dma(
                    d,
                    pb_by_dma.get(did, []),
                    pe_by_dma.get(did, []),
                    feed_by_dma.get(did),
                    wo_by_dma.get(did, []),
                    r1,
                    now_utc,
                    fallback_mode=fallback_mode,
                )

            if role3_enabled:
                r3 = aggregate_dma_citizen_signals(
                    rep_rows,
                    did,
                    now_utc,
                    window_hours=72.0,
                    resolved_before_ts=repaired_cutoff_by_dma.get(did),
                )
            else:
                r3 = {
                    "raw_report_count": 0,
                    "unique_clusters": 0,
                    "duplication_ratio": 0.0,
                    "witness_diversity_exp_h": 0.0,
                    "channel_diversity": 0,
                    "n_eff_weighted": 0.0,
                    "e_citizen_leak": 0.0,
                    "viral_burst_flag": False,
                    "negation_retained_count": 0,
                    "negation_traces": [],
                    "report_ids": [],
                    "clusters": [],
                    "service_status": "disabled",
                }

            fus = fuse_dma_signals(
                dma_id=did,
                role1=r1,
                role2=r2,
                role3=r3,
                ambiguous_reports_present=(did in ambiguous_candidates),
                role3_enabled=role3_enabled,
                force_low_confidence=bool(faults.force_low_confidence),
                fallback_mode=fallback_mode,
                conformal_q_map=self._conformal_q_map,
            )
            if fus["degraded_mode"]:
                degraded_count += 1

            dma_sites = sites_by_dma.get(did, [])
            if ablate_role == "role4":
                econ = {
                    "nrw_cost_bdt_day": 0.0,
                    "nrw_cost_usd_day": 0.0,
                    "avoidable_7d_value_bdt": 0.0,
                    "avoidable_horizon_value_bdt": 0.0,
                    "evpi_bdt": 0.0,
                    "vov_bdt": 0.0,
                    "roi_ver": 0.0,
                    "excavation_emv_bdt": 0.0,
                    "critical_sites": [],
                }
            else:
                econ = compute_economics_and_evpi(
                    est_loss_kl_day=r1["estimated_loss_m3_day"],
                    pi_leak=fus["pi_leak"],
                    n_eff_weighted=r3["n_eff_weighted"],
                    action_tier=fus["action_tier"],
                    critical_sites=dma_sites,
                    min_sla_hours=r2["min_sla_hours_remaining"],
                )

            bundles.append(
                {
                    "dma_id": did,
                    "name": d["name"],
                    "zone_code": d["zone_code"],
                    "role1": r1,
                    "role2": r2,
                    "role3": r3,
                    "fusion": fus,
                    "role4": econ,
                }
            )

        if ablate_role == "role4":
            ranked = sorted(bundles, key=lambda b: (-b["fusion"]["pi_leak"], b["dma_id"]))
            for idx, b in enumerate(ranked, start=1):
                b["rank"] = idx
                b["priority_score"] = round(float(b["fusion"]["pi_leak"]), 4)
                b["p_rank_1"] = 1.0 if idx == 1 else 0.0
                b["p_top_3"] = 1.0 if idx <= 3 else 0.0
                b["role4"]["factor_contributions"] = {"z_leak_prob": b["priority_score"]}
                b["role4"]["additive_delta_check"] = 0.0
                b["role4"]["weights_used"] = {"z_leak_prob": 1.0}
        else:
            ranked = rank_dmas_with_bootstrap(bundles, n_boot=2000, seed=2026, fallback_mode=fallback_mode)

        schedule = solve_crew_dispatch_milp(
            ranked,
            crew_rows,
            dma_lookup,
            now_utc,
            work_orders_by_dma=wo_by_dma,
        )
        assigned_map: dict[str, dict[str, Any]] = {}
        for item in schedule["immediate_night_shift"] + schedule["next_shift_handoff"]:
            assigned_map[item["dma_id"]] = item

        for b in ranked:
            did = b["dma_id"]
            b["assigned_crew"] = assigned_map.get(did)
            b["explanation"] = build_dma_explanation(b, wo_by_dma.get(did, []), assigned_crew=assigned_map.get(did))

        obs.set_gauge("aquasentinel_degraded_dmas", float(degraded_count))
        obs.set_gauge("aquasentinel_open_work_orders", float(sum(1 for w in wo_rows if w["status"] != "closed")))
        obs.inc("aquasentinel_fusion_decisions_total", len(ranked))

        queue_payload = {
            "policy_version": self.settings.policy_version,
            "model_version": self.settings.model_version,
            "global_ingest_status": global_ingest_status,
            "active_scenarios": active_scenarios,
            "sim_now_utc": now_str,
            "fallback_mode": fallback_mode,
            "role3_enabled": role3_enabled,
            "served_from_cached_snapshot": False,
            "resilience_banners": self.resilience.status()["banners"],
            "ambiguous_reports_count": len(ambiguous_reports),
            "items": ranked,
        }
        return queue_payload, schedule

    def compute_whatif(self, dma_id: str, force_live_feeds: bool = True) -> dict[str, Any]:
        """Run instant What-If counterfactual for a single DMA."""
        q, _ = self.get_queue_and_schedule()
        match = next((item for item in q["items"] if item["dma_id"] == dma_id), None)
        if match is None:
            raise KeyError(f"DMA {dma_id} not found")
        if not force_live_feeds:
            return {"dma_id": dma_id, "current": match["fusion"], "whatif_live": match["fusion"]}

        from app.intelligence.fusion_policy import _eval_core_fusion

        live_res = _eval_core_fusion(
            dma_id=dma_id,
            role1=match["role1"],
            role2=match["role2"],
            role3=match["role3"],
            ambiguous_reports_present=False,
            conformal_q_map=self._conformal_q_map,
            force_live=True,
            role3_enabled=True,
            force_low_confidence=False,
            fallback_mode=False,
        )
        return {
            "dma_id": dma_id,
            "current": {
                "confidence": match["fusion"]["confidence"],
                "confidence_band": match["fusion"]["confidence_band"],
                "action_tier": match["fusion"]["action_tier"],
                "act_allowed": match["fusion"]["act_allowed"],
                "mu_predicates": match["fusion"]["mu_predicates"],
            },
            "whatif_live": {
                "confidence": live_res["confidence"],
                "confidence_band": live_res["confidence_band"],
                "action_tier": live_res["action_tier"],
                "act_allowed": live_res["act_allowed"],
                "mu_predicates": live_res["mu_predicates"],
                "delta_confidence": round(live_res["confidence"] - match["fusion"]["confidence"], 4),
            },
        }

    def get_dma_history(self, dma_id: str) -> dict[str, Any]:
        with self.db.session() as conn:
            dma = conn.execute("SELECT * FROM dma_master WHERE dma_id = ?", (dma_id,)).fetchone()
            if dma is None:
                raise KeyError(f"DMA {dma_id} not found")
            rows = conn.execute(
                """
                SELECT ts, observed_at, flags_applied_at, metered_consumption_kl, night_flow_kl_h,
                       inflow_kl, data_quality_flags_json, provenance
                FROM dma_metrics
                WHERE dma_id = ?
                ORDER BY ts ASC, id ASC
                """,
                (dma_id,),
            ).fetchall()
        history = [
            {**dict(r), "data_quality_flags": json.loads(r["data_quality_flags_json"])}
            for r in rows
        ]
        for h in history:
            h.pop("data_quality_flags_json", None)
        return {"dma": dict(dma), "baseline_stats": {k: v for k, v in self._dma_baselines[dma_id].items() if k in {"m0", "i0", "n0", "al0"}}, "history": history}

    def get_map_payload(self) -> dict[str, Any]:
        fault_stat = self.resilience.status()
        rev = int(self.db.get_state("state_revision", 1))
        map_key = (rev, tuple(fault_stat["active_faults"]))
        with self._lock:
            if self._map_cache_key == map_key and self._cached_map is not None:
                return self._cached_map

        queue, _ = self.get_queue_and_schedule()
        rank_by_dma = {item["dma_id"]: item for item in queue["items"]}
        with self.db.session() as conn:
            dmas = [dict(r) for r in conn.execute("SELECT * FROM dma_master ORDER BY dma_id").fetchall()]
            boundaries = [
                json.loads(r["geojson_json"])
                for r in conn.execute("SELECT geojson_json FROM dma_boundaries").fetchall()
            ]
            sites = [dict(r) for r in conn.execute("SELECT * FROM critical_sites ORDER BY site_id").fetchall()]
            crews = [dict(r) for r in conn.execute("SELECT * FROM crews ORDER BY crew_id").fetchall()]
        for d in dmas:
            item = rank_by_dma.get(d["dma_id"], {})
            d["rank"] = item.get("rank")
            d["action_tier"] = item.get("fusion", {}).get("action_tier")
            d["degraded_mode"] = item.get("fusion", {}).get("degraded_mode", False)
            d["confidence"] = item.get("fusion", {}).get("confidence")
            d["est_loss_m3_day"] = item.get("role1", {}).get("estimated_loss_m3_day", 0.0)
        payload = {
            "geojson": {"type": "FeatureCollection", "features": boundaries},
            "dmas": dmas,
            "critical_sites": sites,
            "crews": crews,
        }
        with self._lock:
            self._map_cache_key = map_key
            self._cached_map = payload
        return payload

    def run_scenario(self, scenario: str, reset_first: bool = False) -> dict[str, Any]:
        res = replay_scenario(self.db, self.schemas, self.role3, self.settings, scenario, reset_first=reset_first)
        self.invalidate_cache()
        return res

    def reset_baseline(self) -> dict[str, Any]:
        res = load_baseline(self.db, self.schemas, self.role3, self.settings)
        self._fit_baselines_and_models()
        self.invalidate_cache()
        return res

    def run_invalid_ingest_test(self) -> dict[str, Any]:
        return ingest_invalid_sample(self.db, self.schemas, self.role3, self.settings)

    def run_holdout_ingest_test(self) -> dict[str, Any]:
        res = ingest_holdout_sample(self.db, self.schemas, self.role3, self.settings)
        self.invalidate_cache()
        return res

    def list_rejections(self) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM ingest_rejections ORDER BY id DESC").fetchall()]

    def list_ambiguous_reports(self) -> list[dict[str, Any]]:
        with self.db.session() as conn:
            rows = conn.execute(
                "SELECT * FROM citizen_reports WHERE geocode_status = 'ambiguous_review' OR nlp_uncertainty >= 0.45 ORDER BY ts DESC"
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["candidate_dmas"] = json.loads(d.pop("candidate_dmas_json"))
                d["nlp_labels"] = json.loads(d.pop("nlp_labels_json"))
                out.append(d)
            return out

    def get_validation_summary(self) -> dict[str, Any]:
        """Return cached multi-role validation report or live Mondrian calibration + ablation summary."""
        summary_path = self.settings.artifact_dir / "validation_summary_v1.json"
        if not summary_path.exists():
            # Compose keeps generated artifacts in a volume and ships the reviewed report with the data pack.
            summary_path = self.settings.data_pack_dir.parent / "artifacts" / "validation_summary_v1.json"
        if summary_path.is_file():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        from app.intelligence.fusion_policy import evaluate_conformal_coverage

        return {
            "policy_version": self.settings.policy_version,
            "model_version": self.settings.model_version,
            "conformal_calibration": evaluate_conformal_coverage(self._conformal_q_map, n_eval_per_stratum=200),
            "note": "Run scripts/eval_validation.py to populate full multi-role benchmark artifact.",
        }
