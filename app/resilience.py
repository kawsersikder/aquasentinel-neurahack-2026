"""Live fault-injection & resilience controller with cached read-only snapshot support."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any

from app.observability import obs


@dataclass
class FaultState:
    model_service_down: bool = False
    role3_nlp_down: bool = False
    db_readonly_snapshot: bool = False
    force_low_confidence: bool = False

    def active_list(self) -> list[str]:
        return [k for k, v in asdict(self).items() if v]


class ResilienceController:
    """Manages simulated resilience faults and last-known-good cached snapshots."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.faults = FaultState()
        self.cached_queue_snapshot: dict[str, Any] | None = None
        self.cached_schedule_snapshot: dict[str, Any] | None = None

    def update_faults(self, **kwargs: bool) -> dict[str, Any]:
        with self._lock:
            for k, val in kwargs.items():
                if hasattr(self.faults, k) and val is not None:
                    setattr(self.faults, k, bool(val))
            active = self.faults.active_list()
        obs.set_gauge("aquasentinel_active_faults", float(len(active)))
        obs.log_event("resilience", "faults_updated", active_faults=active)
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            f = asdict(self.faults)
            active = self.faults.active_list()
            banners = []
            if self.faults.model_service_down:
                banners.append("RESILIENCE MODE: Model service unavailable — running deterministic fallback ranker (review_required=True).")
            if self.faults.role3_nlp_down:
                banners.append("RESILIENCE MODE: Role 3 Citizen NLP offline — fusing Roles 1+2+4; surfacing citizen-signal gap.")
            if self.faults.db_readonly_snapshot:
                banners.append("RESILIENCE MODE: DB read-only outage — serving last cached operational snapshot.")
            if self.faults.force_low_confidence:
                banners.append("SAFETY GATE: Forced low-confidence verification mode — auto-dispatch blocked.")
            return {
                "faults": f,
                "active_faults": active,
                "degraded_global": bool(active),
                "has_cached_snapshot": self.cached_queue_snapshot is not None,
                "banners": banners,
            }

    def save_snapshots(self, queue_payload: dict[str, Any], schedule_payload: dict[str, Any]) -> None:
        with self._lock:
            self.cached_queue_snapshot = queue_payload
            self.cached_schedule_snapshot = schedule_payload

    def get_cached_queue(self) -> dict[str, Any] | None:
        with self._lock:
            if self.cached_queue_snapshot is None:
                return None
            copy = dict(self.cached_queue_snapshot)
            copy["served_from_cached_snapshot"] = True
            copy["resilience_banners"] = self.status()["banners"]
            return copy

    def get_cached_schedule(self) -> dict[str, Any] | None:
        with self._lock:
            if self.cached_schedule_snapshot is None:
                return None
            copy = dict(self.cached_schedule_snapshot)
            copy["served_from_cached_snapshot"] = True
            return copy
