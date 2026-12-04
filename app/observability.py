"""Structured PII-redacted logging and Prometheus text metrics registry."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from typing import Any

from app.guardrails import redact_structure


class ObservabilityHub:
    """Thread-safe structured log ring-buffer and Prometheus-compatible metrics."""

    def __init__(self, maxlen: int = 250) -> None:
        self._lock = threading.Lock()
        self._logs: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._counters: Counter[str] = Counter()
        self._labeled_counters: dict[str, Counter[tuple[tuple[str, str], ...]]] = defaultdict(Counter)
        self._latencies_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=1000))
        self._gauges: dict[str, float] = {
            "aquasentinel_degraded_dmas": 0.0,
            "aquasentinel_active_faults": 0.0,
            "aquasentinel_open_work_orders": 0.0,
        }
        self._logger = logging.getLogger("aquasentinel")
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    def log_event(self, component: str, event: str, level: str = "INFO", **fields: Any) -> dict[str, Any]:
        """Emit a structured JSON event with automatic recursive PII redaction."""
        safe_fields = redact_structure(fields)
        entry = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": level.upper(),
            "component": component,
            "event": event,
            **safe_fields,
        }
        with self._lock:
            self._logs.appendleft(entry)
        self._logger.info(json.dumps(entry, ensure_ascii=False, default=str))
        return entry

    def inc(self, name: str, amount: int = 1, **labels: str) -> None:
        with self._lock:
            if labels:
                key = tuple(sorted((str(k), str(v)) for k, v in labels.items()))
                self._labeled_counters[name][key] += amount
            else:
                self._counters[name] += amount

    def observe_latency(self, route: str, duration_ms: float) -> None:
        with self._lock:
            self._latencies_ms[route].append(float(duration_ms))

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def recent_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._logs)[:limit]

    def summary(self) -> dict[str, Any]:
        """Return JSON observability summary including p50/p95/p99 latencies and counts."""
        with self._lock:
            all_lat = [v for dq in self._latencies_ms.values() for v in dq]
            per_route = {}
            for route, dq in self._latencies_ms.items():
                vals = sorted(dq)
                if vals:
                    per_route[route] = {
                        "count": len(vals),
                        "p50_ms": round(_pct(vals, 50), 2),
                        "p95_ms": round(_pct(vals, 95), 2),
                        "p99_ms": round(_pct(vals, 99), 2),
                        "max_ms": round(vals[-1], 2),
                    }
            all_sorted = sorted(all_lat)
            return {
                "counters": dict(self._counters),
                "labeled_counters": {
                    name: {",".join(f"{k}={v}" for k, v in lbl): cnt for lbl, cnt in c.items()}
                    for name, c in self._labeled_counters.items()
                },
                "gauges": dict(self._gauges),
                "overall_latency_ms": {
                    "count": len(all_sorted),
                    "p50_ms": round(_pct(all_sorted, 50), 2) if all_sorted else 0.0,
                    "p95_ms": round(_pct(all_sorted, 95), 2) if all_sorted else 0.0,
                    "p99_ms": round(_pct(all_sorted, 99), 2) if all_sorted else 0.0,
                },
                "routes": per_route,
                "recent_logs": list(self._logs)[:25],
            }

    def prometheus_text(self) -> str:
        """Render Prometheus exposition format text."""
        lines: list[str] = []
        with self._lock:
            for name, val in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {val}")
            for name, counts in sorted(self._labeled_counters.items()):
                lines.append(f"# TYPE {name} counter")
                for lbl_tuple, val in counts.items():
                    lbl_str = ",".join(f'{k}="{v}"' for k, v in lbl_tuple)
                    lines.append(f"{name}{{{lbl_str}}} {val}")
            for name, val in sorted(self._gauges.items()):
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {val}")
            all_sorted = sorted(v for dq in self._latencies_ms.values() for v in dq)
            if all_sorted:
                lines.append("# HELP aquasentinel_http_duration_ms HTTP request duration percentiles in ms")
                lines.append("# TYPE aquasentinel_http_duration_ms summary")
                lines.append(f'aquasentinel_http_duration_ms{{quantile="0.5"}} {_pct(all_sorted, 50):.3f}')
                lines.append(f'aquasentinel_http_duration_ms{{quantile="0.95"}} {_pct(all_sorted, 95):.3f}')
                lines.append(f'aquasentinel_http_duration_ms{{quantile="0.99"}} {_pct(all_sorted, 99):.3f}')
                lines.append(f"aquasentinel_http_duration_ms_sum {sum(all_sorted):.3f}")
                lines.append(f"aquasentinel_http_duration_ms_count {len(all_sorted)}")
        return "\n".join(lines) + "\n"


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


class Timer:
    """Context manager returning elapsed ms."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.elapsed_ms = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0


obs = ObservabilityHub()
