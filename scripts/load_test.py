"""2-Phase Async HTTP Load Test Runner (Phase A: Read Mix, Phase B: Write + Uncached Recompute Mix)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any

import httpx


async def _worker(
    client: httpx.AsyncClient,
    jobs: asyncio.Queue[tuple[str, str, dict[str, Any] | None]],
    latencies: list[float],
    errors: list[str],
) -> None:
    while True:
        try:
            method, path, body = jobs.get_nowait()
        except asyncio.QueueEmpty:
            return
        t0 = time.perf_counter()
        try:
            resp = await (client.get(path) if method == "GET" else client.post(path, json=body))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)
            if resp.status_code >= 500:
                errors.append(f"{method} {path} -> HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(f"{method} {path} -> {exc}")
        finally:
            jobs.task_done()


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1))))
    return round(sorted_vals[idx], 2)


async def _run_phase(
    base_url: str,
    requests_list: list[tuple[str, str, dict[str, Any] | None]],
    concurrency: int,
) -> dict[str, Any]:
    queue: asyncio.Queue[tuple[str, str, dict[str, Any] | None]] = asyncio.Queue()
    for item in requests_list:
        queue.put_nowait(item)

    latencies: list[float] = []
    errors: list[str] = []
    t_start = time.perf_counter()
    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0, limits=limits) as client:
        tasks = [asyncio.create_task(_worker(client, queue, latencies, errors)) for _ in range(concurrency)]
        await asyncio.gather(*tasks)
    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    s_lat = sorted(latencies)
    return {
        "total_requests": len(requests_list),
        "concurrency": concurrency,
        "elapsed_s": round(elapsed_s, 3),
        "rps": round(len(latencies) / elapsed_s, 2),
        "completed": len(latencies),
        "errors_count": len(errors),
        "error_rate_pct": round(100.0 * len(errors) / max(1, len(requests_list)), 3),
        "latency_ms": {
            "min": round(s_lat[0], 2) if s_lat else 0.0,
            "p50": _pct(s_lat, 50),
            "p95": _pct(s_lat, 95),
            "p99": _pct(s_lat, 99),
            "max": round(s_lat[-1], 2) if s_lat else 0.0,
        },
        "sample_errors": errors[:5],
    }


async def run_two_phase(base_url: str, read_reqs: int, write_reqs: int, read_c: int, write_c: int) -> dict[str, Any]:
    read_endpoints = [
        ("GET", "/health", None),
        ("GET", "/api/v1/queue", None),
        ("GET", "/api/v1/dmas/DMA-GUL-014/analysis", None),
        ("GET", "/api/v1/dispatch/schedule", None),
        ("GET", "/api/v1/map", None),
    ]
    phase_a_list = [read_endpoints[i % len(read_endpoints)] for i in range(read_reqs)]
    phase_a = await _run_phase(base_url, phase_a_list, read_c)

    phase_b_list: list[tuple[str, str, dict[str, Any] | None]] = []
    for i in range(write_reqs):
        mod = i % 3
        if mod == 0:
            phase_b_list.append(("POST", "/api/v1/whatif", {"dma_id": "DMA-GUL-014", "force_live_feeds": True}))
        elif mod == 1:
            phase_b_list.append((
                "POST",
                "/api/v1/ingest/citizen_reports",
                {
                    "source_label": "load_test_mix",
                    "rows": [{
                        "report_id": f"RPT-LOAD-{i}",
                        "ts": "2025-12-01T17:45:00Z",
                        "channel": "app",
                        "text": "Dhanmondi 27 e pani chap kom",
                        "language": "mixed",
                    }],
                },
            ))
        else:
            phase_b_list.append(("GET", "/api/v1/queue", None))

    phase_b = await _run_phase(base_url, phase_b_list, write_c)

    # Restore clean baseline after load test writes
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        await client.post("/api/v1/scenarios/reset")

    return {"base_url": base_url, "phase_a_read_mix": phase_a, "phase_b_write_compute_mix": phase_b}


def main() -> int:
    parser = argparse.ArgumentParser(description="AquaSentinel 2-Phase API Load Test")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=400)
    parser.add_argument("--write-requests", type=int, default=150)
    parser.add_argument("--concurrency", type=int, default=25)
    parser.add_argument("--write-concurrency", type=int, default=15)
    args = parser.parse_args()

    res = asyncio.run(run_two_phase(args.url, args.requests, args.write_requests, args.concurrency, args.write_concurrency))
    print(json.dumps(res, indent=2))
    ok_a = res["phase_a_read_mix"]["errors_count"] == 0 and res["phase_a_read_mix"]["latency_ms"]["p95"] < 750.0
    ok_b = res["phase_b_write_compute_mix"]["errors_count"] == 0 and res["phase_b_write_compute_mix"]["latency_ms"]["p95"] < 15000.0
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    sys.exit(main())
