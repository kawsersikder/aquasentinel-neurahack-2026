# Load Test Method & Results — AquaSentinel

> **Required Deliverable (NeuraHack 2026 PDF Sec. 11 & 13, pp. 6, 8)**

## 1. Method & Test Configuration
- **Tool:** Custom 2-phase async `httpx` load harness ([`scripts/load_test.py`](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/scripts/load_test.py)) with connection pooling and automatic baseline reset cleanup.
- **Host Hardware:** Apple M1 CPU-only, 8 GB RAM, macOS, running `.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000` backed by SQLite WAL (`busy_timeout=5000`, single-flight `threading.RLock()` revision-keyed cache for both queue and map payloads).
- **Phase A — Steady-State Concurrent Read Mix (`400` requests @ `concurrency = 25`):** Round-robin across `GET /health`, `GET /api/v1/queue`, `GET /api/v1/dmas/DMA-GUL-014/analysis`, `GET /api/v1/dispatch/schedule`, and `GET /api/v1/map`.
- **Phase B — Mixed Write + Uncached v3 ML/MILP Recompute Storm (`150` requests @ `concurrency = 15`):** Equal mix of `POST /api/v1/whatif`, `POST /api/v1/ingest/citizen_reports` (live v3 NLP ingest + SQLite write + cache invalidation), and `GET /api/v1/queue` (triggering full uncached 8-DMA LODO-stacked Role 1 + Monotone Role 2 + Multi-Family Role 3 + APS Fusion + 2,000-draw bootstrap + HiGHS MILP recompute under single-flight `RLock`).
- **Command Executed:**
  ```bash
  .venv/bin/python scripts/load_test.py --url http://127.0.0.1:8000 --requests 400 --write-requests 150 --concurrency 25 --write-concurrency 15
  ```

---

## 2. Measured Results (v3 Stack)

### Phase A — Read Mix (`400` requests @ `c = 25`)

| Metric | Observed Result |
|---|---|
| **Completed / Total Requests** | `400 / 400` |
| **Elapsed Time** | `2.41 s` |
| **Throughput (RPS)** | **`165.99 req/s`** |
| **HTTP 5xx / Transport Errors** | **`0` (`0.0%`)** |
| **Latency `min` / `p50`** | `27.80 ms` / **`84.62 ms`** |
| **Latency `p95` / `p99` / `max`** | **`380.06 ms`** / `549.25 ms` / `680.58 ms` |

### Phase B — Mixed Write + Uncached Recompute Mix (`150` requests @ `c = 15`)

| Metric | Observed Result |
|---|---|
| **Completed / Total Requests** | `150 / 150` |
| **Elapsed Time** | `68.673 s` |
| **Throughput (RPS)** | `2.18 req/s` |
| **HTTP 5xx / Transport / SQLite Lock Errors** | **`0` (`0.0%`)** |
| **Latency `min` / `p50`** | `21.44 ms` / `6912.03 ms` |
| **Latency `p95` / `p99` / `max`** | **`10737.65 ms`** / `12762.53 ms` / `12763.02 ms` |

**Architecture Note:** Every `POST /api/v1/ingest/citizen_reports` intentionally invalidates cached queue/map snapshots so concurrent `GET /api/v1/queue` calls recompute full 8-DMA v3 stacked sklearn + multi-family NLP + HiGHS MILP inference inside `threading.RLock()` without serving stale ranks or encountering SQLite `database is locked` errors (`0` errors across all `550` requests).

---

## 3. Raw Harness Output
```json
{
  "base_url": "http://127.0.0.1:8000",
  "phase_a_read_mix": {
    "total_requests": 400,
    "concurrency": 25,
    "elapsed_s": 2.41,
    "rps": 165.99,
    "completed": 400,
    "errors_count": 0,
    "error_rate_pct": 0.0,
    "latency_ms": {
      "min": 27.8,
      "p50": 84.62,
      "p95": 380.06,
      "p99": 549.25,
      "max": 680.58
    },
    "sample_errors": []
  },
  "phase_b_write_compute_mix": {
    "total_requests": 150,
    "concurrency": 15,
    "elapsed_s": 68.673,
    "rps": 2.18,
    "completed": 150,
    "errors_count": 0,
    "error_rate_pct": 0.0,
    "latency_ms": {
      "min": 21.44,
      "p50": 6912.03,
      "p95": 10737.65,
      "p99": 12762.53,
      "max": 12763.02
    },
    "sample_errors": []
  }
}
```
