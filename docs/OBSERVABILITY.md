# Observability Evidence — AquaSentinel

> **Required Deliverable #7 (NeuraHack 2026 PDF Sec. 11 & 13, pp. 6, 8):** Captures live `/health`, `/ready`, `/api/v1/cases/audit/verify`, `/metrics` (Prometheus exposition), and PII-redacted structured JSON logs from a running FastAPI instance.

---

## 1. Health & Readiness Endpoints

### `GET /health` (`HTTP 200`)
```json
{"status":"ok","policy_version":"2026.1.0","model_version":"hybrid-ml-phys-v1"}
```

### `GET /ready` (`HTTP 200`)
```json
{
  "ready": true,
  "dmas_scored": 8,
  "models_loaded": true,
  "resilience": {
    "faults": {
      "model_service_down": false,
      "role3_nlp_down": false,
      "db_readonly_snapshot": false,
      "force_low_confidence": false
    },
    "active_faults": [],
    "degraded_global": false,
    "has_cached_snapshot": true,
    "banners": []
  }
}
```

### `GET /api/v1/cases/audit/verify` (`HTTP 200`)
```json
{"chain_valid":true,"entries_checked":4,"work_orders_verified":4,"tampered_entries":[]}
```

---

## 2. PII-Redacted Structured JSON Logs (`app/observability.py`, `app/guardrails.py`)

Phone numbers, emails, NIDs, and flat/house identifiers are redacted before both SQLite persistence (`raw_text_redacted`) and structured logs (`stdout`):

```json
{"ts": "2026-12-04T09:48:57Z", "level": "INFO", "component": "ingest", "event": "batch_processed", "source": "obs_smoke", "dataset": "citizen_reports", "accepted": 1, "rejected": 0}
```

Corresponding persisted & returned record via `GET /api/v1/reports/ambiguous`:
```json
{
  "report_id": "RPT-PII-SMOKE",
  "raw_text_redacted": "Mirpur e pani nai call [REDACTED_PHONE]",
  "resolved_dma_id": null,
  "geocode_status": "ambiguous_review"
}
```

---

## 3. Prometheus Metrics Exposition (`GET /metrics`, `HTTP 200`)

Captured directly from live Uvicorn prior to synthetic load-test execution (counters, gauges, normalized route latency quantiles, and `_sum` / `_count`):

```text
# TYPE aquasentinel_fusion_decisions_total counter
aquasentinel_fusion_decisions_total 16
# TYPE aquasentinel_ingest_rows_accepted_total counter
aquasentinel_ingest_rows_accepted_total 282
# TYPE aquasentinel_ingest_rows_rejected_total counter
aquasentinel_ingest_rows_rejected_total 0
# TYPE aquasentinel_http_requests_total counter
aquasentinel_http_requests_total{method="GET",status="200"} 7
aquasentinel_http_requests_total{method="POST",status="200"} 2
# TYPE aquasentinel_active_faults gauge
aquasentinel_active_faults 0.0
# TYPE aquasentinel_degraded_dmas gauge
aquasentinel_degraded_dmas 2.0
# TYPE aquasentinel_open_work_orders gauge
aquasentinel_open_work_orders 4.0
# HELP aquasentinel_http_duration_ms HTTP request duration percentiles in ms
# TYPE aquasentinel_http_duration_ms summary
aquasentinel_http_duration_ms{quantile="0.5"} 5.237
aquasentinel_http_duration_ms{quantile="0.95"} 1970.349
aquasentinel_http_duration_ms{quantile="0.99"} 1970.349
aquasentinel_http_duration_ms_sum 3719.337
aquasentinel_http_duration_ms_count 9
```

Optional container scraper profile (`docker compose --profile observability up -d`) mounts [`prometheus.yml`](file:///Users/riyadfoysal/Documents/Desktop/NSU%20ECE/aquasentinel/prometheus.yml) to scrape `/metrics`.
