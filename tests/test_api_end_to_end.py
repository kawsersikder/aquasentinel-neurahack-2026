"""End-to-end FastAPI TestClient contract tests covering all REST routes, 503 guards, & new verifier endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app


def test_all_rest_endpoints_end_to_end(tmp_path: Path, monkeypatch) -> None:
    base = Path(__file__).resolve().parent.parent
    monkeypatch.setenv("AQUASENTINEL_DB_PATH", str(tmp_path / "e2e.db"))
    monkeypatch.setenv("AQUASENTINEL_DATA_PACK_DIR", str(base / "data" / "Data_Pack"))
    monkeypatch.setenv("AQUASENTINEL_ARTIFACT_DIR", str(base / "data" / "artifacts"))

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").json()["models_loaded"] is True
        metrics_txt = client.get("/metrics").text
        assert "aquasentinel_http_requests_total" in metrics_txt
        assert "aquasentinel_http_duration_ms_sum" in metrics_txt
        assert client.get("/").status_code == 200

        q = client.get("/api/v1/queue").json()
        assert len(q["items"]) == 8

        assert client.get("/api/v1/dmas/DMA-GUL-014/analysis").status_code == 200
        hist = client.get("/api/v1/dmas/DMA-GUL-014/history").json()
        assert len(hist["history"]) >= 32
        assert client.get("/api/v1/dispatch/schedule").status_code == 200
        m = client.get("/api/v1/map").json()
        assert len(m["geojson"]["features"]) == 2
        assert len(m["critical_sites"]) == 5

        # Hash chain verifier & validation summary
        ver = client.get("/api/v1/cases/audit/verify").json()
        assert ver["chain_valid"] is True and ver["entries_checked"] >= 4
        assert client.get("/api/v1/validation/summary").status_code == 200

        # Replay B+C tie-breaker via HTTP
        assert client.post("/api/v1/scenarios/replay/bc?reset=true").status_code == 200
        wi = client.post("/api/v1/whatif", json={"dma_id": "DMA-GUL-014", "force_live_feeds": True}).json()
        assert wi["whatif_live"]["confidence"] > 0.80

        # Invalid ingest & holdout ingestion tests
        inv = client.post("/api/v1/ingest/test-invalid").json()
        assert inv["rejected_count"] == 6
        assert client.get("/api/v1/ingest/rejections").json()["count"] >= 6

        ho = client.post("/api/v1/ingest/test-holdout").json()
        assert ho["accepted"] == 2

        case_path = "/api/v1/cases/WO-9100/transition"
        assert client.patch(case_path, json={"to_status": "assigned"}).status_code == 400
        assignment = {"to_status": "assigned", "assignee_role": "meter_audit_team", "sent_to": "CREW-D3"}
        assert client.patch(case_path, json=assignment).json()["assignee_role"] == "meter_audit_team"
        replay = {"X-Aqua-Workspace": "replay"}
        assert client.post("/api/v1/scenarios/reset", headers=replay).status_code == 200
        live_audit = client.get("/api/v1/cases/WO-9100/audit").json()["items"]
        assert live_audit[-1]["sent_to"] == "CREW-D3"
        archives = client.get("/api/v1/cases/audit/archives", headers=replay).json()["archives"]
        assert archives and archives[0]["audit_trail"]
        assert client.get("/api/v1/cases/WO-9100/audit", headers=replay).json()["items"][-1]["sent_to"] is None

        # Live citizen report ingestion w/ "Mirpur" ambiguity + PII redaction
        ing_rep = client.post(
            "/api/v1/ingest/citizen_reports",
            json={
                "source_label": "live_test",
                "rows": [
                    {
                        "report_id": "RPT-LIVE-1",
                        "ts": "2025-12-01T17:50:00Z",
                        "channel": "app",
                        "text": "Mirpur e pani nai contact 01811223344",
                        "language": "en",
                    }
                ],
            },
        ).json()
        assert ing_rep["accepted"] == 1
        evidence = client.get("/api/v1/reports/RPT-LIVE-1").json()
        assert evidence["source_label"] == "live_test"
        assert "[REDACTED_PHONE]" in evidence["raw_text_redacted"]
        assert "reporter_hash" not in evidence
        amb = client.get("/api/v1/reports/ambiguous").json()
        assert any(r["report_id"] == "RPT-LIVE-1" and r["geocode_status"] == "ambiguous_review" for r in amb["items"])

        # Case validation errors -> HTTP 400 cleanly (never 500!)
        bad_case = client.post("/api/v1/cases", json={"wo_id": "WO-BAD", "dma_id": "DMA-XXX-999"})
        assert bad_case.status_code == 400

        # Case 409 block when DMA-GUL-014 is degraded in B+C
        block = client.patch(
            "/api/v1/cases/WO-8831/transition",
            json={"to_status": "assigned", "auto_dispatch": True},
        )
        assert block.status_code == 409

        # DB read-only outage fault -> ALL write routes MUST return HTTP 503 while GETs still serve cached snapshot!
        client.post("/api/v1/resilience/faults", json={"db_readonly_snapshot": True})
        assert client.post("/api/v1/cases", json={"wo_id": "WO-RO", "dma_id": "DMA-GUL-014"}).status_code == 503
        assert client.post("/api/v1/scenarios/replay/a").status_code == 503
        assert client.post("/api/v1/ingest/test-invalid").status_code == 503
        assert client.get("/api/v1/queue").json()["served_from_cached_snapshot"] is True
        client.post("/api/v1/resilience/faults", json={"db_readonly_snapshot": False})

        # Model down fault -> /ready reflects models_loaded=False
        client.post("/api/v1/resilience/faults", json={"model_service_down": True})
        assert client.get("/ready").json()["models_loaded"] is False
        client.post("/api/v1/resilience/faults", json={"model_service_down": False})

        assert client.get("/api/v1/cases/export?format=csv").status_code == 200
        assert client.get("/api/v1/cases/export?format=json").status_code == 200
        assert client.get("/api/v1/observability/summary").status_code == 200
        assert client.get("/api/v1/docs/metadata").status_code == 200
