"""FastAPI backend matching the AquaSentinel SCADA Command Deck REST API contract."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.cases import (
    InvalidTransitionError,
    LowConfidenceDispatchBlockedError,
    create_case,
    export_cases_audit,
    get_case_audit,
    list_cases,
    record_operator_override,
    transition_case,
    verify_audit_chain,
)
from app.config import get_settings
from app.ingest import ingest_csv_rows
from app.observability import Timer, obs
from app.pipeline import AquaSentinelPipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
_RE_DMA_SEG = re.compile(r"DMA-[A-Z]{3}-\d{3}")
_RE_WO_SEG = re.compile(r"WO-\d+")


class WhatIfRequest(BaseModel):
    dma_id: str
    force_live_feeds: bool = True


class CaseCreateRequest(BaseModel):
    wo_id: str
    dma_id: str
    type: str = "suspected_leak"
    priority_hint: str = "medium"
    sla_hours_remaining: float = 48.0
    assignee_role: str | None = None
    sent_to: str | None = None
    next_step: str | None = None
    notes: str | None = None


class CaseTransitionRequest(BaseModel):
    to_status: str
    actor: str = "control_room_coordinator"
    assignee_role: str | None = None
    sent_to: str | None = None
    next_step: str | None = None
    resolution_code: str | None = None
    notes: str | None = None
    auto_dispatch: bool = False


class CaseOverrideRequest(BaseModel):
    override_action: str = "approve_verification_dispatch"
    override_reason: str = Field(..., min_length=5)
    actor: str = "control_room_coordinator"
    assignee_role: str | None = None
    sent_to: str | None = None


class FaultsRequest(BaseModel):
    model_service_down: bool | None = None
    role3_nlp_down: bool | None = None
    db_readonly_snapshot: bool | None = None
    force_low_confidence: bool | None = None


class IngestBatchRequest(BaseModel):
    source_label: str = "api_ingest"
    rows: list[dict[str, Any]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipe = AquaSentinelPipeline(get_settings())
    pipe.initialize()
    app.state.replay_lock = Lock()
    app.state.replay_pipeline = None
    app.state.pipeline = pipe
    obs.log_event("api", "startup_complete", policy_version=pipe.settings.policy_version, model_version=pipe.settings.model_version)
    yield


app = FastAPI(
    title="AquaSentinel — Water Loss & Leak Prioritization Command Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    route = _RE_DMA_SEG.sub("{dma_id}", request.url.path)
    route = _RE_WO_SEG.sub("{wo_id}", route)
    with Timer() as t:
        response = await call_next(request)
    obs.inc("aquasentinel_http_requests_total", method=request.method, status=str(response.status_code))
    obs.observe_latency(route, t.elapsed_ms)
    return response


def _pipe(request: Request) -> AquaSentinelPipeline:
    state = request.app.state
    if request.headers.get("X-Aqua-Workspace") != "replay":
        return state.pipeline
    with state.replay_lock:
        if state.replay_pipeline is None:
            settings = state.pipeline.settings
            replay_path = settings.db_path.with_name(settings.db_path.name + ".replay")
            replay = AquaSentinelPipeline(replace(settings, db_path=replay_path))
            replay.initialize()
            state.replay_pipeline = replay
        return state.replay_pipeline


def _require_db_writable(p: AquaSentinelPipeline) -> None:
    if p.resilience.faults.db_readonly_snapshot:
        raise HTTPException(status_code=503, detail="DB in read-only outage snapshot mode")


@app.get("/", include_in_schema=False)
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI static index.html not found")
    return FileResponse(index_path)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    return {
        "status": "ok",
        "policy_version": p.settings.policy_version,
        "model_version": p.settings.model_version,
    }


@app.get("/ready")
def ready(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    try:
        q, _ = p.get_queue_and_schedule()
        return {
            "ready": True,
            "dmas_scored": len(q["items"]),
            "models_loaded": not p.resilience.faults.model_service_down,
            "resilience": p.resilience.status(),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/metrics")
def metrics() -> PlainTextResponse:
    return PlainTextResponse(obs.prometheus_text(), media_type="text/plain; version=0.0.4")


@app.get("/api/v1/queue")
def api_queue(request: Request, ablate: str | None = Query(default=None)) -> dict[str, Any]:
    q, _ = _pipe(request).get_queue_and_schedule(ablate_role=ablate)
    return q


@app.get("/api/v1/dmas/{dma_id}/analysis")
def api_dma_analysis(request: Request, dma_id: str) -> dict[str, Any]:
    q, _ = _pipe(request).get_queue_and_schedule()
    for item in q["items"]:
        if item["dma_id"] == dma_id:
            return item
    raise HTTPException(status_code=404, detail=f"DMA {dma_id} not found")


@app.get("/api/v1/dmas/{dma_id}/history")
def api_dma_history(request: Request, dma_id: str) -> dict[str, Any]:
    try:
        return _pipe(request).get_dma_history(dma_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/v1/whatif")
def api_whatif(request: Request, body: WhatIfRequest) -> dict[str, Any]:
    try:
        return _pipe(request).compute_whatif(body.dma_id, force_live_feeds=body.force_live_feeds)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/v1/dispatch/schedule")
def api_dispatch_schedule(request: Request) -> dict[str, Any]:
    _, sched = _pipe(request).get_queue_and_schedule()
    return sched


@app.get("/api/v1/map")
def api_map(request: Request) -> dict[str, Any]:
    return _pipe(request).get_map_payload()


@app.get("/api/v1/reports/ambiguous")
def api_ambiguous_reports(request: Request) -> dict[str, Any]:
    items = _pipe(request).list_ambiguous_reports()
    return {"count": len(items), "items": items}


@app.get("/api/v1/reports/{report_id}")
def api_report_evidence(report_id: str, request: Request) -> dict[str, Any]:
    pipe = _pipe(request)
    with pipe.db.session() as conn:
        row = conn.execute("""
            SELECT report_id, ts, channel, source_label, raw_text_redacted, resolved_dma_id,
                   geocode_status, duplicate_of FROM citizen_reports WHERE report_id = ?
        """, (report_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Report unavailable")
    return dict(row)


@app.post("/api/v1/ingest/test-invalid")
def api_test_invalid(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    return p.run_invalid_ingest_test()


@app.post("/api/v1/ingest/test-holdout")
def api_test_holdout(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    return p.run_holdout_ingest_test()


@app.get("/api/v1/ingest/rejections")
def api_rejections(request: Request) -> dict[str, Any]:
    items = _pipe(request).list_rejections()
    return {"count": len(items), "items": items}


@app.post("/api/v1/ingest/{dataset_type}")
def api_ingest_dataset(request: Request, dataset_type: str, body: IngestBatchRequest) -> dict[str, Any]:
    if dataset_type not in {"dma_metrics", "citizen_reports", "work_orders", "pressure_events"}:
        raise HTTPException(status_code=400, detail=f"Unsupported dataset_type '{dataset_type}'")
    p = _pipe(request)
    _require_db_writable(p)
    res = ingest_csv_rows(p.db, p.schemas, p.role3, dataset_type, body.rows, body.source_label)
    p.invalidate_cache()
    return res


@app.post("/api/v1/scenarios/reset")
def api_scenarios_reset(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    return p.reset_baseline()


@app.post("/api/v1/scenarios/replay/{scenario}")
def api_scenarios_replay(request: Request, scenario: str, reset: bool = Query(default=False)) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    try:
        return p.run_scenario(scenario, reset_first=reset)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/cases")
def api_list_cases(request: Request) -> dict[str, Any]:
    items = list_cases(_pipe(request).db)
    return {"count": len(items), "items": items}


@app.post("/api/v1/cases")
def api_create_case(request: Request, body: CaseCreateRequest) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    try:
        res = create_case(p.db, body.model_dump())
        p.invalidate_cache()
        return res
    except (InvalidTransitionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/cases/export")
def api_export_cases(request: Request, format: str = Query(default="json")) -> Response:
    media_type, content = export_cases_audit(_pipe(request).db, fmt=format)
    ext = "csv" if format.lower() == "csv" else "json"
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="aquasentinel_audit.{ext}"'},
    )


@app.get("/api/v1/cases/audit/archives")
def archived_case_audits(request: Request) -> dict[str, Any]:
    with _pipe(request).db.session() as conn:
        rows = conn.execute("SELECT id, archived_at, payload FROM case_audit_archives ORDER BY id DESC")
        return {"archives": [{"id": r["id"], "archived_at": r["archived_at"], **json.loads(r["payload"])} for r in rows]}


@app.get("/api/v1/cases/audit/verify")
def api_verify_audit_chain(request: Request) -> dict[str, Any]:
    return verify_audit_chain(_pipe(request).db)


@app.patch("/api/v1/cases/{wo_id}/transition")
def api_transition_case(request: Request, wo_id: str, body: CaseTransitionRequest) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    q, _ = p.get_queue_and_schedule()
    cases = {c["wo_id"]: c for c in list_cases(p.db)}
    if wo_id not in cases:
        raise HTTPException(status_code=404, detail=f"Work order {wo_id} not found")
    dma_id = cases[wo_id]["dma_id"]
    dma_item = next((i for i in q["items"] if i["dma_id"] == dma_id), None)
    act_allowed = bool(dma_item["fusion"]["act_allowed"]) if dma_item else False

    try:
        updated = transition_case(
            p.db,
            wo_id=wo_id,
            to_status=body.to_status,
            actor=body.actor,
            assignee_role=body.assignee_role,
            sent_to=body.sent_to,
            next_step=body.next_step,
            resolution_code=body.resolution_code,
            notes=body.notes,
            auto_dispatch=body.auto_dispatch,
            dma_act_allowed=act_allowed,
        )
        p.invalidate_cache()
        return updated
    except LowConfidenceDispatchBlockedError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except (InvalidTransitionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/cases/{wo_id}/override")
def api_override_case(request: Request, wo_id: str, body: CaseOverrideRequest) -> dict[str, Any]:
    p = _pipe(request)
    _require_db_writable(p)
    try:
        updated = record_operator_override(
            p.db,
            wo_id=wo_id,
            override_action=body.override_action,
            override_reason=body.override_reason,
            actor=body.actor,
            assignee_role=body.assignee_role,
            sent_to=body.sent_to,
        )
        p.invalidate_cache()
        return updated
    except (InvalidTransitionError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/cases/{wo_id}/audit")
def api_case_audit(request: Request, wo_id: str) -> dict[str, Any]:
    items = get_case_audit(_pipe(request).db, wo_id=wo_id)
    return {"wo_id": wo_id, "count": len(items), "items": items}


@app.get("/api/v1/resilience/status")
def api_resilience_status(request: Request) -> dict[str, Any]:
    return _pipe(request).resilience.status()


@app.post("/api/v1/resilience/faults")
def api_resilience_faults(request: Request, body: FaultsRequest) -> dict[str, Any]:
    p = _pipe(request)
    res = p.resilience.update_faults(**body.model_dump())
    p.invalidate_cache()
    return res


@app.get("/api/v1/observability/summary")
def api_observability_summary() -> dict[str, Any]:
    return obs.summary()


@app.get("/api/v1/validation/summary")
def api_validation_summary(request: Request) -> dict[str, Any]:
    return _pipe(request).get_validation_summary()


@app.get("/api/v1/docs/metadata")
def api_docs_metadata(request: Request) -> dict[str, Any]:
    p = _pipe(request)
    return {
        "policy_version": p.settings.policy_version,
        "model_version": p.settings.model_version,
        "baseline_realism": p.db.get_state("baseline_realism", {}),
        "honest_limitations": [
            "Synthetic 28-day baseline history; starter metrics contain 1-4 days per DMA.",
            "Conformal quantiles are stratified by Hamming live-modality count |s| on offline synthetic priors.",
            "No physical valve control, autonomous shutoffs, billing changes, or theft verdicts.",
            "No single 2026 paper jointly solves 3-way billing/heat/leak; Role 1 is a physics + CPU ML synthesis.",
        ],
        "synthetic_zone_notice": "Zone codes (e.g. GUL, MDP) are synthetic IDs, not real utility abbreviations.",
    }
