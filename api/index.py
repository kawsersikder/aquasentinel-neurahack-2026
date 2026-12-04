"""Vercel serverless entrypoint for AquaSentinel (no application code changes).

Vercel's filesystem is read-only except /tmp, so the SQLite case store and a working copy of the
model artifacts live in /tmp. State is per warm instance: a cold start re-ingests the Data Pack and
starts a fresh case store and audit chain. Use Docker Compose / run.sh for a persistent deployment.
"""
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TMP_ARTIFACTS = Path("/tmp/aquasentinel_artifacts")
if not TMP_ARTIFACTS.exists():
    shutil.copytree(ROOT / "data" / "artifacts", TMP_ARTIFACTS)

os.environ.setdefault("AQUASENTINEL_ENV", "vercel")
os.environ.setdefault("AQUASENTINEL_DATA_PACK_DIR", str(ROOT / "data" / "Data_Pack"))
os.environ.setdefault("AQUASENTINEL_DB_PATH", "/tmp/aquasentinel.db")
os.environ.setdefault("AQUASENTINEL_ARTIFACT_DIR", str(TMP_ARTIFACTS))

import asyncio  # noqa: E402

from app.main import app as fastapi_app  # noqa: E402

_start_lock = asyncio.Lock()
_lifespan_cm = None


async def _ensure_started() -> None:
    """Run the FastAPI lifespan once if the platform did not send ASGI lifespan events."""
    global _lifespan_cm
    if getattr(fastapi_app.state, "pipeline", None) is not None:
        return
    async with _start_lock:
        if getattr(fastapi_app.state, "pipeline", None) is None:
            _lifespan_cm = fastapi_app.router.lifespan_context(fastapi_app)
            await _lifespan_cm.__aenter__()


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        await fastapi_app(scope, receive, send)
        return
    await _ensure_started()
    await fastapi_app(scope, receive, send)
