#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ -z "${PYTHON_BIN:-}" ]; then
  if [ -x "/usr/local/bin/python3" ]; then
    PYTHON_BIN="/usr/local/bin/python3"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

if [ ! -d ".venv" ]; then
  echo "[run.sh] Creating virtual environment using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv --system-site-packages .venv
  .venv/bin/pip install -r requirements.txt
fi

export AQUASENTINEL_DATA_PACK_DIR="${AQUASENTINEL_DATA_PACK_DIR:-$ROOT_DIR/data/Data_Pack}"
export AQUASENTINEL_DB_PATH="${AQUASENTINEL_DB_PATH:-$ROOT_DIR/data/aquasentinel.db}"
export AQUASENTINEL_ARTIFACT_DIR="${AQUASENTINEL_ARTIFACT_DIR:-$ROOT_DIR/data/artifacts}"

echo "[run.sh] Starting AquaSentinel on http://127.0.0.1:${AQUASENTINEL_PORT:-8000}"
exec .venv/bin/uvicorn app.main:app --host "${AQUASENTINEL_HOST:-0.0.0.0}" --port "${AQUASENTINEL_PORT:-8000}"
