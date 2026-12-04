FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AQUASENTINEL_ENV=production \
    AQUASENTINEL_HOST=0.0.0.0 \
    AQUASENTINEL_PORT=8000 \
    AQUASENTINEL_DATA_PACK_DIR=/app/data/Data_Pack \
    AQUASENTINEL_DB_PATH=/app/data/runtime/aquasentinel.db \
    AQUASENTINEL_ARTIFACT_DIR=/app/data/runtime/artifacts

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data/Data_Pack ./data/Data_Pack
COPY data/artifacts/validation_summary_v1.json ./data/artifacts/validation_summary_v1.json
COPY scripts ./scripts
COPY pyproject.toml .

RUN mkdir -p /app/data/runtime/artifacts && useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health').read()"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
