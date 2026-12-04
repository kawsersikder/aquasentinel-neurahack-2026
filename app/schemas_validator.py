"""JSON Schema Draft 2020-12 validator enforcing all 8 Data_Pack quirks."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

_DMA_ID_RE = re.compile(r"^DMA-[A-Z]{3}-[0-9]{3}$")


def _check_iso_utc(ts: Any) -> bool:
    if not isinstance(ts, str) or not ts.endswith("Z"):
        return False
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _normalize_null(val: Any) -> Any:
    """Quirk #5: normalize literal 'null'/'NULL'/'None'/'' strings to Python None."""
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in {"", "null", "none", "nan"}:
        return None
    return val


def _to_float_or_none(val: Any) -> tuple[bool, float | None]:
    v = _normalize_null(val)
    if v is None:
        return True, None
    try:
        f = float(v)
        if f != f:  # NaN check
            return True, None
        return True, f
    except (TypeError, ValueError):
        return False, None


def _to_int_or_none(val: Any) -> tuple[bool, int | None]:
    v = _normalize_null(val)
    if v is None:
        return True, None
    try:
        return True, int(float(v))
    except (TypeError, ValueError):
        return False, None


class SchemaRegistry:
    """Loads all 10 Data_Pack JSON schemas and validates CSV/JSON payloads."""

    def __init__(self, schemas_dir: Path) -> None:
        self.schemas_dir = Path(schemas_dir)
        self._validators: dict[str, Draft202012Validator] = {}
        self._load_all()

    def _load_all(self) -> None:
        checker = FormatChecker()
        for path in sorted(self.schemas_dir.glob("*.schema.json")):
            name = path.name.replace(".schema.json", "")
            schema = json.loads(path.read_text(encoding="utf-8"))
            self._validators[name] = Draft202012Validator(schema, format_checker=checker)

    def _validate_schema(self, schema_name: str, obj: dict[str, Any]) -> str | None:
        validator = self._validators[schema_name]
        errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
        if not errors:
            return None
        first = errors[0]
        path = ".".join(str(p) for p in first.path) or "(root)"
        return f"{path}: {first.message}"

    def validate_csv_row(
        self,
        dataset: str,
        raw_row: dict[str, Any],
        known_dmas: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, tuple[str, str] | None]:
        """Normalize a CSV row per Data_Pack quirks and validate against JSON schema.

        Returns (cleaned_dict, None) on success or (None, (error_code, detail)) on rejection.
        """
        try:
            row = {k: _normalize_null(v) for k, v in raw_row.items()}

            if dataset == "dma_master":
                for col in ("centroid_lat", "centroid_lon", "pipe_km_est"):
                    ok, val = _to_float_or_none(row.get(col))
                    if not ok:
                        return None, ("TYPE_ERROR", f"Invalid float in {col}: {raw_row.get(col)}")
                    if val is not None:
                        row[col] = val
                    else:
                        row.pop(col, None)
                ok, pop = _to_int_or_none(row.get("population_est"))
                if not ok:
                    return None, ("TYPE_ERROR", f"Invalid int in population_est: {raw_row.get('population_est')}")
                if pop is not None:
                    row["population_est"] = pop
                else:
                    row.pop("population_est", None)

            elif dataset == "dma_metrics":
                # Quirk #1: pipe-separated data_quality_flags string -> array
                raw_flags = row.get("data_quality_flags")
                if raw_flags is None:
                    row["data_quality_flags"] = []
                elif isinstance(raw_flags, str):
                    row["data_quality_flags"] = [t.strip() for t in raw_flags.split("|") if t.strip()]
                for col in ("metered_consumption_kl", "night_flow_kl_h", "inflow_kl"):
                    ok, val = _to_float_or_none(row.get(col))
                    if not ok:
                        return None, ("TYPE_ERROR", f"Non-numeric value in {col}: {raw_row.get(col)!r}")
                    if val is not None:
                        row[col] = val
                    else:
                        row.pop(col, None)

            elif dataset == "citizen_reports":
                for col in ("lat", "lon"):
                    ok, val = _to_float_or_none(row.get(col))
                    if not ok:
                        return None, ("TYPE_ERROR", f"Invalid coordinate {col}: {raw_row.get(col)!r}")
                    row[col] = val

            elif dataset == "work_orders":
                ok, sla = _to_float_or_none(row.get("sla_hours_remaining"))
                if not ok:
                    return None, ("TYPE_ERROR", f"Invalid sla_hours_remaining: {raw_row.get('sla_hours_remaining')}")
                if sla is not None:
                    row["sla_hours_remaining"] = sla
                else:
                    row.pop("sla_hours_remaining", None)

            elif dataset == "pressure_events":
                ok, pk = _to_float_or_none(row.get("pressure_kpa"))
                if not ok or pk is None:
                    return None, ("TYPE_ERROR", f"Invalid pressure_kpa: {raw_row.get('pressure_kpa')}")
                row["pressure_kpa"] = pk
                if row.get("feed_status") is None:
                    row.pop("feed_status", None)

            elif dataset == "critical_sites":
                for col in ("lat", "lon"):
                    ok, val = _to_float_or_none(row.get(col))
                    if not ok or val is None:
                        return None, ("TYPE_ERROR", f"Invalid coordinate {col}: {raw_row.get(col)}")
                    row[col] = val

            elif dataset == "crews":
                ok, mj = _to_int_or_none(row.get("max_jobs_per_shift"))
                if not ok:
                    return None, ("TYPE_ERROR", f"Invalid max_jobs_per_shift: {raw_row.get('max_jobs_per_shift')}")
                if mj is not None:
                    row["max_jobs_per_shift"] = mj
                else:
                    row.pop("max_jobs_per_shift", None)

            elif dataset == "landmark_gazetteer":
                for col in ("lat", "lon"):
                    ok, val = _to_float_or_none(row.get(col))
                    if not ok or val is None:
                        return None, ("TYPE_ERROR", f"Invalid coordinate {col}: {raw_row.get(col)}")
                    row[col] = val

            # Strip None from required checks only for optional missing fields not nullable in schema
            clean_for_schema = {
                k: v
                for k, v in row.items()
                if v is not None or self._is_nullable(dataset, k)
            }

            err = self._validate_schema(dataset, clean_for_schema)
            if err:
                return None, ("SCHEMA_VALIDATION_ERROR", err)

            # Explicit ISO UTC check because jsonschema FormatChecker may not enforce strict UTC 'Z'
            for ts_key in ("ts", "opened_at", "closed_at", "ts_start", "ts_end", "shift_start", "shift_end"):
                if clean_for_schema.get(ts_key) is not None and not _check_iso_utc(clean_for_schema[ts_key]):
                    return None, ("INVALID_TIMESTAMP", f"{ts_key} must be ISO-8601 UTC ('Z'): {clean_for_schema[ts_key]!r}")

            dma_id = clean_for_schema.get("dma_id")
            if dma_id is not None:
                if not _DMA_ID_RE.match(str(dma_id)):
                    return None, ("INVALID_DMA_ID", f"dma_id format invalid: {dma_id!r}")
                if known_dmas is not None and dma_id not in known_dmas and dataset != "dma_master":
                    return None, ("UNKNOWN_DMA", f"dma_id {dma_id!r} not in dma_master")

            return row, None
        except Exception as exc:  # pragma: no cover - defensive boundary
            return None, ("INGEST_EXCEPTION", str(exc))

    def validate_json_payload(self, schema_name: str, payload: dict[str, Any]) -> str | None:
        """Validate a JSON object (Scenario C pressure_feed_status or Scenario E work_order_update)."""
        err = self._validate_schema(schema_name, payload)
        if err:
            return err
        if schema_name == "pressure_feed_status":
            for sensor in payload.get("sensors", []):
                if not _check_iso_utc(sensor.get("last_live_at")):
                    return f"Invalid last_live_at UTC timestamp: {sensor.get('last_live_at')!r}"
            for ov in payload.get("dma_metric_overlay", []):
                if not _check_iso_utc(ov.get("ts")):
                    return f"Invalid overlay ts UTC timestamp: {ov.get('ts')!r}"
        elif schema_name == "work_order_update":
            if payload.get("closed_at") is not None and not _check_iso_utc(payload["closed_at"]):
                return f"Invalid closed_at UTC timestamp: {payload['closed_at']!r}"
        return None

    def _is_nullable(self, schema_name: str, prop_name: str) -> bool:
        schema = self._validators[schema_name].schema
        prop = schema.get("properties", {}).get(prop_name, {})
        t = prop.get("type")
        if isinstance(t, list) and "null" in t:
            return True
        return False
