"""Environment-driven settings for AquaSentinel (zero hard-coded secrets)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _ephemeral_or_env_hmac_key() -> str:
    env_val = os.environ.get("AQUASENTINEL_PII_HMAC_KEY", "").strip()
    if env_val:
        return env_val
    return secrets.token_hex(32)


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    env: str = field(default_factory=lambda: os.environ.get("AQUASENTINEL_ENV", "development"))
    host: str = field(default_factory=lambda: os.environ.get("AQUASENTINEL_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.environ.get("AQUASENTINEL_PORT", "8000")))
    data_pack_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("AQUASENTINEL_DATA_PACK_DIR", str(BASE_DIR / "data" / "Data_Pack"))
        ).resolve()
    )
    db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("AQUASENTINEL_DB_PATH", str(BASE_DIR / "data" / "aquasentinel.db"))
        ).resolve()
    )
    artifact_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("AQUASENTINEL_ARTIFACT_DIR", str(BASE_DIR / "data" / "artifacts"))
        ).resolve()
    )
    pii_hmac_key: str = field(default_factory=_ephemeral_or_env_hmac_key)
    log_level: str = field(default_factory=lambda: os.environ.get("AQUASENTINEL_LOG_LEVEL", "INFO"))
    policy_version: str = "2026.1.0"
    model_version: str = "hybrid-ml-phys-v1"
    default_now_utc: str = "2025-12-01T18:00:00Z"


def get_settings() -> Settings:
    """Return current runtime settings from environment."""
    return Settings()
