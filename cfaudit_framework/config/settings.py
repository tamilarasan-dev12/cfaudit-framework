from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SecuritySettings:
    api_key: str | None = None


@dataclass(frozen=True)
class RateLimitSettings:
    enabled: bool = False
    requests_per_minute: int = 60


@dataclass(frozen=True)
class CorsSettings:
    allowed_origins: list[str]


@dataclass(frozen=True)
class AppSettings:
    name: str = "CFAudit Framework"
    version: str = "0.1.0"


@dataclass(frozen=True)
class Settings:
    app: AppSettings
    cors: CorsSettings
    security: SecuritySettings
    rate_limit: RateLimitSettings


def _deep_get(d: dict[str, Any], keys: list[str], default: Any):
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def load_settings(settings_path: str | None = None) -> Settings:
    env_path = os.getenv("CFAUDIT_SETTINGS_PATH")
    path = Path(settings_path or env_path or Path(__file__).with_name("settings.yaml")).resolve()

    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    app = AppSettings(
        name=str(_deep_get(raw, ["app", "name"], "CFAudit Framework")),
        version=str(_deep_get(raw, ["app", "version"], "0.1.0")),
    )

    allowed_origins = _deep_get(raw, ["cors", "allowed_origins"], None)
    if not isinstance(allowed_origins, list) or not allowed_origins:
        allowed_origins = ["http://localhost:8501"]

    cors = CorsSettings(allowed_origins=[str(x) for x in allowed_origins])

    api_key = _deep_get(raw, ["security", "api_key"], None)
    api_key = str(api_key) if api_key not in (None, "") else None
    security = SecuritySettings(api_key=api_key)

    rl_enabled = bool(_deep_get(raw, ["rate_limit", "enabled"], False))
    rpm = int(_deep_get(raw, ["rate_limit", "requests_per_minute"], 60))
    rate_limit = RateLimitSettings(enabled=rl_enabled, requests_per_minute=max(1, rpm))

    return Settings(app=app, cors=cors, security=security, rate_limit=rate_limit)
