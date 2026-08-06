"""Environment-driven configuration for ChurnGuard."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    app_name: str = "ChurnGuard API"
    model_uri: str = "/app/model"
    prediction_threshold: float = 0.35
    api_key: str = ""
    auth_enabled: bool = False
    log_level: str = "INFO"
    otel_service_name: str = "churnguard-inference-api"
    otel_exporter_otlp_endpoint: str = ""
    mlflow_tracking_uri: str = ""
    model_name: str = "ChurnGuard"
    model_stage: str = "Production"


def get_settings() -> Settings:
    api_key = os.getenv("CHURNGUARD_API_KEY", "").strip()
    auth_flag = os.getenv("CHURNGUARD_AUTH_ENABLED", "").strip().lower()
    if auth_flag in {"1", "true", "yes"}:
        auth_enabled = True
    elif auth_flag in {"0", "false", "no"}:
        auth_enabled = False
    else:
        auth_enabled = bool(api_key)

    return Settings(
        app_name=os.getenv("CHURNGUARD_APP_NAME", "ChurnGuard API"),
        model_uri=os.getenv("MODEL_URI", os.getenv("CHURNGUARD_MODEL_URI", "/app/model")),
        prediction_threshold=float(os.getenv("PREDICTION_THRESHOLD", "0.35")),
        api_key=api_key,
        auth_enabled=auth_enabled,
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        otel_service_name=os.getenv("OTEL_SERVICE_NAME", "churnguard-inference-api"),
        otel_exporter_otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", ""),
        model_name=os.getenv("MLFLOW_MODEL_NAME", "ChurnGuard"),
        model_stage=os.getenv("MLFLOW_MODEL_STAGE", "Production"),
    )
