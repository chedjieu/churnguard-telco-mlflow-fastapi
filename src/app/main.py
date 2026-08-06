"""
ChurnGuard API — FastAPI + Gradio serving for telco churn prediction.
"""

from __future__ import annotations

import time
from typing import Optional

import gradio as gr
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from src.serving import inference
from src.utils.config import get_settings
from src.utils.logging import setup_logging

settings = get_settings()
logger = setup_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    description="ChurnGuard — ML API for predicting telecom customer churn",
    version="1.0.0",
)


def _setup_otel() -> None:
    endpoint = settings.otel_exporter_otlp_endpoint
    if not endpoint:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": settings.otel_service_name})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        trace.set_tracer_provider(provider)
        FastAPIInstrumentor.instrument_app(app)
        logger.info("OpenTelemetry tracing enabled")
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenTelemetry setup skipped: %s", exc)


_setup_otel()


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    from src.utils.logging import request_id_ctx

    rid = request.headers.get("X-Request-ID") or str(__import__("uuid").uuid4())
    token = request_id_ctx.set(rid)
    start = time.time()
    try:
        response = await call_next(request)
        duration_ms = round((time.time() - start) * 1000, 2)
        response.headers["X-Request-ID"] = rid
        logger.info(
            "request completed path=%s method=%s status=%s duration_ms=%s request_id=%s",
            request.url.path,
            request.method,
            response.status_code,
            duration_ms,
            rid,
        )
        return response
    finally:
        request_id_ctx.reset(token)


async def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")):
    if not settings.auth_enabled:
        return
    if not x_api_key or x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class CustomerData(BaseModel):
    """Customer features required for churn prediction."""

    gender: str
    SeniorCitizen: int = Field(0, ge=0, le=1, description="1 if senior citizen else 0")
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    tenure: int
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    threshold: float
    label: int


@app.get("/")
def root():
    """Legacy ALB health check."""
    return {"status": "ok", "service": "churnguard"}


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():
    if not inference.is_ready():
        try:
            inference.load_artifacts()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Model not ready: {exc}") from exc
    if not inference.is_ready():
        raise HTTPException(status_code=503, detail="Model not ready")
    return {"status": "ready", "model_uri": settings.model_uri}


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
@app.post("/v1/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
def get_prediction(data: CustomerData):
    try:
        result = inference.predict_proba(data.model_dump())
        return PredictionResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def gradio_interface(
    gender,
    SeniorCitizen,
    Partner,
    Dependents,
    PhoneService,
    MultipleLines,
    InternetService,
    OnlineSecurity,
    OnlineBackup,
    DeviceProtection,
    TechSupport,
    StreamingTV,
    StreamingMovies,
    Contract,
    PaperlessBilling,
    PaymentMethod,
    tenure,
    MonthlyCharges,
    TotalCharges,
):
    data = {
        "gender": gender,
        "SeniorCitizen": int(SeniorCitizen),
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
    }
    result = inference.predict_proba(data)
    return (
        f"{result['prediction']} "
        f"(probability={result['probability']:.3f}, threshold={result['threshold']:.2f})"
    )


demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
        gr.Dropdown([0, 1], label="Senior Citizen", value=0),
        gr.Dropdown(["Yes", "No"], label="Partner", value="No"),
        gr.Dropdown(["Yes", "No"], label="Dependents", value="No"),
        gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes"),
        gr.Dropdown(["Yes", "No", "No phone service"], label="Multiple Lines", value="No"),
        gr.Dropdown(["DSL", "Fiber optic", "No"], label="Internet Service", value="Fiber optic"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Security", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Online Backup", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Device Protection", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Tech Support", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming TV", value="Yes"),
        gr.Dropdown(["Yes", "No", "No internet service"], label="Streaming Movies", value="Yes"),
        gr.Dropdown(["Month-to-month", "One year", "Two year"], label="Contract", value="Month-to-month"),
        gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes"),
        gr.Dropdown(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            label="Payment Method",
            value="Electronic check",
        ),
        gr.Number(label="Tenure (months)", value=1, minimum=0, maximum=100),
        gr.Number(label="Monthly Charges ($)", value=85.0, minimum=0, maximum=200),
        gr.Number(label="Total Charges ($)", value=85.0, minimum=0, maximum=10000),
    ],
    outputs=gr.Textbox(label="Churn Prediction", lines=2),
    title="ChurnGuard — Telco Customer Churn Predictor",
    description=(
        "Predict customer churn probability with the ChurnGuard XGBoost model. "
        "Month-to-month contracts with fiber optic and electronic check payments "
        "tend to have higher churn rates."
    ),
    examples=[
        [
            "Female",
            0,
            "No",
            "No",
            "Yes",
            "No",
            "Fiber optic",
            "No",
            "No",
            "No",
            "No",
            "Yes",
            "Yes",
            "Month-to-month",
            "Yes",
            "Electronic check",
            1,
            85.0,
            85.0,
        ],
        [
            "Male",
            0,
            "Yes",
            "Yes",
            "Yes",
            "Yes",
            "DSL",
            "Yes",
            "Yes",
            "Yes",
            "Yes",
            "No",
            "No",
            "Two year",
            "No",
            "Credit card (automatic)",
            60,
            45.0,
            2700.0,
        ],
    ],
    theme=gr.themes.Soft(),
)

app = gr.mount_gradio_app(app, demo, path="/ui")
