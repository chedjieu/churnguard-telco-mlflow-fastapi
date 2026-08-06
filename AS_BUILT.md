# AS_BUILT — ChurnGuard (Telco Customer Churn Prediction Platform)

**Document status:** As-built after modernization (2026-08-02)  
**Clean project folder:** `Telco_Customer_Churn_Prediction_Platform`  
**Package / short name:** `churnguard-ml`  
**Source plan:** [.cursor/plan.md](.cursor/plan.md) — *Telco Churn MLOps — Project Review & Modernization Plan*

This file describes what is actually present in the repository after implementing the modernization plan. Prefer this over older README/CLAUDE notes when they disagree.

---

## 1. Product identity (as built)

| Item | Value |
|------|--------|
| Project title | Telco Customer Churn Prediction Platform |
| Product / API name | ChurnGuard API |
| Python package | `churnguard-ml` (`pyproject.toml`) |
| MLflow experiment (default) | `churnguard-prod` |
| Registered model name | `ChurnGuard` |
| Docker image (CI) | `anasriad8/churnguard-inference-api` |
| Folder (legacy) | `2.telco_customer_churn_ML` |

---

## 2. Runtime architecture (as built)

```text
Raw CSV
  -> Great Expectations (validate_telco_data)
  -> preprocess_data
  -> FeatureTransformer (fit + persist preprocessing.pkl)
  -> XGBoost (train_xgboost)
  -> MLflow log + Model Registry (ChurnGuard / Production)
  -> export src/serving/model/production
  -> Docker /app/model
  -> FastAPI (/v1/predict) + Gradio (/ui)
```

### Training

| Step | Implementation |
|------|----------------|
| Entry | `scripts/run_pipeline.py` |
| Load | `src/data/load_data.py` |
| Validate | `src/utils/validate_data.py` (Great Expectations) |
| Preprocess | `src/data/preprocess.py` |
| Features | `src/features/build_features.py` → `src/features/transformer.py` |
| Train | `src/models/train.py` (`train_xgboost`) |
| Eval threshold | `0.35` (CLI `--threshold`) |
| Registry | Registers `ChurnGuard`, transitions to `Production` by default |
| Export | `scripts/export_model.py` → `src/serving/model/production` |

### Serving

| Step | Implementation |
|------|----------------|
| App | `src/app/main.py` (`src.app.app:app` re-exports for compatibility) |
| Inference | `src/serving/inference.py` |
| Transform | Loads `FeatureTransformer` from `preprocessing.pkl` (or `feature_columns.txt` fallback) |
| Decision | `predict_proba` + `PREDICTION_THRESHOLD` / transformer.threshold (default **0.35**) |
| Response | `{ prediction, probability, threshold, label }` |
| Model URI | `MODEL_URI` — path, `runs:/...`, or `models:/ChurnGuard/Production` |

---

## 3. HTTP surface (as built)

| Method | Path | Notes |
|--------|------|--------|
| GET | `/` | Legacy ALB-style health `{"status":"ok"}` |
| GET | `/health/live` | Liveness |
| GET | `/health/ready` | Readiness (model loaded) |
| POST | `/predict` | Same as v1 (auth optional) |
| POST | `/v1/predict` | Versioned predict |
| UI | `/ui` | Gradio |

**Request schema:** includes `SeniorCitizen` (0/1) plus demographics, services, contract, charges.

**Auth:** `X-API-Key` when `CHURNGUARD_API_KEY` / `CHURNGUARD_AUTH_ENABLED` is set.

**Errors:** prediction failures return HTTP **500** with `detail` (not 200 + `error` JSON).

---

## 4. Configuration (as built)

See `.env.example`. Primary env vars:

| Variable | Role |
|----------|------|
| `MODEL_URI` | Model path or registry URI |
| `PREDICTION_THRESHOLD` | Decision threshold (default `0.35`) |
| `MLFLOW_TRACKING_URI` | Tracking store |
| `MLFLOW_MODEL_NAME` / `MLFLOW_MODEL_STAGE` | Registry lookup |
| `CHURNGUARD_API_KEY` / `CHURNGUARD_AUTH_ENABLED` | API auth |
| `LOG_LEVEL` | Structured JSON logger |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Optional OpenTelemetry |

---

## 5. Packaging & quality gates (as built)

| Artifact | Purpose |
|----------|---------|
| `pyproject.toml` | Installable package, pytest/ruff config |
| `requirements.txt` | Pinned runtime (+ pytest/ruff/httpx for CI) including `xgboost`, `gradio`, OTel |
| `tests/` | Preprocess, FeatureTransformer parity, threshold, API contract |
| `.github/workflows/ci.yml` | lint → pytest → Docker build/push → optional ECS force deploy |
| `infra/terraform/` | ECS Fargate + ALB + security groups + CloudWatch |

**Verification recorded at build time:** `ruff check` clean; **12** pytest tests passed.

---

## 6. Container & model bundle (as built)

| Item | As built |
|------|----------|
| Dockerfile | `Dockerfile` — Python 3.11-slim, `PYTHONPATH=/app`, serves `src.app.main:app` |
| Model in image | Copied from `src/serving/model/production` → `/app/model` |
| Seed without retrain | `python scripts/export_model.py --from-bundled` (from historical run `3b1a4122…`) |
| Promote from registry | `python scripts/export_model.py --model-name ChurnGuard --stage Production` |
| Healthcheck | Hits `/health/live` |

Hard-coded run-id `COPY` paths were removed from the Dockerfile in favor of the `production/` bundle.

---

## 7. Plan items vs as-built

| Plan todo | Status | As-built notes |
|-----------|--------|----------------|
| Naming (ChurnGuard) | Done | README, API, experiment, image, CLAUDE.md |
| Train/serve parity + threshold + SeniorCitizen + probability | Done | Shared `FeatureTransformer`; API returns probability |
| Packaging (`pyproject.toml`, pinned deps) | Done | Editable install `pip install -e ".[dev]"` |
| pytest + CI gates | Done | Lint/test before push; ECS deploy when vars set |
| Model Registry promotion | Done | Register + stage + export script; Docker uses `production/` |
| Prod hardening | Done (baseline) | API key, JSON logs, request IDs, live/ready, OTel hook, Terraform, ECS CI step |

**Not fully enterprise-complete (explicitly out of as-built scope or partial):** remote MLflow server by default (still file store locally), DVC/feature store, WAF/private subnets, rate limiting, blue/green, CODEOWNERS/SLO runbooks, dependency/container scanning in CI.

---

## 8. Key paths (quick index)

```text
AS_BUILT.md                 <- this document
.cursor/plan.md             <- original modernization plan (source of truth for intent)
README.md / CLAUDE.md       <- operator docs (updated to ChurnGuard)
src/features/transformer.py <- shared train/serve encoder
src/serving/inference.py    <- model load + predict_proba
src/app/main.py             <- FastAPI + Gradio
scripts/run_pipeline.py     <- training + registry
scripts/export_model.py     <- production bundle export
tests/                      <- automated tests
infra/terraform/            <- AWS ECS/ALB
.github/workflows/ci.yml    <- CI/CD
src/serving/model/production/ <- Docker bake source
```

---

## 9. Operator smoke commands

```bash
pip install -r requirements.txt
pip install -e ".[dev]"
python scripts/export_model.py --from-bundled
ruff check src tests scripts
pytest
# Windows:
set MODEL_URI=src/serving/model/production
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```
