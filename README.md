# Telco Customer Churn Prediction Platform

**Product:** ChurnGuard  
**Folder:** `13.telco-customer-churn-prediction-platform(anasRiad)`  
**Short name / package:** `churnguard-ml`  
**API:** ChurnGuard API  
**MLflow experiment:** `churnguard-prod`  
**Docker image:** `anasriad8/churnguard-inference-api`  
**As-built docs:** [AS_BUILT.md](AS_BUILT.md) · Architecture: [docs/architecture.md](docs/architecture.md) · Plan: [.cursor/plan.md](.cursor/plan.md)

Predict which telecom customers are likely to churn so retention teams can intervene early — from training through a production-style inference API.

## What it does

1. **Train** an XGBoost churn model (`scripts/run_pipeline.py`)
2. **Validate** data with Great Expectations
3. **Track & register** models with MLflow (`ChurnGuard` registry name)
4. **Serve** predictions via FastAPI (`/v1/predict`) + Gradio UI (`/ui`)
5. **Ship** a Docker image and optionally redeploy to AWS ECS Fargate

## Quick start

```bash
# Preferred (locked):
uv sync --extra dev
# Or: pip install -r requirements.txt && pip install -e ".[dev]"

# Seed the production model bundle used by Docker / local serving
uv run python scripts/export_model.py --from-bundled
# Or: python scripts/export_model.py --from-bundled

# Run API
export MODEL_URI=src/serving/model/production   # Windows: set MODEL_URI=...
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

- Health: `GET /health/live`, `GET /health/ready`
- Predict: `POST /v1/predict` (also `/predict`)
- UI: `/ui`
- Optional auth: set `CHURNGUARD_API_KEY` and send header `X-API-Key`

### Train

```bash
python scripts/run_pipeline.py \
  --input data/raw/Telco-Customer-Churn.csv \
  --target Churn \
  --experiment churnguard-prod
```

This logs metrics/artifacts, registers `ChurnGuard` in the MLflow Model Registry (stage `Production` by default), and exports `src/serving/model/production`.

### Tests & lint

```bash
ruff check src tests scripts
pytest
```

### Docker

```bash
python scripts/export_model.py --from-bundled
docker build -t churnguard/inference-api -f Dockerfile .
docker run -p 8000:8000 -e PREDICTION_THRESHOLD=0.35 churnguard/inference-api
```

## CI gates

GitHub Actions uses `uv sync --frozen --extra dev`, ruff, pytest, PR Docker build (no push), and on `main` Docker Hub push + optional ECS redeploy. Dependabot watches `uv` + Actions weekly. Lockfile: `uv.lock` (Docker still can use `requirements.txt`).

## Architecture

Mermaid HLA (CSV→GE→train→MLflow→FastAPI+Gradio): [`docs/architecture.md`](docs/architecture.md)

| Layer | Path |
|-------|------|
| Shared transforms | `src/features/transformer.py` |
| Training | `scripts/run_pipeline.py`, `src/models/train.py` |
| Serving | `src/serving/inference.py`, `src/app/main.py` |
| Model export | `scripts/export_model.py` |
| IaC | `infra/terraform/` |
| CI/CD | `.github/workflows/ci.yml` |

Training and serving share one `FeatureTransformer` (persisted as `preprocessing.pkl`). Inference uses `predict_proba` with the same threshold as training (default **0.35**) and returns probability + label.

## Configuration

| Env var | Purpose |
|---------|---------|
| `MODEL_URI` | Local path, `runs:/...`, or `models:/ChurnGuard/Production` |
| `PREDICTION_THRESHOLD` | Decision threshold (default `0.35`) |
| `CHURNGUARD_API_KEY` | API key for `/predict` |
| `CHURNGUARD_AUTH_ENABLED` | `true`/`false` (defaults on when key is set) |
| `MLFLOW_TRACKING_URI` | Tracking server / file store |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Optional OpenTelemetry OTLP endpoint |
| `LOG_LEVEL` | Logging level |

## AWS deploy

See [infra/terraform/README.md](infra/terraform/README.md). CI builds/pushes the image on `main` and force-redeploys ECS when `ECS_CLUSTER` / `ECS_SERVICE` repository variables are set.

## Project layout

```
src/
  app/           # FastAPI + Gradio
  data/          # load + preprocess
  features/      # shared FeatureTransformer
  models/        # training helpers
  serving/       # inference + production model bundle
  utils/         # validation, config, logging
scripts/         # train, export, smoke tests
tests/           # pytest suite
infra/terraform/ # ECS + ALB
```
