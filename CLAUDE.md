# CLAUDE.md

Guidance for working in the **ChurnGuard** (`churnguard-ml`) repository.

## Commands

### Training Pipeline
```bash
python scripts/run_pipeline.py --input data/raw/Telco-Customer-Churn.csv --target Churn

python scripts/prepare_processed_data.py

# Export registry / run / bundled artifacts into the Docker production path
python scripts/export_model.py --from-bundled
python scripts/export_model.py --model-name ChurnGuard --stage Production
```

### Testing
```bash
pytest
ruff check src tests scripts
python scripts/test_fastapi.py
```

### Local Development
```bash
python scripts/export_model.py --from-bundled
set MODEL_URI=src/serving/model/production
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

### Docker
```bash
python scripts/export_model.py --from-bundled
docker build -t churnguard/inference-api -f Dockerfile .
docker run -p 8000:8000 churnguard/inference-api
```

## Architecture Overview

**Product names**
- Title: Telco Customer Churn Prediction Platform
- API: ChurnGuard API
- Experiment: `churnguard-prod`
- Registered model: `ChurnGuard`
- Image: `anasriad8/churnguard-inference-api`

**Training** (`scripts/run_pipeline.py`):
Load → Great Expectations → preprocess → `FeatureTransformer` → XGBoost → MLflow log + Model Registry → export `src/serving/model/production`

**Serving** (`src/app/main.py` + `src/serving/inference.py`):
FastAPI `/v1/predict` + Gradio `/ui` → load model (`MODEL_URI`) → shared transformer → `predict_proba` + threshold → label + probability

## Key Implementation Details

- Shared transforms live in `src/features/transformer.py` (no serve-time `get_dummies` skew)
- Default threshold: `0.35` (`PREDICTION_THRESHOLD`)
- Health: `/health/live`, `/health/ready` (ALB may use either; Terraform uses live)
- Auth: `X-API-Key` when `CHURNGUARD_API_KEY` / `CHURNGUARD_AUTH_ENABLED` set
- IaC: `infra/terraform` (ECS Fargate + ALB)
- CI: lint + pytest, then Docker Hub push + optional ECS force deploy
