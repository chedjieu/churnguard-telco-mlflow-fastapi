# Architecture

ChurnGuard — telco customer churn prediction from CSV training through FastAPI + Gradio serving.

## High-Level Architecture (HLA)

```mermaid
flowchart LR
  CSV[Telco_Customer_Churn_csv]
  GE[Great_Expectations]
  Prep[preprocess_data]
  FT[FeatureTransformer]
  XGB[train_xgboost]
  MLF[MLflow_ChurnGuard]
  Exp[export_production_bundle]
  API[FastAPI_v1_predict]
  UI[Gradio_ui]

  CSV --> GE --> Prep --> FT --> XGB --> MLF --> Exp --> API
  API --> UI
```

**Serving:** `GET /health/live` · `GET /health/ready` · `POST /v1/predict` · Gradio `/ui` · default port `8000`.  
**Registry model:** `ChurnGuard` (stage `Production`). Decision threshold default `0.35`.

## LLA omitted

The platform is a linear train → register → export → serve path (`scripts/run_pipeline.py` → `scripts/export_model.py` → `src.app.main:app`). There is no multi-hop async orchestration or HITL loop, so a sequence diagram would only restate the HLA stages above. See [`AS_BUILT.md`](../AS_BUILT.md) for module-level detail.
