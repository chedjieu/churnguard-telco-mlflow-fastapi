"""
ChurnGuard inference — loads model + shared FeatureTransformer for train/serve parity.
"""

from __future__ import annotations

import glob
import os
from typing import Any, Dict, Optional, Tuple, Union

import mlflow
import numpy as np
import pandas as pd

from src.features.transformer import FeatureTransformer
from src.utils.config import get_settings
from src.utils.logging import setup_logging

logger = setup_logging()
settings = get_settings()

model = None
sklearn_model = None
transformer: Optional[FeatureTransformer] = None
MODEL_DIR: Optional[str] = None
_READY = False


def _resolve_model_uri(uri: str) -> str:
    """Resolve MODEL_URI; support registry aliases and local fallbacks."""
    if uri.startswith("models:/") or uri.startswith("runs:/"):
        return uri
    if uri and os.path.isdir(uri):
        return uri

    candidates = [
        uri,
        os.path.join("src", "serving", "model", "production"),
        "/app/model",
    ]
    for path in candidates:
        if path and os.path.isdir(path):
            return path

    local_model_paths = glob.glob("./mlruns/*/*/artifacts/model")
    if local_model_paths:
        return max(local_model_paths, key=os.path.getmtime)

    raise FileNotFoundError(
        f"No model found for MODEL_URI={uri!r}. "
        "Export a production model or set MODEL_URI / MLFLOW_TRACKING_URI."
    )


def _load_transformer(model_dir: str, threshold: float) -> FeatureTransformer:
    """Load FeatureTransformer from artifact next to or inside the model dir."""
    candidates = [
        os.path.join(model_dir, "preprocessing.pkl"),
        os.path.join(os.path.dirname(model_dir), "preprocessing.pkl"),
        os.path.join("artifacts", "preprocessing.pkl"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            tf = FeatureTransformer.load(path)
            tf.threshold = threshold
            return tf

    feature_file_candidates = [
        os.path.join(model_dir, "feature_columns.txt"),
        os.path.join(os.path.dirname(model_dir), "feature_columns.txt"),
    ]
    for feature_file in feature_file_candidates:
        if os.path.isfile(feature_file):
            with open(feature_file, encoding="utf-8") as f:
                feature_cols = [ln.strip() for ln in f if ln.strip()]
            return FeatureTransformer.from_feature_columns(
                feature_cols, threshold=threshold
            )

    raise FileNotFoundError(
        f"Could not locate preprocessing.pkl or feature_columns.txt near {model_dir}"
    )


def _unwrap_sklearn(model_obj: Any) -> Any:
    if model_obj is None:
        return None
    if hasattr(model_obj, "predict_proba"):
        return model_obj
    impl = getattr(model_obj, "_model_impl", None)
    if impl is not None:
        for attr in ("sklearn_model", "python_model", "xgb_model"):
            inner = getattr(impl, attr, None)
            if inner is not None and hasattr(inner, "predict_proba"):
                return inner
            if inner is not None and hasattr(inner, "predict"):
                # unwrap nested pyfunc python_model
                nested = getattr(inner, "_model_impl", None) or getattr(inner, "model", None)
                if nested is not None and hasattr(nested, "predict_proba"):
                    return nested
    return model_obj


def load_artifacts(
    model_uri: Optional[str] = None,
    threshold: Optional[float] = None,
) -> Tuple[Any, FeatureTransformer]:
    """Load model and transformer; used at import and in readiness checks."""
    global model, sklearn_model, transformer, MODEL_DIR, _READY

    cfg = get_settings()
    uri = _resolve_model_uri(model_uri or cfg.model_uri)
    thr = cfg.prediction_threshold if threshold is None else threshold

    if cfg.mlflow_tracking_uri:
        mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)

    loaded = mlflow.pyfunc.load_model(uri)
    sk_model = None
    try:
        from mlflow import sklearn as mlflow_sklearn

        sk_model = mlflow_sklearn.load_model(uri)
    except Exception:  # noqa: BLE001
        sk_model = _unwrap_sklearn(loaded)

    model_dir = uri if os.path.isdir(uri) else cfg.model_uri
    if uri.startswith("models:/"):
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            versions = client.get_latest_versions(cfg.model_name, stages=[cfg.model_stage])
            if versions:
                run_id = versions[0].run_id
                local_dir = client.download_artifacts(run_id, "")
                model_dir = local_dir
        except Exception as exc:  # noqa: BLE001
            logger.warning("Registry artifact download failed: %s", exc)
            model_dir = uri

    lookup_dir = model_dir if os.path.isdir(str(model_dir)) else uri
    tf = _load_transformer(lookup_dir, thr)
    model = loaded
    sklearn_model = sk_model
    transformer = tf
    MODEL_DIR = model_dir if isinstance(model_dir, str) else uri
    _READY = True
    logger.info("Model loaded from %s with %d features", uri, len(tf.feature_columns))
    return model, tf


def is_ready() -> bool:
    return _READY and model is not None and transformer is not None


def predict(input_dict: dict) -> str:
    """Backward-compatible string prediction."""
    result = predict_proba(input_dict)
    return str(result["prediction"])


def predict_proba(input_dict: dict) -> Dict[str, Union[str, float, int]]:
    """
    Run inference with shared transformer and training-aligned threshold.

    Returns prediction label, churn probability, and threshold used.
    """
    if not is_ready():
        load_artifacts()

    assert model is not None and transformer is not None

    df = pd.DataFrame([input_dict])
    df_enc = transformer.transform(df, include_target=False)

    proba_model = sklearn_model if sklearn_model is not None else _unwrap_sklearn(model)
    try:
        if proba_model is not None and hasattr(proba_model, "predict_proba"):
            proba = float(np.asarray(proba_model.predict_proba(df_enc))[0, 1])
        else:
            raw = model.predict(df_enc)
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            label_raw = raw[0] if isinstance(raw, (list, tuple)) else raw
            proba = float(label_raw)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Model prediction failed: {exc}") from exc

    threshold = float(transformer.threshold)
    label = 1 if proba >= threshold else 0
    prediction = "Likely to churn" if label == 1 else "Not likely to churn"
    return {
        "prediction": prediction,
        "probability": round(proba, 6),
        "threshold": threshold,
        "label": label,
    }


try:
    load_artifacts()
except Exception as exc:  # noqa: BLE001
    logger.warning("Deferred model load: %s", exc)
    _READY = False
