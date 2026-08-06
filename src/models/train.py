"""XGBoost training helpers for ChurnGuard."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd
from xgboost import XGBClassifier

DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 301,
    "learning_rate": 0.034,
    "max_depth": 7,
    "subsample": 0.95,
    "colsample_bytree": 0.98,
    "n_jobs": -1,
    "random_state": 42,
    "eval_metric": "logloss",
}


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[XGBClassifier, Dict[str, Any]]:
    """Train an XGBoost classifier with production hyperparameters."""
    model_params = dict(DEFAULT_XGB_PARAMS)
    if params:
        model_params.update(params)
    if scale_pos_weight is None:
        neg = int((y_train == 0).sum())
        pos = int((y_train == 1).sum())
        scale_pos_weight = (neg / pos) if pos else 1.0
    model_params["scale_pos_weight"] = scale_pos_weight

    model = XGBClassifier(**model_params)
    model.fit(X_train, y_train)
    return model, model_params
