"""
Shared FeatureTransformer for train/serve parity.

Fits category schemas once during training and applies the same encoding
at serving time, including single-row inference (no get_dummies drop_first skew).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import joblib
import pandas as pd

# Deterministic binary maps (must stay stable across train and serve)
BINARY_MAP: Dict[str, Dict[str, int]] = {
    "gender": {"Female": 0, "Male": 1},
    "Partner": {"No": 0, "Yes": 1},
    "Dependents": {"No": 0, "Yes": 1},
    "PhoneService": {"No": 0, "Yes": 1},
    "PaperlessBilling": {"No": 0, "Yes": 1},
}

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

# Full category sets for multi-level features (alphabetical; first is drop_first baseline)
MULTI_CATEGORY_SCHEMA: Dict[str, List[str]] = {
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


class FeatureTransformer:
    """Fit-once, transform-anywhere feature encoder for ChurnGuard."""

    def __init__(
        self,
        feature_columns: Optional[List[str]] = None,
        binary_map: Optional[Dict[str, Dict[str, int]]] = None,
        multi_categories: Optional[Dict[str, List[str]]] = None,
        target_col: str = "Churn",
        threshold: float = 0.35,
    ):
        self.feature_columns = feature_columns or []
        self.binary_map = binary_map or dict(BINARY_MAP)
        self.multi_categories = multi_categories or {
            k: list(v) for k, v in MULTI_CATEGORY_SCHEMA.items()
        }
        self.target_col = target_col
        self.threshold = threshold
        self._fitted = bool(feature_columns)

    def fit(self, df: pd.DataFrame, target_col: Optional[str] = None) -> "FeatureTransformer":
        """Learn feature column order from a training dataframe."""
        if target_col is not None:
            self.target_col = target_col
        encoded = self._transform_raw(df, include_target=True)
        self.feature_columns = [
            c for c in encoded.columns if c != self.target_col
        ]
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame, include_target: bool = False) -> pd.DataFrame:
        """Transform raw/preprocessed customer rows into model features."""
        if not self._fitted and not self.feature_columns:
            raise RuntimeError("FeatureTransformer must be fit before transform")
        out = self._transform_raw(df, include_target=include_target)
        cols = list(self.feature_columns)
        if include_target and self.target_col in out.columns:
            cols = cols + [self.target_col]
        return out.reindex(columns=cols, fill_value=0)

    def fit_transform(self, df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
        self.fit(df, target_col=target_col)
        return self.transform(df, include_target=True)

    def _transform_raw(self, df: pd.DataFrame, include_target: bool) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip()

        for c in NUMERIC_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        for col, mapping in self.binary_map.items():
            if col in df.columns:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.strip()
                    .map(mapping)
                    .astype("Int64")
                    .fillna(0)
                    .astype(int)
                )

        dummy_frames = []
        drop_cols = []
        for col, categories in self.multi_categories.items():
            if col not in df.columns:
                continue
            drop_cols.append(col)
            values = df[col].astype(str).str.strip()
            # drop_first: skip categories[0] (alphabetical baseline)
            kept = categories[1:]
            for cat in kept:
                dummy_frames.append(
                    pd.Series((values == cat).astype(int), name=f"{col}_{cat}", index=df.index)
                )

        if drop_cols:
            df = df.drop(columns=drop_cols)
        if dummy_frames:
            df = pd.concat([df] + dummy_frames, axis=1)

        bool_cols = df.select_dtypes(include=["bool"]).columns
        if len(bool_cols) > 0:
            df[bool_cols] = df[bool_cols].astype(int)

        if not include_target and self.target_col in df.columns:
            df = df.drop(columns=[self.target_col])

        # Drop leftover object columns that were not encoded
        leftover = [
            c for c in df.select_dtypes(include=["object"]).columns
            if c != self.target_col
        ]
        if leftover:
            df = df.drop(columns=leftover)

        return df

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "FeatureTransformer":
        obj = joblib.load(path)
        if isinstance(obj, cls):
            return obj
        # Backward-compatible dict artifact from older pipeline runs
        if isinstance(obj, dict) and "feature_columns" in obj:
            return cls(
                feature_columns=list(obj["feature_columns"]),
                target_col=obj.get("target", "Churn"),
                threshold=float(obj.get("threshold", 0.35)),
            )
        raise TypeError(f"Unsupported preprocessing artifact type: {type(obj)}")

    @classmethod
    def from_feature_columns(
        cls,
        feature_columns: List[str],
        threshold: float = 0.35,
        target_col: str = "Churn",
    ) -> "FeatureTransformer":
        """Build a transformer from a saved feature column list (legacy models)."""
        return cls(
            feature_columns=list(feature_columns),
            threshold=threshold,
            target_col=target_col,
        )
