"""Feature engineering entry point — delegates to shared FeatureTransformer."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd

from src.features.transformer import FeatureTransformer


def build_features(
    df: pd.DataFrame,
    target_col: str = "Churn",
    transformer: Optional[FeatureTransformer] = None,
) -> Tuple[pd.DataFrame, FeatureTransformer]:
    """
    Apply feature engineering and return (encoded_df, fitted_transformer).

    Training should persist the returned transformer for serving parity.
    """
    if transformer is None:
        transformer = FeatureTransformer(target_col=target_col)
        encoded = transformer.fit_transform(df, target_col=target_col)
    else:
        encoded = transformer.transform(df, include_target=target_col in df.columns)
    return encoded, transformer
