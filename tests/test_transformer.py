"""Unit tests for shared FeatureTransformer train/serve parity."""

import tempfile
from pathlib import Path

import pandas as pd

from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.features.transformer import FeatureTransformer


def _sample_raw_df(n: int = 5) -> pd.DataFrame:
    rows = []
    contracts = ["Month-to-month", "One year", "Two year"]
    for i in range(n):
        rows.append(
            {
                "customerID": f"C{i}",
                "gender": "Male" if i % 2 == 0 else "Female",
                "SeniorCitizen": i % 2,
                "Partner": "Yes" if i % 3 == 0 else "No",
                "Dependents": "No",
                "tenure": 1 + i,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic" if i % 2 else "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": contracts[i % 3],
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 70.0 + i,
                "TotalCharges": 70.0 + i,
                "Churn": "Yes" if i % 4 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


def test_fit_transform_produces_expected_columns():
    df = preprocess_data(_sample_raw_df(6))
    encoded, tf = build_features(df, target_col="Churn")
    assert "Churn" in encoded.columns
    assert "SeniorCitizen" in tf.feature_columns
    assert "Contract_One year" in tf.feature_columns
    assert "Contract_Two year" in tf.feature_columns
    assert "Contract_Month-to-month" not in tf.feature_columns  # drop_first baseline


def test_single_row_encoding_matches_batch():
    df = preprocess_data(_sample_raw_df(6))
    _, tf = build_features(df, target_col="Churn")

    batch = tf.transform(df.drop(columns=["Churn"]), include_target=False)
    # Single-row for a non-baseline contract must set the correct dummy
    row = df.iloc[[2]].drop(columns=["Churn"])
    single = tf.transform(row, include_target=False)
    assert list(single.columns) == list(batch.columns)
    pd.testing.assert_series_equal(
        single.iloc[0].astype(float),
        batch.iloc[2].astype(float),
        check_names=False,
    )


def test_transformer_roundtrip_joblib():
    df = preprocess_data(_sample_raw_df(4))
    _, tf = build_features(df, target_col="Churn")
    tf.threshold = 0.35
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "preprocessing.pkl"
        tf.save(str(path))
        loaded = FeatureTransformer.load(str(path))
    assert loaded.feature_columns == tf.feature_columns
    assert loaded.threshold == 0.35


def test_from_feature_columns_legacy():
    cols = ["gender", "SeniorCitizen", "Contract_One year", "Contract_Two year"]
    tf = FeatureTransformer.from_feature_columns(cols, threshold=0.4)
    row = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "PhoneService": "Yes",
                "PaperlessBilling": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaymentMethod": "Mailed check",
                "tenure": 12,
                "MonthlyCharges": 50.0,
                "TotalCharges": 600.0,
            }
        ]
    )
    out = tf.transform(row)
    assert list(out.columns) == cols
    assert out.loc[0, "Contract_One year"] == 1
    assert out.loc[0, "Contract_Two year"] == 0
