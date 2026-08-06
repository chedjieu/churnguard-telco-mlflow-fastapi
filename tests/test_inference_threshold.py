"""Ensure predict_proba applies the configured threshold (not hard 0.5)."""

from src.features.transformer import FeatureTransformer
from src.serving import inference


class _ProbaModel:
    def predict_proba(self, X):
        # Always return 0.40 probability of churn
        import numpy as np

        n = len(X)
        return np.column_stack([np.ones(n) * 0.60, np.ones(n) * 0.40])


def test_threshold_035_labels_positive():
    tf = FeatureTransformer.from_feature_columns(
        ["gender", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"],
        threshold=0.35,
    )
    inference.transformer = tf
    inference.model = _ProbaModel()
    inference._READY = True

    result = inference.predict_proba(
        {
            "gender": "Male",
            "SeniorCitizen": 0,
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
            "Contract": "Month-to-month",
            "PaymentMethod": "Mailed check",
            "tenure": 1,
            "MonthlyCharges": 50.0,
            "TotalCharges": 50.0,
        }
    )
    assert result["probability"] == 0.4
    assert result["label"] == 1
    assert result["prediction"] == "Likely to churn"


def test_threshold_05_labels_negative():
    tf = FeatureTransformer.from_feature_columns(
        ["gender", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"],
        threshold=0.5,
    )
    inference.transformer = tf
    inference.model = _ProbaModel()
    inference._READY = True

    result = inference.predict_proba(
        {
            "gender": "Male",
            "SeniorCitizen": 0,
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
            "Contract": "Month-to-month",
            "PaymentMethod": "Mailed check",
            "tenure": 1,
            "MonthlyCharges": 50.0,
            "TotalCharges": 50.0,
        }
    )
    assert result["label"] == 0
    assert result["prediction"] == "Not likely to churn"
