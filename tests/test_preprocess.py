import pandas as pd

from src.data.preprocess import preprocess_data


def test_preprocess_maps_churn_and_total_charges():
    df = pd.DataFrame(
        {
            "customerID": ["a"],
            "gender": ["Male"],
            "SeniorCitizen": [1],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "tenure": [1],
            "PhoneService": ["Yes"],
            "MultipleLines": ["No"],
            "InternetService": ["DSL"],
            "OnlineSecurity": ["No"],
            "OnlineBackup": ["No"],
            "DeviceProtection": ["No"],
            "TechSupport": ["No"],
            "StreamingTV": ["No"],
            "StreamingMovies": ["No"],
            "Contract": ["Month-to-month"],
            "PaperlessBilling": ["Yes"],
            "PaymentMethod": ["Electronic check"],
            "MonthlyCharges": [29.85],
            "TotalCharges": [" "],
            "Churn": ["Yes"],
        }
    )
    out = preprocess_data(df)
    assert "customerID" not in out.columns
    assert out.loc[0, "Churn"] == 1
    assert out.loc[0, "TotalCharges"] == 0.0
    assert int(out.loc[0, "SeniorCitizen"]) == 1
