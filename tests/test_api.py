"""API contract tests with mocked inference."""

from fastapi.testclient import TestClient

from src.app import main as main_mod

client = TestClient(main_mod.app)


def test_liveness():
    resp = client.get("/health/live")
    assert resp.status_code == 200
    assert resp.json()["status"] == "alive"


def test_root_health():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_requires_auth_when_enabled(monkeypatch):
    monkeypatch.setattr(main_mod.settings, "auth_enabled", True)
    monkeypatch.setattr(main_mod.settings, "api_key", "secret")
    resp = client.post("/v1/predict", json=_payload())
    assert resp.status_code == 401


def test_predict_success(monkeypatch):
    monkeypatch.setattr(main_mod.settings, "auth_enabled", False)

    def fake_predict_proba(_data):
        return {
            "prediction": "Likely to churn",
            "probability": 0.82,
            "threshold": 0.35,
            "label": 1,
        }

    monkeypatch.setattr(main_mod.inference, "predict_proba", fake_predict_proba)
    resp = client.post("/v1/predict", json=_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] == "Likely to churn"
    assert body["probability"] == 0.82
    assert body["threshold"] == 0.35


def test_predict_error_returns_500(monkeypatch):
    monkeypatch.setattr(main_mod.settings, "auth_enabled", False)

    def boom(_data):
        raise RuntimeError("model failed")

    monkeypatch.setattr(main_mod.inference, "predict_proba", boom)
    resp = client.post("/predict", json=_payload())
    assert resp.status_code == 500
    assert "model failed" in resp.json()["detail"]


def _payload():
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "tenure": 1,
        "MonthlyCharges": 85.0,
        "TotalCharges": 85.0,
    }
