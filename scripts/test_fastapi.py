"""Smoke-test a running ChurnGuard API (server must already be up)."""

import json
import os
import urllib.request

API_URL = os.getenv("CHURNGUARD_URL", "http://127.0.0.1:8000/v1/predict")
API_KEY = os.getenv("CHURNGUARD_API_KEY", "")

payload = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "tenure": 1,
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}

data = json.dumps(payload).encode("utf-8")
headers = {"Content-Type": "application/json"}
if API_KEY:
    headers["X-API-Key"] = API_KEY

req = urllib.request.Request(API_URL, data=data, headers=headers, method="POST")
with urllib.request.urlopen(req) as resp:
    print(resp.status, resp.read().decode())
