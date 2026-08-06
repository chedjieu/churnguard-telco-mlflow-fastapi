"""Smoke test: load → preprocess → shared FeatureTransformer."""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data", "raw", "Telco-Customer-Churn.csv")

df = load_data(RAW)
df = preprocess_data(df)
encoded, transformer = build_features(df, target_col="Churn")
print("OK", encoded.shape, "features=", len(transformer.feature_columns))
