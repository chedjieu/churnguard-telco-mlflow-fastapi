#!/usr/bin/env python3
"""ChurnGuard training pipeline: load → validate → preprocess → features → train → register."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mlflow
import mlflow.sklearn
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.load_data import load_data
from src.data.preprocess import preprocess_data
from src.features.build_features import build_features
from src.models.train import train_xgboost
from src.utils.validate_data import validate_telco_data

REGISTERED_MODEL_NAME = "ChurnGuard"


def main(args: argparse.Namespace) -> None:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mlruns_path = args.mlflow_uri or f"file://{project_root}/mlruns"
    mlflow.set_tracking_uri(mlruns_path)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run() as run:
        mlflow.log_param("model", "xgboost")
        mlflow.log_param("threshold", args.threshold)
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("registered_model_name", args.registered_model_name)

        print("Loading data...")
        df = load_data(args.input)
        print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        print("Validating data quality...")
        is_valid, failed = validate_telco_data(df)
        mlflow.log_metric("data_quality_pass", int(is_valid))
        if not is_valid:
            mlflow.log_text(json.dumps(failed, indent=2), artifact_file="failed_expectations.json")
            raise ValueError(f"Data quality check failed: {failed}")
        print("Data validation passed.")

        print("Preprocessing data...")
        df = preprocess_data(df)
        processed_path = os.path.join(project_root, "data", "processed", "telco_churn_processed.csv")
        os.makedirs(os.path.dirname(processed_path), exist_ok=True)
        df.to_csv(processed_path, index=False)

        print("Building features...")
        target = args.target
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")

        df_enc, transformer = build_features(df, target_col=target)
        transformer.threshold = args.threshold

        artifacts_dir = os.path.join(project_root, "artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)
        feature_cols = list(transformer.feature_columns)

        with open(os.path.join(artifacts_dir, "feature_columns.json"), "w", encoding="utf-8") as f:
            json.dump(feature_cols, f)

        mlflow.log_text("\n".join(feature_cols), artifact_file="feature_columns.txt")
        preprocessing_path = os.path.join(artifacts_dir, "preprocessing.pkl")
        transformer.save(preprocessing_path)
        mlflow.log_artifact(preprocessing_path)
        print(f"Saved {len(feature_cols)} feature columns and FeatureTransformer")

        print("Splitting data...")
        X = df_enc.drop(columns=[target])
        y = df_enc[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, stratify=y, random_state=42
        )

        scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        print(f"Class imbalance ratio: {scale_pos_weight:.2f}")

        print("Training XGBoost model...")
        t0 = time.time()
        model, model_params = train_xgboost(X_train, y_train, scale_pos_weight=scale_pos_weight)
        train_time = time.time() - t0
        mlflow.log_metric("train_time", train_time)
        for k, v in model_params.items():
            if isinstance(v, (int, float, str, bool)):
                mlflow.log_param(f"xgb_{k}", v)

        print("Evaluating model...")
        t1 = time.time()
        proba = model.predict_proba(X_test)[:, 1]
        y_pred = (proba >= args.threshold).astype(int)
        pred_time = time.time() - t1
        mlflow.log_metric("pred_time", pred_time)

        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, proba)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)
        mlflow.log_metric("roc_auc", roc_auc)
        print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f} | ROC AUC: {roc_auc:.3f}")

        print("Logging and registering model...")
        model_info = mlflow.sklearn.log_model(model, artifact_path="model")

        if args.register_model:
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            try:
                client.create_registered_model(args.registered_model_name)
            except Exception:
                pass

            mv = client.create_model_version(
                name=args.registered_model_name,
                source=model_info.model_uri,
                run_id=run.info.run_id,
            )
            if args.model_stage:
                client.transition_model_version_stage(
                    name=args.registered_model_name,
                    version=mv.version,
                    stage=args.model_stage,
                    archive_existing_versions=True,
                )
                print(
                    f"Registered {args.registered_model_name} v{mv.version} → stage={args.model_stage}"
                )
                print(f"Serve with MODEL_URI=models:/{args.registered_model_name}/{args.model_stage}")

        # Also export a production bundle for Docker bake
        if args.export_production:
            export_dir = os.path.join(os.path.dirname(__file__))
            if export_dir not in sys.path:
                sys.path.insert(0, export_dir)
            from export_model import export_run_to_production

            export_run_to_production(run.info.run_id, project_root)

        print(classification_report(y_test, y_pred, digits=3))
        print(f"Run ID: {run.info.run_id}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Run ChurnGuard training pipeline")
    p.add_argument("--input", type=str, required=True, help="path to CSV")
    p.add_argument("--target", type=str, default="Churn")
    p.add_argument("--threshold", type=float, default=0.35)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--experiment", type=str, default="churnguard-prod")
    p.add_argument("--mlflow_uri", type=str, default=None)
    p.add_argument("--registered_model_name", type=str, default=REGISTERED_MODEL_NAME)
    p.add_argument("--register_model", action="store_true", default=True)
    p.add_argument("--no_register_model", action="store_false", dest="register_model")
    p.add_argument("--model_stage", type=str, default="Production")
    p.add_argument("--export_production", action="store_true", default=True)
    p.add_argument("--no_export_production", action="store_false", dest="export_production")
    args = p.parse_args()
    main(args)
