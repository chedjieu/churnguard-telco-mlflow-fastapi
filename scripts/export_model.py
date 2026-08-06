#!/usr/bin/env python3
"""Export an MLflow run or registry model into src/serving/model/production for Docker."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Optional


def export_run_to_production(run_id: str, project_root: Optional[str] = None) -> Path:
    """Copy model + feature artifacts from a run into the production bundle path."""
    import mlflow
    from mlflow.tracking import MlflowClient

    root = Path(project_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or f"file://{(root / 'mlruns').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    dest = root / "src" / "serving" / "model" / "production"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    local_model = client.download_artifacts(run_id, "model", dst_path=str(dest / "_tmp"))
    model_src = Path(local_model)
    # Flatten into production/
    for item in model_src.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    shutil.rmtree(dest / "_tmp", ignore_errors=True)

    # Sidecar artifacts
    for artifact in ("feature_columns.txt", "preprocessing.pkl"):
        try:
            downloaded = client.download_artifacts(run_id, artifact, dst_path=str(dest / "_art"))
            src = Path(downloaded)
            if src.is_dir():
                candidate = src / artifact
                if candidate.exists():
                    shutil.copy2(candidate, dest / artifact)
            elif src.exists():
                shutil.copy2(src, dest / artifact)
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not export {artifact}: {exc}")
        finally:
            shutil.rmtree(dest / "_art", ignore_errors=True)

    # Persist pointer for CI/CD
    (dest / "RUN_ID").write_text(run_id, encoding="utf-8")
    print(f"Exported run {run_id} -> {dest}")
    return dest


def export_registry_to_production(
    model_name: str = "ChurnGuard",
    stage: str = "Production",
    project_root: Optional[str] = None,
) -> Path:
    import mlflow
    from mlflow.tracking import MlflowClient

    root = Path(project_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or f"file://{(root / 'mlruns').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    versions = client.get_latest_versions(model_name, stages=[stage])
    if not versions:
        raise RuntimeError(f"No model versions for {model_name} at stage={stage}")
    return export_run_to_production(versions[0].run_id, project_root=str(root))


def seed_production_from_bundled_run(
    run_id: str = "3b1a41221fc44548aed629fa42b762e0",
    project_root: Optional[str] = None,
) -> Path:
    """Copy the historically bundled run into production/ (no MLflow server needed)."""
    root = Path(project_root or os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    src = root / "src" / "serving" / "model" / run_id / "artifacts"
    dest = root / "src" / "serving" / "model" / "production"
    if not src.exists():
        raise FileNotFoundError(f"Bundled run artifacts not found: {src}")

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    model_src = src / "model"
    for item in model_src.iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    for name in ("feature_columns.txt", "preprocessing.pkl"):
        artifact = src / name
        if artifact.exists():
            shutil.copy2(artifact, dest / name)

    # Prefer a FeatureTransformer pickle when joblib/src are available; otherwise
    # serving falls back to feature_columns.txt via FeatureTransformer.from_feature_columns.
    try:
        sys.path.append(str(root))
        from src.features.transformer import FeatureTransformer

        feature_file = dest / "feature_columns.txt"
        feature_cols = [
            ln.strip()
            for ln in feature_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        tf = FeatureTransformer.from_feature_columns(feature_cols, threshold=0.35)
        tf.save(str(dest / "preprocessing.pkl"))
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: left legacy preprocessing.pkl in place ({exc})")

    (dest / "RUN_ID").write_text(run_id, encoding="utf-8")
    print(f"Seeded production bundle from bundled run {run_id} -> {dest}")
    return dest


if __name__ == "__main__":
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    parser = argparse.ArgumentParser(description="Export ChurnGuard model to production bundle")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="ChurnGuard")
    parser.add_argument("--stage", type=str, default="Production")
    parser.add_argument(
        "--from-bundled",
        action="store_true",
        help="Seed production/ from the checked-in historical run artifacts",
    )
    args = parser.parse_args()

    if args.from_bundled:
        seed_production_from_bundled_run(args.run_id or "3b1a41221fc44548aed629fa42b762e0")
    elif args.run_id:
        export_run_to_production(args.run_id)
    else:
        export_registry_to_production(args.model_name, args.stage)
