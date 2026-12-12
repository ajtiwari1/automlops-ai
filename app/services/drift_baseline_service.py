import json
import os

import mlflow

from config import settings


mlflow.set_tracking_uri(settings.mlflow_tracking_uri)


def load_drift_baseline(mlflow_run_id: str) -> dict:

    if not mlflow_run_id:
        raise ValueError("MLflow run ID is missing.")

    artifact_path = mlflow.artifacts.download_artifacts(
        run_id=mlflow_run_id,
        artifact_path="drift/drift_baseline.json"
    )

    with open(artifact_path, "r", encoding="utf-8") as file:
        baseline = json.load(file)

    if not isinstance(baseline, dict) or not baseline:
        raise ValueError("Drift baseline artifact is empty or invalid.")

    return baseline