import argparse
import os

import numpy as np
import pandas as pd

from ml_engine.drift_baseline import generate_drift_baseline
from ml_engine.drift_detector import detect_dataset_drift


def build_synthetic_batches():
    training_rng = np.random.default_rng(42)
    training = pd.DataFrame(
        {
            "annual_income": training_rng.normal(60_000, 12_000, 5_000),
            "region": training_rng.choice(
                ["North", "South", "East", "West"],
                size=5_000,
                p=[0.25, 0.25, 0.25, 0.25],
            ),
        }
    )

    stable_rng = np.random.default_rng(43)
    stable = pd.DataFrame(
        {
            "annual_income": stable_rng.normal(60_000, 12_000, 5_000),
            "region": stable_rng.choice(
                ["North", "South", "East", "West"],
                size=5_000,
                p=[0.25, 0.25, 0.25, 0.25],
            ),
        }
    )

    shifted_rng = np.random.default_rng(44)
    shifted = pd.DataFrame(
        {
            "annual_income": shifted_rng.normal(145_000, 5_000, 5_000),
            "region": shifted_rng.choice(
                ["North", "South", "East", "West"],
                size=5_000,
                p=[0.02, 0.03, 0.05, 0.90],
            ),
        }
    )

    return training, stable, shifted


def verify_reports(baseline, stable, shifted):
    stable_report = detect_dataset_drift(baseline, stable)
    shifted_report = detect_dataset_drift(baseline, shifted)

    if stable_report["status"] != "stable":
        raise AssertionError(
            f"Stable batch classified as {stable_report['status']} "
            f"(average PSI {stable_report['average_psi']})."
        )

    if shifted_report["status"] != "significant_drift":
        raise AssertionError(
            f"Shifted batch classified as {shifted_report['status']} "
            f"(average PSI {shifted_report['average_psi']})."
        )

    print(
        "Stable batch:",
        stable_report["status"],
        "average PSI:",
        stable_report["average_psi"],
    )
    print(
        "Shifted batch:",
        shifted_report["status"],
        "average PSI:",
        shifted_report["average_psi"],
    )

    return stable_report, shifted_report


def validate_locally():
    training, stable, shifted = build_synthetic_batches()
    baseline = generate_drift_baseline(training)
    verify_reports(baseline, stable, shifted)

    insufficient = detect_dataset_drift(
        baseline,
        stable.iloc[:29],
    )
    if insufficient["production_rows"] != 29:
        raise AssertionError("The insufficient sample row count is incorrect.")

    print(
        "Local drift validation completed. "
        "The 30-row minimum is enforced by the prediction API."
    )


def validate_live_api():
    required = {
        "AUTOMLOPS_API_URL": os.getenv(
            "AUTOMLOPS_API_URL",
            "http://localhost:8000",
        ),
        "AUTOMLOPS_DEPLOYMENT_ID": os.getenv("AUTOMLOPS_DEPLOYMENT_ID"),
        "AUTOMLOPS_DATASET_ID": os.getenv("AUTOMLOPS_DATASET_ID"),
        "AUTOMLOPS_MLFLOW_RUN_ID": os.getenv("AUTOMLOPS_MLFLOW_RUN_ID"),
        "AUTOMLOPS_TARGET_COLUMN": os.getenv("AUTOMLOPS_TARGET_COLUMN"),
        "AUTOMLOPS_PROBLEM_TYPE": os.getenv("AUTOMLOPS_PROBLEM_TYPE"),
    }
    missing = [key for key, value in required.items() if not value]
    if missing:
        raise ValueError(
            "Live API validation needs environment values for: "
            + ", ".join(missing)
        )

    import requests
    from sklearn.model_selection import train_test_split

    from database import SessionLocal
    from ml_engine.dataset_loader import load_dataset
    from models import Dataset
    from services.dataset_service import download_dataset
    from services.drift_baseline_service import load_drift_baseline

    db = SessionLocal()
    try:
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == required["AUTOMLOPS_DATASET_ID"])
            .first()
        )
        if dataset is None:
            raise ValueError("Configured dataset does not exist.")
        file_path = download_dataset(dataset.storage_uri)
    finally:
        db.close()

    dataframe = load_dataset(file_path)
    baseline = load_drift_baseline(required["AUTOMLOPS_MLFLOW_RUN_ID"])
    features = list(baseline.get("features", {}))
    target_column = required["AUTOMLOPS_TARGET_COLUMN"]
    missing_columns = [
        column
        for column in [*features, target_column]
        if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Configured dataset is missing columns: {missing_columns}"
        )

    data = dataframe[features + [target_column]].dropna(
        subset=[target_column]
    )
    X = data[features]
    y = data[target_column]
    stratify = (
        y
        if required["AUTOMLOPS_PROBLEM_TYPE"] != "regression"
        else None
    )
    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify,
    )
    if len(X_train) < 30:
        raise ValueError(
            "Configured training split has fewer than 30 records."
        )

    sample_size = min(1_000, len(X_train))
    stable = X_train.sample(n=sample_size, random_state=42).reset_index(drop=True)
    shifted = stable.copy()

    for column, reference in baseline["features"].items():
        if reference["type"] == "numerical":
            shifted[column] = (
                pd.to_numeric(shifted[column], errors="coerce").fillna(0) * 3
                + 1_000
            )
        else:
            shifted[column] = "DRIFT_TEST"

    api_url = required["AUTOMLOPS_API_URL"].rstrip("/")
    endpoint = (
        f"{api_url}/api/v1/deployments/"
        f"{required['AUTOMLOPS_DEPLOYMENT_ID']}/predict"
    )
    api_token = os.getenv("AUTOMLOPS_API_TOKEN")
    headers = (
        {"Authorization": f"Bearer {api_token}"}
        if api_token
        else {}
    )

    reports = []
    for name, batch in [("stable", stable), ("shifted", shifted)]:
        json_batch = batch.replace([np.inf, -np.inf], np.nan)
        json_batch = json_batch.astype(object).where(
            pd.notna(json_batch),
            None,
        )
        response = requests.post(
            endpoint,
            json={"records": json_batch.to_dict(orient="records")},
            headers=headers,
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        drift = result["drift_monitoring"]
        if drift.get("status") != "completed":
            raise AssertionError(
                f"Live {name} drift check did not complete: {drift}"
            )
        reports.append(drift)
        print(
            f"Live {name} batch:",
            drift["drift_status"],
            "average PSI:",
            drift["average_psi"],
        )

    if reports[0]["drift_status"] != "stable":
        raise AssertionError("Live stable batch was not classified as stable.")
    if reports[1]["drift_status"] != "significant_drift":
        raise AssertionError(
            "Live shifted batch was not classified as significant drift."
        )

    print(
        "Live validation creates prediction metrics and drift-history "
        "records for the configured deployment."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Validate PSI drift detection locally or against an API."
    )
    parser.add_argument(
        "--api",
        action="store_true",
        help=(
            "Send prediction requests to a configured deployment. "
            "This updates its prediction metrics and drift history."
        ),
    )
    args = parser.parse_args()

    if args.api:
        validate_live_api()
    else:
        validate_locally()


if __name__ == "__main__":
    main()
