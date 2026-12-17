
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient

from config import settings
import json
import tempfile
import os


mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

client = MlflowClient(
    tracking_uri=settings.mlflow_tracking_uri
)


def check_mlflow():
    client.search_experiments(max_results=1)
    return True


def get_or_create_experiment():
    experiment = client.get_experiment_by_name(
        settings.mlflow_experiment_name
    )

    if experiment is None:
        return client.create_experiment(
            settings.mlflow_experiment_name
        )

    return experiment.experiment_id


def log_training_results(
    dataset_id: str,
    training_plan: dict,
    report: dict,
    trained_models: dict,
    drift_baseline: dict | None = None,
):
    if drift_baseline is None:
        drift_baseline = {}

    experiment_id = get_or_create_experiment()

    logged_runs = []

    for result in report["model_results"]:

        if result["status"] != "success":
            continue

        algorithm = result["algorithm"]
        model = trained_models[algorithm]

        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=f"{algorithm}-{dataset_id[:8]}",
        ):
            with tempfile.TemporaryDirectory() as temp_dir:

                baseline_path = os.path.join(
                    temp_dir,
                    "drift_baseline.json"
                )

                with open(baseline_path, "w") as file:
                    json.dump(
                        drift_baseline,
                        file,
                        indent=2,
                        allow_nan=False
                    )

                mlflow.log_artifact(
                    baseline_path,
                    artifact_path="drift"
                )

                feature_selection = report.get(
                    "feature_selection",
                    training_plan.get("feature_selection", {}),
                )
                feature_selection_path = os.path.join(
                    temp_dir,
                    "feature_selection_report.json",
                )
                with open(feature_selection_path, "w") as file:
                    json.dump(
                        {
                            "selected_features": training_plan.get(
                                "feature_columns", []
                            ),
                            "excluded_features": feature_selection.get(
                                "excluded_features", []
                            ),
                            "configuration": training_plan.get(
                                "feature_selection_config",
                                feature_selection.get("configuration", {}),
                            ),
                            "report": feature_selection,
                        },
                        file,
                        indent=2,
                        allow_nan=False,
                    )

                mlflow.log_artifact(
                    feature_selection_path,
                    artifact_path="feature_selection",
                )

                selection_config = training_plan.get(
                    "feature_selection_config", {}
                )
                mlflow.log_params({
                    "feature_selection_enabled": str(
                        selection_config.get("enable_feature_selection", True)
                    ),
                    "feature_selection_mode": selection_config.get(
                        "feature_selection_mode", "automatic"
                    ),
                    "selected_feature_count": len(
                        training_plan.get("feature_columns", [])
                    ),
                    "excluded_feature_count": len(
                        feature_selection.get("excluded_features", [])
                    ),
                })

            # Log model parameters
            estimator = model.named_steps["model"]

            params = estimator.get_params(deep=False)

            mlflow.log_params({
                key: str(value)
                for key, value in params.items()
                if value is not None
            })

            # Log training information
            mlflow.log_params({
                "algorithm": algorithm,
                "target_column": training_plan["target_column"],
                "problem_type": training_plan["problem_type"],
                "training_rows": report["training_rows"],
                "testing_rows": report["testing_rows"],
                "cv_folds": report["cv_folds"],
            })

            # Log cross-validation metrics
            mlflow.log_metric(
                "cv_score_mean",
                result["cv_score_mean"],
            )

            mlflow.log_metric(
                "cv_score_std",
                result["cv_score_std"],
            )

            # Log holdout test metrics
            for metric_name, metric_value in result["test_metrics"].items():
                mlflow.log_metric(
                    f"test_{metric_name}",
                    metric_value,
                )

            # Add metadata tags
            mlflow.set_tags({
                "dataset_id": dataset_id,
                "target_column": training_plan["target_column"],
                "problem_type": training_plan["problem_type"],
                "algorithm": algorithm,
                "training_status": "completed",
            })

            # MLflow 3: Log a named model and capture its identity
            model_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                serialization_format="cloudpickle",
            )

            run_id = mlflow.active_run().info.run_id

            model_id = model_info.model_id

            model_uri = (
                model_info.model_uri
                or f"models:/{model_id}"
            )

            logged_runs.append({
                "algorithm": algorithm,
                "run_id": run_id,
                "model_id": model_id,
                "model_uri": model_uri,
                "status": "logged",
            })

    return logged_runs
