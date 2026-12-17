import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from agents.ml_planner_agent import build_ml_training_plan
from ml_engine import training
from ml_engine.feature_selection import analyze_features
from schema.analysis import FeatureSelectionRequest
from services import mlflow_service
import main


def make_dataset(rows=120):
    rng = np.random.default_rng(42)
    signal = rng.normal(size=rows)
    return pd.DataFrame(
        {
            "numeric signal": signal,
            "category value": rng.choice(["a", "b", "c"], size=rows),
            "boolean value": rng.choice([True, False], size=rows),
            "target result": np.where(signal > 0, "yes", "no"),
        }
    )


def test_automatic_selection_excludes_constant_duplicate_and_identifier():
    rows = 120
    dataframe = make_dataset(rows)
    dataframe["constant value"] = "same"
    dataframe["duplicate signal"] = dataframe["numeric signal"]
    dataframe["account_id"] = np.arange(1, rows + 1)

    report = analyze_features(dataframe, "target result")
    exclusions = {
        item["feature"]: item["reason"]
        for item in report["excluded_features"]
    }

    assert exclusions["constant value"] == "constant_column"
    assert exclusions["duplicate signal"] == "duplicate_column"
    assert exclusions["account_id"] == "identifier_column"
    assert "target result" not in report["selected_features"]


def test_missing_value_threshold_is_configurable_and_inclusive_by_excess():
    dataframe = make_dataset(20)
    dataframe["sparse feature"] = [1] * 10 + [np.nan] * 10

    report = analyze_features(
        dataframe,
        "target result",
        config={"missing_threshold": 0.49},
    )

    assert {
        item["feature"]: item["reason"]
        for item in report["excluded_features"]
    }["sparse feature"] == "excessive_missing_values"


def test_target_leakage_and_all_missing_features_are_excluded():
    dataframe = make_dataset(30)
    dataframe["target copy"] = dataframe["target result"]
    dataframe["empty feature"] = np.nan

    report = analyze_features(dataframe, "target result")
    exclusions = {
        item["feature"]: item["reason"]
        for item in report["excluded_features"]
    }

    assert exclusions["target copy"] == "data_leakage"
    assert exclusions["empty feature"] == "invalid_or_unusable"
    assert "target result" not in report["selected_features"]


def test_high_cardinality_category_is_retained_with_warning():
    dataframe = make_dataset(120)
    dataframe["category with many values"] = [
        f"category-{value}" for value in range(len(dataframe))
    ]

    report = analyze_features(dataframe, "target result")

    assert "category with many values" in report["selected_features"]
    assert any(
        "high categorical cardinality" in warning
        for warning in report["warnings"]
    )


def test_categorical_boolean_and_numerical_features_are_preserved():
    dataframe = make_dataset()

    report = analyze_features(dataframe, "target result")
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
    )

    assert {"numeric signal", "category value", "boolean value"} <= set(
        report["selected_features"]
    )
    assert "numeric signal" in plan["numerical_features"]
    assert {"category value", "boolean value"} <= set(
        plan["categorical_features"]
    )


def test_date_features_are_selected_and_assigned_datetime_pipeline():
    dataframe = make_dataset()
    dataframe["event timestamp"] = pd.date_range(
        "2025-01-01",
        periods=len(dataframe),
        freq="h",
    ).astype(str)

    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
    )

    assert "event timestamp" in plan["datetime_features"]
    assert "event timestamp" in plan["feature_columns"]


@pytest.mark.parametrize(
    "target_column,frame",
    [
        (
            "renewed",
            pd.DataFrame(
                {
                    "subscriptionKey": np.arange(60),
                    "plan level": ["basic", "pro"] * 30,
                    "monthly usage": np.tile([5.0, 12.0, 18.0], 20),
                    "renewed": ["yes", "no"] * 30,
                }
            ),
        ),
        (
            "left company",
            pd.DataFrame(
                {
                    "employeeUUID": [
                        f"550e8400-e29b-41d4-a716-{value:012d}"
                        for value in range(60)
                    ],
                    "years employed": np.tile([1, 3, 5], 20),
                    "department label": ["ops", "sales", "research"] * 20,
                    "uses automation": [True, False, True] * 20,
                    "left company": ["yes", "no"] * 30,
                }
            ),
        ),
    ],
)
def test_selection_supports_subscription_and_employee_schemas(
    target_column,
    frame,
):
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=frame,
        target_column=target_column,
        problem_type="binary_classification",
    )

    assert target_column not in plan["feature_columns"]
    assert not ({"subscriptionKey", "employeeUUID"} & set(
        plan["feature_columns"]
    ))
    assert plan["feature_selection"]["excluded_feature_count"] >= 1


def test_manual_selection_and_user_exclusion_are_applied():
    dataframe = make_dataset()
    with pytest.raises(ValueError, match="both included and excluded"):
        analyze_features(
            dataframe,
            "target result",
            config={"feature_selection_mode": "manual"},
            included_features=["numeric signal", "category value"],
            excluded_features=["category value"],
        )

    report = analyze_features(
        dataframe,
        "target result",
        config={"feature_selection_mode": "manual"},
        included_features=["numeric signal"],
        excluded_features=["category value"],
    )
    assert report["selected_features"] == ["numeric signal"]
    assert report["excluded_feature_count"] == 2
    assert {
        item["feature"]: item["reason"]
        for item in report["excluded_features"]
    }["category value"] == "user_excluded"


def test_approval_based_plan_waits_for_explicit_training_selection():
    dataframe = make_dataset()
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
        feature_selection_config={
            "feature_selection_mode": "approval_based",
        },
    )

    assert plan["feature_selection"]["mode"] == "approval_based"
    assert plan["feature_selection"]["recommendations"]
    assert plan["feature_selection"]["selected_features"] == []
    assert plan["feature_selection"]["pending_features"]
    assert plan["feature_columns"]


@pytest.mark.parametrize(
    "mode,detail",
    [
        ("approval_based", "Approve a feature list"),
        ("manual", "Provide included_features"),
    ],
)
def test_training_api_requires_features_for_gated_modes(mode, detail):
    class Query:
        def __init__(self, value):
            self.value = value

        def filter(self, *_):
            return self

        def order_by(self, *_):
            return self

        def first(self):
            return self.value

    class Database:
        def query(self, model):
            if model is main.Dataset:
                return Query(SimpleNamespace(id="dataset-1"))
            if model is main.TargetSelection:
                return Query(
                    SimpleNamespace(
                        id="selection-1",
                        target_column="target",
                        problem_type="binary_classification",
                    )
                )
            raise AssertionError(f"Unexpected query: {model}")

        def rollback(self):
            return None

    with pytest.raises(main.HTTPException) as error:
        main.train_dataset_models(
            "dataset-1",
            Database(),
            FeatureSelectionRequest(feature_selection_mode=mode),
        )

    assert error.value.status_code == 400
    assert detail in error.value.detail


def test_manual_selection_cannot_include_hard_invalid_features():
    dataframe = make_dataset()
    dataframe["constant value"] = 1

    with pytest.raises(ValueError, match="cannot be selected"):
        analyze_features(
            dataframe,
            "target result",
            included_features=["constant value"],
        )


def test_correlated_features_are_reported_but_not_removed():
    dataframe = make_dataset()
    dataframe["second numeric signal"] = dataframe["numeric signal"] * 2

    report = analyze_features(dataframe, "target result")

    assert "second numeric signal" in report["selected_features"]
    assert any("Spearman correlation" in warning for warning in report["warnings"])


def test_training_uses_only_selected_features_and_reports_permutation_importance(
    monkeypatch,
):
    dataframe = make_dataset()
    dataframe["irrelevant constant"] = 3
    requested_parallelism = []
    cross_validate = training._cross_validate_with_progress
    permutation_importance = training.permutation_importance

    def track_cross_validate(*args, **kwargs):
        requested_parallelism.append(args[3].get_n_splits(args[1], args[2]))
        return cross_validate(*args, **kwargs)

    def track_permutation_importance(*args, **kwargs):
        requested_parallelism.append(kwargs["n_jobs"])
        return permutation_importance(*args, **kwargs)

    monkeypatch.setattr(
        training,
        "get_models",
        lambda _: {
            "LogisticRegression": LogisticRegression(max_iter=200),
        },
    )
    monkeypatch.setattr(
        training,
        "_cross_validate_with_progress",
        track_cross_validate,
    )
    monkeypatch.setattr(
        training,
        "permutation_importance",
        track_permutation_importance,
    )
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
        feature_selection_config={
            "enable_model_based_selection": True,
        },
    )

    report, fitted_models = training.train_models(dataframe, plan)

    assert report["status"] == "completed"
    assert "irrelevant constant" not in plan["feature_columns"]
    assert set(fitted_models["LogisticRegression"].feature_names_in_) == set(
        plan["feature_columns"]
    )
    importance = report["feature_selection"]["feature_importance_scores"]
    assert set(importance) == set(plan["feature_columns"])
    assert all(
        item["method"] == "held_out_permutation_importance"
        for item in importance.values()
    )
    assert requested_parallelism == [5, 1]


def test_large_dense_candidate_is_skipped_while_sparse_model_trains(monkeypatch):
    dataframe = make_dataset()
    monkeypatch.setattr(
        training,
        "get_models",
        lambda _: {
            "LogisticRegression": LogisticRegression(max_iter=200),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(),
        },
    )
    monkeypatch.setattr(training, "MAX_DENSE_TRAINING_MATRIX_BYTES", 1)

    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
    )
    report, fitted_models = training.train_models(dataframe, plan)

    model_results = {
        result["algorithm"]: result
        for result in report["model_results"]
    }
    assert model_results["LogisticRegression"]["status"] == "success"
    assert model_results["HistGradientBoostingClassifier"]["status"] == "failed"
    assert "dense feature matrix" in model_results[
        "HistGradientBoostingClassifier"
    ]["error"]
    assert set(fitted_models) == {"LogisticRegression"}


def test_large_dataset_uses_fewer_folds_and_random_forest_trees(monkeypatch):
    dataframe = make_dataset()
    monkeypatch.setattr(training, "LARGE_DATASET_ROW_THRESHOLD", 50)
    monkeypatch.setattr(training, "LARGE_DATASET_RF_TREES", 7)
    monkeypatch.setattr(
        training,
        "get_models",
        lambda _: {
            "RandomForestClassifier": training.RandomForestClassifier(
                n_estimators=2,
                random_state=42,
                n_jobs=1,
            ),
        },
    )
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
    )

    report, fitted_models = training.train_models(dataframe, plan)

    assert report["cv_folds"] == 3
    assert fitted_models["RandomForestClassifier"].named_steps[
        "model"
    ].n_estimators == 7


def test_feature_selection_api_configuration_defaults_and_validation():
    config = FeatureSelectionRequest()
    assert config.feature_selection_mode == "automatic"
    assert config.missing_threshold == 0.5

    with pytest.raises(ValueError):
        FeatureSelectionRequest(feature_selection_mode="unknown")


def test_mlflow_persists_feature_selection_metadata_as_artifact(monkeypatch):
    artifacts = []
    params = {}

    class FakeRun:
        info = SimpleNamespace(run_id="run-1")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    class FakeMlflow:
        sklearn = SimpleNamespace(
            log_model=lambda **_: SimpleNamespace(
                model_id="model-1",
                model_uri="models:/model-1",
            )
        )

        @staticmethod
        def start_run(**_):
            return FakeRun()

        @staticmethod
        def log_artifact(path, artifact_path=None):
            with open(path, encoding="utf-8") as file:
                artifacts.append((artifact_path, json.load(file)))

        @staticmethod
        def log_params(values):
            params.update(values)

        @staticmethod
        def log_metric(*_):
            return None

        @staticmethod
        def set_tags(*_):
            return None

        @staticmethod
        def active_run():
            return FakeRun()

    monkeypatch.setattr(mlflow_service, "mlflow", FakeMlflow)
    monkeypatch.setattr(
        mlflow_service,
        "get_or_create_experiment",
        lambda: "experiment-1",
    )
    estimator = LogisticRegression()
    model = SimpleNamespace(
        named_steps={"model": estimator},
    )
    plan = {
        "target_column": "target result",
        "problem_type": "binary_classification",
        "feature_columns": ["numeric signal"],
        "feature_selection_config": {
            "enable_feature_selection": True,
            "feature_selection_mode": "automatic",
        },
        "feature_selection": {
            "excluded_features": [
                {"feature": "record key", "reason": "identifier_column"}
            ],
        },
    }
    report = {
        "model_results": [
            {
                "algorithm": "LogisticRegression",
                "status": "success",
                "cv_score_mean": 0.8,
                "cv_score_std": 0.02,
                "test_metrics": {"f1": 0.81},
            }
        ],
        "training_rows": 90,
        "testing_rows": 20,
        "cv_folds": 5,
        "feature_selection": {
            **plan["feature_selection"],
            "feature_importance_scores": {
                "numeric signal": {"mean": 0.2, "std": 0.01}
            },
        },
    }

    runs = mlflow_service.log_training_results(
        dataset_id="dataset-1",
        training_plan=plan,
        report=report,
        trained_models={"LogisticRegression": model},
    )

    selection_artifact = next(
        data
        for path, data in artifacts
        if path == "feature_selection"
    )
    assert runs[0]["run_id"] == "run-1"
    assert selection_artifact["selected_features"] == ["numeric signal"]
    assert selection_artifact["excluded_features"][0]["reason"] == (
        "identifier_column"
    )
    assert selection_artifact["report"]["feature_importance_scores"]
    assert params["feature_selection_mode"] == "automatic"


def test_datetime_preprocessing_accepts_csv_style_date_strings(monkeypatch):
    dataframe = make_dataset()
    dataframe["event timestamp"] = pd.date_range(
        "2025-01-01",
        periods=len(dataframe),
        freq="h",
    ).astype(str)
    plan = build_ml_training_plan(
        dataset_id="dataset-1",
        df=dataframe,
        target_column="target result",
        problem_type="binary_classification",
    )
    monkeypatch.setattr(
        training,
        "get_models",
        lambda _: {
            "LogisticRegression": LogisticRegression(max_iter=200),
        },
    )

    report, models = training.train_models(dataframe, plan)

    assert report["status"] == "completed"
    assert len(models["LogisticRegression"].predict(dataframe.iloc[:5])) == 5
