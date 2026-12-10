
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_validate

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


MODEL_REGISTRY = {
    "LinearRegression": LinearRegression,
    "RandomForestRegressor": RandomForestRegressor,
    "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    "LogisticRegression": LogisticRegression,
    "RandomForestClassifier": RandomForestClassifier,
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
}


def build_preprocessor(numerical_features, categorical_features):
    """Build preprocessing that is fitted independently inside each CV fold."""

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def get_scoring_metrics(problem_type):
    if problem_type == "regression":
        return {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        }

    if problem_type == "binary_classification":
        return {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        }

    return {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1": "f1_weighted",
    }


def evaluate_holdout(model, X_test, y_test, problem_type):
    predictions = model.predict(X_test)

    if problem_type == "regression":
        return {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "r2": float(r2_score(y_test, predictions)),
        }

    average = (
        "binary"
        if problem_type == "binary_classification"
        else "weighted"
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, average=average, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, average=average, zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, average=average, zero_division=0)
        ),
    }

    if problem_type == "binary_classification":
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))

    return metrics


def train_candidate_models(df: pd.DataFrame, training_plan: dict):
    """
    Train and compare candidate models using:
    1. An untouched holdout test set.
    2. Cross-validation on the training split.
    3. Leakage-safe preprocessing pipelines.

    Returns metrics and fitted model objects.
    """

    target_column = training_plan["target_column"]
    problem_type = training_plan["problem_type"]

    feature_columns = training_plan["feature_columns"]
    numerical_features = training_plan["numerical_features"]
    categorical_features = training_plan["categorical_features"]

    algorithms = training_plan["algorithms"]
    requested_folds = int(training_plan.get("cv_folds", 5))

    if problem_type not in {
        "regression",
        "binary_classification",
        "multiclass_classification",
    }:
        raise ValueError(f"Unsupported problem type: {problem_type}")

    if target_column not in df.columns:
        raise ValueError(f"Target column not found: {target_column}")

    missing_features = [
        column for column in feature_columns if column not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Feature columns not found: {missing_features}")

    if not feature_columns:
        raise ValueError("No usable feature columns found.")

    # Keep only selected features and target.
    data = df[feature_columns + [target_column]].copy()

    # Remove rows where the target is missing.
    data = data.dropna(subset=[target_column])

    if len(data) < 10:
        raise ValueError("At least 10 rows with valid targets are required.")

    X = data[feature_columns]
    y = data[target_column]

    is_classification = problem_type in {
        "binary_classification",
        "multiclass_classification",
    }

    if is_classification:
        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError("Classification requires at least two target classes.")

        if class_counts.min() < 2:
            raise ValueError(
                "Each target class must have at least two rows for training."
            )

        if problem_type == "binary_classification" and len(class_counts) != 2:
            raise ValueError("Binary classification requires exactly two classes.")

        if problem_type == "multiclass_classification" and len(class_counts) < 3:
            raise ValueError("Multiclass classification requires at least three classes.")

    else:
        y = pd.to_numeric(y, errors="coerce")
        valid_indices = y.dropna().index
        X = X.loc[valid_indices]
        y = y.loc[valid_indices]

        if y.nunique() < 2:
            raise ValueError("Regression requires at least two distinct target values.")

    # Reserve an untouched test set for final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y if is_classification else None,
    )

    # Adapt CV folds to the available training data.
    if is_classification:
        minority_count = int(y_train.value_counts().min())
        cv_folds = min(requested_folds, minority_count)
    else:
        cv_folds = min(requested_folds, len(X_train))

    if cv_folds < 2:
        raise ValueError("Not enough training rows for cross-validation.")

    scoring = get_scoring_metrics(problem_type)

    candidate_results = []
    fitted_models = {}

    for algorithm_name in algorithms:
        try:
            if algorithm_name not in MODEL_REGISTRY:
                raise ValueError(f"Unsupported algorithm: {algorithm_name}")

            model_class = MODEL_REGISTRY[algorithm_name]

            model_params = {}

            if algorithm_name == "LogisticRegression":
                model_params = {"max_iter": 2000, "random_state": 42}

            elif algorithm_name in {
                "RandomForestClassifier",
                "RandomForestRegressor",
            }:
                model_params = {
                    "n_estimators": 200,
                    "random_state": 42,
                    "n_jobs": -1,
                }

            elif algorithm_name in {
                "HistGradientBoostingClassifier",
                "HistGradientBoostingRegressor",
            }:
                model_params = {"random_state": 42}

            estimator = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numerical_features,
                            categorical_features,
                        ),
                    ),
                    ("model", model_class(**model_params)),
                ]
            )

            # Cross-validation is performed only on the training split.
            cv_results = cross_validate(
                estimator,
                X_train,
                y_train,
                cv=cv_folds,
                scoring=scoring,
                error_score="raise",
                n_jobs=-1,
            )

            cv_metrics = {}

            for metric_name in scoring:
                scores = cv_results[f"test_{metric_name}"]

                # sklearn uses negative values for loss metrics.
                if metric_name in {"mae", "rmse"}:
                    scores = -scores

                cv_metrics[metric_name] = {
                    "mean": float(np.mean(scores)),
                    "std": float(np.std(scores)),
                }

            # Fit final candidate on the complete training split.
            estimator.fit(X_train, y_train)

            # Evaluate once on the untouched holdout test set.
            holdout_metrics = evaluate_holdout(
                estimator,
                X_test,
                y_test,
                problem_type,
            )

            fitted_models[algorithm_name] = estimator

            candidate_results.append(
                {
                    "algorithm": algorithm_name,
                    "status": "success",
                    "cv_metrics": cv_metrics,
                    "holdout_metrics": holdout_metrics,
                }
            )

        except Exception as exc:
            candidate_results.append(
                {
                    "algorithm": algorithm_name,
                    "status": "failed",
                    "error": str(exc),
                }
            )

    successful_results = [
        result
        for result in candidate_results
        if result["status"] == "success"
    ]

    if not successful_results:
        raise RuntimeError(
            "All candidate models failed. Check the candidate errors."
        )

    # Select the best candidate using a consistent primary metric.
    if problem_type == "regression":
        best_result = min(
            successful_results,
            key=lambda result: result["holdout_metrics"]["rmse"],
        )
    else:
        best_result = max(
            successful_results,
            key=lambda result: result["holdout_metrics"]["f1"],
        )

    return {
        "status": "completed",
        "target_column": target_column,
        "problem_type": problem_type,
        "training_rows": len(X_train),
        "test_rows": len(X_test),
        "cv_folds": cv_folds,
        "candidate_results": candidate_results,
        "best_algorithm": best_result["algorithm"],
        "best_holdout_metrics": best_result["holdout_metrics"],
        "fitted_models": fitted_models,
    }
