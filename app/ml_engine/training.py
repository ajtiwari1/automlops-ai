
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    cross_validate,
)

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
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
from ml_engine.drift_baseline import generate_drift_baseline

def build_preprocessor(numerical_features, categorical_features):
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


def get_models(problem_type):
    if problem_type == "binary_classification":
        return {
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
            "RandomForestClassifier": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
                random_state=42,
            ),
        }

    if problem_type == "multiclass_classification":
        return {
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            ),
            "RandomForestClassifier": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
                random_state=42,
            ),
        }

    if problem_type == "regression":
        return {
            "LinearRegression": LinearRegression(),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
            "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
                random_state=42,
            ),
        }

    raise ValueError(f"Unsupported problem type: {problem_type}")


def calculate_classification_metrics(model, X_test, y_test):
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, average="weighted", zero_division=0)
        ),
        "f1": float(
            f1_score(y_test, predictions, average="weighted", zero_division=0)
        ),
    }

    if len(model.classes_) == 2:
        probabilities = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(
            roc_auc_score(y_test, probabilities)
        )

    return metrics


def calculate_regression_metrics(model, X_test, y_test):
    predictions = model.predict(X_test)

    return {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }


def train_models(df, training_plan):
    target = training_plan["target_column"]
    problem_type = training_plan["problem_type"]

    numerical_features = training_plan["numerical_features"]
    categorical_features = training_plan["categorical_features"]

    feature_columns = numerical_features + categorical_features

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' does not exist.")

    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    # Remove rows where the target is missing.
    data = df[feature_columns + [target]].copy()
    data = data.dropna(subset=[target])

    if len(data) < 10:
        raise ValueError("At least 10 rows with valid target values are required.")

    X = data[feature_columns]
    y = data[target]

    if problem_type == "regression":
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression target must be numeric.")

        if y.nunique() < 2:
            raise ValueError("Regression target must contain at least 2 unique values.")

        stratify = None

    elif problem_type in (
        "binary_classification",
        "multiclass_classification",
    ):
        expected_classes = 2 if problem_type == "binary_classification" else 3

        if y.nunique() < expected_classes:
            raise ValueError("Target has insufficient unique classes.")

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Every class must have at least 2 rows for stratified validation."
            )

        stratify = y

    else:
        raise ValueError(f"Unsupported problem type: {problem_type}")

    # Keep a separate test set for final evaluation.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify,
    )
    # Generate reference statistics from training features only
    drift_baseline = generate_drift_baseline(X_train)

    if problem_type == "regression":
        cv_folds = min(5, len(X_train))

        cv = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42,
        )

        scoring = "neg_root_mean_squared_error"

    else:
        minimum_class_count = int(y_train.value_counts().min())
        cv_folds = min(5, minimum_class_count)

        if cv_folds < 2:
            raise ValueError(
                "Not enough training samples per class for cross-validation."
            )

        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42,
        )

        scoring = "f1_weighted"

    models = get_models(problem_type)

    results = []
    trained_models = {}

    for model_name, estimator in models.items():
        try:
            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numerical_features,
                            categorical_features,
                        ),
                    ),
                    ("model", estimator),
                ]
            )

            cv_results = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score="raise",
            )

            pipeline.fit(X_train, y_train)

            if problem_type == "regression":
                test_metrics = calculate_regression_metrics(
                    pipeline, X_test, y_test
                )
            else:
                test_metrics = calculate_classification_metrics(
                    pipeline, X_test, y_test
                )

            result = {
                "algorithm": model_name,
                "status": "success",
                "cv_score_mean": float(
                    np.mean(cv_results["test_score"])
                ),
                "cv_score_std": float(
                    np.std(cv_results["test_score"])
                ),
                "cv_metric": scoring,
                "cv_folds": cv_folds,
                "test_metrics": test_metrics,
            }

            results.append(result)
            trained_models[model_name] = pipeline

        except Exception as exc:
            results.append({
                "algorithm": model_name,
                "status": "failed",
                "error": str(exc),
            })

    successful_results = [
        result for result in results
        if result["status"] == "success"
    ]

    if not successful_results:
        raise RuntimeError("All model training attempts failed.")

    # Higher F1 is better; lower RMSE is better.
    reverse = problem_type != "regression"

    successful_results.sort(
        key=lambda result: result["cv_score_mean"],
        reverse=reverse,
    )

    return {
        "status": "completed",
        "target_column": target,
        "problem_type": problem_type,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "cv_folds": cv_folds,
        "selection_metric": scoring,
        "best_algorithm": successful_results[0]["algorithm"],
        "model_results": results,
        "_drift_baseline": drift_baseline
    }, trained_models
