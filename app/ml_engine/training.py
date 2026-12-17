
import logging
import time

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.inspection import permutation_importance

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
)
from sklearn.base import clone
from sklearn.metrics import get_scorer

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

logger = logging.getLogger(__name__)
MAX_DENSE_TRAINING_MATRIX_BYTES = 512 * 1024 * 1024
LARGE_DATASET_ROW_THRESHOLD = 100_000
LARGE_DATASET_RF_TREES = 50


def _normalize_categorical_column(values):
    return values.map(
        lambda value: np.nan if pd.isna(value) else str(value)
    )


def _estimate_dense_matrix_bytes(
    dataframe,
    numerical_features,
    categorical_features,
    datetime_features,
):
    encoded_feature_count = len(numerical_features) + len(datetime_features)
    encoded_feature_count += sum(
        max(1, int(dataframe[column].nunique(dropna=True)))
        for column in categorical_features
    )
    return len(dataframe) * max(1, encoded_feature_count) * np.dtype(
        np.float64
    ).itemsize


def _cross_validate_with_progress(
    pipeline,
    X,
    y,
    cv,
    scoring,
    model_name,
):
    scorer = get_scorer(scoring)
    scores = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        cv.split(X, y),
        start=1,
    ):
        logger.info(
            "Candidate %s: cross-validation fold %d/%d started "
            "(training_rows=%d validation_rows=%d)",
            model_name,
            fold_number,
            cv.get_n_splits(X, y),
            len(train_indices),
            len(validation_indices),
        )
        fold_pipeline = clone(pipeline)
        fold_started = time.monotonic()
        fold_pipeline.fit(X.iloc[train_indices], y.iloc[train_indices])
        score = float(
            scorer(
                fold_pipeline,
                X.iloc[validation_indices],
                y.iloc[validation_indices],
            )
        )
        scores.append(score)
        logger.info(
            "Candidate %s: cross-validation fold %d/%d complete in %.1f "
            "seconds (score=%.5f)",
            model_name,
            fold_number,
            cv.get_n_splits(X, y),
            time.monotonic() - fold_started,
            score,
        )

    return np.asarray(scores)


def _datetime_to_epoch(values):
    dataframe = pd.DataFrame(values)
    transformed = []
    for column in dataframe.columns:
        timestamps = pd.to_datetime(
            dataframe[column],
            errors="coerce",
            utc=True,
        )
        epoch = timestamps.astype("int64").astype(float) / 1_000_000_000
        epoch.loc[timestamps.isna()] = np.nan
        transformed.append(epoch.to_numpy())
    return np.column_stack(transformed)


def build_preprocessor(
    numerical_features,
    categorical_features,
    datetime_features=None,
    dense_categorical=False,
):
    if datetime_features is None:
        datetime_features = []

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    datetime_pipeline = Pipeline(
        steps=[
            (
                "to_epoch",
                FunctionTransformer(
                    _datetime_to_epoch,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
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
                    sparse_output=not dense_categorical,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_features),
            ("datetime", datetime_pipeline, datetime_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0 if dense_categorical else 1.0,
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
                n_jobs=1,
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
                n_jobs=1,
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
                n_jobs=1,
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
    datetime_features = training_plan.get("datetime_features", [])
    logger.info(
        "Training preparation started: rows=%d columns=%d problem_type=%s",
        len(df),
        len(df.columns),
        problem_type,
    )

    typed_feature_columns = (
        numerical_features + datetime_features + categorical_features
    )
    feature_columns = training_plan.get(
        "feature_columns",
        typed_feature_columns,
    )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Feature selection contains duplicate columns.")
    if set(feature_columns) != set(typed_feature_columns):
        raise ValueError(
            "Selected features do not match the typed feature lists."
        )

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' does not exist.")

    missing_features = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing feature columns: {missing_features}")

    # Keep only the selected features and rows with a valid target.
    valid_target_rows = df[target].notna()
    X = df.loc[valid_target_rows, feature_columns].copy()
    y = df.loc[valid_target_rows, target]

    if len(X) < 10:
        raise ValueError("At least 10 rows with valid target values are required.")

    for column in categorical_features:
        X[column] = _normalize_categorical_column(X[column])
    logger.info(
        "Training features prepared: usable_rows=%d selected_features=%d "
        "(numeric=%d categorical=%d datetime=%d)",
        len(X),
        len(feature_columns),
        len(numerical_features),
        len(categorical_features),
        len(datetime_features),
    )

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
    logger.info(
        "Train/test split complete: training_rows=%d testing_rows=%d",
        len(X_train),
        len(X_test),
    )
    # Generate reference statistics from training features only
    drift_baseline = generate_drift_baseline(X_train)

    if problem_type == "regression":
        max_cv_folds = (
            3 if len(X_train) >= LARGE_DATASET_ROW_THRESHOLD else 5
        )
        cv_folds = min(max_cv_folds, len(X_train))

        cv = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42,
        )

        scoring = "neg_root_mean_squared_error"

    else:
        minimum_class_count = int(y_train.value_counts().min())
        max_cv_folds = (
            3 if len(X_train) >= LARGE_DATASET_ROW_THRESHOLD else 5
        )
        cv_folds = min(max_cv_folds, minimum_class_count)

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
    if len(X_train) >= LARGE_DATASET_ROW_THRESHOLD:
        for model_name, estimator in models.items():
            if model_name.startswith("RandomForest"):
                estimator.set_params(n_estimators=LARGE_DATASET_RF_TREES)
                logger.info(
                    "Large dataset detected (%d training rows); limiting "
                    "%s to %d trees",
                    len(X_train),
                    model_name,
                    LARGE_DATASET_RF_TREES,
                )
    logger.info(
        "Cross-validation configured: folds=%d metric=%s candidates=%d",
        cv_folds,
        scoring,
        len(models),
    )
    estimated_dense_bytes = _estimate_dense_matrix_bytes(
        X_train,
        numerical_features,
        categorical_features,
        datetime_features,
    )

    results = []
    trained_models = {}

    for model_name, estimator in models.items():
        is_histogram_gradient_boosting = model_name.startswith(
            "HistGradientBoosting"
        )
        if (
            is_histogram_gradient_boosting
            and categorical_features
            and estimated_dense_bytes > MAX_DENSE_TRAINING_MATRIX_BYTES
        ):
            logger.warning(
                "Skipping %s: estimated dense feature matrix is %.2f GiB "
                "(limit %.2f MiB)",
                model_name,
                estimated_dense_bytes / (1024 ** 3),
                MAX_DENSE_TRAINING_MATRIX_BYTES / (1024 ** 2),
            )
            results.append({
                "algorithm": model_name,
                "status": "failed",
                "error": (
                    "Skipped because this dataset would require an estimated "
                    f"{estimated_dense_bytes / (1024 ** 3):.2f} GiB dense "
                    "feature matrix; use sparse-compatible models instead."
                ),
            })
            continue

        try:
            logger.info(
                "Candidate %s: cross-validation started (%d folds)",
                model_name,
                cv_folds,
            )
            pipeline = Pipeline(
                steps=[
                    (
                        "preprocessor",
                        build_preprocessor(
                            numerical_features,
                            categorical_features,
                            datetime_features,
                            dense_categorical=is_histogram_gradient_boosting,
                        ),
                    ),
                    ("model", estimator),
                ]
            )

            stage_started = time.monotonic()
            cv_scores = _cross_validate_with_progress(
                pipeline,
                X_train,
                y_train,
                cv,
                scoring,
                model_name,
            )
            logger.info(
                "Candidate %s: cross-validation complete in %.1f seconds "
                "(mean score=%.5f)",
                model_name,
                time.monotonic() - stage_started,
                float(np.mean(cv_scores)),
            )

            stage_started = time.monotonic()
            logger.info("Candidate %s: final fit started", model_name)
            pipeline.fit(X_train, y_train)
            logger.info(
                "Candidate %s: final fit complete in %.1f seconds",
                model_name,
                time.monotonic() - stage_started,
            )

            logger.info("Candidate %s: holdout evaluation started", model_name)
            if problem_type == "regression":
                test_metrics = calculate_regression_metrics(
                    pipeline, X_test, y_test
                )
            else:
                test_metrics = calculate_classification_metrics(
                    pipeline, X_test, y_test
                )
            logger.info(
                "Candidate %s: holdout evaluation complete",
                model_name,
            )

            result = {
                "algorithm": model_name,
                "status": "success",
                "cv_score_mean": float(
                    np.mean(cv_scores)
                ),
                "cv_score_std": float(
                    np.std(cv_scores)
                ),
                "cv_metric": scoring,
                "cv_folds": cv_folds,
                "test_metrics": test_metrics,
            }

            results.append(result)
            trained_models[model_name] = pipeline

        except Exception as exc:
            logger.exception("Candidate %s failed", model_name)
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
    logger.info(
        "Candidate training complete: successful=%d failed=%d best=%s",
        len(successful_results),
        len(results) - len(successful_results),
        successful_results[0]["algorithm"],
    )

    feature_selection = training_plan.get("feature_selection")
    if feature_selection is not None:
        feature_selection = dict(feature_selection)
        feature_selection["feature_importance_scores"] = {}
        feature_selection["warnings"] = list(
            feature_selection.get("warnings", [])
        )
        if training_plan.get(
            "feature_selection_config", {}
        ).get("enable_model_based_selection", False):
            best_model = trained_models[successful_results[0]["algorithm"]]
            try:
                logger.info(
                    "Held-out permutation importance started for %s",
                    successful_results[0]["algorithm"],
                )
                importance = permutation_importance(
                    best_model,
                    X_test,
                    y_test,
                    scoring=scoring,
                    n_repeats=3,
                    random_state=42,
                    n_jobs=1,
                )
                logger.info("Held-out permutation importance complete")
                feature_selection["feature_importance_scores"] = {
                    column: {
                        "mean": float(importance.importances_mean[index]),
                        "std": float(importance.importances_std[index]),
                        "method": "held_out_permutation_importance",
                        "model": successful_results[0]["algorithm"],
                    }
                    for index, column in enumerate(feature_columns)
                }
                low_importance = [
                    column
                    for column, score in feature_selection[
                        "feature_importance_scores"
                    ].items()
                    if score["mean"] <= 0
                ]
                if low_importance:
                    feature_selection["recommendations"] = list(
                        feature_selection.get("recommendations", [])
                    )
                    feature_selection["recommendations"].append(
                        "Held-out permutation importance was non-positive for "
                        f"{low_importance}; review these features, but they are "
                        "retained because a single model's importance is not "
                        "sufficient reason for automatic removal."
                    )
            except Exception as exc:
                message = (
                    "Permutation importance could not be calculated "
                    f"({type(exc).__name__})."
                )
                feature_selection["warnings"].append(message)
                logger.warning(message)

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
        "_drift_baseline": drift_baseline,
        **(
            {"feature_selection": feature_selection}
            if feature_selection is not None
            else {}
        ),
    }, trained_models
