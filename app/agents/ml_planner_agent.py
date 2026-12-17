 
from typing import Any

import pandas as pd
from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype,
)

from ml_engine.feature_selection import analyze_features, is_datetime_feature
from schema.analysis import MLTrainingPlan


def build_ml_training_plan(
    dataset_id: str,
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    previously_excluded: list[str] | None = None,
    feature_selection_config: dict[str, Any] | None = None,
    included_features: list[str] | None = None,
    excluded_features: list[str] | None = None,
) -> dict[str, Any]:

    # 1. Validate target column
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist in dataset."
        )

    supported_types = [
        "regression",
        "binary_classification",
        "multiclass_classification",
    ]

    if problem_type not in supported_types:
        raise ValueError(f"Unsupported problem type: {problem_type}")

    # 2. Validate target data
    target_series = df[target_column]

    dropped_target_rows = int(target_series.isna().sum())
    valid_target = target_series.dropna()
    training_rows = len(valid_target)

    if training_rows < 10:
        raise ValueError(
            "Insufficient rows with non-missing target values."
        )

    class_distribution = {}
    cv_folds = 5

    if problem_type == "regression":

        if not is_numeric_dtype(valid_target):
            raise ValueError(
                "Regression requires a numerical target."
            )

        if valid_target.nunique() < 2:
            raise ValueError(
                "Regression target must have at least 2 unique values."
            )

        cv_folds = min(5, training_rows)

    else:

        unique_classes = valid_target.nunique()

        if (
            problem_type == "binary_classification"
            and unique_classes != 2
        ):
            raise ValueError(
                "Binary classification requires exactly 2 classes."
            )

        if (
            problem_type == "multiclass_classification"
            and unique_classes < 3
        ):
            raise ValueError(
                "Multiclass classification requires at least 3 classes."
            )

        class_counts = valid_target.value_counts()

        class_distribution = {
            str(label): int(count)
            for label, count in class_counts.items()
        }

        minority_class_count = int(class_counts.min())

        if minority_class_count < 2:
            raise ValueError(
                "At least 2 examples per class are required "
                "for stratified cross-validation."
            )

        cv_folds = min(5, minority_class_count)

    feature_selection = analyze_features(
        dataframe=df,
        target_column=target_column,
        config=feature_selection_config,
        included_features=included_features,
        excluded_features=excluded_features,
    )
    if previously_excluded:
        feature_selection["warnings"].append(
            "The prior readiness analysis flagged columns "
            f"{sorted(set(previously_excluded))}; these were not automatically "
            "excluded because name-based flags alone are not sufficient."
        )
    feature_columns = feature_selection["selected_features"]
    if not feature_columns:
        feature_columns = feature_selection["recommended_features"]

    if not feature_columns:
        raise ValueError(
            "No usable feature columns found for model training."
        )

    numerical_features = []
    categorical_features = []
    datetime_features = []
    for column in feature_columns:
        series = df[column]
        if is_datetime_feature(series):
            datetime_features.append(column)
        elif is_bool_dtype(series):
            categorical_features.append(column)
        elif is_numeric_dtype(series):
            numerical_features.append(column)
        else:
            categorical_features.append(column)

    # 4. Algorithm selection
    if problem_type == "regression":

        algorithms = [
            "LinearRegression",
            "RandomForestRegressor",
            "HistGradientBoostingRegressor",
        ]

        evaluation_metrics = ["MAE", "RMSE", "R2"]

        validation_strategy = (
            f"{cv_folds}-Fold KFold Cross Validation"
        )

    elif problem_type == "binary_classification":

        algorithms = [
            "LogisticRegression",
            "RandomForestClassifier",
            "HistGradientBoostingClassifier",
        ]

        evaluation_metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "ROC-AUC",
        ]

        validation_strategy = (
            f"{cv_folds}-Fold Stratified Cross Validation"
        )

    else:

        algorithms = [
            "LogisticRegression",
            "RandomForestClassifier",
            "HistGradientBoostingClassifier",
        ]

        evaluation_metrics = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
        ]

        validation_strategy = (
            f"{cv_folds}-Fold Stratified Cross Validation"
        )

    # 5. Preprocessing
    preprocessing_steps = [
        "Remove rows with missing target values",
        "Handle missing feature values",
        "Apply numerical imputation",
        "Apply categorical imputation",
        "One-hot encode categorical features",
        "Scale numerical features where required",
        "Split training and testing data",
    ]

    # 6. Recommendations
    recommendations = []

    if training_rows < 1000:
        recommendations.append(
            "Small dataset: use cross-validation and avoid overfitting."
        )

    if dropped_target_rows > 0:
        recommendations.append(
            f"{dropped_target_rows} rows have missing target values "
            "and must be excluded from training."
        )

    if categorical_features:
        recommendations.append(
            "Use OneHotEncoder with handle_unknown='ignore' "
            "for categorical features."
        )

    if datetime_features:
        recommendations.append(
            "Date features are converted to UTC epoch values before numerical "
            "imputation and scaling."
        )

    if numerical_features:
        recommendations.append(
            "Use numerical imputation for missing numerical values."
        )

    if problem_type != "regression":
        recommendations.append(
            "Check class imbalance and consider class weighting "
            "or resampling when appropriate."
        )

    recommendations.append(
        "Fit preprocessing only on training folds to prevent data leakage."
    )

    # 7. Generate final plan
    plan = MLTrainingPlan(
        dataset_id=dataset_id,
        target_column=target_column,
        problem_type=problem_type,
        feature_columns=feature_columns,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        datetime_features=datetime_features,
        excluded_columns=[
            item["feature"]
            for item in feature_selection["excluded_features"]
        ],
        feature_selection=feature_selection,
        feature_selection_config=feature_selection["configuration"],
        algorithms=algorithms,
        validation_strategy=validation_strategy,
        evaluation_metrics=evaluation_metrics,
        preprocessing_steps=preprocessing_steps,
        recommendations=recommendations,
        cv_folds=cv_folds,
        training_rows=training_rows,
        dropped_target_rows=dropped_target_rows,
        class_distribution=class_distribution,
    )

    return plan.model_dump()
