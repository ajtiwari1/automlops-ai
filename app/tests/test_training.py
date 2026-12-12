import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

from ml_engine import training


@pytest.mark.parametrize(
    "problem_type, target_column, model_name, estimator",
    [
        (
            "binary_classification",
            "will renew?",
            "LogisticRegression",
            LogisticRegression(max_iter=200),
        ),
        (
            "regression",
            "monthly spend",
            "RandomForestRegressor",
            RandomForestRegressor(n_estimators=10, random_state=7),
        ),
    ],
)
def test_training_uses_generic_columns_and_fits_preprocessing(
    monkeypatch,
    problem_type,
    target_column,
    model_name,
    estimator,
):
    rng = np.random.default_rng(7)
    rows = 100
    numeric = rng.normal(size=rows)
    category = rng.choice(["basic", "premium", "plus"], size=rows)

    if problem_type == "binary_classification":
        target = np.where(numeric + (category == "premium") > 0, "yes", "no")
    else:
        target = 3.0 * numeric + (category == "premium") * 2.0

    frame = pd.DataFrame(
        {
            "numeric feature!": numeric,
            "subscription tier": category,
            target_column: target,
        }
    )
    frame.loc[[1, 4], "numeric feature!"] = np.nan
    frame.loc[[2, 5], "subscription tier"] = None

    monkeypatch.setattr(
        training,
        "get_models",
        lambda _: {model_name: estimator},
    )

    report, fitted_models = training.train_models(
        frame,
        {
            "target_column": target_column,
            "problem_type": problem_type,
            "numerical_features": ["numeric feature!"],
            "categorical_features": ["subscription tier"],
        },
    )

    assert report["status"] == "completed"
    assert report["best_algorithm"] == model_name
    assert report["model_results"][0]["status"] == "success"
    assert report["training_rows"] + report["testing_rows"] == rows
    assert report["_drift_baseline"]["row_count"] == report["training_rows"]
    assert set(fitted_models) == {model_name}
    assert len(fitted_models[model_name].predict(frame.iloc[:5])) == 5
