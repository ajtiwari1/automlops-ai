import numpy as np
import pandas as pd
import pytest

from ml_engine.drift_baseline import generate_drift_baseline
from ml_engine.drift_detector import (
    calculate_psi,
    detect_dataset_drift,
    detect_feature_drift,
)


def make_reference_data(seed: int = 42, rows: int = 2_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "annual_income": rng.normal(60_000, 12_000, rows),
            "region name": rng.choice(
                ["North", "South", "East", "West"],
                size=rows,
                p=[0.25, 0.25, 0.25, 0.25],
            ),
        }
    )


def test_identical_training_distribution_has_zero_psi():
    training = make_reference_data()
    baseline = generate_drift_baseline(training)

    report = detect_dataset_drift(baseline, training)

    assert report["status"] == "stable"
    assert report["average_psi"] == pytest.approx(0.0, abs=1e-6)
    assert all(
        result["psi"] == pytest.approx(0.0, abs=1e-6)
        for result in report["feature_results"].values()
    )


def test_representative_batch_is_stable():
    baseline = generate_drift_baseline(make_reference_data(seed=10))
    production = make_reference_data(seed=11)

    report = detect_dataset_drift(baseline, production)

    assert report["status"] == "stable"
    assert report["average_psi"] < 0.1


def test_shifted_numeric_and_categorical_batch_is_significant():
    baseline = generate_drift_baseline(make_reference_data())
    rng = np.random.default_rng(7)
    production = pd.DataFrame(
        {
            "annual_income": rng.normal(145_000, 5_000, 2_000),
            "region name": rng.choice(
                ["North", "South", "East", "West"],
                size=2_000,
                p=[0.02, 0.03, 0.05, 0.90],
            ),
        }
    )

    report = detect_dataset_drift(baseline, production)

    assert report["status"] == "significant_drift"
    assert report["average_psi"] >= 0.2
    assert report["drifted_features_count"] > 0


def test_numerical_missing_value_shift_is_detected():
    baseline = generate_drift_baseline(
        pd.DataFrame({"value": np.arange(100, dtype=float)})
    )
    production = pd.Series([None] * 50 + list(range(50)), dtype="float64")

    result = detect_feature_drift(
        baseline["features"]["value"],
        production,
    )

    assert result["status"] == "significant_drift"
    assert result["missing_percentage"] == 50.0


def test_categorical_missing_value_shift_is_detected():
    baseline = generate_drift_baseline(
        pd.DataFrame({"region": ["North", "South"] * 50})
    )
    production = pd.Series(["North"] * 50 + [None] * 50, dtype="object")

    result = detect_feature_drift(
        baseline["features"]["region"],
        production,
    )

    assert result["status"] == "significant_drift"
    assert result["missing_percentage"] == 50.0


def test_missing_feature_is_significant_dataset_drift():
    baseline = generate_drift_baseline(
        pd.DataFrame({"expected_feature": [1.0, 2.0, 3.0]})
    )

    report = detect_dataset_drift(
        baseline,
        pd.DataFrame({"other_feature": [1.0, 2.0, 3.0]}),
    )

    assert report["status"] == "significant_drift"
    assert report["feature_results"]["expected_feature"]["status"] == (
        "missing_feature"
    )


def test_all_missing_numerical_reference_is_reported_as_insufficient():
    baseline = generate_drift_baseline(
        pd.DataFrame({"value": [np.nan, np.nan, np.nan]})
    )

    report = detect_dataset_drift(
        baseline,
        pd.DataFrame({"value": [1.0, 2.0, 3.0]}),
    )

    assert report["status"] == "insufficient_reference_data"
    assert report["average_psi"] == 0.0


@pytest.mark.parametrize(
    "expected, actual, epsilon",
    [
        ([1.0, -1.0], [1.0, 1.0], 1e-6),
        ([1.0, np.inf], [1.0, 1.0], 1e-6),
        ([1.0, 1.0], [1.0, 1.0], 0.0),
    ],
)
def test_invalid_psi_distributions_are_rejected(expected, actual, epsilon):
    with pytest.raises(ValueError):
        calculate_psi(expected, actual, epsilon)
