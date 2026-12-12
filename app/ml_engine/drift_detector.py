
import numpy as np
import pandas as pd


def calculate_psi(
    expected: list,
    actual: list,
    epsilon: float = 1e-6
) -> float:

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if expected.shape != actual.shape:
        raise ValueError(
            f"PSI dimensions differ: expected {expected.shape}, "
            f"actual {actual.shape}"
        )

    if expected.ndim != 1:
        raise ValueError("PSI distributions must be one-dimensional.")

    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("PSI epsilon must be a positive finite number.")

    if (
        not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
        or (expected < 0).any()
        or (actual < 0).any()
    ):
        raise ValueError(
            "PSI distributions must contain finite, non-negative values."
        )

    if expected.sum() <= 0 or actual.sum() <= 0:
        raise ValueError(
            "PSI distributions must have positive totals."
        )

    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


def detect_feature_drift(
    reference: dict,
    production: pd.Series
) -> dict:

    total_rows = len(production)

    if total_rows == 0:
        raise ValueError(
            "Production data cannot be empty."
        )

    reference_rows = int(
        reference.get("row_count", 0)
    )

    missing_count = int(production.isna().sum())

    missing_percentage = float(
        production.isna().mean() * 100
    )

    if reference["type"] == "numerical":

        expected_counts = list(
            reference.get("bin_counts", [])
        )

        bin_edges = list(
            reference.get("bin_edges", [])
        )

        if not expected_counts:
            raise ValueError(
                "Numerical baseline is missing bin_counts."
            )

        # No valid numerical observations existed in training.
        if sum(expected_counts) == 0:

            return {
                "psi": None,
                "status": "insufficient_reference_data",
                "production_rows": total_rows,
                "missing_percentage": round(
                    missing_percentage, 2
                )
            }

        clean = production.dropna().astype(float)

        histogram_edges = (
            [-np.inf] + bin_edges + [np.inf]
        )

        if len(histogram_edges) != len(expected_counts) + 1:
            raise ValueError(
                "Numerical baseline bin_edges and bin_counts "
                "have incompatible dimensions."
            )

        if not np.all(np.diff(histogram_edges) > 0):
            raise ValueError(
                "Numerical baseline bin_edges must be strictly increasing."
            )

        actual_counts = (
            np.histogram(
                clean.to_numpy(),
                bins=histogram_edges
            )[0].tolist()
            if len(clean)
            else [0] * len(expected_counts)
        )

        # Add missing observations as a separate PSI bucket.
        expected_counts.append(
            int(reference.get("missing_count", 0))
        )

        actual_counts.append(missing_count)

    elif reference["type"] == "categorical":

        expected_distribution = reference.get(
            "category_distribution", {}
        )

        if not expected_distribution:
            raise ValueError(
                "Categorical baseline is missing category_distribution."
            )

        actual_distribution = (
            production.fillna("__MISSING__")
            .astype(str)
            .value_counts()
            .to_dict()
        )

        categories = sorted(
            set(expected_distribution)
            | set(actual_distribution)
        )

        # Convert reference proportions into counts.
        expected_counts = [
            float(expected_distribution.get(category, 0.0))
            * reference_rows
            for category in categories
        ]

        actual_counts = [
            int(actual_distribution.get(category, 0))
            for category in categories
        ]

    else:
        raise ValueError(
            f"Unsupported feature type: {reference['type']}"
        )

    psi = calculate_psi(
        expected_counts,
        actual_counts
    )

    if psi < 0.1:
        status = "stable"
    elif psi < 0.2:
        status = "moderate_drift"
    else:
        status = "significant_drift"

    return {
        "psi": round(psi, 6),
        "status": status,
        "production_rows": total_rows,
        "missing_percentage": round(
            missing_percentage, 2
        )
    }


def detect_dataset_drift(
    baseline: dict,
    production_df: pd.DataFrame
) -> dict:

    if production_df.empty:
        raise ValueError(
            "Production dataset cannot be empty."
        )

    if "features" not in baseline:
        raise ValueError(
            "Invalid drift baseline: features are missing."
        )

    feature_results = {}

    for feature_name, reference in baseline["features"].items():

        if feature_name not in production_df.columns:

            feature_results[feature_name] = {
                "status": "missing_feature",
                "psi": None,
                "production_rows": len(production_df)
            }

            continue

        result = detect_feature_drift(
            reference=reference,
            production=production_df[feature_name]
        )

        feature_results[feature_name] = result

    valid_scores = [
        result["psi"]
        for result in feature_results.values()
        if result.get("psi") is not None
    ]

    average_psi = (
        sum(valid_scores) / len(valid_scores)
        if valid_scores else 0.0
    )

    drifted_features = [
        feature
        for feature, result in feature_results.items()
        if result["status"] in [
            "moderate_drift",
            "significant_drift",
            "missing_feature"
        ]
    ]

    insufficient_features = [
        feature
        for feature, result in feature_results.items()
        if result["status"] == "insufficient_reference_data"
    ]

    if any(
        result["status"] in [
            "significant_drift",
            "missing_feature"
        ]
        for result in feature_results.values()
    ):
        dataset_status = "significant_drift"

    elif drifted_features:
        dataset_status = "moderate_drift"

    elif insufficient_features:
        dataset_status = "insufficient_reference_data"

    else:
        dataset_status = "stable"

    return {
        "status": dataset_status,
        "average_psi": round(average_psi, 6),
        "total_features": len(feature_results),
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "insufficient_features": insufficient_features,
        "production_rows": len(production_df),
        "feature_results": feature_results
    }
