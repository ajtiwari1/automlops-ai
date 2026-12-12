
import numpy as np
import pandas as pd


def generate_drift_baseline(
    X: pd.DataFrame,
    bins: int = 10
) -> dict:

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("Cannot generate baseline from empty data.")

    if bins < 1:
        raise ValueError("bins must be at least 1.")

    baseline = {
        "schema_version": 2,
        "row_count": int(len(X)),
        "features": {}
    }

    for column in X.columns:

        series = X[column]

        missing_count = int(series.isna().sum())

        missing_percentage = float(
            series.isna().mean() * 100
        )

        if pd.api.types.is_numeric_dtype(series):

            clean = series.dropna().astype(float)

            if len(clean):

                # Quantile-based histogram boundaries.
                quantiles = np.linspace(0, 1, bins + 1)

                edges = np.unique(
                    clean.quantile(quantiles).to_numpy()
                )

                # Handle constant numerical features.
                if len(edges) == 1:

                    value = float(edges[0])

                    internal_edges = [
                        value - 0.5,
                        value + 0.5
                    ]

                else:

                    internal_edges = (
                        edges[1:-1].tolist()
                    )

                histogram_edges = (
                    [-np.inf]
                    + internal_edges
                    + [np.inf]
                )

                counts, _ = np.histogram(
                    clean.to_numpy(),
                    bins=histogram_edges
                )

                feature_data = {
                    "type": "numerical",
                    "missing_percentage": missing_percentage,
                    "mean": float(clean.mean()),
                    "std": (
                        float(clean.std())
                        if len(clean) > 1 else 0.0
                    ),
                    "min": float(clean.min()),
                    "max": float(clean.max()),
                    "median": float(clean.median()),
                    "bin_edges": [
                        float(edge)
                        for edge in internal_edges
                    ],
                    "bin_counts": [
                        int(count)
                        for count in counts
                    ],
                    "missing_count": missing_count,
                    "row_count": int(len(X))
                }

            else:

                feature_data = {
                    "type": "numerical",
                    "missing_percentage": missing_percentage,
                    "mean": None,
                    "std": None,
                    "min": None,
                    "max": None,
                    "median": None,
                    "bin_edges": [],
                    "bin_counts": [0],
                    "missing_count": missing_count,
                    "row_count": int(len(X))
                }

        else:

            distribution = (
                series.fillna("__MISSING__")
                .astype(str)
                .value_counts(normalize=True)
                .to_dict()
            )

            feature_data = {
                "type": "categorical",
                "missing_percentage": missing_percentage,
                "category_distribution": {
                    str(key): float(value)
                    for key, value in distribution.items()
                },
                "missing_count": missing_count,
                "row_count": int(len(X))
            }

        baseline["features"][column] = feature_data

    return baseline
