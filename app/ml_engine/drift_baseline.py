import pandas as pd


def generate_drift_baseline(
    X: pd.DataFrame
) -> dict:

    baseline = {
        "row_count": len(X),
        "features": {}
    }

    for column in X.columns:

        series = X[column]

        missing_percentage = (
            float(series.isna().mean() * 100)
        )

        if pd.api.types.is_numeric_dtype(series):

            clean_series = series.dropna()

            baseline["features"][column] = {
                "type": "numerical",
                "missing_percentage": missing_percentage,
                "mean": float(clean_series.mean()),
                "std": float(clean_series.std() or 0),
                "min": float(clean_series.min()),
                "max": float(clean_series.max()),
                "median": float(clean_series.median()),
                "quantiles": {
                    "25": float(clean_series.quantile(0.25)),
                    "50": float(clean_series.quantile(0.50)),
                    "75": float(clean_series.quantile(0.75))
                }
            }

        else:

            frequencies = (
                series.fillna("__MISSING__")
                .astype(str)
                .value_counts(normalize=True)
                .to_dict()
            )

            baseline["features"][column] = {
                "type": "categorical",
                "missing_percentage": missing_percentage,
                "category_distribution": {
                    str(key): float(value)
                    for key, value in frequencies.items()
                }
            }

    return baseline