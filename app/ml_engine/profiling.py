
import pandas as pd
import numpy as np


IDENTIFIER_KEYWORDS = [
    "id", "uuid", "customer_id", "email",
    "phone", "account_number"
]


def detect_column_type(column_name, series):
    name = column_name.lower().replace(" ", "_")

    if any(keyword in name for keyword in IDENTIFIER_KEYWORDS):
        return "identifier"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_bool_dtype(series):
        return "categorical"

    if pd.api.types.is_numeric_dtype(series):
        return "numerical"

    return "categorical"



def calculate_outliers(series):
    numeric_series = pd.to_numeric(series, errors="coerce").dropna()

    if numeric_series.empty:
        return {
            "count": 0,
            "lower_bound": None,
            "upper_bound": None
        }

    q1 = numeric_series.quantile(0.25)
    q3 = numeric_series.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - (1.5 * iqr)
    upper_bound = q3 + (1.5 * iqr)

    outliers = numeric_series[
        (numeric_series < lower_bound) |
        (numeric_series > upper_bound)
    ]

    return {
        "count": int(len(outliers)),
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound)
    }


def profile_dataset(df: pd.DataFrame):

    profile = {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": {}
    }

    for column in df.columns:

        series = df[column]
        column_type = detect_column_type(column, series)

        missing_count = int(series.isna().sum())

        column_info = {
            "column_type": column_type,
            "data_type": str(series.dtype),
            "missing_count": missing_count,
            "missing_percentage": round(
                (missing_count / len(df)) * 100, 2
            ) if len(df) else 0,
            "unique_values": int(series.nunique(dropna=True)),
            "high_cardinality": (
    series.nunique(dropna=True) / max(len(df), 1) > 0.95
)
        }

        if column_type in ["numerical", "numeric_high_cardinality"]:

            column_info["statistics"] = {
                "mean": float(series.mean()) if series.notna().any() else None,
                "median": float(series.median()) if series.notna().any() else None,
                "std": float(series.std()) if series.notna().any() else None,
                "min": float(series.min()) if series.notna().any() else None,
                "max": float(series.max()) if series.notna().any() else None
            }

            column_info["outliers"] = calculate_outliers(series)

        elif column_type == "categorical":

            column_info["top_values"] = {
                str(key): int(value)
                for key, value in series.value_counts(dropna=True).head(5).items()
            }

        profile["columns"][column] = column_info

    return profile
