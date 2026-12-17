import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)


DEFAULT_FEATURE_SELECTION_CONFIG: dict[str, Any] = {
    "enable_feature_selection": True,
    "missing_threshold": 0.5,
    "correlation_threshold": 0.95,
    "enable_identifier_detection": True,
    "enable_duplicate_detection": True,
    "enable_constant_detection": True,
    "enable_model_based_selection": False,
    "feature_selection_mode": "automatic",
}

_IDENTIFIER_NAME_PATTERN = re.compile(
    r"(^|[\W_])(id|uuid|guid|identifier|record|row|index|key)([\W_]|$)",
    re.IGNORECASE,
)
_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$",
    re.IGNORECASE,
)
_DATE_VALUE_PATTERN = re.compile(
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}"
)
_HARD_EXCLUSION_REASONS = {
    "constant_column",
    "duplicate_column",
    "zero_variance",
    "invalid_or_unusable",
    "data_leakage",
}


def normalize_feature_selection_config(
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    normalized = {**DEFAULT_FEATURE_SELECTION_CONFIG, **(config or {})}
    mode = normalized["feature_selection_mode"]
    if mode not in {"automatic", "approval_based", "manual"}:
        raise ValueError(
            "feature_selection_mode must be automatic, approval_based, or manual."
        )

    for key in ("missing_threshold", "correlation_threshold"):
        value = normalized[key]
        if not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be between 0 and 1.")
        normalized[key] = float(value)

    for key in (
        "enable_feature_selection",
        "enable_identifier_detection",
        "enable_duplicate_detection",
        "enable_constant_detection",
        "enable_model_based_selection",
    ):
        if not isinstance(normalized[key], bool):
            raise ValueError(f"{key} must be a boolean.")

    return normalized


def _is_scalar_feature(series: pd.Series) -> bool:
    non_missing = series.dropna()
    return all(
        np.isscalar(value)
        or isinstance(value, (pd.Timestamp, np.datetime64))
        for value in non_missing
    )


def _looks_like_identifier(name: str, series: pd.Series) -> bool:
    values = series.dropna()
    if len(values) < 10:
        return False

    unique_ratio = values.nunique(dropna=True) / len(values)
    if unique_ratio < 0.98:
        return False

    sample = values.astype(str).head(100)
    uuid_like = bool(len(sample)) and sample.map(
        lambda value: bool(_UUID_PATTERN.fullmatch(value))
    ).all()

    normalized_name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name_hint = bool(_IDENTIFIER_NAME_PATTERN.search(normalized_name))

    sequential_numeric = False
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all() and len(numeric) > 1:
        observed = numeric.to_numpy(dtype=float)
        expected = np.arange(len(observed), dtype=float)
        sequential_numeric = bool(
            np.array_equal(observed, expected)
            or np.array_equal(observed, expected + 1)
        )

    return uuid_like or (unique_ratio >= 0.995 and (name_hint or sequential_numeric))


def _matches_target(feature: pd.Series, target: pd.Series) -> bool:
    valid = feature.notna() & target.notna()
    if int(valid.sum()) < 2:
        return False

    feature_values = feature.loc[valid].astype(str).to_numpy()
    target_values = target.loc[valid].astype(str).to_numpy()
    return bool(np.array_equal(feature_values, target_values))


def _column_type(series: pd.Series) -> str:
    if is_datetime64_any_dtype(series):
        return "datetime"
    if is_bool_dtype(series):
        return "categorical"
    if is_numeric_dtype(series):
        return "numerical"

    if not is_datetime_feature(series):
        return "categorical"
    parsed_dates = pd.to_datetime(
        series.dropna().head(100),
        errors="coerce",
        utc=True,
        format="mixed",
    )
    if len(parsed_dates) >= 10 and parsed_dates.notna().mean() >= 0.9:
        return "datetime"
    return "categorical"


def is_datetime_feature(series: pd.Series) -> bool:
    if is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().head(100).astype(str)
    if len(sample) < 10:
        return False
    date_like_ratio = sample.map(
        lambda value: bool(_DATE_VALUE_PATTERN.search(value))
    ).mean()
    if date_like_ratio < 0.9:
        return False
    parsed_dates = pd.to_datetime(
        sample,
        errors="coerce",
        utc=True,
        format="mixed",
    )
    return bool(parsed_dates.notna().mean() >= 0.9)


def _correlation_warnings(
    dataframe: pd.DataFrame,
    features: list[str],
    threshold: float,
) -> list[str]:
    numeric_features = [
        column
        for column in features
        if is_numeric_dtype(dataframe[column])
        and not is_bool_dtype(dataframe[column])
    ]
    if len(numeric_features) < 2:
        return []

    correlation_frame = dataframe[numeric_features]
    if len(correlation_frame) > 10_000:
        correlation_frame = correlation_frame.sample(
            n=10_000,
            random_state=42,
        )
    correlation = correlation_frame.corr(method="spearman").abs()
    warnings = []
    for index, first in enumerate(numeric_features):
        for second in numeric_features[index + 1:]:
            value = correlation.loc[first, second]
            if pd.notna(value) and value >= threshold:
                warnings.append(
                    f"Features '{first}' and '{second}' have absolute "
                    f"Spearman correlation {value:.3f}; review redundancy "
                    "but both are retained."
                )
    return warnings


def analyze_features(
    dataframe: pd.DataFrame,
    target_column: str,
    config: Mapping[str, Any] | None = None,
    included_features: list[str] | None = None,
    excluded_features: list[str] | None = None,
) -> dict[str, Any]:
    """Create deterministic, target-aware feature recommendations and report."""
    settings = normalize_feature_selection_config(config)
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    available = [str(column) for column in dataframe.columns if column != target_column]
    unknown = sorted(
        (set(included_features or []) | set(excluded_features or []))
        - set(available)
    )
    if unknown:
        raise ValueError(f"Unknown feature columns requested: {unknown}")
    overlap = set(included_features or []) & set(excluded_features or [])
    if overlap:
        raise ValueError(
            f"Features cannot be both included and excluded: {sorted(overlap)}"
        )

    reasons: dict[str, str] = {}
    warnings: list[str] = []
    missing_threshold = settings["missing_threshold"]
    active = settings["enable_feature_selection"]

    for column in available:
        series = dataframe[column]
        if not _is_scalar_feature(series):
            reasons[column] = "invalid_or_unusable"
            continue

        missing_ratio = float(series.isna().mean())
        if missing_ratio == 1:
            reasons[column] = "invalid_or_unusable"
            continue
        if active and missing_ratio > missing_threshold:
            reasons[column] = "excessive_missing_values"
            continue

        if active and settings["enable_constant_detection"]:
            non_missing = series.dropna()
            unique_count = int(non_missing.nunique(dropna=True))
            if unique_count <= 1:
                reasons[column] = (
                    "invalid_or_unusable"
                    if unique_count == 0
                    else "constant_column"
                )
                continue

            if len(non_missing) >= 100:
                dominant_ratio = (
                    float(non_missing.value_counts(normalize=True).iloc[0])
                )
                if dominant_ratio >= 0.999:
                    reasons[column] = "zero_variance"
                    continue

        if active and settings["enable_duplicate_detection"]:
            duplicate_of = next(
                (
                    prior
                    for prior in available
                    if prior != column
                    and prior in dataframe.columns
                    and dataframe[prior].equals(series)
                    and available.index(prior) < available.index(column)
                ),
                None,
            )
            if duplicate_of is not None:
                reasons[column] = "duplicate_column"
                warnings.append(
                    f"'{column}' duplicates '{duplicate_of}' and is excluded."
                )
                continue

        if active and _matches_target(series, dataframe[target_column]):
            reasons[column] = "data_leakage"
            continue

        if (
            active
            and settings["enable_identifier_detection"]
            and _looks_like_identifier(column, series)
        ):
            reasons[column] = "identifier_column"
            continue

        if _column_type(series) == "categorical":
            unique_count = int(series.nunique(dropna=True))
            if unique_count > 50 or (
                len(series) > 0 and unique_count / len(series) > 0.5
            ):
                warnings.append(
                    f"'{column}' has high categorical cardinality; it is retained "
                    "because cardinality alone is not sufficient reason to exclude it."
                )

    if not active:
        reasons = {
            column: reason
            for column, reason in reasons.items()
            if reason in {"invalid_or_unusable", "excessive_missing_values"}
        }

    hard_exclusions = {
        column
        for column, reason in reasons.items()
        if reason in _HARD_EXCLUSION_REASONS
    }
    soft_exclusions = set(reasons) - hard_exclusions
    eligible = set(available) - hard_exclusions
    user_excluded = set(excluded_features or [])
    eligible -= user_excluded

    recommended = eligible - soft_exclusions
    if included_features is not None:
        included = set(included_features)
        invalid_includes = sorted(included & hard_exclusions)
        if invalid_includes:
            raise ValueError(
                "Features that are constant, duplicated, leaking, or unusable "
                f"cannot be selected: {invalid_includes}"
            )
        selected = included & eligible
    elif settings["feature_selection_mode"] == "automatic":
        selected = recommended
    else:
        selected = set()

    for column in user_excluded:
        if column not in hard_exclusions:
            reasons[column] = "user_excluded"
    for column in sorted(eligible):
        if column in selected:
            reasons.pop(column, None)

    selected_features = [column for column in available if column in selected]
    excluded_report = []
    for column in available:
        if column in selected:
            continue
        if column in reasons:
            excluded_report.append(
                {"feature": column, "reason": reasons[column]}
            )
        elif included_features is not None:
            excluded_report.append(
                {"feature": column, "reason": "user_excluded"}
            )
    pending_features = (
        [column for column in available if column in eligible]
        if included_features is None
        and settings["feature_selection_mode"] != "automatic"
        else []
    )
    selectable_features = [
        column for column in available if column in eligible
    ]
    warnings.extend(
        _correlation_warnings(
            dataframe,
            selectable_features,
            settings["correlation_threshold"],
        )
    )

    recommendations = []
    if settings["feature_selection_mode"] == "approval_based":
        recommendations.append(
            "Review the proposed feature set and explicitly approve it before training."
        )
    elif settings["feature_selection_mode"] == "manual":
        recommendations.append(
            "Choose the included feature list before training; hard-invalid "
            "or target-leaking columns cannot be selected."
        )
    if any(item["reason"] == "identifier_column" for item in excluded_report):
        recommendations.append(
            "Identifier-like features were excluded based on both their value "
            "structure and high uniqueness; review exclusions if those features "
            "have domain meaning."
        )
    if any(
        item["reason"] == "excessive_missing_values"
        for item in excluded_report
    ):
        recommendations.append(
            "Review excluded high-missingness features and the configured "
            "missing-value threshold."
        )
    if settings["enable_model_based_selection"]:
        recommendations.append(
            "Permutation importance will be computed on the held-out test set; "
            "importance alone will not remove features."
        )

    return {
        "strategy": (
            "rule_based_with_model_based_importance"
            if settings["enable_model_based_selection"]
            else "rule_based"
        ),
        "mode": settings["feature_selection_mode"],
        "configuration": settings,
        "original_feature_count": len(available),
        "selected_feature_count": len(selected_features),
        "excluded_feature_count": len(excluded_report),
        "selected_features": selected_features,
        "recommended_features": [
            column for column in available if column in recommended
        ],
        "pending_features": pending_features,
        "excluded_features": excluded_report,
        "feature_importance_scores": {},
        "warnings": warnings,
        "recommendations": recommendations,
        "selectable_features": selectable_features,
    }
