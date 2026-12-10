
import pandas as pd

from database import SessionLocal
from models import Dataset

from services.dataset_service import download_dataset
from ml_engine.dataset_loader import load_dataset
from ml_engine.profiling import profile_dataset

from orchestrator.state import DataAnalystState
from schema.analysis import (
    ColumnAnalysis,
    DataQualityReport,
    MLReadinessReport,
    DataAnalystReport,
)


PII_KEYWORDS = [
    "name",
    "email",
    "phone",
    "address",
    "customer_id",
    "ssn",
    "passport",
]
FREE_TEXT_KEYWORDS = [
    "note",
    "notes",
    "comment",
    "comments",
    "description",
    "feedback",
    "remarks",
    "review",
    "message",
    "text",
]


def load_dataset_node(state: DataAnalystState):
    """Retrieve dataset metadata and download its file."""

    db = SessionLocal()

    try:
        dataset = (
            db.query(Dataset)
            .filter(Dataset.id == state["dataset_id"])
            .first()
        )

        if dataset is None:
            raise ValueError(
                f"Dataset not found: {state['dataset_id']}"
            )

        file_path = download_dataset(dataset.storage_uri)
        dataframe = load_dataset(file_path)

        return {
            "storage_uri": dataset.storage_uri,
            "file_path": file_path,
            "dataframe": dataframe,
        }

    finally:
        db.close()


def profiling_node(state: DataAnalystState):
    """Run the existing dataset profiling engine."""

    df = state["dataframe"]
    profile = profile_dataset(df)

    return {
        "profile": profile
    }


def data_quality_node(state: DataAnalystState):
    """Analyze missing values, duplicates and data quality."""

    profile = state["profile"]

    issues = []
    total_missing = 0
    analyzed_columns = []
    excluded_columns = []
    target_candidates = []
    problem_types = []
    recommendations = []
    target_details = []

    for column_name, info in profile["columns"].items():

        missing = info["missing_count"]
        total_missing += missing

        if missing > 0:
            issues.append(
                f"{column_name} has {missing} missing values "
                f"({info['missing_percentage']}%)."
            )

        is_pii = (
                info["column_type"] == "identifier"
                or any(
                keyword in column_name.lower()
                for keyword in PII_KEYWORDS
                 )
                )
       

        analyzed_columns.append(
            ColumnAnalysis(
                column_name=column_name,
                column_type=info["column_type"],
                missing_count=missing,
                missing_percentage=info["missing_percentage"],
                unique_values=info["unique_values"],
                is_high_cardinality=info.get(
                    "high_cardinality", False
                ),
                is_pii_candidate=is_pii,
            ).model_dump()
        )

    if profile["duplicate_rows"] > 0:
        issues.append(
            f"Dataset contains {profile['duplicate_rows']} duplicate rows."
        )

    report = DataQualityReport(
        row_count=profile["row_count"],
        column_count=profile["column_count"],
        duplicate_rows=profile["duplicate_rows"],
        total_missing_values=total_missing,
        quality_issues=issues,
        columns=[
            ColumnAnalysis(**column)
            for column in analyzed_columns
        ],
    )

    return {
        "data_quality": report.model_dump()
    }



def ml_readiness_node(state: DataAnalystState):
    """Identify suitable ML targets and excluded features."""

    df = state["dataframe"]
    profile = state["profile"]

    excluded_columns = []
    target_candidates = []
    problem_types = []
    recommendations = []

    target_details = []

    for column_name, info in profile["columns"].items():

        column_type = info["column_type"]
        unique_values = info["unique_values"]
        missing_count = info["missing_count"]

        column_lower = column_name.lower()

        # 1. Detect identifiers and potential PII
        is_pii = (
            column_type == "identifier"
            or any(
                keyword in column_lower
                for keyword in PII_KEYWORDS
            )
        )

        if is_pii:
            excluded_columns.append(column_name)
            continue
        is_free_text = any(
                    keyword in column_name.lower()
                    for keyword in FREE_TEXT_KEYWORDS
                )
        
        if is_free_text:
            excluded_columns.append(column_name)
            continue

        # 2. Exclude constant columns
        if unique_values <= 1:
            excluded_columns.append(column_name)
            continue

        # 3. Exclude datetime columns from direct target selection
        if column_type == "datetime":
            excluded_columns.append(column_name)
            continue

        # 4. Exclude likely free-text columns
        if column_type == "categorical":
            cardinality_ratio = (
                unique_values / max(profile["row_count"], 1)
            )

            if cardinality_ratio > 0.5 or unique_values > 50:
                excluded_columns.append(column_name)
                continue

        # 5. Identify numerical targets
        if column_type == "numerical":

            target_candidates.append(column_name)

            target_details.append({
                "column_name": column_name,
                "problem_type": "regression",
                "unique_values": unique_values,
                "missing_count": missing_count,
                "reason": "Numerical column suitable for regression."
            })

            if "regression" not in problem_types:
                problem_types.append("regression")

        # 6. Identify categorical targets
        elif column_type == "categorical":

            if unique_values == 2:
                candidate_type = "binary_classification"
            else:
                candidate_type = "multiclass_classification"

            target_candidates.append(column_name)

            target_details.append({
                "column_name": column_name,
                "problem_type": candidate_type,
                "unique_values": unique_values,
                "missing_count": missing_count,
                "reason": (
                    "Categorical column suitable for "
                    f"{candidate_type}."
                )
            })

            if candidate_type not in problem_types:
                problem_types.append(candidate_type)

    # Dataset-level recommendations
    if profile["row_count"] < 1000:
        recommendations.append(
            "Dataset has fewer than 1000 rows. "
            "Use cross-validation and avoid overly complex models."
        )

    if excluded_columns:
        recommendations.append(
            "Some columns were excluded because they are identifiers, "
            "potential PII, datetime, constant, or unsuitable "
            "high-cardinality categorical columns."
        )

    if any(
        info["missing_count"] > 0
        for info in profile["columns"].values()
    ):
        recommendations.append(
            "Missing-value imputation should be considered "
            "before model training."
        )

    if not target_candidates:
        readiness_status = "no_suitable_target"
        recommendations.append(
            "No suitable target candidates were identified."
        )
    else:
        readiness_status = "needs_target_selection"

    # Build ML readiness report
    readiness = MLReadinessReport(
        readiness_status=readiness_status,
        recommended_problem_types=problem_types,
        excluded_columns=excluded_columns,
        target_candidates=target_candidates,
        recommendations=recommendations,
    )

    return {
        "ml_readiness": readiness.model_dump(),
        "target_details": target_details
    }



def generate_report_node(state: DataAnalystState):
    """Combine profiling and readiness into one report."""

    report = DataAnalystReport(
        dataset_id=state["dataset_id"],
        data_quality=DataQualityReport(
            **state["data_quality"]
        ),
        ml_readiness=MLReadinessReport(
            **state["ml_readiness"]
        ),
        profile=state["profile"],
        target_details=state.get("target_details", []),
    )

    return {
        "report": report.model_dump()
    }
