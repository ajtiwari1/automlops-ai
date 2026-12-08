
from typing import Any
from pydantic import BaseModel, Field


class ColumnAnalysis(BaseModel):
    column_name: str
    column_type: str
    missing_count: int
    missing_percentage: float
    unique_values: int
    is_high_cardinality: bool = False
    is_pii_candidate: bool = False


class DataQualityReport(BaseModel):
    row_count: int
    column_count: int
    duplicate_rows: int
    total_missing_values: int
    quality_issues: list[str] = Field(default_factory=list)
    columns: list[ColumnAnalysis] = Field(default_factory=list)


class MLReadinessReport(BaseModel):
    readiness_status: str
    recommended_problem_types: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(default_factory=list)
    target_candidates: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)


class DataAnalystReport(BaseModel):
    dataset_id: str
    data_quality: DataQualityReport
    ml_readiness: MLReadinessReport
    profile: dict[str, Any]
