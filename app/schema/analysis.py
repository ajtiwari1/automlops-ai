
from typing import Any
from pydantic import BaseModel, Field,field_validator


class ColumnAnalysis(BaseModel):
    column_name: str
    column_type: str
    missing_count: int
    missing_percentage: float
    unique_values: int
    is_high_cardinality: bool = False
    is_pii_candidate: bool = False

class TargetDetail(BaseModel):
    column_name: str
    problem_type: str
    unique_values: int
    missing_count: int
    reason: str

class TargetSelectionRequest(BaseModel):
    target_column: str
    problem_type: str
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
    target_details: list[TargetDetail] = Field(default_factory=list)


class MLTrainingPlan(BaseModel):
    dataset_id: str

    target_column: str
    problem_type: str

    feature_columns: list[str] = Field(default_factory=list)

    numerical_features: list[str] = Field(default_factory=list)
    categorical_features: list[str] = Field(default_factory=list)
    datetime_features: list[str] = Field(default_factory=list)

    excluded_columns: list[str] = Field(default_factory=list)
    feature_selection: dict[str, Any] = Field(default_factory=dict)
    feature_selection_config: dict[str, Any] = Field(default_factory=dict)

    algorithms: list[str] = Field(default_factory=list)

    validation_strategy: str

    preprocessing_steps: list[str] = Field(default_factory=list)

    evaluation_metrics: list[str] = Field(default_factory=list)

    recommendations: list[str] = Field(default_factory=list)
    cv_folds: int
    training_rows: int
    dropped_target_rows: int

    class_distribution: dict[str, int] = Field(
        default_factory=dict
    )


class FeatureSelectionRequest(BaseModel):
    enable_feature_selection: bool = True
    missing_threshold: float = Field(default=0.5, ge=0, le=1)
    correlation_threshold: float = Field(default=0.95, ge=0, le=1)
    enable_identifier_detection: bool = True
    enable_duplicate_detection: bool = True
    enable_constant_detection: bool = True
    enable_model_based_selection: bool = False
    feature_selection_mode: str = "automatic"
    included_features: list[str] | None = None
    excluded_features: list[str] = Field(default_factory=list)
    approved_features: list[str] | None = None

    @field_validator("feature_selection_mode")
    @classmethod
    def validate_feature_selection_mode(cls, value):
        allowed = {"automatic", "approval_based", "manual"}
        if value not in allowed:
            raise ValueError(
                "feature_selection_mode must be automatic, approval_based, or manual."
            )
        return value


class ModelApprovalRequest(BaseModel):
    decision: str
    reviewed_by: str
    comments: str | None = None

    @field_validator("decision")
    @classmethod
    def validate_decision(cls, value):
        allowed = ["approved", "rejected"]

        if value not in allowed:
            raise ValueError(
                "Decision must be either 'approved' or 'rejected'."
            )

        return value

    @field_validator("reviewed_by")
    @classmethod
    def validate_reviewer(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("reviewed_by cannot be empty.")

        return value


class ModelReleaseRequest(BaseModel):
    candidate_id: str
    requested_by: str
    comments: str | None = None

    @field_validator("candidate_id")
    @classmethod
    def validate_candidate_id(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("candidate_id cannot be empty.")

        return value

    @field_validator("requested_by")
    @classmethod
    def validate_requested_by(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("requested_by cannot be empty.")

        return value
