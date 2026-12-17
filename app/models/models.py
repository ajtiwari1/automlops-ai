
from sqlalchemy import (
    Column,
    String,
    Integer,
    Float,
    DateTime,
    ForeignKey,
    Text,
    JSON,
    Boolean,
    Index,
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database import Base
import uuid
from datetime import datetime, timezone

class DataSource(Base):
    __tablename__ = "data_sources"

    id = Column(String(36), primary_key=True)
    name = Column(String(255), nullable=False)
    source_type = Column(String(50), nullable=False)  # csv, excel, postgres
    connection_config = Column(JSON, nullable=True)
    status = Column(String(30), default="active")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    datasets = relationship("Dataset", back_populates="data_source")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(36), primary_key=True)
    name = Column(String(255), nullable=False)
    file_name = Column(String(255), nullable=True)
    file_type = Column(String(30), nullable=True)
    storage_uri = Column(Text, nullable=False)

    row_count = Column(Integer, nullable=True)
    column_count = Column(Integer, nullable=True)
    size_bytes = Column(Integer, nullable=True)

    target_column = Column(String(255), nullable=True)
    problem_type = Column(String(30), nullable=True)

    data_source_id = Column(
        String(36),
        ForeignKey("data_sources.id"),
        nullable=True
    )

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    data_source = relationship("DataSource", back_populates="datasets")
    workflows = relationship("Workflow", back_populates="dataset")


class Workflow(Base):
    __tablename__ = "workflows"

    id = Column(String(36), primary_key=True)
    name = Column(String(255), nullable=False)
    status = Column(String(30), default="pending", index=True)

    dataset_id = Column(
        String(36),
        ForeignKey("datasets.id"),
        nullable=False
    )

    problem_type = Column(String(30), nullable=True)
    configuration = Column(JSON, nullable=True)
    result_summary = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)

    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    dataset = relationship("Dataset", back_populates="workflows")
    approvals = relationship("Approval", back_populates="workflow")
    models = relationship("ModelRegistry", back_populates="workflow")


class Approval(Base):
    __tablename__ = "approvals"

    id = Column(String(36), primary_key=True)

    workflow_id = Column(
        String(36),
        ForeignKey("workflows.id"),
        nullable=False
    )

    approval_type = Column(String(50), default="production_release")
    status = Column(String(30), default="pending", index=True)

    requested_by = Column(String(255), nullable=True)
    reviewed_by = Column(String(255), nullable=True)
    comments = Column(Text, nullable=True)

    requested_at = Column(DateTime(timezone=True), server_default=func.now())
    reviewed_at = Column(DateTime(timezone=True), nullable=True)

    workflow = relationship("Workflow", back_populates="approvals")


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id = Column(String(36), primary_key=True)

    workflow_id = Column(
        String(36),
        ForeignKey("workflows.id"),
        nullable=False
    )

    model_name = Column(String(255), nullable=False)
    version = Column(Integer, nullable=False)

    algorithm = Column(String(100), nullable=False)
    problem_type = Column(String(30), nullable=False)

    mlflow_run_id = Column(String(100), nullable=True)
    mlflow_model_uri = Column(Text, nullable=True)
    artifact_uri = Column(Text, nullable=True)

    metrics = Column(JSON, nullable=True)

    stage = Column(String(30), default="candidate", index=True)
    is_champion = Column(Boolean, default=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    workflow = relationship("Workflow", back_populates="models")

    __table_args__ = (
        Index("ix_model_name_version", "model_name", "version", unique=True),
    )

class DatasetAnalysis(Base):
    __tablename__ = "dataset_analyses"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )

    dataset_id = Column(
        String(36),
        ForeignKey("datasets.id"),
        nullable=False,
        index=True
    )

    status = Column(
        String(30),
        nullable=False,
        default="completed"
    )

    report = Column(
        JSON,
        nullable=False
    )

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

class TargetSelection(Base):
    __tablename__ = "target_selections"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    dataset_id = Column(
        String(36),
        ForeignKey("datasets.id"),
        nullable=False,
        index=True
    )

    target_column = Column(String(255), nullable=False)

    problem_type = Column(String(50), nullable=False)

    status = Column(String(30), default="selected", nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )

    dataset_id = Column(
        String(36),
        ForeignKey("datasets.id"),
        nullable=False,
        index=True
    )

    selection_id = Column(
        String(36),
        ForeignKey("target_selections.id"),
        nullable=False
    )

    status = Column(
        String(30),
        nullable=False,
        default="completed",
        index=True
    )

    target_column = Column(String(255), nullable=False)
    problem_type = Column(String(50), nullable=False)

    best_algorithm = Column(String(100), nullable=True)

    training_rows = Column(Integer, nullable=True)
    testing_rows = Column(Integer, nullable=True)
    cv_folds = Column(Integer, nullable=True)

    training_report = Column(JSON, nullable=False)
    mlflow_runs = Column(JSON, nullable=True)

    error_message = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True
    )


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(String(36), primary_key=True)
    dataset_id = Column(String(36), nullable=False, index=True)
    status = Column(String(30), nullable=False, default="queued", index=True)
    message = Column(Text, nullable=False)
    request_payload = Column(JSON, nullable=False)
    result = Column(JSON, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class ModelCandidate(Base):
    __tablename__ = "model_candidates"

    id = Column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4())
    )

    training_run_id = Column(
        String(36),
        ForeignKey("training_runs.id"),
        nullable=False,
        index=True
    )

    algorithm = Column(String(100), nullable=False)

    rank = Column(Integer, nullable=False)

    cv_score_mean = Column(Float, nullable=False)
    cv_score_std = Column(Float, nullable=False)

    cv_metric = Column(String(100), nullable=False)

    test_metrics = Column(JSON, nullable=True)

    mlflow_run_id = Column(String(100), nullable=True)
    model_id = Column(String(100), nullable=True)
    model_uri = Column(String(500), nullable=True)

    is_champion = Column(Boolean, default=False, nullable=False)

    approval_status = Column(
        String(30),
        default="pending",
        nullable=False,
        index=True
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
    reviewed_by = Column(String(255), nullable=True)

    reviewed_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    __table_args__ = (
        Index(
            "ix_training_run_algorithm",
            "training_run_id",
            "algorithm",
            unique=True
        ),
    )


class Deployment(Base):
    __tablename__ = "deployments"

    id = Column(String(36), primary_key=True)

    registry_id = Column(
        String(36),
        ForeignKey("model_registry.id"),
        nullable=False,
        index=True
    )

    deployment_name = Column(String(255), nullable=False)
    environment = Column(String(50), default="development")

    status = Column(
        String(30),
        default="pending",
        nullable=False,
        index=True
    )

    container_image = Column(String(500), nullable=True)
    endpoint_url = Column(String(500), nullable=True)
    host_port = Column(Integer, nullable=True)

    configuration = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now()
    )
    # Prediction monitoring metrics
    request_count = Column(
        Integer,
        default=0,
        nullable=False
    )

    success_count = Column(
        Integer,
        default=0,
        nullable=False
    )

    failure_count = Column(
        Integer,
        default=0,
        nullable=False
    )

    total_latency_ms = Column(
        Float,
        default=0.0,
        nullable=False
    )

    avg_latency_ms = Column(
        Float,
        default=0.0,
        nullable=False
    )

    last_prediction_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

class DriftReport(Base):
    __tablename__ = "drift_reports"

    id = Column(String(36), primary_key=True)

    deployment_id = Column(
        String(36),
        ForeignKey("deployments.id"),
        nullable=False,
        index=True
    )

    model_id = Column(String(255), nullable=True)

    status = Column(String(40), nullable=False, index=True)

    average_psi = Column(Float, nullable=False, default=0.0)

    drifted_features = Column(JSON, nullable=True)

    feature_results = Column(JSON, nullable=True)

    production_rows = Column(Integer, nullable=False)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )
