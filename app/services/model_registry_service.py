
import uuid
import mlflow

from models import (
    ModelCandidate,
    TrainingRun,
    ModelRegistry,
)
from config import settings


def register_approved_model(
    db,
    workflow,
    approval,
):
    """
    Register an MLflow model after production release approval.
    """

    candidate_id = workflow.configuration.get("candidate_id")

    if not candidate_id:
        raise ValueError("Candidate ID missing from workflow configuration.")

    candidate = (
        db.query(ModelCandidate)
        .filter(ModelCandidate.id == candidate_id)
        .with_for_update()
        .first()
    )

    if not candidate:
        raise ValueError("Model candidate not found.")

    if candidate.approval_status != "approved":
        raise ValueError("Candidate must be approved before registration.")

    if not candidate.model_uri or not candidate.mlflow_run_id:
        raise ValueError("MLflow model references are missing.")

    # Prevent duplicate registration for this workflow.
    existing = (
        db.query(ModelRegistry)
        .filter(ModelRegistry.workflow_id == workflow.id)
        .first()
    )

    if existing:
        return existing

    # Validate that the model artifact can actually be loaded.
    

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    loaded_model = mlflow.pyfunc.load_model(candidate.model_uri)

    if loaded_model is None:
        raise ValueError("MLflow model could not be loaded.")

    training_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.id == candidate.training_run_id)
        .first()
    )

    if not training_run:
        raise ValueError("Training run not found.")

    # Generate the next version for this model name.
    model_name = f"automlops-{candidate.algorithm.lower()}"

    latest = (
        db.query(ModelRegistry)
        .filter(ModelRegistry.model_name == model_name)
        .order_by(ModelRegistry.version.desc())
        .first()
    )

    version = latest.version + 1 if latest else 1

    # Extract the candidate's evaluation metrics.
    metrics = {
        "cv_score_mean": candidate.cv_score_mean,
        "cv_score_std": candidate.cv_score_std,
        "cv_metric": candidate.cv_metric,
        "test_metrics": candidate.test_metrics or {},
    }

    registry_record = ModelRegistry(
        id=str(uuid.uuid4()),
        workflow_id=workflow.id,
        model_name=model_name,
        version=version,
        algorithm=candidate.algorithm,
        problem_type=training_run.problem_type,
        mlflow_run_id=candidate.mlflow_run_id,
        mlflow_model_uri=candidate.model_uri,
        artifact_uri=None,
        metrics=metrics,
        stage="registered",
        is_champion=candidate.is_champion,
    )

    db.add(registry_record)
    db.flush()

    return registry_record
