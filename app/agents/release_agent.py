
import uuid
from datetime import datetime, timezone

from models import Workflow, Approval, ModelCandidate, TrainingRun


def create_release_workflow(
    db,
    candidate_id: str,
    requested_by: str,
    comments: str | None = None
):
    candidate = (
        db.query(ModelCandidate)
        .filter(ModelCandidate.id == candidate_id)
        .first()
    )

    if not candidate:
        raise ValueError("Model candidate not found.")

    if candidate.approval_status != "approved":
        raise ValueError(
            "Only approved model candidates can be released."
        )

    training_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.id == candidate.training_run_id)
        .first()
    )

    if not training_run:
        raise ValueError("Training run not found.")

    workflow = Workflow(
        id=str(uuid.uuid4()),
        name=f"Release-{candidate.algorithm}",
        status="pending",
        dataset_id=training_run.dataset_id,
        problem_type=training_run.problem_type,
        configuration={
            "candidate_id": candidate.id,
            "training_run_id": training_run.id,
            "algorithm": candidate.algorithm,
            "mlflow_run_id": candidate.mlflow_run_id,
        },
        started_at=datetime.now(timezone.utc),
    )

    db.add(workflow)
    db.flush()

    approval = Approval(
        id=str(uuid.uuid4()),
        workflow_id=workflow.id,
        approval_type="production_release",
        status="pending",
        requested_by=requested_by,
        comments=comments,
    )

    db.add(approval)
    db.commit()

    db.refresh(workflow)
    db.refresh(approval)

    return workflow, approval
