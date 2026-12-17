from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from models import TrainingJob


def job_payload(job: TrainingJob) -> dict[str, Any]:
    return {
        "job_id": job.id,
        "dataset_id": job.dataset_id,
        "status": job.status,
        "message": job.message,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        **(job.result or {}),
    }


def create_job(
    db: Session,
    dataset_id: str,
    request_payload: dict[str, Any],
) -> TrainingJob:
    job = TrainingJob(
        id=str(uuid4()),
        dataset_id=dataset_id,
        status="queued",
        message="Training is queued.",
        request_payload=request_payload,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job
