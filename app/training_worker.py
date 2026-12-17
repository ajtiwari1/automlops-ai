import logging
import time
from datetime import datetime, timezone
from typing import Any

from database import SessionLocal
from fastapi import HTTPException
from main import train_dataset_models
from models import TrainingJob
from schema.analysis import FeatureSelectionRequest

logger = logging.getLogger("training_worker")


def _claim_next_job() -> dict[str, Any] | None:
    db = SessionLocal()
    try:
        job = (
            db.query(TrainingJob)
            .filter(TrainingJob.status == "queued")
            .order_by(TrainingJob.created_at.asc())
            .with_for_update(skip_locked=True)
            .first()
        )
        if job is None:
            return None

        job.status = "running"
        job.message = "Model training has started."
        job.updated_at = datetime.now(timezone.utc)
        payload = {
            "job_id": job.id,
            "dataset_id": job.dataset_id,
            "request_payload": job.request_payload,
        }
        db.commit()
        return payload
    finally:
        db.close()


def _update_job(
    job_id: str,
    status: str,
    message: str,
    result: dict[str, Any] | None = None,
) -> None:
    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        if job is None:
            logger.error("Training job %s disappeared before completion", job_id)
            return
        job.status = status
        job.message = message
        job.result = result
        job.updated_at = datetime.now(timezone.utc)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _run_job(job_data: dict[str, Any]) -> None:
    job_id = job_data["job_id"]
    logger.info(
        "Training job %s: validating request for dataset %s",
        job_id,
        job_data["dataset_id"],
    )
    db = SessionLocal()
    try:
        feature_request = FeatureSelectionRequest.model_validate(
            job_data["request_payload"]
        )
        logger.info(
            "Training job %s: request validated; invoking training workflow",
            job_id,
        )
        result = train_dataset_models(
            job_data["dataset_id"],
            db,
            feature_request,
        )
        _update_job(
            job_id,
            "completed",
            (
                "Model training completed"
                f" ({result['training_report']['best_algorithm']})."
            ),
            {
                "training_run_id": result["training_run_id"],
                "best_algorithm": result["training_report"]["best_algorithm"],
            },
        )
        logger.info(
            "Training job %s completed: training_run_id=%s best_algorithm=%s",
            job_id,
            result["training_run_id"],
            result["training_report"]["best_algorithm"],
        )
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, str) else (
            "Model training failed."
        )
        logger.error(
            "Training job %s failed with HTTP %s: %s",
            job_id,
            exc.status_code,
            detail,
        )
        _update_job(job_id, "failed", detail)
    except Exception:
        db.rollback()
        logger.exception("Training job %s failed", job_id)
        _update_job(
            job_id,
            "failed",
            "Model training failed. Check the training worker logs for details.",
        )
    finally:
        db.close()


def _mark_interrupted_jobs() -> None:
    db = SessionLocal()
    try:
        jobs = db.query(TrainingJob).filter(
            TrainingJob.status == "running"
        ).all()
        for job in jobs:
            job.status = "failed"
            job.message = (
                "Training worker restarted before this job completed. "
                "Start a new training job."
            )
            job.updated_at = datetime.now(timezone.utc)
        if jobs:
            db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _wait_for_job_table() -> None:
    while True:
        db = SessionLocal()
        try:
            db.query(TrainingJob.id).limit(1).all()
            return
        except Exception as exc:
            db.rollback()
            logger.warning(
                "Waiting for training job table (%s)",
                type(exc).__name__,
            )
            time.sleep(2)
        finally:
            db.close()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    _wait_for_job_table()
    _mark_interrupted_jobs()
    logger.info("Training worker is ready")
    while True:
        try:
            job = _claim_next_job()
            if job is None:
                time.sleep(1)
                continue
            logger.info("Starting training job %s", job["job_id"])
            _run_job(job)
        except Exception:
            logger.exception("Training worker loop failed")
            time.sleep(2)


if __name__ == "__main__":
    main()
