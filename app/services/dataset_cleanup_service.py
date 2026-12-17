import logging
from urllib.parse import urlparse

from fastapi import HTTPException
from sqlalchemy.orm import Session

from config import settings
from models import (
    Approval,
    Dataset,
    DatasetAnalysis,
    Deployment,
    DriftReport,
    ModelCandidate,
    ModelRegistry,
    TargetSelection,
    TrainingJob,
    TrainingRun,
    Workflow,
)
from services.dataset_service import s3_client
from services.deployment_runtime import remove_deployment_runtime
from services.mlflow_service import client as mlflow_client


logger = logging.getLogger(__name__)
MLFLOW_ARTIFACT_BUCKET = "mlflow-artifacts"


def _s3_location(uri: str) -> tuple[str, str]:
    parsed_uri = urlparse(uri)
    if parsed_uri.scheme == "s3":
        bucket, prefix = parsed_uri.netloc, parsed_uri.path.lstrip("/")
    elif parsed_uri.scheme == "mlflow-artifacts":
        bucket, prefix = MLFLOW_ARTIFACT_BUCKET, parsed_uri.path.lstrip("/")
    else:
        raise ValueError("Unsupported artifact storage URI.")

    if not bucket or not prefix:
        raise ValueError("Artifact storage URI is incomplete.")
    if bucket != MLFLOW_ARTIFACT_BUCKET:
        raise ValueError("Artifact URI points outside the MLflow artifact bucket.")
    return bucket, prefix.rstrip("/") + "/"


def _delete_s3_prefix(bucket: str, prefix: str) -> int:
    paginator = s3_client.get_paginator("list_objects_v2")
    deleted_count = 0
    pending = []

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            pending.append({"Key": item["Key"]})
            if len(pending) == 1000:
                response = s3_client.delete_objects(
                    Bucket=bucket,
                    Delete={"Objects": pending, "Quiet": True},
                )
                errors = response.get("Errors", [])
                if errors:
                    raise RuntimeError(
                        f"Object storage reported {len(errors)} deletion errors."
                    )
                deleted_count += len(pending)
                pending = []

    if pending:
        response = s3_client.delete_objects(
            Bucket=bucket,
            Delete={"Objects": pending, "Quiet": True},
        )
        errors = response.get("Errors", [])
        if errors:
            raise RuntimeError(
                f"Object storage reported {len(errors)} deletion errors."
            )
        deleted_count += len(pending)

    return deleted_count


def _collect_model_ids(candidates, registries, training_runs) -> set[str]:
    model_ids = {
        candidate.model_id
        for candidate in candidates
        if candidate.model_id
    }
    run_ids = {
        item.get("model_id")
        for run in training_runs
        for item in (run.mlflow_runs or [])
        if isinstance(item, dict)
    }
    model_ids.update(model_id for model_id in run_ids if model_id)

    for item in [*candidates, *registries]:
        model_uri = getattr(item, "model_uri", None) or getattr(
            item,
            "mlflow_model_uri",
            None,
        )
        if model_uri and model_uri.startswith("models:/m-"):
            model_ids.add(model_uri.removeprefix("models:/"))
    return model_ids


def _collect_run_ids(candidates, registries, training_runs) -> set[str]:
    run_ids = {
        run_id
        for item in [*candidates, *registries]
        if (run_id := getattr(item, "mlflow_run_id", None))
    }
    for run in training_runs:
        run_ids.update(
            item["run_id"]
            for item in (run.mlflow_runs or [])
            if isinstance(item, dict) and item.get("run_id")
        )
    return run_ids


def _remove_mlflow_artifacts(model_ids: set[str], run_ids: set[str]) -> int:
    artifact_prefixes: set[tuple[str, str]] = set()
    logged_models = {}
    mlflow_runs = {}

    for model_id in model_ids:
        logged_model = mlflow_client.get_logged_model(model_id)
        logged_models[model_id] = logged_model
        location = getattr(logged_model, "artifact_location", None)
        if location:
            artifact_prefixes.add(_s3_location(location))

    for run_id in run_ids:
        mlflow_run = mlflow_client.get_run(run_id)
        mlflow_runs[run_id] = mlflow_run
        artifact_uri = mlflow_run.info.artifact_uri
        if artifact_uri:
            artifact_prefixes.add(_s3_location(artifact_uri))

    for model_id, logged_model in logged_models.items():
        status = getattr(logged_model, "status", "")
        status_value = getattr(status, "value", status)
        if str(status_value).upper() != "DELETED":
            mlflow_client.delete_logged_model(model_id)

    for run_id, mlflow_run in mlflow_runs.items():
        if str(mlflow_run.info.lifecycle_stage).lower() != "deleted":
            mlflow_client.delete_run(run_id)

    deleted_objects = 0
    for bucket, prefix in sorted(artifact_prefixes):
        deleted_objects += _delete_s3_prefix(bucket, prefix)
    return deleted_objects


def cleanup_dataset(db: Session, dataset_id: str) -> dict:
    dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    active_jobs = (
        db.query(TrainingJob)
        .filter(
            TrainingJob.dataset_id == dataset_id,
            TrainingJob.status.in_(["queued", "running"]),
        )
        .count()
    )
    if active_jobs:
        raise HTTPException(
            status_code=409,
            detail=(
                "Dataset cleanup is blocked while training jobs are queued "
                "or running."
            ),
        )

    workflows = (
        db.query(Workflow)
        .filter(Workflow.dataset_id == dataset_id)
        .all()
    )
    workflow_ids = [workflow.id for workflow in workflows]
    analyses = (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .count()
    )
    selections = (
        db.query(TargetSelection)
        .filter(TargetSelection.dataset_id == dataset_id)
        .all()
    )
    selection_ids = [selection.id for selection in selections]
    training_runs = (
        db.query(TrainingRun)
        .filter(TrainingRun.dataset_id == dataset_id)
        .all()
    )
    training_run_ids = [run.id for run in training_runs]
    candidates = (
        db.query(ModelCandidate)
        .filter(ModelCandidate.training_run_id.in_(training_run_ids))
        .all()
        if training_run_ids
        else []
    )
    registries = (
        db.query(ModelRegistry)
        .filter(ModelRegistry.workflow_id.in_(workflow_ids))
        .all()
        if workflow_ids
        else []
    )
    registry_ids = [registry.id for registry in registries]
    deployments = (
        db.query(Deployment)
        .filter(Deployment.registry_id.in_(registry_ids))
        .all()
        if registry_ids
        else []
    )
    deployment_ids = [deployment.id for deployment in deployments]
    model_ids = _collect_model_ids(candidates, registries, training_runs)
    run_ids = _collect_run_ids(candidates, registries, training_runs)
    parsed_uri = urlparse(dataset.storage_uri)
    if (
        parsed_uri.scheme != "s3"
        or parsed_uri.netloc != settings.dataset_bucket
        or not parsed_uri.path.lstrip("/")
    ):
        raise HTTPException(
            status_code=500,
            detail="Dataset storage URI is invalid; cleanup was not started.",
        )

    try:
        for deployment in deployments:
            remove_deployment_runtime(deployment)
        mlflow_artifacts_deleted = _remove_mlflow_artifacts(
            model_ids,
            run_ids,
        )
        s3_client.delete_object(
            Bucket=settings.dataset_bucket,
            Key=parsed_uri.path.lstrip("/"),
        )
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Dataset cleanup failed for %s (%s)",
            dataset_id,
            type(exc).__name__,
        )
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(
            status_code=502,
            detail=(
                "External cleanup failed before database records were "
                "removed. Check API logs and retry cleanup."
            ),
        ) from exc

    deleted = {
        "dataset": 1,
        "analyses": analyses,
        "training_jobs": db.query(TrainingJob)
        .filter(TrainingJob.dataset_id == dataset_id)
        .count(),
        "workflows": len(workflow_ids),
        "approvals": 0,
        "target_selections": len(selection_ids),
        "training_runs": len(training_run_ids),
        "model_candidates": len(candidates),
        "registered_models": len(registry_ids),
        "deployments": len(deployment_ids),
        "drift_reports": 0,
        "mlflow_models": len(model_ids),
        "mlflow_runs": len(run_ids),
        "mlflow_artifacts": mlflow_artifacts_deleted,
    }

    if deployment_ids:
        deleted["drift_reports"] = (
            db.query(DriftReport)
            .filter(DriftReport.deployment_id.in_(deployment_ids))
            .delete(synchronize_session=False)
        )
        db.query(Deployment).filter(
            Deployment.id.in_(deployment_ids)
        ).delete(synchronize_session=False)
    if workflow_ids:
        deleted["approvals"] = (
            db.query(Approval)
            .filter(Approval.workflow_id.in_(workflow_ids))
            .delete(synchronize_session=False)
        )
        db.query(ModelRegistry).filter(
            ModelRegistry.workflow_id.in_(workflow_ids)
        ).delete(synchronize_session=False)
        db.query(Workflow).filter(
            Workflow.id.in_(workflow_ids)
        ).delete(synchronize_session=False)
    if training_run_ids:
        db.query(ModelCandidate).filter(
            ModelCandidate.training_run_id.in_(training_run_ids)
        ).delete(synchronize_session=False)
        db.query(TrainingRun).filter(
            TrainingRun.id.in_(training_run_ids)
        ).delete(synchronize_session=False)
    if selection_ids:
        db.query(TargetSelection).filter(
            TargetSelection.id.in_(selection_ids)
        ).delete(synchronize_session=False)

    deleted["analyses"] = (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .delete(synchronize_session=False)
    )
    deleted["training_jobs"] = (
        db.query(TrainingJob)
        .filter(TrainingJob.dataset_id == dataset_id)
        .delete(synchronize_session=False)
    )
    db.query(Dataset).filter(Dataset.id == dataset_id).delete(
        synchronize_session=False
    )

    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Dataset cleanup database commit failed for %s (%s)",
            dataset_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "External resources were cleaned, but database cleanup "
                "failed. Contact an administrator before retrying."
            ),
        ) from exc

    return {"dataset_id": dataset_id, "deleted": deleted}
