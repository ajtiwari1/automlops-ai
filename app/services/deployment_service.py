
import uuid
import logging
from sqlalchemy.orm import Session
from fastapi import HTTPException

from models import ModelRegistry, Deployment
from config import settings
import requests
from services.deployment_runtime import (
    create_deployment_runtime,
    deployment_endpoint,
    inspect_deployment_runtime,
    is_legacy_deployment,
    remove_deployment_runtime,
)


logger = logging.getLogger(__name__)

def validate_deployment_port(
    db: Session,
    host_port: int,
    exclude_deployment_id: str = None
):
    query = db.query(Deployment).filter(
        Deployment.host_port == host_port,
        Deployment.status.in_(["pending", "running", "healthy"])
    )

    if exclude_deployment_id:
        query = query.filter(
            Deployment.id != exclude_deployment_id
        )

    existing = query.first()

    if existing:
        raise ValueError(
            f"Port {host_port} is already assigned to active "
            f"deployment {existing.deployment_name}."
        )

    return True

def create_deployment(
    db: Session,
    registry_id: str,
    deployment_name: str,
    environment: str = "development",
    host_port: int = 8002,
):
    # 1. Find registered model
    registered_model = (
        db.query(ModelRegistry)
        .filter(ModelRegistry.id == registry_id)
        .first()
    )

    if not registered_model:
        raise ValueError("Registered model not found.")

    # 2. Validate model registration
    if registered_model.stage != "registered":
        raise ValueError(
            "Only registered models can be deployed."
        )

    if not registered_model.mlflow_model_uri:
        raise ValueError("MLflow model URI is missing.")

    if host_port == settings.legacy_host_port:
        raise ValueError(
            f"Port {settings.legacy_host_port} is reserved for the existing "
            "model-serving deployment."
        )

    # 3. Prevent duplicate active deployment
    # Validate deployment port availability
    validate_deployment_port(
        db=db,
        host_port=host_port
    )
    existing = (
        db.query(Deployment)
        .filter(
            Deployment.registry_id == registry_id,
            Deployment.environment == environment,
            Deployment.status.in_(["pending", "running", "healthy"])
        )
        .first()
    )

    if existing:
        raise ValueError(
            "An active deployment already exists for this model and environment."
        )

    # 4. Create deployment record
    deployment = Deployment(
        id=str(uuid.uuid4()),
        registry_id=registered_model.id,
        deployment_name=deployment_name,
        environment=environment,
        status="pending",
        container_image="automlops-ai-model-serving:latest",
        endpoint_url=f"http://localhost:{host_port}",
        host_port=host_port,
        configuration={
            "model_name": registered_model.model_name,
            "model_version": registered_model.version,
            "algorithm": registered_model.algorithm,
            "problem_type": registered_model.problem_type,
            "model_uri": registered_model.mlflow_model_uri,
        },
    )

    db.add(deployment)
    db.commit()
    db.refresh(deployment)

    runtime = None
    try:
        runtime = create_deployment_runtime(deployment)
        deployment.configuration = {
            **(deployment.configuration or {}),
            "runtime": {
                "container_name": runtime["container_name"],
                "container_id": runtime["container_id"],
                "internal_endpoint_url": runtime["internal_endpoint_url"],
                "legacy": False,
            },
        }
        deployment.status = "running"
        deployment.error_message = None
        db.commit()
        db.refresh(deployment)
    except Exception as exc:
        logger.error(
            "Could not start deployment %s (%s)",
            deployment.id,
            type(exc).__name__,
        )
        if runtime:
            try:
                remove_deployment_runtime(deployment)
            except Exception as cleanup_error:
                logger.error(
                    "Could not clean up incomplete deployment %s (%s)",
                    deployment.id,
                    type(cleanup_error).__name__,
                )
        db.rollback()
        failed_deployment = (
            db.query(Deployment)
            .filter(Deployment.id == deployment.id)
            .first()
        )
        if failed_deployment:
            failed_deployment.status = "failed"
            failed_deployment.error_message = "Deployment container startup failed."
            db.commit()
        raise

    return deployment


def check_deployment_health(db: Session, deployment_id: str):

    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise ValueError("Deployment not found.")

    try:
        health_base_url = deployment_endpoint(deployment)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc

    health_url = f"{health_base_url}/health"

    try:
        response = requests.get(
            health_url,
            timeout=10
        )

        response.raise_for_status()

        health_data = response.json()

        if (
            health_data.get("status") != "healthy"
            or health_data.get("model_loaded") is not True
        ):
            raise ValueError(
                "Serving endpoint is reachable, but the model is not healthy."
            )

        runtime = (deployment.configuration or {}).get("runtime") or {}
        if (
            not runtime.get("legacy")
            and not is_legacy_deployment(deployment)
            and health_data.get("deployment_id") != deployment.id
        ):
            raise ValueError(
                "Serving endpoint does not match the requested deployment."
            )

        deployment.status = "healthy"
        deployment.error_message = None

        db.commit()
        db.refresh(deployment)

        return {
            "status": "healthy",
            "deployment_id": deployment.id,
            "endpoint_url": deployment.endpoint_url,
            "health": health_data
        }

    except requests.RequestException as exc:
        db.rollback()

        deployment = (
            db.query(Deployment)
            .filter(Deployment.id == deployment_id)
            .first()
        )

        if deployment:
            deployment.status = "failed"
            deployment.error_message = str(exc)
            db.commit()

        raise ValueError(
            f"Deployment health check failed: {type(exc).__name__}."
        ) from exc
    except ValueError as exc:
        db.rollback()
        deployment = (
            db.query(Deployment)
            .filter(Deployment.id == deployment_id)
            .first()
        )
        if deployment:
            deployment.status = "failed"
            deployment.error_message = str(exc)
            db.commit()
        raise


def get_deployment_runtime_status(db: Session, deployment_id: str):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )
    if not deployment:
        raise ValueError("Deployment not found.")

    try:
        runtime = inspect_deployment_runtime(deployment)
    except HTTPException as exc:
        if exc.status_code == 503:
            raise
        db.rollback()
        deployment.status = "failed"
        deployment.error_message = "Deployment container is unavailable."
        db.commit()
        return {
            "deployment_id": deployment.id,
            "deployment_name": deployment.deployment_name,
            "status": "failed",
            "runtime": {"error": deployment.error_message},
        }
    except Exception as exc:
        db.rollback()
        deployment.status = "failed"
        deployment.error_message = "Deployment runtime is unavailable."
        db.commit()
        raise ValueError(deployment.error_message) from exc

    runtime_status = runtime.get("container_status")
    if runtime_status in {"created", "running", "restarting"}:
        try:
            health = check_deployment_health(db, deployment_id)
            return {
                **health,
                "runtime": runtime,
            }
        except ValueError:
            deployment = (
                db.query(Deployment)
                .filter(Deployment.id == deployment_id)
                .first()
            )
            return {
                "deployment_id": deployment_id,
                "status": deployment.status if deployment else "failed",
                "runtime": runtime,
            }

    deployment.status = (
        "stopped" if runtime_status == "exited" else "failed"
    )
    deployment.error_message = (
        None if deployment.status == "stopped"
        else f"Serving container state: {runtime_status or 'unknown'}."
    )
    db.commit()
    return {
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "status": deployment.status,
        "runtime": runtime,
    }
