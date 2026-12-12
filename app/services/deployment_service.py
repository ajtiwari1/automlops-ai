
import uuid

from sqlalchemy.orm import Session

from models import ModelRegistry, Deployment
from config import settings
import requests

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
    host_port: int = 8001,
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
        container_image="automlops-model-serving:latest",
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

    return deployment





def check_deployment_health(db: Session, deployment_id: str):

    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise ValueError("Deployment not found.")

    if not deployment.endpoint_url:
        raise ValueError("Deployment endpoint URL is missing.")

    if deployment.endpoint_url.startswith(
        ("http://localhost", "http://127.0.0.1")
    ):
        health_base_url = settings.model_serving_url.rstrip("/")
    else:
        health_base_url = deployment.endpoint_url.rstrip("/")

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

    except Exception as exc:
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
            f"Deployment health check failed: {str(exc)}"
        )

