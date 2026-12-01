from fastapi import FastAPI, HTTPException

from config import settings
from database import check_database

from services.storage import check_storage
from services.mlflow_service import (
    check_mlflow,
    get_or_create_experiment
)


app = FastAPI(
    title=settings.project_name,
    description="Autonomous ML Lifecycle Orchestration Platform",
    version="0.1.0"
)


@app.get("/")
def root():
    return {
        "project": settings.project_name,
        "status": "running",
        "version": "0.1.0"
    }


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


@app.get("/health/ready")
def readiness():

    checks = {}

    dependencies = {
        "postgres": check_database,
        "storage": check_storage,
        "mlflow": check_mlflow
    }

    for name, check in dependencies.items():
        try:
            check()
            checks[name] = {
                "status": "connected"
            }

        except Exception as exc:
            checks[name] = {
                "status": "error",
                "message": str(exc)
            }

    all_healthy = all(
        item["status"] == "connected"
        for item in checks.values()
    )

    if not all_healthy:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "checks": checks
            }
        )

    return {
        "status": "ready",
        "checks": checks
    }


@app.post("/api/v1/setup/experiment")
def setup_experiment():
    try:
        experiment_id = get_or_create_experiment()

        return {
            "message": "MLflow experiment is ready",
            "experiment_id": experiment_id
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )