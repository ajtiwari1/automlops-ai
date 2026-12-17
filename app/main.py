
import asyncio
import logging
import io
import json
from secrets import compare_digest

from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.openapi.utils import get_openapi
from api.dataset_routes import router as dataset_router
import requests
from config import settings
from database import (
    SessionLocal,
    check_database,
    create_tables,
    get_database_tables,
)
from services.model_registry_service import register_approved_model
from services.storage import check_storage
from services.mlflow_service import (
    check_mlflow,
    get_or_create_experiment,
)
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

from database import get_db
from orchestrator.workflow import data_analyst_workflow
from services.analysis_service import (
    save_analysis_report,
    get_latest_analysis,
    get_all_analyses,
)

from schema.analysis import (
    FeatureSelectionRequest,
    TargetSelectionRequest,
    ModelApprovalRequest,
    ModelReleaseRequest,
)
from schema.prediction_schema import PredictionRequest
from agents.release_agent import create_release_workflow


from agents.ml_planner_agent import build_ml_training_plan
from ml_engine.dataset_loader import load_dataset
from services.dataset_service import download_dataset

from models import (
    Dataset,
    TargetSelection,
    DatasetAnalysis,
    TrainingJob,
    TrainingRun,
    ModelCandidate,
    ModelRegistry,
    Approval,
    Workflow,
)
from ml_engine.training import train_models

from services.mlflow_service import log_training_results
from services.training_jobs import create_job, job_payload
from services.dataset_cleanup_service import cleanup_dataset
from ml_engine.evaluation import evaluate_challengers
from datetime import datetime, timezone
from services.deployment_service import (
    check_deployment_health,
    create_deployment,
    get_deployment_runtime_status,
)
from services.deployment_runtime import (
    deployment_endpoint,
    operate_deployment_runtime,
)
from schema.deployment_schema import DeploymentRequest
from models import Deployment
import time

from services.prediction_monitoring_service import record_prediction
from services.mlflow_tracing_service import log_prediction_trace
from services.drift_monitoring_service import (
    MIN_DRIFT_SAMPLE_SIZE,
    get_deployment_drift_history,
    save_drift_report,
)
from services.drift_baseline_service import load_drift_baseline
from ml_engine.drift_detector import detect_dataset_drift
import pandas as pd
from sqlalchemy.engine import make_url

logger = logging.getLogger(__name__)
MAX_PREDICTION_CSV_BYTES = 100 * 1024 * 1024

app = FastAPI(
    title=settings.project_name,
    description="Autonomous ML Lifecycle Orchestration Platform",
    version="0.1.0",
)


def authenticated_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    security_schemes = schema.setdefault("components", {}).setdefault(
        "securitySchemes",
        {},
    )
    security_schemes["BearerAuth"] = {
        "type": "http",
        "scheme": "bearer",
    }
    for path, operations in schema.get("paths", {}).items():
        if path == "/health/live":
            continue
        for operation in operations.values():
            if isinstance(operation, dict) and "responses" in operation:
                operation["security"] = [{"BearerAuth": []}]

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = authenticated_openapi


@app.middleware("http")
async def protect_api_routes(request: Request, call_next):
    authenticated_paths = {
        "/docs",
        "/docs/oauth2-redirect",
        "/openapi.json",
        "/redoc",
        "/health/ready",
    }
    if (
        request.url.path.startswith("/api/")
        or request.url.path in authenticated_paths
    ):
        authorization = request.headers.get("authorization", "")
        scheme, separator, supplied_token = authorization.partition(" ")
        is_admin = (
            scheme.lower() == "bearer"
            and bool(separator)
            and compare_digest(
                supplied_token.encode("utf-8"),
                settings.api_access_token.encode("utf-8"),
            )
        )
        is_readonly = (
            scheme.lower() == "bearer"
            and bool(separator)
            and compare_digest(
                supplied_token.encode("utf-8"),
                settings.api_readonly_token.encode("utf-8"),
            )
        )
        if not is_admin and not is_readonly:
            return JSONResponse(
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
                content={"detail": "Not authenticated"},
            )
        get_status_updates_deployment = (
            request.url.path.startswith("/api/v1/deployments/")
            and request.url.path.endswith("/status")
        )
        if is_readonly and (
            request.method not in {"GET", "HEAD"}
            or get_status_updates_deployment
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Read-only API token cannot modify data."},
            )

    return await call_next(request)


@app.on_event("startup")
def startup_event():
    validate_startup_secrets()
    create_tables()


def _validate_secret(name: str, value: str | None, minimum_length: int) -> None:
    if (
        not value
        or len(value) < minimum_length
        or len(set(value)) < 12
        or value != value.strip()
        or value.lower().startswith("replace-with-")
        or value.lower() in {"changeme", "change-me", "password", "minioadmin"}
    ):
        raise RuntimeError(
            f"{name} must be a unique secret of at least "
            f"{minimum_length} characters."
        )


def validate_startup_secrets() -> None:
    _validate_secret("API_ACCESS_TOKEN", settings.api_access_token, 32)
    _validate_secret("API_READONLY_TOKEN", settings.api_readonly_token, 32)
    _validate_secret(
        "DEPLOYMENT_CONTROLLER_TOKEN",
        settings.deployment_controller_token,
        32,
    )
    if compare_digest(
        settings.api_access_token.encode("utf-8"),
        settings.deployment_controller_token.encode("utf-8"),
    ):
        raise RuntimeError(
            "API_ACCESS_TOKEN and DEPLOYMENT_CONTROLLER_TOKEN must differ."
        )
    _validate_secret("MINIO_SECRET_KEY", settings.minio_secret_key, 24)
    try:
        postgres_password = make_url(settings.database_url).password
    except Exception as exc:
        raise RuntimeError("DATABASE_URL is invalid.") from exc
    _validate_secret("POSTGRES_PASSWORD", postgres_password, 16)
    if settings.minio_access_key.lower() == "minioadmin":
        raise RuntimeError("MINIO_ROOT_USER must not use the default username.")
    configured_secrets = [
        settings.api_access_token,
        settings.deployment_controller_token,
        settings.minio_secret_key,
        postgres_password,
    ]
    configured_secrets.append(settings.api_readonly_token)
    for index, secret in enumerate(configured_secrets):
        if any(
            compare_digest(secret.encode("utf-8"), other.encode("utf-8"))
            for other in configured_secrets[index + 1:]
        ):
            raise RuntimeError("Configured credentials must be unique.")


@app.get("/")
def root():
    return {
        "project": settings.project_name,
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/health/live")
def liveness():
    return {"status": "alive"}


def check_model_serving():
    response = requests.get(
        f"{settings.model_serving_url.rstrip('/')}/health",
        timeout=5,
    )
    response.raise_for_status()
    health = response.json()

    if health.get("status") != "healthy" or health.get("model_loaded") is not True:
        raise RuntimeError("The configured model-serving service is unhealthy.")

    return True


def check_deployment_controller():
    response = requests.get(
        f"{settings.deployment_controller_url.rstrip('/')}/health",
        timeout=5,
    )
    response.raise_for_status()
    if response.json().get("status") != "healthy":
        raise RuntimeError("The deployment controller is unhealthy.")
    return True


@app.get("/health/ready")
def readiness():
    checks = {}

    dependencies = {
        "postgres": check_database,
        "storage": check_storage,
        "mlflow": check_mlflow,
        "model_serving": check_model_serving,
        "deployment_controller": check_deployment_controller,
    }

    for name, check in dependencies.items():
        try:
            check()
            checks[name] = {"status": "connected"}
        except Exception as exc:
            logger.error(
                "Readiness check failed for %s (%s)",
                name,
                type(exc).__name__,
            )
            checks[name] = {
                "status": "error",
                "message": "Dependency is unavailable.",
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
                "checks": checks,
            },
        )

    return {
        "status": "ready",
        "checks": checks,
    }


@app.post("/api/v1/setup/experiment")
def setup_experiment():
    try:
        experiment_id = get_or_create_experiment()
        return {
            "message": "MLflow experiment is ready",
            "experiment_id": experiment_id,
        }
    except Exception as exc:
        logger.error(
            "Could not initialize the MLflow experiment (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Could not initialize the MLflow experiment.",
        ) from exc


@app.get("/api/v1/system/database")
def database_status():
    try:
        check_database()
        tables = get_database_tables()
    except Exception as exc:
        logger.error(
            "Database status check failed (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Database status is unavailable.",
        )

    return {
        "database": "postgresql",
        "status": "connected",
        "tables": tables,
    }


@app.get("/api/v1/datasets")
def list_datasets(db: Session = Depends(get_db)):
    datasets = (
        db.query(Dataset)
        .order_by(Dataset.created_at.desc())
        .all()
    )

    return {
        "total": len(datasets),
        "datasets": [
            {
                "id": dataset.id,
                "name": dataset.name,
                "file_name": dataset.file_name,
                "file_type": dataset.file_type,
                "row_count": dataset.row_count,
                "column_count": dataset.column_count,
                "size_bytes": dataset.size_bytes,
                "created_at": dataset.created_at,
            }
            for dataset in datasets
        ],
    }


@app.post("/api/v1/datasets/{dataset_id}/cleanup")
def cleanup_dataset_resources(
    dataset_id: str,
    db: Session = Depends(get_db),
):
    return cleanup_dataset(db, dataset_id)


@app.get("/api/v1/model-registry")
def list_model_registry(db: Session = Depends(get_db)):
    records = (
        db.query(ModelRegistry)
        .order_by(ModelRegistry.created_at.desc())
        .all()
    )

    return {
        "total": len(records),
        "models": [
            {
                "registry_id": record.id,
                "model_name": record.model_name,
                "version": record.version,
                "algorithm": record.algorithm,
                "problem_type": record.problem_type,
                "stage": record.stage,
                "is_champion": record.is_champion,
                "mlflow_run_id": record.mlflow_run_id,
                "metrics": record.metrics,
                "created_at": record.created_at,
            }
            for record in records
        ],
    }


@app.post("/api/v1/analysis/{dataset_id}")
def run_dataset_analysis(
    dataset_id: str,
    db: Session = Depends(get_db)
):
    # Verify dataset exists
    dataset = db.query(Dataset).filter(
        Dataset.id == dataset_id
    ).first()

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    try:
        result = data_analyst_workflow.invoke({
            "dataset_id": dataset_id,
            "errors": []
        })

        report = result.get("report")

        if not report:
            raise HTTPException(
                status_code=500,
                detail="Analysis workflow did not generate a report"
            )

        # Convert Pydantic model to dictionary if necessary
        if hasattr(report, "model_dump"):
            report = report.model_dump()

        analysis = save_analysis_report(
            db=db,
            dataset_id=dataset_id,
            report=report
        )

        return {
            "analysis_id": analysis.id,
            "dataset_id": dataset_id,
            "status": analysis.status,
            "report": analysis.report,
            "created_at": analysis.created_at
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.error("Dataset analysis failed (%s)", type(e).__name__)
        raise HTTPException(
            status_code=500,
            detail="Dataset analysis failed.",
        ) from e

@app.get("/api/v1/analysis/{dataset_id}")
def fetch_dataset_analysis(
    dataset_id: str,
    db: Session = Depends(get_db)
):
    analysis = get_latest_analysis(
        db=db,
        dataset_id=dataset_id
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="No analysis report found for this dataset"
        )

    return {
        "analysis_id": analysis.id,
        "dataset_id": analysis.dataset_id,
        "status": analysis.status,
        "report": analysis.report,
        "created_at": analysis.created_at
    }
@app.get("/api/v1/analysis/{dataset_id}/history")
def fetch_analysis_history(
    dataset_id: str,
    db: Session = Depends(get_db)
):
    analyses = get_all_analyses(
        db=db,
        dataset_id=dataset_id
    )

    return {
        "dataset_id": dataset_id,
        "total_analyses": len(analyses),
        "analyses": [
            {
                "analysis_id": item.id,
                "status": item.status,
                "created_at": item.created_at
            }
            for item in analyses
        ]
    }

@app.post("/api/v1/datasets/{dataset_id}/target-selection")
def select_target(
    dataset_id: str,
    request: TargetSelectionRequest,
    db: Session = Depends(get_db)
):
    # 1. Check latest analysis
    analysis = (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .order_by(DatasetAnalysis.created_at.desc())
        .first()
    )

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis report not found. Run dataset analysis first."
        )

    # 2. Validate target column
    target_details = analysis.report.get("target_details", [])

    selected_target = next(
        (
            item for item in target_details
            if item["column_name"] == request.target_column
        ),
        None
    )

    if not selected_target:
        raise HTTPException(
            status_code=400,
            detail="Selected target column is not a valid target candidate."
        )

    # 3. Validate problem type
    if selected_target["problem_type"] != request.problem_type:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid problem type. "
                f"Expected: {selected_target['problem_type']}"
            )
        )

    # 4. Save selection
    selection = TargetSelection(
        dataset_id=dataset_id,
        target_column=request.target_column,
        problem_type=request.problem_type,
        status="selected"
    )

    db.add(selection)
    db.commit()
    db.refresh(selection)

    return {
        "message": "Target selected successfully",
        "selection_id": selection.id,
        "dataset_id": selection.dataset_id,
        "target_column": selection.target_column,
        "problem_type": selection.problem_type,
        "status": selection.status
    }


@app.post("/api/v1/datasets/{dataset_id}/training-plan")
def generate_training_plan(
    dataset_id: str,
    db: Session = Depends(get_db),
    request: FeatureSelectionRequest | None = Body(default=None),
):
    # 1. Fetch dataset
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    # 2. Fetch latest target selection
    selection = (
        db.query(TargetSelection)
        .filter(TargetSelection.dataset_id == dataset_id)
        .order_by(TargetSelection.created_at.desc())
        .first()
    )

    if not selection:
        raise HTTPException(
            status_code=400,
            detail="Please select a target before generating a training plan."
        )

    # 3. Download dataset from MinIO
    file_path = download_dataset(dataset.storage_uri)

    # 4. Load dataset
    df = load_dataset(file_path)

    # 5. Generate a data-driven plan; prior name-based analysis exclusions
    # remain advisory and do not silently override this selection.
    feature_request = request or FeatureSelectionRequest()
    request_values = feature_request.model_dump()
    feature_selection_config = {
        key: value
        for key, value in request_values.items()
        if key not in {
            "included_features",
            "excluded_features",
            "approved_features",
        }
    }

    try:
        plan = build_ml_training_plan(
            dataset_id=dataset_id,
            df=df,
            target_column=selection.target_column,
            problem_type=selection.problem_type,
            feature_selection_config=feature_selection_config,
            included_features=feature_request.included_features,
            excluded_features=feature_request.excluded_features,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return {
        "status": "success",
        "dataset_id": dataset_id,
        "selection_id": selection.id,
        "training_plan": plan
    }



@app.post("/api/v1/datasets/{dataset_id}/train")
def train_dataset_models(
    dataset_id: str,
    db: Session = Depends(get_db),
    request: FeatureSelectionRequest | None = Body(default=None),
):
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    selection = (
        db.query(TargetSelection)
        .filter(TargetSelection.dataset_id == dataset_id)
        .order_by(TargetSelection.created_at.desc())
        .first()
    )

    if not selection:
        raise HTTPException(
            status_code=400,
            detail="Please select a target before training."
        )

    try:
        logger.info(
            "Training workflow started: dataset_id=%s selection_id=%s",
            dataset_id,
            selection.id,
        )
        feature_request = request or FeatureSelectionRequest()
        feature_selection_mode = feature_request.feature_selection_mode
        if (
            feature_selection_mode == "approval_based"
            and feature_request.approved_features is None
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Approve a feature list before training in "
                    "approval_based mode."
                ),
            )
        if (
            feature_selection_mode == "manual"
            and feature_request.included_features is None
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Provide included_features before training in manual mode."
                ),
            )

        # 1. Download and load dataset
        logger.info("Training workflow: downloading dataset %s", dataset_id)
        file_path = download_dataset(dataset.storage_uri)
        logger.info("Training workflow: parsing dataset %s", dataset_id)
        df = load_dataset(file_path)
        logger.info(
            "Training workflow: dataset loaded dataset_id=%s rows=%d columns=%d",
            dataset_id,
            len(df),
            len(df.columns),
        )

        request_values = feature_request.model_dump()
        feature_selection_config = {
            key: value
            for key, value in request_values.items()
            if key not in {
                "included_features",
                "excluded_features",
                "approved_features",
            }
        }
        approved_features = (
            feature_request.approved_features
            if feature_selection_mode == "approval_based"
            else feature_request.included_features
            if feature_selection_mode == "manual"
            else None
        )

        # 2. Recompute the same selection from the immutable uploaded dataset.
        logger.info(
            "Training workflow: selecting features dataset_id=%s mode=%s",
            dataset_id,
            feature_selection_mode,
        )
        plan = build_ml_training_plan(
            dataset_id=dataset_id,
            df=df,
            target_column=selection.target_column,
            problem_type=selection.problem_type,
            feature_selection_config=feature_selection_config,
            included_features=approved_features,
            excluded_features=feature_request.excluded_features,
        )

        if hasattr(plan, "model_dump"):
            plan = plan.model_dump()
        feature_selection_report = plan.get("feature_selection", {})
        logger.info(
            "Training workflow: feature selection complete dataset_id=%s "
            "selected=%d excluded=%d",
            dataset_id,
            len(feature_selection_report.get("selected_features", [])),
            len(feature_selection_report.get("excluded_features", [])),
        )

        # 4. Train candidate models
        logger.info("Training workflow: fitting candidates dataset_id=%s", dataset_id)
        report, trained_models = train_models(
            df=df,
            training_plan=plan
        )
        logger.info(
            "Training workflow: candidate fitting complete dataset_id=%s "
            "best_algorithm=%s",
            dataset_id,
            report["best_algorithm"],
        )
        # Champion vs Challenger evaluation
        logger.info("Training workflow: evaluating candidates dataset_id=%s", dataset_id)
        evaluation_report = evaluate_challengers(report)
        logger.info("Training workflow: candidate evaluation complete dataset_id=%s", dataset_id)

        # Add evaluation details to the training report
        report["champion_evaluation"] = evaluation_report

        # 5. Log models in MLflow
        logger.info("Training workflow: logging models to MLflow dataset_id=%s", dataset_id)
        mlflow_runs = log_training_results(
            dataset_id=dataset_id,
            training_plan=plan,
            report=report,
            trained_models=trained_models,
            drift_baseline=report.get("_drift_baseline", {})
        )
        logger.info(
            "Training workflow: MLflow logging complete dataset_id=%s runs=%d",
            dataset_id,
            len(mlflow_runs),
        )

        # 6. Persist training results in PostgreSQL
        logger.info("Training workflow: saving results dataset_id=%s", dataset_id)
        training_record = TrainingRun(
            dataset_id=dataset_id,
            selection_id=selection.id,
            status="completed",
            target_column=selection.target_column,
            problem_type=selection.problem_type,
            best_algorithm=report["best_algorithm"],
            training_rows=report["training_rows"],
            testing_rows=report["testing_rows"],
            cv_folds=report["cv_folds"],
            training_report=report,
            mlflow_runs=mlflow_runs
        )

        db.add(training_record)
        db.commit()
        db.refresh(training_record)

# Map each algorithm to its MLflow run ID.
        mlflow_by_algorithm = {
        item["algorithm"]: item
            for item in mlflow_runs
            if item.get("status") == "logged"
        }
        # Persist champion and challenger candidates.
        # Persist champion and challenger candidates.
        candidate_records = []

        for item in evaluation_report["model_comparison"]:

            mlflow_info = mlflow_by_algorithm.get(
                item["algorithm"], {}
            )

            candidate = ModelCandidate(
                training_run_id=training_record.id,
                algorithm=item["algorithm"],
                rank=item["rank"],
                cv_score_mean=item["cv_score_mean"],
                cv_score_std=item["cv_score_std"],
                cv_metric=item["cv_metric"],
                test_metrics=item.get("test_metrics", {}),

                # MLflow references
                mlflow_run_id=mlflow_info.get("run_id"),
                model_id=mlflow_info.get("model_id"),
                model_uri=mlflow_info.get("model_uri"),

                is_champion=item["is_champion"],
                approval_status="pending"
            )

            candidate_records.append(candidate)

        db.add_all(candidate_records)
        db.commit()
        logger.info(
            "Training workflow complete: dataset_id=%s training_run_id=%s "
            "candidates=%d",
            dataset_id,
            training_record.id,
            len(candidate_records),
        )


                # 7. Return result
        return {
            "status": "success",
            "training_run_id": training_record.id,
            "dataset_id": dataset_id,
            "selection_id": selection.id,
            "training_report": report,
            "mlflow_runs": mlflow_runs
        }

    except HTTPException:
        db.rollback()
        raise

    except ValueError as exc:
        db.rollback()
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        db.rollback()
        logger.error("Model training failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Model training failed.",
        ) from exc


@app.post(
    "/api/v1/datasets/{dataset_id}/training-jobs",
    status_code=202,
)
def start_training_job(
    dataset_id: str,
    db: Session = Depends(get_db),
    request: FeatureSelectionRequest | None = Body(default=None),
):
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    selection = (
        db.query(TargetSelection)
        .filter(TargetSelection.dataset_id == dataset_id)
        .order_by(TargetSelection.created_at.desc())
        .first()
    )
    if not selection:
        raise HTTPException(
            status_code=400,
            detail="Please select a target before training.",
        )

    feature_request = request or FeatureSelectionRequest()
    if (
        feature_request.feature_selection_mode == "approval_based"
        and feature_request.approved_features is None
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Approve a feature list before training in "
                "approval_based mode."
            ),
        )
    if (
        feature_request.feature_selection_mode == "manual"
        and feature_request.included_features is None
    ):
        raise HTTPException(
            status_code=400,
            detail="Provide included_features before training in manual mode.",
        )

    job = create_job(db, dataset_id, feature_request.model_dump())
    return {
        **job_payload(job),
        "message": "Training job accepted. Connect to its WebSocket for updates.",
        "websocket_path": f"/api/v1/training-jobs/{job.id}/ws",
    }


@app.get("/api/v1/training-jobs/{job_id}")
def get_training_job(job_id: str, db: Session = Depends(get_db)):
    job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=404, detail="Training job not found")
    return job_payload(job)


@app.websocket("/api/v1/training-jobs/{job_id}/ws")
async def training_job_updates(websocket: WebSocket, job_id: str):
    offered_protocols = websocket.scope.get("subprotocols", [])
    credential = next(
        (
            protocol.removeprefix("token.")
            for protocol in offered_protocols
            if protocol.startswith("token.")
        ),
        "",
    )
    valid_token = any(
        credential
        and compare_digest(credential.encode("utf-8"), configured.encode("utf-8"))
        for configured in (
            settings.api_access_token,
            settings.api_readonly_token,
        )
    )
    if "automlops.v1" not in offered_protocols or not valid_token:
        await websocket.close(code=1008)
        return

    db = SessionLocal()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.id == job_id).first()
        initial = job_payload(job) if job else None
    finally:
        db.close()
    if initial is None:
        await websocket.close(code=4404)
        return

    await websocket.accept(subprotocol="automlops.v1")
    try:
        await websocket.send_json(initial)
        last_payload = initial
        if initial["status"] in {"completed", "failed"}:
            return
        while True:
            await asyncio.sleep(1)
            db = SessionLocal()
            try:
                job = db.query(TrainingJob).filter(
                    TrainingJob.id == job_id
                ).first()
                update = job_payload(job) if job else None
            finally:
                db.close()
            if update is None:
                await websocket.send_json({
                    "job_id": job_id,
                    "status": "failed",
                    "message": "Training job status is no longer available.",
                })
                return
            if update == last_payload:
                continue
            await websocket.send_json(update)
            last_payload = update
            if update["status"] in {"completed", "failed"}:
                return
    except WebSocketDisconnect:
        logger.info("Training status WebSocket closed for job %s", job_id)


@app.get("/api/v1/datasets/{dataset_id}/training-runs")
def get_training_history(
    dataset_id: str,
    db: Session = Depends(get_db)
):
    dataset = (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    runs = (
        db.query(TrainingRun)
        .filter(TrainingRun.dataset_id == dataset_id)
        .order_by(TrainingRun.created_at.desc())
        .all()
    )

    return {
        "dataset_id": dataset_id,
        "total_runs": len(runs),
        "training_runs": [
            {
                "training_run_id": run.id,
                "status": run.status,
                "target_column": run.target_column,
                "problem_type": run.problem_type,
                "best_algorithm": run.best_algorithm,
                "training_rows": run.training_rows,
                "testing_rows": run.testing_rows,
                "cv_folds": run.cv_folds,
                "training_report": run.training_report,
                "mlflow_runs": run.mlflow_runs,
                "created_at": run.created_at
            }
            for run in runs
        ]
    }


@app.post("/api/v1/model-candidates/{candidate_id}/approval")
def review_model_candidate(
    candidate_id: str,
    request: ModelApprovalRequest,
    db: Session = Depends(get_db)
):
    candidate = (
        db.query(ModelCandidate)
        .filter(ModelCandidate.id == candidate_id)
        .first()
    )

    if not candidate:
        raise HTTPException(
            status_code=404,
            detail="Model candidate not found."
        )

    # Verify that the associated training run exists.
    training_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.id == candidate.training_run_id)
        .first()
    )

    if not training_run:
        raise HTTPException(
            status_code=404,
            detail="Associated training run not found."
        )

    try:
        if request.decision == "approved":

            # Supersede any previously approved candidate
            # from this same training run.
            db.query(ModelCandidate).filter(
                ModelCandidate.training_run_id == candidate.training_run_id,
                ModelCandidate.approval_status == "approved",
                ModelCandidate.id != candidate.id
            ).update(
                {"approval_status": "superseded"},
                synchronize_session=False
            )

        candidate.approval_status = request.decision
        candidate.reviewed_by = request.reviewed_by
        candidate.reviewed_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(candidate)

    except Exception:
        db.rollback()
        raise

    return {
        "status": "success",
        "candidate_id": candidate.id,
        "training_run_id": candidate.training_run_id,
        "algorithm": candidate.algorithm,
        "rank": candidate.rank,
        "is_champion": candidate.is_champion,
        "approval_status": candidate.approval_status,
        "reviewed_by": candidate.reviewed_by,
        "reviewed_at": candidate.reviewed_at,
        "message": (
            "Candidate approved."
            if request.decision == "approved"
            else "Candidate rejected."
        )
    }


@app.get("/api/v1/training-runs/{training_run_id}/candidates")
def get_training_candidates(
    training_run_id: str,
    db: Session = Depends(get_db)
):
    training_run = (
        db.query(TrainingRun)
        .filter(TrainingRun.id == training_run_id)
        .first()
    )

    if not training_run:
        raise HTTPException(
            status_code=404,
            detail="Training run not found."
        )

    candidates = (
        db.query(ModelCandidate)
        .filter(
            ModelCandidate.training_run_id == training_run_id
        )
        .order_by(ModelCandidate.rank.asc())
        .all()
    )

    return {
        "training_run_id": training_run_id,
        "total_candidates": len(candidates),
        "approved_candidate": next(
            (
                candidate.algorithm
                for candidate in candidates
                if candidate.approval_status == "approved"
            ),
            None
        ),
        "candidates": [
            {
                "candidate_id": candidate.id,
                "algorithm": candidate.algorithm,
                "rank": candidate.rank,
                "cv_score_mean": candidate.cv_score_mean,
                "cv_score_std": candidate.cv_score_std,
                "cv_metric": candidate.cv_metric,
                "test_metrics": candidate.test_metrics,
                "mlflow_run_id": candidate.mlflow_run_id,
                "is_champion": candidate.is_champion,
                "approval_status": candidate.approval_status,
                "reviewed_by": candidate.reviewed_by,
                "reviewed_at": candidate.reviewed_at
            }
            for candidate in candidates
        ]
    }

@app.post("/api/v1/model-releases/request")
def request_model_release(
    request: ModelReleaseRequest,
    db: Session = Depends(get_db)
):
    try:
        workflow, approval = create_release_workflow(
            db=db,
            candidate_id=request.candidate_id,
            requested_by=request.requested_by,
            comments=request.comments,
        )

        return {
            "status": "success",
            "message": "Production release approval requested.",
            "workflow_id": workflow.id,
            "approval_id": approval.id,
            "candidate_id": request.candidate_id,
            "approval_status": approval.status,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to create production release request."
        )


@app.post("/api/v1/model-releases/{approval_id}/decision")
def decide_model_release(
    approval_id: str,
    request: ModelApprovalRequest,
    db: Session = Depends(get_db)
):
    approval = (
        db.query(Approval)
        .filter(Approval.id == approval_id)
        .first()
    )

    if not approval:
        raise HTTPException(
            status_code=404,
            detail="Release approval not found."
        )

    if approval.approval_type != "production_release":
        raise HTTPException(
            status_code=400,
            detail="This is not a production release approval."
        )

    if approval.status != "pending":
        raise HTTPException(
            status_code=400,
            detail=f"Approval has already been {approval.status}."
        )

    workflow = (
        db.query(Workflow)
        .filter(Workflow.id == approval.workflow_id)
        .first()
    )

    if not workflow:
        raise HTTPException(
            status_code=404,
            detail="Release workflow not found."
        )

    try:
        now = datetime.now(timezone.utc)

        registry_record = None

        # Register the model only after production approval.
        if request.decision == "approved":

            registry_record = register_approved_model(
                db=db,
                workflow=workflow,
                approval=approval
            )

        # Record the approval decision.
        approval.status = request.decision
        approval.reviewed_by = request.reviewed_by
        approval.comments = request.comments
        approval.reviewed_at = now

        workflow.status = request.decision
        workflow.completed_at = now

        db.commit()

        db.refresh(approval)
        db.refresh(workflow)

        if registry_record:
            db.refresh(registry_record)

        return {
            "status": "success",
            "approval_id": approval.id,
            "workflow_id": workflow.id,
            "decision": approval.status,
            "reviewed_by": approval.reviewed_by,
            "workflow_status": workflow.status,
            "registered_model": (
                {
                    "registry_id": registry_record.id,
                    "model_name": registry_record.model_name,
                    "version": registry_record.version,
                    "algorithm": registry_record.algorithm,
                    "mlflow_model_uri": registry_record.mlflow_model_uri,
                    "stage": registry_record.stage,
                }
                if registry_record else None
            ),
            "message": (
                "Production model approved and registered."
                if registry_record
                else "Production release rejected."
            )
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as exc:
        db.rollback()
        logger.error(
            "Production release processing failed (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Production release processing failed.",
        ) from exc


@app.post("/api/v1/deployments")
def create_model_deployment(
    request: DeploymentRequest,
    db: Session = Depends(get_db)
):
    try:
        deployment = create_deployment(
            db=db,
            registry_id=request.registry_id,
            deployment_name=request.deployment_name,
            environment=request.environment,
            host_port=request.host_port,
        )

        return {
            "status": "success",
            "deployment": {
                "deployment_id": deployment.id,
                "registry_id": deployment.registry_id,
                "deployment_name": deployment.deployment_name,
                "environment": deployment.environment,
                "deployment_status": deployment.status,
                "endpoint_url": deployment.endpoint_url,
                "host_port": deployment.host_port,
                "configuration": deployment.configuration,
            },
            "message": "Deployment record created successfully."
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except HTTPException:
        db.rollback()
        raise

    except Exception as exc:
        db.rollback()
        logger.error("Deployment creation failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Deployment creation failed.",
        ) from exc


@app.post("/api/v1/deployments/{deployment_id}/health")
def verify_deployment_health(
    deployment_id: str,
    db: Session = Depends(get_db)
):
    try:
        return check_deployment_health(
            db=db,
            deployment_id=deployment_id
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

@app.get("/api/v1/deployments")
def list_deployments(
    db: Session = Depends(get_db)
):
    deployments = (
        db.query(Deployment)
        .order_by(Deployment.created_at.desc())
        .all()
    )

    return {
        "total": len(deployments),
        "deployments": [
            {
                "deployment_id": item.id,
                "registry_id": item.registry_id,
                "deployment_name": item.deployment_name,
                "environment": item.environment,
                "status": item.status,
                "endpoint_url": item.endpoint_url,
                "host_port": item.host_port,
                "configuration": item.configuration,
                "error_message": item.error_message,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
            }
            for item in deployments
        ]
    }


@app.post("/api/v1/deployments/{deployment_id}/predict")
def predict_using_deployment(
    deployment_id: str,
    request: PredictionRequest,
    db: Session = Depends(get_db)
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found."
        )

    if deployment.status != "healthy":
        raise HTTPException(
            status_code=400,
            detail=f"Deployment is not healthy. Current status: {deployment.status}"
        )

    try:
        health_base_url = deployment_endpoint(deployment)
    except ValueError as exc:
        raise HTTPException(
            status_code=503,
            detail="Deployment runtime is not configured.",
        ) from exc

    start_time = time.perf_counter()

    try:
        response = requests.post(
            f"{health_base_url}/predict",
            json=request.model_dump(),
            timeout=30
        )

        response.raise_for_status()
        prediction_result = response.json()

    except (requests.RequestException, ValueError) as exc:

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_prediction(
            db=db,
            deployment=deployment,
            latency_ms=latency_ms,
            success=False
        )

        log_prediction_trace(
            deployment_id=deployment.id,
            model_uri=deployment.configuration.get(
                "model_uri", "unknown"
            ),
            latency_ms=latency_ms,
            success=False,
            error_message="Model serving request failed."
        )

        if (
            isinstance(exc, requests.HTTPError)
            and exc.response is not None
            and exc.response.status_code in {400, 422}
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "Prediction input was rejected. Check that each record "
                    "contains the model's feature columns with valid values."
                ),
            ) from exc

        raise HTTPException(
            status_code=502,
            detail="Model serving request failed.",
        ) from exc

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    monitoring = record_prediction(
        db=db,
        deployment=deployment,
        latency_ms=latency_ms,
        success=True
    )

    log_prediction_trace(
        deployment_id=deployment.id,
        model_uri=deployment.configuration.get(
            "model_uri", "unknown"
        ),
        latency_ms=latency_ms,
        success=True,
        prediction_count=prediction_result.get(
            "prediction_count", 0
        )
    )

    # Production drift monitoring
        # Production drift monitoring
    drift_monitoring = {
        "status": "unavailable",
        "message": "Drift monitoring has not completed."
    }

    try:
        registry = (
            db.query(ModelRegistry)
            .filter(
                ModelRegistry.id == deployment.registry_id
            )
            .first()
        )

        if not registry:
            raise ValueError(
                "Model registry record not found."
            )

        if not registry.mlflow_run_id:
            raise ValueError(
                "MLflow run ID is missing from model registry."
            )

        if len(request.records) < MIN_DRIFT_SAMPLE_SIZE:

            drift_monitoring = {
                "status": "insufficient_data",
                "message": (
                    f"At least {MIN_DRIFT_SAMPLE_SIZE} records "
                    "are required for drift detection."
                ),
                "minimum_required": MIN_DRIFT_SAMPLE_SIZE,
                "production_rows": len(request.records),
                "drift_status": "insufficient_data"
            }

        else:
            production_df = pd.DataFrame(request.records)

            baseline = load_drift_baseline(
                registry.mlflow_run_id
            )

            drift_report = detect_dataset_drift(
                baseline=baseline,
                production_df=production_df
            )

            drift_record = save_drift_report(
                db=db,
                deployment_id=deployment.id,
                model_id=registry.mlflow_model_uri,
                report=drift_report
            )

            drift_monitoring = {
                "status": "completed",
                "drift_report_id": drift_record.id,
                "drift_status": drift_report["status"],
                "average_psi": drift_report["average_psi"],
                "drifted_features": drift_report["drifted_features"],
                "production_rows": drift_report["production_rows"]
            }

    except Exception as exc:
        db.rollback()
        logger.error(
            "Production drift monitoring failed (%s)",
            type(exc).__name__,
        )
        drift_monitoring = {
            "status": "failed",
            "message": "Drift monitoring could not be completed."
        }

    return {
        "status": "success",
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "prediction_result": prediction_result,
        "monitoring": {
            **monitoring,
            "last_latency_ms": round(latency_ms, 2)
        },
        "drift_monitoring": drift_monitoring
    }


@app.post("/api/v1/deployments/{deployment_id}/predict/csv")
async def predict_csv_using_deployment(
    deployment_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Only CSV files are supported.",
        )

    content = await file.read(MAX_PREDICTION_CSV_BYTES + 1)
    await file.close()

    if len(content) > MAX_PREDICTION_CSV_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Prediction CSV exceeds the 100 MiB upload limit.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded CSV is empty.",
        )

    try:
        dataframe = pd.read_csv(io.BytesIO(content))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to read CSV. Verify the file format and contents.",
        ) from exc

    if dataframe.empty:
        raise HTTPException(
            status_code=400,
            detail="CSV contains no prediction records.",
        )

    if "prediction" in dataframe.columns:
        raise HTTPException(
            status_code=400,
            detail="CSV already contains a 'prediction' column.",
        )

    records = json.loads(dataframe.to_json(orient="records"))
    result = predict_using_deployment(
        deployment_id,
        PredictionRequest(records=records),
        db,
    )
    predictions = result["prediction_result"].get("predictions")

    if not isinstance(predictions, list) or len(predictions) != len(dataframe):
        raise HTTPException(
            status_code=502,
            detail="Model serving returned an unexpected number of predictions.",
        )

    dataframe["prediction"] = predictions
    output = dataframe.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(output),
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="predictions.csv"',
        },
    )


@app.get("/api/v1/deployments/{deployment_id}")
def get_deployment_details(
    deployment_id: str,
    db: Session = Depends(get_db)
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found"
        )

    return {
        "deployment_id": deployment.id,
        "registry_id": deployment.registry_id,
        "deployment_name": deployment.deployment_name,
        "environment": deployment.environment,
        "status": deployment.status,
        "container_image": deployment.container_image,
        "endpoint_url": deployment.endpoint_url,
        "host_port": deployment.host_port,
        "configuration": deployment.configuration,
        "error_message": deployment.error_message,
        "created_at": deployment.created_at,
        "updated_at": deployment.updated_at
    }


@app.get("/api/v1/deployments/{deployment_id}/status")
def get_deployment_status(
    deployment_id: str,
    db: Session = Depends(get_db),
):
    try:
        return get_deployment_runtime_status(db, deployment_id)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/v1/deployments/{deployment_id}/restart")
def restart_deployment(
    deployment_id: str,
    db: Session = Depends(get_db),
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )
    if not deployment:
        raise HTTPException(status_code=404, detail="Deployment not found.")

    try:
        runtime = operate_deployment_runtime(deployment, "restart")
        deployment.status = "running"
        deployment.error_message = None
        db.commit()
        return {
            "status": "success",
            "deployment_id": deployment.id,
            "deployment_status": deployment.status,
            "runtime": runtime,
            "message": "Deployment restarted. Health check required.",
        }
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc

@app.post("/api/v1/deployments/{deployment_id}/stop")
def stop_deployment(
    deployment_id: str,
    db: Session = Depends(get_db)
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found."
        )

    if deployment.status == "stopped":
        raise HTTPException(status_code=400, detail="Deployment is already stopped.")

    if deployment.status not in ["healthy", "running", "pending", "failed"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot stop deployment with status: {deployment.status}"
        )

    try:
        operate_deployment_runtime(deployment, "stop")
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    deployment.status = "stopped"
    deployment.error_message = None

    db.commit()
    db.refresh(deployment)

    return {
        "status": "success",
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "deployment_status": deployment.status,
        "message": "Deployment stopped successfully."
    }
@app.post("/api/v1/deployments/{deployment_id}/start")
def start_deployment(
    deployment_id: str,
    db: Session = Depends(get_db)
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found."
        )

    if deployment.status not in ["stopped", "failed"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot start deployment with status: {deployment.status}"
        )

    try:
        operate_deployment_runtime(deployment, "start")
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    deployment.status = "running"
    deployment.error_message = None

    db.commit()
    db.refresh(deployment)

    return {
        "status": "success",
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "deployment_status": deployment.status,
        "message": "Deployment reactivated. Health check required."
    }
@app.get("/api/v1/deployments/{deployment_id}/monitoring")
def get_deployment_monitoring(
    deployment_id: str,
    db: Session = Depends(get_db)
):
    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found."
        )

    total_requests = deployment.request_count

    success_rate = (
        deployment.success_count / total_requests * 100
        if total_requests > 0
        else 0
    )

    return {
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "deployment_status": deployment.status,
        "monitoring": {
            "request_count": deployment.request_count,
            "success_count": deployment.success_count,
            "failure_count": deployment.failure_count,
            "success_rate_percentage": round(success_rate, 2),
            "total_latency_ms": round(
                deployment.total_latency_ms, 2
            ),
            "avg_latency_ms": round(
                deployment.avg_latency_ms, 2
            ),
            "last_prediction_at": deployment.last_prediction_at
        }
    }
@app.get(
    "/api/v1/deployments/{deployment_id}/drift-history"
)
def get_drift_history(
    deployment_id: str,
    limit: int = 20,
    db: Session = Depends(get_db)
):

    deployment = (
        db.query(Deployment)
        .filter(Deployment.id == deployment_id)
        .first()
    )

    if not deployment:
        raise HTTPException(
            status_code=404,
            detail="Deployment not found"
        )

    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Limit must be between 1 and 100."
        )

    records = get_deployment_drift_history(
        db=db,
        deployment_id=deployment_id,
        limit=limit
    )

    return {
        "deployment_id": deployment_id,
        "total_reports": len(records),
        "drift_reports": [
            {
                "id": record.id,
                "model_id": record.model_id,
                "status": record.status,
                "average_psi": record.average_psi,
                "drifted_features": record.drifted_features,
                "feature_results": record.feature_results,
                "production_rows": record.production_rows,
                "created_at": record.created_at
            }
            for record in records
        ]
    }
app.include_router(dataset_router)