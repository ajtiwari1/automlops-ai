
from fastapi import FastAPI, HTTPException
from api.dataset_routes import router as dataset_router
import uuid
import mlflow
import requests
from config import settings
from database import (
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
from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from orchestrator.workflow import data_analyst_workflow
from services.analysis_service import (
    save_analysis_report,
    get_latest_analysis,
    get_all_analyses,
)

from schema.analysis import TargetSelectionRequest,ModelApprovalRequest,ModelReleaseRequest
from agents.release_agent import create_release_workflow


from agents.ml_planner_agent import build_ml_training_plan
from ml_engine.dataset_loader import load_dataset
from services.dataset_service import download_dataset

from models import (
    Dataset,
    TargetSelection,
    DatasetAnalysis,
    TrainingRun,
    ModelCandidate,
    ModelRegistry,
    Approval,
    Workflow,
)
from ml_engine.training import train_models

from services.mlflow_service import log_training_results
from ml_engine.evaluation import evaluate_challengers
from datetime import datetime, timezone
from services.deployment_service import create_deployment,check_deployment_health
from schema.deployment_schema import DeploymentRequest
from models import Deployment
import time

from services.prediction_monitoring_service import record_prediction
from services.mlflow_tracing_service import log_prediction_trace

app = FastAPI(
    title=settings.project_name,
    description="Autonomous ML Lifecycle Orchestration Platform",
    version="0.1.0",
)


@app.on_event("startup")
def startup_event():
    create_tables()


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


@app.get("/health/ready")
def readiness():
    checks = {}

    dependencies = {
        "postgres": check_database,
        "storage": check_storage,
        "mlflow": check_mlflow,
    }

    for name, check in dependencies.items():
        try:
            check()
            checks[name] = {"status": "connected"}
        except Exception as exc:
            checks[name] = {
                "status": "error",
                "message": str(exc),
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
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/system/database")
def database_status():
    try:
        check_database()
        tables = get_database_tables()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return {
        "database": "postgresql",
        "status": "connected",
        "tables": tables,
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
        raise HTTPException(
            status_code=500,
            detail=f"Dataset analysis failed: {str(e)}"
        )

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
    db: Session = Depends(get_db)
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

    # 3. Fetch latest analysis for excluded columns
    analysis = (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .order_by(DatasetAnalysis.created_at.desc())
        .first()
    )

    excluded_columns = []

    if analysis:
        excluded_columns = (
            analysis.report
            .get("ml_readiness", {})
            .get("excluded_columns", [])
        )

    # 4. Download dataset from MinIO
    file_path = download_dataset(dataset.storage_uri)

    # 5. Load dataset
    df = load_dataset(file_path)

    # 6. Generate dynamic training plan
    plan = build_ml_training_plan(
        dataset_id=dataset_id,
        df=df,
        target_column=selection.target_column,
        problem_type=selection.problem_type,
        previously_excluded=excluded_columns
    )

    return {
        "status": "success",
        "dataset_id": dataset_id,
        "selection_id": selection.id,
        "training_plan": plan
    }



@app.post("/api/v1/datasets/{dataset_id}/train")
def train_dataset_models(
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
        # 1. Fetch analysis exclusions
        analysis = (
            db.query(DatasetAnalysis)
            .filter(DatasetAnalysis.dataset_id == dataset_id)
            .order_by(DatasetAnalysis.created_at.desc())
            .first()
        )

        excluded_columns = []

        if analysis:
            excluded_columns = (
                analysis.report
                .get("ml_readiness", {})
                .get("excluded_columns", [])
            )

        # 2. Download and load dataset
        file_path = download_dataset(dataset.storage_uri)
        df = load_dataset(file_path)

        # 3. Generate training plan
        plan = build_ml_training_plan(
            dataset_id=dataset_id,
            df=df,
            target_column=selection.target_column,
            problem_type=selection.problem_type,
            previously_excluded=excluded_columns
        )

        if hasattr(plan, "model_dump"):
            plan = plan.model_dump()

        # 4. Train candidate models
        report, trained_models = train_models(
            df=df,
            training_plan=plan
        )
        # Champion vs Challenger evaluation
        evaluation_report = evaluate_challengers(report)

        # Add evaluation details to the training report
        report["champion_evaluation"] = evaluation_report

        # 5. Log models in MLflow
        mlflow_runs = log_training_results(
            dataset_id=dataset_id,
            training_plan=plan,
            report=report,
            trained_models=trained_models,
            drift_baseline=report.get("_drift_baseline", {})
        )

        # 6. Persist training results in PostgreSQL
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

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Model training failed: {str(exc)}"
        )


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
        raise HTTPException(
            status_code=500,
            detail=f"Production release processing failed: {str(exc)}"
        )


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

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Deployment creation failed: {str(exc)}"
        )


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
    request: dict,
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

    health_base_url = "http://model-serving:8001"

    start_time = time.perf_counter()

    try:
        response = requests.post(
            f"{health_base_url}/predict",
            json=request,
            timeout=30
        )

        response.raise_for_status()

        prediction_result = response.json()

    except (requests.RequestException, ValueError) as exc:
        log_prediction_trace(
            deployment_id=deployment.id,
            model_uri=deployment.configuration.get("model_uri", "unknown"),
            latency_ms=latency_ms,
            success=False,
            error_message=str(exc)
        )

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_prediction(
            db=db,
            deployment=deployment,
            latency_ms=latency_ms,
            success=False
        )

        raise HTTPException(
            status_code=502,
            detail=f"Model serving request failed: {str(exc)}"
        )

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
        model_uri=deployment.configuration.get("model_uri", "unknown"),
        latency_ms=latency_ms,
        success=True,
        prediction_count=prediction_result.get("prediction_count", 0)
    )

    return {
        "status": "success",
        "deployment_id": deployment.id,
        "deployment_name": deployment.deployment_name,
        "prediction_result": prediction_result,
        "monitoring": {
            **monitoring,
            "last_latency_ms": round(latency_ms, 2)
        }
    }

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
        raise HTTPException(
            status_code=400,
            detail="Deployment is already stopped."
        )

    if deployment.status not in ["healthy", "running", "pending"]:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot stop deployment with status: {deployment.status}"
        )

    deployment.status = "stopped"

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

    if deployment.status != "stopped":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot start deployment with status: {deployment.status}"
        )

    deployment.status = "running"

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
app.include_router(dataset_router)