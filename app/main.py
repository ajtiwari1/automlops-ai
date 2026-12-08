
from fastapi import FastAPI, HTTPException
from api.dataset_routes import router as dataset_router

from config import settings
from database import (
    check_database,
    create_tables,
    get_database_tables,
)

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
from models import Dataset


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
app.include_router(dataset_router)