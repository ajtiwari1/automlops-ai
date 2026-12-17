from types import SimpleNamespace

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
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
from services import dataset_cleanup_service as cleanup


def make_session_factory():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def add_dataset_records(db, job_status="completed"):
    dataset = Dataset(
        id="dataset-1",
        name="sample",
        storage_uri="s3://automlops-datasets/datasets/dataset-1/sample.csv",
    )
    workflow = Workflow(
        id="workflow-1",
        name="workflow",
        dataset_id=dataset.id,
    )
    selection = TargetSelection(
        id="selection-1",
        dataset_id=dataset.id,
        target_column="target",
        problem_type="binary_classification",
    )
    run = TrainingRun(
        id="run-record-1",
        dataset_id=dataset.id,
        selection_id=selection.id,
        target_column="target",
        problem_type="binary_classification",
        training_report={},
        mlflow_runs=[{"run_id": "mlflow-run-1", "model_id": "m-1"}],
    )
    candidate = ModelCandidate(
        id="candidate-1",
        training_run_id=run.id,
        algorithm="LogisticRegression",
        rank=1,
        cv_score_mean=0.8,
        cv_score_std=0.01,
        cv_metric="f1_weighted",
        mlflow_run_id="mlflow-run-1",
        model_id="m-1",
        model_uri="models:/m-1",
    )
    registry = ModelRegistry(
        id="registry-1",
        workflow_id=workflow.id,
        model_name="automlops-logisticregression",
        version=1,
        algorithm="LogisticRegression",
        problem_type="binary_classification",
        mlflow_run_id="mlflow-run-1",
        mlflow_model_uri="models:/m-1",
    )
    deployment = Deployment(
        id="deployment-1",
        registry_id=registry.id,
        deployment_name="sample",
    )
    db.add_all(
        [
            dataset,
            workflow,
            selection,
            run,
            candidate,
            registry,
            deployment,
            Approval(id="approval-1", workflow_id=workflow.id),
            DatasetAnalysis(
                id="analysis-1",
                dataset_id=dataset.id,
                report={},
            ),
            TrainingJob(
                id="job-1",
                dataset_id=dataset.id,
                status=job_status,
                message="done",
                request_payload={},
            ),
            DriftReport(
                id="drift-1",
                deployment_id=deployment.id,
                status="stable",
                production_rows=30,
            ),
        ]
    )
    db.commit()
    return dataset


def test_cleanup_removes_dataset_dependents_and_external_artifacts(monkeypatch):
    session_factory = make_session_factory()
    db = session_factory()
    dataset = add_dataset_records(db)
    removed_deployments = []
    deleted_objects = []

    class Paginator:
        def paginate(self, **kwargs):
            assert kwargs == {
                "Bucket": "mlflow-artifacts",
                "Prefix": "1/models/m-1/artifacts/",
            } or kwargs == {
                "Bucket": "mlflow-artifacts",
                "Prefix": "1/mlflow-run-1/artifacts/",
            }
            prefix = kwargs["Prefix"]
            yield {"Contents": [{"Key": f"{prefix}model.pkl"}]}

    class Storage:
        def get_paginator(self, _):
            return Paginator()

        def delete_objects(self, **kwargs):
            deleted_objects.extend(item["Key"] for item in kwargs["Delete"]["Objects"])
            return {}

        def delete_object(self, **kwargs):
            assert kwargs == {
                "Bucket": "automlops-datasets",
                "Key": "datasets/dataset-1/sample.csv",
            }

    class MlflowClient:
        def get_logged_model(self, model_id):
            assert model_id == "m-1"
            return SimpleNamespace(
                artifact_location="mlflow-artifacts:/1/models/m-1/artifacts",
                status="READY",
            )

        def get_run(self, run_id):
            assert run_id == "mlflow-run-1"
            return SimpleNamespace(
                info=SimpleNamespace(
                    artifact_uri=(
                        "mlflow-artifacts:/1/mlflow-run-1/artifacts"
                    ),
                    lifecycle_stage="active",
                )
            )

        def delete_logged_model(self, model_id):
            assert model_id == "m-1"

        def delete_run(self, run_id):
            assert run_id == "mlflow-run-1"

    monkeypatch.setattr(cleanup, "s3_client", Storage())
    monkeypatch.setattr(cleanup, "mlflow_client", MlflowClient())
    monkeypatch.setattr(
        cleanup,
        "remove_deployment_runtime",
        lambda deployment: removed_deployments.append(deployment.id),
    )

    result = cleanup.cleanup_dataset(db, dataset.id)

    assert result["deleted"]["dataset"] == 1
    assert result["deleted"]["analyses"] == 1
    assert result["deleted"]["training_jobs"] == 1
    assert result["deleted"]["workflows"] == 1
    assert result["deleted"]["approvals"] == 1
    assert result["deleted"]["target_selections"] == 1
    assert result["deleted"]["training_runs"] == 1
    assert result["deleted"]["model_candidates"] == 1
    assert result["deleted"]["registered_models"] == 1
    assert result["deleted"]["deployments"] == 1
    assert result["deleted"]["drift_reports"] == 1
    assert result["deleted"]["mlflow_models"] == 1
    assert result["deleted"]["mlflow_runs"] == 1
    assert result["deleted"]["mlflow_artifacts"] == 2
    assert len(deleted_objects) == 2
    assert removed_deployments == ["deployment-1"]
    assert db.query(Dataset).count() == 0
    assert db.query(Workflow).count() == 0
    assert db.query(ModelRegistry).count() == 0
    assert db.query(Deployment).count() == 0
    db.close()


def test_cleanup_refuses_while_training_is_active(monkeypatch):
    session_factory = make_session_factory()
    db = session_factory()
    dataset = add_dataset_records(db, job_status="running")
    monkeypatch.setattr(
        cleanup,
        "remove_deployment_runtime",
        lambda _: (_ for _ in ()).throw(AssertionError("must not remove runtime")),
    )

    try:
        cleanup.cleanup_dataset(db, dataset.id)
    except HTTPException as exc:
        assert exc.status_code == 409
        assert "training jobs" in exc.detail
    else:
        raise AssertionError("Cleanup should be blocked by the active job.")

    assert db.query(Dataset).filter(Dataset.id == dataset.id).count() == 1
    db.close()
