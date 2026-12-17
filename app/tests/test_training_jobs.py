from datetime import datetime, timezone
from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

import main
from models import TrainingJob
from schema.analysis import FeatureSelectionRequest
from services.training_jobs import create_job, job_payload


def make_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TrainingJob.__table__.create(engine)
    return sessionmaker(bind=engine)


def test_training_job_is_saved_to_database():
    session_factory = make_session_factory()
    db = session_factory()
    try:
        job = create_job(
            db,
            "dataset-1",
            FeatureSelectionRequest().model_dump(),
        )
        stored = db.query(TrainingJob).filter(
            TrainingJob.id == job.id
        ).first()

        assert stored.status == "queued"
        assert stored.request_payload["feature_selection_mode"] == "automatic"
        assert job_payload(stored)["job_id"] == job.id
    finally:
        db.close()


def test_training_job_endpoint_returns_accepted_job(monkeypatch):
    class Query:
        def __init__(self, value):
            self.value = value

        def filter(self, *_):
            return self

        def order_by(self, *_):
            return self

        def first(self):
            return self.value

    class Database:
        def __init__(self):
            self.added = None

        def query(self, model):
            if model is main.Dataset:
                return Query(SimpleNamespace(id="dataset-1"))
            if model is main.TargetSelection:
                return Query(SimpleNamespace(id="selection-1"))
            raise AssertionError(f"Unexpected query: {model}")

        def add(self, value):
            self.added = value

        def commit(self):
            self.added.created_at = datetime.now(timezone.utc)
            self.added.updated_at = datetime.now(timezone.utc)

        def refresh(self, value):
            assert value is self.added

    database = Database()
    response = main.start_training_job(
        "dataset-1",
        database,
        FeatureSelectionRequest(),
    )

    assert response["status"] == "queued"
    assert response["job_id"] == database.added.id
    assert response["websocket_path"].endswith(
        f"{response['job_id']}/ws"
    )


def test_training_websocket_authenticates_and_sends_terminal_status(
    monkeypatch,
):
    session_factory = make_session_factory()
    db = session_factory()
    job = TrainingJob(
        id="job-1",
        dataset_id="dataset-1",
        status="completed",
        message="Model training completed.",
        request_payload={},
        result={
            "training_run_id": "run-1",
            "best_algorithm": "LogisticRegression",
        },
    )
    db.add(job)
    db.commit()
    db.close()
    monkeypatch.setattr(main, "SessionLocal", session_factory)
    protocols = [
        "automlops.v1",
        f"token.{main.settings.api_access_token}",
    ]

    from fastapi.testclient import TestClient

    with TestClient(main.app) as client:
        with client.websocket_connect(
            "/api/v1/training-jobs/job-1/ws",
            subprotocols=protocols,
        ) as websocket:
            update = websocket.receive_json()

    assert websocket.accepted_subprotocol == "automlops.v1"
    assert update["status"] == "completed"
    assert update["training_run_id"] == "run-1"
