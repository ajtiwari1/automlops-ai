import io
from types import SimpleNamespace

import pytest
import requests
from pydantic import ValidationError
from httpx import ASGITransport, AsyncClient
from starlette.datastructures import UploadFile

import main
from models import Deployment, ModelRegistry
from schema.prediction_schema import PredictionRequest


class FakeQuery:
    def __init__(self, value):
        self.value = value

    def filter(self, *_):
        return self

    def first(self):
        return self.value


class FakeDatabase:
    def __init__(self, deployment, registry):
        self.deployment = deployment
        self.registry = registry
        self.rollback_count = 0

    def query(self, model):
        if model is Deployment:
            return FakeQuery(self.deployment)
        if model is ModelRegistry:
            return FakeQuery(self.registry)
        raise AssertionError(f"Unexpected query model: {model}")

    def rollback(self):
        self.rollback_count += 1


class FakeResponse:
    def __init__(self, prediction_count):
        self.prediction_count = prediction_count

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "status": "success",
            "prediction_count": self.prediction_count,
            "predictions": [0] * self.prediction_count,
        }


def setup_prediction_dependencies(monkeypatch, records):
    deployment = SimpleNamespace(
        id="deployment-1",
        registry_id="registry-1",
        status="healthy",
        configuration={
            "model_uri": "model-uri",
            "runtime": {
                "internal_endpoint_url": main.settings.model_serving_url,
                "legacy": True,
            },
        },
        deployment_name="test-deployment",
    )
    registry = SimpleNamespace(
        mlflow_run_id="run-1",
        mlflow_model_uri="model-uri",
    )
    database = FakeDatabase(deployment, registry)

    monkeypatch.setattr(
        main.requests,
        "post",
        lambda *_args, **_kwargs: FakeResponse(len(records)),
    )
    monkeypatch.setattr(
        main,
        "record_prediction",
        lambda **_kwargs: {"request_count": 1},
    )
    monkeypatch.setattr(main, "log_prediction_trace", lambda **_kwargs: True)

    return database


def test_prediction_rejects_empty_batch():
    with pytest.raises(ValidationError):
        PredictionRequest(records=[])


@pytest.mark.asyncio
async def test_csv_prediction_returns_rows_with_prediction_column(monkeypatch):
    database = setup_prediction_dependencies(
        monkeypatch,
        [{"age": 34, "department": "Engineering"},
         {"age": 27, "department": "Sales"}],
    )
    upload = UploadFile(
        filename="employees.csv",
        file=io.BytesIO(
            b"age,department\n34,Engineering\n27,Sales\n"
        ),
    )

    response = await main.predict_csv_using_deployment(
        "deployment-1",
        upload,
        database,
    )
    body = b"".join(
        [chunk async for chunk in response.body_iterator]
    )
    result = main.pd.read_csv(io.BytesIO(body))

    assert response.media_type == "text/csv"
    assert list(result.columns) == ["age", "department", "prediction"]
    assert result.to_dict(orient="records") == [
        {"age": 34, "department": "Engineering", "prediction": 0},
        {"age": 27, "department": "Sales", "prediction": 0},
    ]


@pytest.mark.asyncio
async def test_csv_prediction_rejects_existing_prediction_column():
    upload = UploadFile(
        filename="employees.csv",
        file=io.BytesIO(b"age,prediction\n34,No\n"),
    )

    with pytest.raises(main.HTTPException) as error:
        await main.predict_csv_using_deployment(
            "deployment-1",
            upload,
            None,
        )

    assert error.value.status_code == 400
    assert "already contains" in error.value.detail


@pytest.mark.asyncio
async def test_csv_prediction_rejects_non_csv_upload():
    upload = UploadFile(
        filename="employees.xlsx",
        file=io.BytesIO(b"not a CSV"),
    )

    with pytest.raises(main.HTTPException) as error:
        await main.predict_csv_using_deployment(
            "deployment-1",
            upload,
            None,
        )

    assert error.value.status_code == 400
    assert "Only CSV" in error.value.detail


def test_dataset_upload_route_is_registered():
    upload_route = main.app.openapi()["paths"]["/api/v1/datasets/upload"]

    assert "post" in upload_route


def test_csv_prediction_route_is_registered():
    route = main.app.openapi()["paths"][
        "/api/v1/deployments/{deployment_id}/predict/csv"
    ]

    assert "post" in route


@pytest.mark.asyncio
async def test_production_api_requires_bearer_token(monkeypatch):
    monkeypatch.setattr(main.settings, "environment", "production")
    monkeypatch.setattr(
        main.settings,
        "api_access_token",
        "test-only-token",
    )

    async with AsyncClient(
        transport=ASGITransport(app=main.app),
        base_url="http://test",
    ) as client:
        unauthorized = await client.get("/api/v1/unknown")
        authorized = await client.get(
            "/api/v1/unknown",
            headers={"Authorization": "Bearer test-only-token"},
        )
        health = await client.get("/health/live")

    assert unauthorized.status_code == 401
    assert authorized.status_code == 404
    assert health.status_code == 200


def test_non_development_startup_requires_api_token(monkeypatch):
    monkeypatch.setattr(main.settings, "environment", "production")
    monkeypatch.setattr(main.settings, "api_access_token", None)
    monkeypatch.setattr(main, "create_tables", lambda: None)

    with pytest.raises(RuntimeError, match="API_ACCESS_TOKEN"):
        main.startup_event()


def test_readiness_does_not_expose_dependency_errors(monkeypatch):
    def fail_with_sensitive_detail():
        raise RuntimeError("credential-value must not appear in the response")

    monkeypatch.setattr(main, "check_database", fail_with_sensitive_detail)
    monkeypatch.setattr(main, "check_storage", lambda: True)
    monkeypatch.setattr(main, "check_mlflow", lambda: True)
    monkeypatch.setattr(main, "check_model_serving", lambda: True)

    with pytest.raises(main.HTTPException) as error:
        main.readiness()

    assert error.value.status_code == 503
    assert "credential-value" not in repr(error.value.detail)
    assert error.value.detail["checks"]["postgres"]["message"] == (
        "Dependency is unavailable."
    )


def test_insufficient_batch_does_not_load_or_persist_drift(
    monkeypatch,
):
    records = [{"numeric feature": value} for value in range(29)]
    database = setup_prediction_dependencies(monkeypatch, records)
    monkeypatch.setattr(
        main,
        "load_drift_baseline",
        lambda *_: pytest.fail("Insufficient batches must not load a baseline"),
    )
    monkeypatch.setattr(
        main,
        "save_drift_report",
        lambda **_: pytest.fail("Insufficient batches must not be persisted"),
    )

    response = main.predict_using_deployment(
        "deployment-1",
        PredictionRequest(records=records),
        database,
    )

    assert response["prediction_result"]["prediction_count"] == 29
    assert response["drift_monitoring"]["status"] == "insufficient_data"
    assert response["drift_monitoring"]["production_rows"] == 29


def test_model_input_rejection_is_reported_as_bad_request(monkeypatch):
    database = setup_prediction_dependencies(
        monkeypatch,
        [{"feature": "invalid"}],
    )
    downstream_response = requests.Response()
    downstream_response.status_code = 400

    def reject_prediction(*_args, **_kwargs):
        raise requests.HTTPError(response=downstream_response)

    monkeypatch.setattr(main.requests, "post", reject_prediction)

    with pytest.raises(main.HTTPException) as error:
        main.predict_using_deployment(
            "deployment-1",
            PredictionRequest(records=[{"feature": "invalid"}]),
            database,
        )

    assert error.value.status_code == 400
    assert "feature columns" in error.value.detail


def test_sufficient_batch_persists_drift_report(monkeypatch):
    records = [{"numeric feature": value} for value in range(30)]
    database = setup_prediction_dependencies(monkeypatch, records)
    report = {
        "status": "stable",
        "average_psi": 0.02,
        "drifted_features": [],
        "production_rows": 30,
    }
    saved_report = SimpleNamespace(id="drift-report-1")

    monkeypatch.setattr(main, "load_drift_baseline", lambda *_: {"features": {}})
    monkeypatch.setattr(
        main,
        "detect_dataset_drift",
        lambda **_: report,
    )
    monkeypatch.setattr(
        main,
        "save_drift_report",
        lambda **_: saved_report,
    )

    response = main.predict_using_deployment(
        "deployment-1",
        PredictionRequest(records=records),
        database,
    )

    assert response["drift_monitoring"] == {
        "status": "completed",
        "drift_report_id": "drift-report-1",
        "drift_status": "stable",
        "average_psi": 0.02,
        "drifted_features": [],
        "production_rows": 30,
    }
    assert database.rollback_count == 0


def test_drift_failure_does_not_retry_or_fail_prediction(monkeypatch):
    records = [{"numeric feature": value} for value in range(30)]
    database = setup_prediction_dependencies(monkeypatch, records)
    calls = []

    def fail_loading_baseline(*_):
        calls.append("load")
        raise RuntimeError("internal baseline detail")

    monkeypatch.setattr(main, "load_drift_baseline", fail_loading_baseline)
    monkeypatch.setattr(
        main,
        "detect_dataset_drift",
        lambda **_: pytest.fail("Detection should not run after baseline failure"),
    )
    monkeypatch.setattr(
        main,
        "save_drift_report",
        lambda **_: pytest.fail("Failed drift must not be persisted"),
    )

    response = main.predict_using_deployment(
        "deployment-1",
        PredictionRequest(records=records),
        database,
    )

    assert response["status"] == "success"
    assert response["drift_monitoring"] == {
        "status": "failed",
        "message": "Drift monitoring could not be completed.",
    }
    assert calls == ["load"]
    assert database.rollback_count == 1
