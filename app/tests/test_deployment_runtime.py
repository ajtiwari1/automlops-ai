from types import SimpleNamespace

import main
from config import settings
from models import Deployment, ModelRegistry
from schema.prediction_schema import PredictionRequest
from services import deployment_runtime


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

    def query(self, model):
        if model is Deployment:
            return FakeQuery(self.deployment)
        if model is ModelRegistry:
            return FakeQuery(self.registry)
        raise AssertionError(f"Unexpected query model: {model}")


class FakeResponse:
    def __init__(self, prediction):
        self.prediction = prediction

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "status": "success",
            "prediction_count": 1,
            "predictions": [self.prediction],
        }


def test_legacy_deployment_keeps_existing_model_serving_url(monkeypatch):
    monkeypatch.setattr(settings, "legacy_host_port", 8001)
    monkeypatch.setattr(settings, "legacy_model_uri", "models:/legacy/1")
    deployment = SimpleNamespace(
        host_port=8001,
        configuration={"model_uri": "models:/legacy/1"},
    )

    assert deployment_runtime.is_legacy_deployment(deployment)
    assert deployment_runtime.deployment_endpoint(deployment) == (
        settings.model_serving_url
    )


def test_deployments_route_predictions_to_their_own_containers(monkeypatch):
    routed_urls = []
    deployments = {
        "deployment-one": SimpleNamespace(
            id="deployment-one",
            registry_id="registry-one",
            deployment_name="model-one",
            status="healthy",
            configuration={
                "model_uri": "models:/one/1",
                "runtime": {
                    "internal_endpoint_url":
                        "http://automlops-deployment-one:8001",
                },
            },
        ),
        "deployment-two": SimpleNamespace(
            id="deployment-two",
            registry_id="registry-two",
            deployment_name="model-two",
            status="healthy",
            configuration={
                "model_uri": "models:/two/3",
                "runtime": {
                    "internal_endpoint_url":
                        "http://automlops-deployment-two:8001",
                },
            },
        ),
    }

    def fake_post(url, **_):
        routed_urls.append(url)
        return FakeResponse(url)

    monkeypatch.setattr(main.requests, "post", fake_post)
    monkeypatch.setattr(
        main,
        "record_prediction",
        lambda **_: {"request_count": 1},
    )
    monkeypatch.setattr(main, "log_prediction_trace", lambda **_: True)
    monkeypatch.setattr(
        main,
        "load_drift_baseline",
        lambda *_: (_ for _ in ()).throw(AssertionError("not needed")),
    )

    results = []
    for deployment_id, deployment in deployments.items():
        database = FakeDatabase(
            deployment,
            SimpleNamespace(
                mlflow_run_id="run-id",
                mlflow_model_uri=deployment.configuration["model_uri"],
            ),
        )
        results.append(
            main.predict_using_deployment(
                deployment_id,
                PredictionRequest(records=[{"feature": 1}]),
                database,
            )
        )

    assert routed_urls == [
        "http://automlops-deployment-one:8001/predict",
        "http://automlops-deployment-two:8001/predict",
    ]
    assert [
        result["prediction_result"]["predictions"][0]
        for result in results
    ] == routed_urls


def test_runtime_create_requests_include_distinct_model_uris(monkeypatch):
    requests = []

    class ControllerResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "running"}

    def fake_request(method, url, **kwargs):
        requests.append((method, url, kwargs["json"]))
        return ControllerResponse()

    monkeypatch.setattr(deployment_runtime.requests, "request", fake_request)
    deployments = [
        SimpleNamespace(
            id="deployment-one",
            host_port=8002,
            configuration={"model_uri": "models:/one/1"},
        ),
        SimpleNamespace(
            id="deployment-two",
            host_port=8003,
            configuration={"model_uri": "models:/two/3"},
        ),
    ]

    for deployment in deployments:
        deployment_runtime.create_deployment_runtime(deployment)

    assert [request[2]["model_uri"] for request in requests] == [
        "models:/one/1",
        "models:/two/3",
    ]
    assert [request[2]["host_port"] for request in requests] == [8002, 8003]


def test_lifecycle_actions_target_each_deployment(monkeypatch):
    calls = []

    class ControllerResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"container_status": "running"}

    def fake_request(method, url, **_):
        calls.append((method, url))
        return ControllerResponse()

    monkeypatch.setattr(deployment_runtime.requests, "request", fake_request)
    for deployment_id in ("deployment-one", "deployment-two"):
        deployment_runtime.operate_deployment_runtime(
            SimpleNamespace(
                id=deployment_id,
                host_port=8000,
                configuration={
                    "runtime": {
                        "internal_endpoint_url":
                            f"http://automlops-{deployment_id}:8001",
                    },
                },
            ),
            "restart",
        )

    assert calls == [
        (
            "POST",
            f"{settings.deployment_controller_url}/deployments/"
            "deployment-one/restart",
        ),
        (
            "POST",
            f"{settings.deployment_controller_url}/deployments/"
            "deployment-two/restart",
        ),
    ]
