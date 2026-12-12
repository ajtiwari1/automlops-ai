import numpy as np
import pytest
from fastapi import HTTPException

import serving.main as serving


class FakeModel:
    def predict(self, dataframe):
        return np.arange(len(dataframe))


def test_serving_supports_single_and_batch_prediction(monkeypatch):
    monkeypatch.setattr(serving, "model", FakeModel())
    request = serving.PredictionRequest(
        records=[
            {"numeric feature": 1, "category": "a"},
            {"numeric feature": 2, "category": "b"},
        ]
    )

    response = serving.predict(request)

    assert response["status"] == "success"
    assert response["prediction_count"] == 2
    assert response["predictions"] == [0, 1]
    assert "model_uri" not in response


def test_serving_health_does_not_expose_model_uri(monkeypatch):
    monkeypatch.setattr(serving, "model", FakeModel())

    response = serving.health()

    assert response == {"status": "healthy", "model_loaded": True}


def test_unhealthy_serving_health_is_not_success_shaped(monkeypatch):
    monkeypatch.setattr(serving, "model", None)
    monkeypatch.setattr(serving, "model_load_error", "private load details")

    with pytest.raises(HTTPException) as error:
        serving.health()

    assert error.value.status_code == 503
    assert error.value.detail == "Serving model is not available."


def test_serving_unavailable_error_does_not_expose_load_details(monkeypatch):
    monkeypatch.setattr(serving, "model", None)
    monkeypatch.setattr(
        serving,
        "model_load_error",
        "internal credentials or artifact path",
    )

    with pytest.raises(HTTPException) as error:
        serving.predict(serving.PredictionRequest(records=[{"x": 1}]))

    assert error.value.status_code == 503
    assert error.value.detail == "Model is not available."
