
import os
import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Any


app = FastAPI(
    title="AutoMLOps Model Serving",
    description="Prediction API for registered AutoMLOps models",
    version="1.0.0"
)

MODEL_URI = os.getenv("MODEL_URI", "")

model = None
model_load_error = None


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of records containing model feature values"
    )


@app.on_event("startup")
def load_registered_model():
    global model, model_load_error

    if not MODEL_URI:
        model_load_error = "MODEL_URI environment variable is missing."
        return

    try:
        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://mlflow:5001"
        )

        mlflow.set_tracking_uri(tracking_uri)

        model = mlflow.pyfunc.load_model(MODEL_URI)

        model_load_error = None

        print(f"Model loaded successfully: {MODEL_URI}")

    except Exception as exc:
        model_load_error = str(exc)
        print(f"Model loading failed: {model_load_error}")


@app.get("/health")
def health():
    if model is None:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "model_uri": MODEL_URI,
            "error": model_load_error
        }

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_uri": MODEL_URI
    }


@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not available: {model_load_error}"
        )

    try:
        dataframe = pd.DataFrame(request.records)

        predictions = model.predict(dataframe)

        return {
            "status": "success",
            "model_uri": MODEL_URI,
            "prediction_count": len(predictions),
            "predictions": predictions.tolist()
        }

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(exc)}"
        )
