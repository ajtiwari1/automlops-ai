
import os
import logging
import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Any


logger = logging.getLogger(__name__)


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
        model_load_error = "Serving model is not configured."
        logger.error("MODEL_URI environment variable is missing")
        return

    try:
        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://mlflow:5001"
        )

        mlflow.set_tracking_uri(tracking_uri)

        model = mlflow.pyfunc.load_model(MODEL_URI)

        model_load_error = None

        logger.info("Serving model loaded")

    except Exception as exc:
        model_load_error = "Serving model could not be loaded."
        logger.error("Serving model loading failed (%s)", type(exc).__name__)


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Serving model is not available.",
        )

    health_response = {
        "status": "healthy",
        "model_loaded": True,
    }
    deployment_id = os.getenv("DEPLOYMENT_ID")
    if deployment_id:
        health_response["deployment_id"] = deployment_id
    return health_response


@app.post("/predict")
def predict(request: PredictionRequest):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available."
        )

    try:
        dataframe = pd.DataFrame(request.records)

        predictions = model.predict(dataframe)

        return {
            "status": "success",
            "prediction_count": len(predictions),
            "predictions": predictions.tolist()
        }

    except Exception as exc:
        logger.error("Prediction request failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=400,
            detail="Prediction failed. Check input features and values."
        )
