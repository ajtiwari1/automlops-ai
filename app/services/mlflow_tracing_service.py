import logging

import mlflow

from config import settings


mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
logger = logging.getLogger(__name__)


def log_prediction_trace(
    deployment_id: str,
    model_uri: str,
    latency_ms: float,
    success: bool,
    prediction_count: int = 0,
    error_message: str = None
):
    try:
        with mlflow.start_span(
            name="automlops_model_prediction"
        ) as span:

            span.set_inputs({
                "deployment_id": deployment_id,
                "model_uri": model_uri
            })

            span.set_outputs({
                "success": success,
                "prediction_count": prediction_count,
                "latency_ms": round(latency_ms, 2),
                "error": error_message
            })

            span.set_attribute(
                "deployment_id", deployment_id
            )

            span.set_attribute(
                "model_uri", model_uri
            )

            span.set_attribute(
                "prediction.success", success
            )

            span.set_attribute(
                "prediction.latency_ms",
                round(latency_ms, 2)
            )

        return True

    except Exception as exc:
        logger.error("MLflow prediction tracing failed (%s)", type(exc).__name__)
        return False