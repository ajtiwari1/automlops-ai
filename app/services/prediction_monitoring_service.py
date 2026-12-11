from datetime import datetime, timezone

from sqlalchemy.orm import Session

from models import Deployment


def record_prediction(
    db: Session,
    deployment: Deployment,
    latency_ms: float,
    success: bool
):
    deployment.request_count += 1

    if success:
        deployment.success_count += 1
    else:
        deployment.failure_count += 1

    deployment.total_latency_ms += latency_ms

    deployment.avg_latency_ms = (
        deployment.total_latency_ms
        / deployment.request_count
    )

    deployment.last_prediction_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(deployment)

    return {
        "request_count": deployment.request_count,
        "success_count": deployment.success_count,
        "failure_count": deployment.failure_count,
        "avg_latency_ms": round(
            deployment.avg_latency_ms, 2
        )
    }