
import uuid

from sqlalchemy.orm import Session

from models import DriftReport


MIN_DRIFT_SAMPLE_SIZE = 30


def save_drift_report(
    db: Session,
    deployment_id: str,
    model_id: str,
    report: dict
) -> DriftReport:

    drift_record = DriftReport(
        id=str(uuid.uuid4()),
        deployment_id=deployment_id,
        model_id=model_id,
        status=report["status"],
        average_psi=report["average_psi"],
        drifted_features=report["drifted_features"],
        feature_results=report["feature_results"],
        production_rows=report["production_rows"]
    )

    db.add(drift_record)
    db.commit()
    db.refresh(drift_record)

    return drift_record


def get_deployment_drift_history(
    db: Session,
    deployment_id: str,
    limit: int = 20
):

    records = (
        db.query(DriftReport)
        .filter(
            DriftReport.deployment_id == deployment_id
        )
        .order_by(DriftReport.created_at.desc())
        .limit(limit)
        .all()
    )

    return records
