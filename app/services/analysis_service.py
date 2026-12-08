from typing import Any

from sqlalchemy.orm import Session

from models import DatasetAnalysis


def save_analysis_report(
    db: Session,
    dataset_id: str,
    report: dict[str, Any]
) -> DatasetAnalysis:
    """
    Save a Data Analyst Agent report in PostgreSQL.
    """

    analysis = DatasetAnalysis(
        dataset_id=dataset_id,
        status="completed",
        report=report
    )

    try:
        db.add(analysis)
        db.commit()
        db.refresh(analysis)
        return analysis

    except Exception:
        db.rollback()
        raise


def get_latest_analysis(
    db: Session,
    dataset_id: str
) -> DatasetAnalysis | None:
    """
    Retrieve the latest analysis report for a dataset.
    """

    return (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .order_by(DatasetAnalysis.created_at.desc())
        .first()
    )


def get_all_analyses(
    db: Session,
    dataset_id: str
) -> list[DatasetAnalysis]:
    """
    Retrieve all analysis reports for a dataset.
    """

    return (
        db.query(DatasetAnalysis)
        .filter(DatasetAnalysis.dataset_id == dataset_id)
        .order_by(DatasetAnalysis.created_at.desc())
        .all()
    )