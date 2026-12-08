
from typing import Any, TypedDict


class DataAnalystState(TypedDict, total=False):
    dataset_id: str
    storage_uri: str
    file_path: str
    dataframe: Any
    profile: dict
    data_quality: dict
    ml_readiness: dict
    target_details: list[dict]
    report: dict
    errors: list[str]