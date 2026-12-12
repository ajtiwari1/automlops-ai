from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1)
