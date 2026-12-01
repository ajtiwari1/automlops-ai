from pydantic import BaseModel
from datetime import datetime
from typing import Optional


class DatasetResponse(BaseModel):
    id: str
    name: str
    file_name: str
    file_type: str
    storage_uri: str
    row_count: int
    column_count: int
    size_bytes: int
    created_at: datetime

    class Config:
        from_attributes = True