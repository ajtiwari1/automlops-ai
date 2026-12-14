import uuid
import os
import io
import hashlib
import logging

import pandas as pd

from fastapi import UploadFile, HTTPException
from sqlalchemy.orm import Session

from models import Dataset
from services.storage import s3_client
from config import settings
from urllib.parse import urlparse


logger = logging.getLogger(__name__)


ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_DATASET_UPLOAD_BYTES = 100 * 1024 * 1024


async def upload_dataset(
    file: UploadFile,
    db: Session,
):
    filename = file.filename or ""

    extension = os.path.splitext(filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV, XLSX and XLS files are supported",
        )

    content = await file.read(MAX_DATASET_UPLOAD_BYTES + 1)

    if len(content) > MAX_DATASET_UPLOAD_BYTES:
        await file.close()
        raise HTTPException(
            status_code=413,
            detail="Dataset exceeds the 100 MiB upload limit.",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty",
        )

    # Read dataset
    try:
        if extension == ".csv":
            df = pd.read_csv(io.BytesIO(content))
        elif extension == ".xlsx":
            df = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        else:
            df = pd.read_excel(io.BytesIO(content), engine="xlrd")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Unable to read dataset. Verify the file format and contents.",
        ) from exc

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Dataset contains no rows",
        )

    if len(df.columns) == 0:
        raise HTTPException(
            status_code=400,
            detail="Dataset contains no columns",
        )

    dataset_id = str(uuid.uuid4())

    safe_filename = os.path.basename(filename)
    object_key = f"datasets/{dataset_id}/{safe_filename}"

    storage_uri = f"s3://{settings.dataset_bucket}/{object_key}"

    try:
        s3_client.upload_fileobj(
            io.BytesIO(content),
            settings.dataset_bucket,
            object_key,
            ExtraArgs={
                "ContentType": file.content_type or "application/octet-stream"
            },
        )

        dataset = Dataset(
            id=dataset_id,
            name=os.path.splitext(safe_filename)[0],
            file_name=safe_filename,
            file_type=extension.replace(".", ""),
            storage_uri=storage_uri,
            row_count=int(df.shape[0]),
            column_count=int(df.shape[1]),
            size_bytes=len(content),
        )

        db.add(dataset)
        db.commit()
        db.refresh(dataset)

        return {
            "id": dataset.id,
            "name": dataset.name,
            "file_name": dataset.file_name,
            "file_type": dataset.file_type,
            "storage_uri": dataset.storage_uri,
            "row_count": dataset.row_count,
            "column_count": dataset.column_count,
            "size_bytes": dataset.size_bytes,
            "created_at": dataset.created_at,
            "profile": {
                "columns": list(df.columns),
                "missing_values": df.isnull().sum().to_dict(),
                "data_types": df.dtypes.astype(str).to_dict(),
            },
        }

    except Exception:
        db.rollback()

        try:
            s3_client.delete_object(
                Bucket=settings.dataset_bucket,
                Key=object_key,
            )
        except Exception as cleanup_error:
            logger.error(
                "Could not remove dataset object after upload failure (%s)",
                type(cleanup_error).__name__,
            )

        raise
    finally:
        await file.close()





def download_dataset(storage_uri: str) -> str:
    """
    Download an uploaded dataset from S3/MinIO.
    Returns the local file path.
    """

    parsed_uri = urlparse(storage_uri)

    bucket_name = parsed_uri.netloc
    object_key = parsed_uri.path.lstrip("/")

    if not bucket_name or not object_key:
        raise ValueError("Invalid dataset storage URI")

    local_dir = "/tmp/automlops/datasets"
    file_name = os.path.basename(object_key)
    dataset_dir = os.path.join(
        local_dir,
        hashlib.sha256(storage_uri.encode("utf-8")).hexdigest(),
    )
    os.makedirs(dataset_dir, exist_ok=True)
    local_path = os.path.join(dataset_dir, file_name)

    s3_client.download_file(
        bucket_name,
        object_key,
        local_path
    )

    return local_path