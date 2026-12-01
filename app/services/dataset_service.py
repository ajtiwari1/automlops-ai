import uuid
import os
import io

import pandas as pd

from fastapi import UploadFile, HTTPException
from sqlalchemy.orm import Session

from models import Dataset
from services.storage import s3_client
from config import settings


ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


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

    content = await file.read()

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
            detail=f"Unable to read dataset: {str(exc)}",
        )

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
        except Exception:
            pass

        raise
    finally:
        await file.close()