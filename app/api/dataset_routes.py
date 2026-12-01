from fastapi import APIRouter, UploadFile, File, Depends
from sqlalchemy.orm import Session

from database import get_db
from services.dataset_service import upload_dataset

router = APIRouter(
    prefix="/api/v1/datasets",
    tags=["Datasets"],
)


@router.post("/upload")
async def upload_dataset_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    return await upload_dataset(file, db)