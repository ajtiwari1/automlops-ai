
import boto3

from botocore.config import Config
from config import settings


s3_client = boto3.client(
    "s3",
    endpoint_url=settings.minio_endpoint,
    aws_access_key_id=settings.minio_access_key,
    aws_secret_access_key=settings.minio_secret_key,
    region_name="us-east-1",
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"}
    )
)


def ensure_buckets():
    existing = {
        bucket["Name"]
        for bucket in s3_client.list_buckets().get("Buckets", [])
    }

    required = [
        settings.dataset_bucket,
        "mlflow-artifacts"
    ]

    for bucket in required:
        if bucket not in existing:
            s3_client.create_bucket(Bucket=bucket)


def check_storage():
    s3_client.head_bucket(Bucket=settings.dataset_bucket)
    s3_client.head_bucket(Bucket="mlflow-artifacts")
    return True
