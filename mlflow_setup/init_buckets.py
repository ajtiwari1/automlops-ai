import os

import boto3
from botocore.config import Config


client = boto3.client(
    "s3",
    endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"],
    aws_access_key_id=os.environ["MINIO_ROOT_USER"],
    aws_secret_access_key=os.environ["MINIO_ROOT_PASSWORD"],
    region_name="us-east-1",
    config=Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
    ),
)

existing = {
    bucket["Name"]
    for bucket in client.list_buckets().get("Buckets", [])
}

for bucket_name in ("automlops-datasets", "mlflow-artifacts"):
    if bucket_name not in existing:
        client.create_bucket(Bucket=bucket_name)

print("S3 buckets are ready.")
