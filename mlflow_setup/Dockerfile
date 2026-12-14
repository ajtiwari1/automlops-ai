
FROM python:3.12-slim

WORKDIR /mlflow

RUN pip install --no-cache-dir \
    "mlflow>=3.0,<4" \
    "psycopg[binary]>=3.2,<4" \
    "boto3>=1.35,<2"

COPY init_buckets.py /mlflow/init_buckets.py

EXPOSE 5001

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5001 --allowed-hosts 'localhost:*,127.0.0.1:*,mlflow:*,automlops-mlflow:*,host.lima.internal:*' --backend-store-uri \"postgresql+psycopg://${POSTGRES_USER:-automlops}:${POSTGRES_PASSWORD}@postgres:5432/automlops_mlflow\" --artifacts-destination s3://mlflow-artifacts"]
