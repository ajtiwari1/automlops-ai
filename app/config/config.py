from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "AutoMLOps AI"
    environment: str = "development"

    database_url: str

    mlflow_tracking_uri: str = "http://mlflow:5001"
    mlflow_experiment_name: str = "automlops-experiments"

    minio_endpoint: str = "http://minio:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin123"
    dataset_bucket: str = "automlops-datasets"

    openai_api_key: str = ""
    openai_base_url: str = "https://openrouter.ai/api/v1"
    openai_model: str = ""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()