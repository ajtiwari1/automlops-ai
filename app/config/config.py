from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    project_name: str = "AutoMLOps AI"
    environment: str = "development"

    database_url: str

    mlflow_tracking_uri: str = "http://mlflow:5001"
    mlflow_experiment_name: str = "automlops-experiments"
    model_serving_url: str = "http://model-serving:8001"
    legacy_model_uri: str | None = None
    legacy_host_port: int = 8001
    deployment_controller_url: str = "http://deployment-controller:9000"
    deployment_controller_token: str

    minio_endpoint: str = "http://minio:9000"
    minio_access_key: str
    minio_secret_key: str
    dataset_bucket: str = "automlops-datasets"
    api_access_token: str
    api_readonly_token: str

    openai_api_key: str = ""
    openai_base_url: str = "https://openrouter.ai/api/v1"
    openai_model: str = ""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()