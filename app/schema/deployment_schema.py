
from pydantic import BaseModel, Field


class DeploymentRequest(BaseModel):
    registry_id: str = Field(..., min_length=1)
    deployment_name: str = Field(..., min_length=1, max_length=255)
    environment: str = "development"
    host_port: int = Field(default=8001, ge=1024, le=65535)
