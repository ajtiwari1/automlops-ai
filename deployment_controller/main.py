import logging
import os
import re
from secrets import compare_digest
from uuid import UUID

import docker
from docker.errors import APIError, NotFound
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)

app = FastAPI(title="AutoMLOps Deployment Controller")

CONTROLLER_TOKEN = os.getenv("DEPLOYMENT_CONTROLLER_TOKEN", "")
SERVING_IMAGE = os.getenv("SERVING_IMAGE", "")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://mlflow:5001",
)
MEMORY_LIMIT = os.getenv("DEPLOYMENT_MEMORY_LIMIT", "2g")
CPU_LIMIT = float(os.getenv("DEPLOYMENT_CPU_LIMIT", "1.0"))
SERVING_PORT = 8001
MANAGED_LABEL = "automlops.managed"
DEPLOYMENT_LABEL = "automlops.deployment_id"
MODEL_URI_LABEL = "automlops.model_uri"
TEMP_VOLUME_LABEL = "automlops.temporary"
LEGACY_LABEL = "automlops.legacy"
LEGACY_CONTAINER_NAME = "automlops-model-serving"
LEGACY_NETWORK_NAME = "automlops-legacy-network"
LEGACY_TEMP_VOLUME_NAME = "automlops-model-serving-tmp"
LEGACY_MODEL_URI = os.getenv("LEGACY_MODEL_URI", "")
LEGACY_HOST_PORT = int(os.getenv("LEGACY_HOST_PORT", "8001"))


class DeploymentSpec(BaseModel):
    deployment_id: str
    model_uri: str = Field(min_length=1, max_length=2000)
    host_port: int = Field(ge=1024, le=65535)


def authorize(authorization: str | None = Header(default=None)):
    scheme, separator, supplied_token = (authorization or "").partition(" ")
    if (
        not CONTROLLER_TOKEN
        or scheme.lower() != "bearer"
        or not separator
        or not compare_digest(supplied_token, CONTROLLER_TOKEN)
    ):
        raise HTTPException(status_code=401, detail="Not authenticated.")


@app.on_event("startup")
def validate_controller_configuration():
    if (
        len(CONTROLLER_TOKEN) < 32
        or len(set(CONTROLLER_TOKEN)) < 12
        or CONTROLLER_TOKEN != CONTROLLER_TOKEN.strip()
        or CONTROLLER_TOKEN.lower().startswith("replace-with-")
        or CONTROLLER_TOKEN.lower() in {"changeme", "change-me", "password"}
    ):
        raise RuntimeError(
            "DEPLOYMENT_CONTROLLER_TOKEN must be a unique secret of at least "
            "32 characters."
        )
    if not SERVING_IMAGE or not MLFLOW_TRACKING_URI or not LEGACY_MODEL_URI:
        raise RuntimeError(
            "SERVING_IMAGE, MLFLOW_TRACKING_URI, and LEGACY_MODEL_URI "
            "must be configured."
        )
    if not 1024 <= LEGACY_HOST_PORT <= 65535:
        raise RuntimeError("LEGACY_HOST_PORT must be between 1024 and 65535.")
    ensure_legacy_container(docker_client())


def docker_client():
    try:
        return docker.from_env()
    except Exception as exc:
        logger.error("Could not connect to Docker Engine (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Container runtime is unavailable.",
        ) from exc


def deployment_name(deployment_id: str) -> str:
    try:
        normalized_id = str(UUID(deployment_id))
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid deployment ID.",
        ) from exc
    return f"automlops-deployment-{normalized_id}"


def deployment_network_name(deployment_id: str) -> str:
    return deployment_name(deployment_id)


def deployment_temp_volume_name(deployment_id: str) -> str:
    return f"{deployment_name(deployment_id)}-tmp"


def ensure_network(client, name: str, labels: dict[str, str]):
    try:
        network = client.networks.get(name)
    except NotFound:
        return client.networks.create(
            name=name,
            driver="bridge",
            labels=labels,
        )
    network_labels = network.attrs.get("Labels", {})
    if any(network_labels.get(key) != value for key, value in labels.items()):
        raise HTTPException(
            status_code=409,
            detail="A conflicting network already uses this deployment name.",
        )
    return network


def ensure_temporary_volume(client, name: str, labels: dict[str, str]):
    try:
        volume = client.volumes.get(name)
    except NotFound:
        return client.volumes.create(
            name=name,
            labels={**labels, TEMP_VOLUME_LABEL: "true"},
        )
    volume_labels = volume.attrs.get("Labels", {})
    if any(volume_labels.get(key) != value for key, value in labels.items()):
        raise HTTPException(
            status_code=409,
            detail="A conflicting volume already uses this deployment name.",
        )
    return volume


def serving_container_options(
    *,
    name: str,
    model_uri: str,
    host_port: int,
    network: str,
    temporary_volume: str,
    labels: dict[str, str],
    deployment_id: str | None = None,
):
    environment = {
        "MODEL_URI": model_uri,
        "MLFLOW_TRACKING_URI": MLFLOW_TRACKING_URI,
    }
    if deployment_id:
        environment["DEPLOYMENT_ID"] = deployment_id

    return {
        "image": SERVING_IMAGE,
        "name": name,
        "detach": True,
        "network": network,
        "ports": {f"{SERVING_PORT}/tcp": ("127.0.0.1", host_port)},
        "environment": environment,
        "command": [
            "uvicorn",
            "serving.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(SERVING_PORT),
        ],
        "labels": labels,
        "restart_policy": {"Name": "unless-stopped"},
        "mem_limit": MEMORY_LIMIT,
        "nano_cpus": int(CPU_LIMIT * 1_000_000_000),
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
        "volumes": {
            temporary_volume: {
                "bind": "/tmp",
                "mode": "rw",
            },
        },
    }


def ensure_legacy_container(client):
    try:
        container = client.containers.get(LEGACY_CONTAINER_NAME)
    except NotFound:
        ensure_network(
            client,
            LEGACY_NETWORK_NAME,
            {LEGACY_LABEL: "true"},
        )
        ensure_temporary_volume(
            client,
            LEGACY_TEMP_VOLUME_NAME,
            {LEGACY_LABEL: "true"},
        )
        return client.containers.run(
            **serving_container_options(
                name=LEGACY_CONTAINER_NAME,
                model_uri=LEGACY_MODEL_URI,
                host_port=LEGACY_HOST_PORT,
                network=LEGACY_NETWORK_NAME,
                temporary_volume=LEGACY_TEMP_VOLUME_NAME,
                labels={
                    LEGACY_LABEL: "true",
                    MODEL_URI_LABEL: LEGACY_MODEL_URI,
                },
            )
        )

    if (
        container.labels.get(LEGACY_LABEL) != "true"
        or container.labels.get(MODEL_URI_LABEL) != LEGACY_MODEL_URI
    ):
        raise RuntimeError(
            "The existing legacy serving container does not match the "
            "configured model."
        )
    return container


def legacy_runtime():
    return {
        "container_name": LEGACY_CONTAINER_NAME,
        "internal_endpoint_url":
            f"http://host.docker.internal:{LEGACY_HOST_PORT}",
        "legacy": True,
    }


def container_status(container, host_port: int | None = None):
    try:
        container.reload()
        state = container.attrs.get("State", {})
        health = state.get("Health", {}).get("Status")
        result = {
            "container_name": container.name,
            "container_id": container.id,
            "container_status": state.get("Status", container.status),
            "health_status": health,
            "model_uri": container.labels.get(MODEL_URI_LABEL),
        }
        if host_port is not None:
            result["internal_endpoint_url"] = (
                f"http://host.docker.internal:{host_port}"
            )
        return result
    except APIError as exc:
        logger.error("Could not inspect deployment container (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Could not inspect deployment container.",
        ) from exc


def get_owned_container(client, deployment_id: str):
    name = deployment_name(deployment_id)
    try:
        container = client.containers.get(name)
    except NotFound as exc:
        raise HTTPException(
            status_code=404,
            detail="Deployment container not found.",
        ) from exc

    if (
        container.labels.get(MANAGED_LABEL) != "true"
        or container.labels.get(DEPLOYMENT_LABEL) != str(UUID(deployment_id))
    ):
        raise HTTPException(
            status_code=409,
            detail="Container is not owned by this deployment.",
        )
    return container


def get_legacy_container(client):
    try:
        container = client.containers.get(LEGACY_CONTAINER_NAME)
    except NotFound as exc:
        raise HTTPException(
            status_code=404,
            detail="Existing serving container not found.",
        ) from exc

    labels = container.labels
    if (
        labels.get(LEGACY_LABEL) != "true"
        or labels.get(MODEL_URI_LABEL) != LEGACY_MODEL_URI
    ):
        raise HTTPException(
            status_code=409,
            detail="Legacy serving container identity could not be verified.",
        )
    return container


@app.get("/health")
def health():
    if not CONTROLLER_TOKEN or not SERVING_IMAGE or not LEGACY_MODEL_URI:
        raise HTTPException(
            status_code=503,
            detail="Deployment controller is not fully configured.",
        )
    client = docker_client()
    try:
        client.ping()
    except APIError as exc:
        logger.error("Docker Engine health check failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Container runtime is unavailable.",
        ) from exc
    return {"status": "healthy"}


@app.get(
    "/legacy",
    dependencies=[Depends(authorize)],
)
def inspect_legacy_container():
    return container_status(
        get_legacy_container(docker_client()),
        LEGACY_HOST_PORT,
    )


@app.post(
    "/legacy/{action}",
    dependencies=[Depends(authorize)],
)
def operate_legacy_container(action: str):
    if action not in {"start", "stop", "restart"}:
        raise HTTPException(status_code=404, detail="Unsupported operation.")

    container = get_legacy_container(docker_client())
    try:
        if action == "start":
            container.start()
        elif action == "stop":
            container.stop(timeout=20)
        else:
            container.restart(timeout=20)
        return container_status(container, LEGACY_HOST_PORT)
    except APIError as exc:
        logger.error("Legacy serving operation failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail=f"Could not {action} the existing serving container.",
        ) from exc


@app.post(
    "/deployments/{deployment_id}",
    dependencies=[Depends(authorize)],
)
def create_container(deployment_id: str, spec: DeploymentSpec):
    if str(UUID(deployment_id)) != str(UUID(spec.deployment_id)):
        raise HTTPException(status_code=400, detail="Deployment ID mismatch.")

    normalized_id = str(UUID(deployment_id))
    container_name = deployment_name(normalized_id)
    network_name = deployment_network_name(normalized_id)
    client = docker_client()
    try:
        try:
            existing = client.containers.get(container_name)
        except NotFound:
            existing = None

        if existing:
            if (
                existing.labels.get(MANAGED_LABEL) != "true"
                or existing.labels.get(DEPLOYMENT_LABEL) != str(UUID(deployment_id))
                or existing.labels.get(MODEL_URI_LABEL) != spec.model_uri
            ):
                raise HTTPException(
                    status_code=409,
                    detail="A conflicting container already uses this deployment name.",
                )
            status = container_status(existing)
            return {
                **status,
                "internal_endpoint_url":
                    f"http://host.docker.internal:{spec.host_port}",
            }

        ensure_network(
            client,
            network_name,
            {
                MANAGED_LABEL: "true",
                DEPLOYMENT_LABEL: normalized_id,
            },
        )
        temp_volume_name = deployment_temp_volume_name(normalized_id)
        ensure_temporary_volume(
            client,
            temp_volume_name,
            {
                MANAGED_LABEL: "true",
                DEPLOYMENT_LABEL: normalized_id,
            },
        )
        container = client.containers.run(
            **serving_container_options(
                name=container_name,
                model_uri=spec.model_uri,
                host_port=spec.host_port,
                network=network_name,
                temporary_volume=temp_volume_name,
                deployment_id=normalized_id,
                labels={
                    MANAGED_LABEL: "true",
                    DEPLOYMENT_LABEL: normalized_id,
                    MODEL_URI_LABEL: spec.model_uri,
                },
            )
        )
        return {
            **container_status(container, spec.host_port),
        }
    except HTTPException:
        raise
    except APIError as exc:
        logger.error("Could not create model-serving container (%s)", type(exc).__name__)
        detail = "Could not create deployment container."
        if re.search(r"port is already allocated|address already in use", str(exc), re.I):
            raise HTTPException(
                status_code=409,
                detail="Requested host port is already in use.",
            ) from exc
        raise HTTPException(status_code=502, detail=detail) from exc


@app.get(
    "/deployments/{deployment_id}",
    dependencies=[Depends(authorize)],
)
def inspect_container(deployment_id: str):
    client = docker_client()
    return container_status(get_owned_container(client, deployment_id))


@app.delete(
    "/deployments/{deployment_id}",
    dependencies=[Depends(authorize)],
)
def remove_container(deployment_id: str):
    client = docker_client()
    try:
        try:
            container = get_owned_container(client, deployment_id)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        else:
            container.remove(force=True)

        try:
            network = client.networks.get(
                deployment_network_name(deployment_id)
            )
        except NotFound:
            network = None
        if network is not None:
            labels = network.attrs.get("Labels", {})
            if (
                labels.get(MANAGED_LABEL) != "true"
                or labels.get(DEPLOYMENT_LABEL) != str(UUID(deployment_id))
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Network is not owned by this deployment.",
                )
            network.remove()

        try:
            volume = client.volumes.get(
                deployment_temp_volume_name(deployment_id)
            )
        except NotFound:
            volume = None
        if volume is not None:
            labels = volume.attrs.get("Labels", {})
            if (
                labels.get(MANAGED_LABEL) != "true"
                or labels.get(DEPLOYMENT_LABEL) != str(UUID(deployment_id))
                or labels.get(TEMP_VOLUME_LABEL) != "true"
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Temporary volume is not owned by this deployment.",
                )
            volume.remove()
    except HTTPException:
        raise
    except APIError as exc:
        logger.error(
            "Could not remove deployment runtime resources (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail="Could not remove incomplete deployment container.",
        ) from exc
    return {"status": "removed", "deployment_id": str(UUID(deployment_id))}


@app.post(
    "/deployments/{deployment_id}/{action}",
    dependencies=[Depends(authorize)],
)
def operate_container(deployment_id: str, action: str):
    if action not in {"start", "stop", "restart"}:
        raise HTTPException(status_code=404, detail="Unsupported operation.")

    client = docker_client()
    container = get_owned_container(client, deployment_id)
    try:
        if action == "start":
            container.start()
        elif action == "stop":
            container.stop(timeout=20)
        else:
            container.restart(timeout=20)
        return container_status(container)
    except APIError as exc:
        logger.error("Deployment container operation failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail=f"Could not {action} deployment container.",
        ) from exc
