import logging

import requests
from fastapi import HTTPException

from config import settings
from models import Deployment


logger = logging.getLogger(__name__)


def _controller_request(method: str, path: str, **kwargs):
    headers = kwargs.pop("headers", {})
    headers["Authorization"] = (
        f"Bearer {settings.deployment_controller_token}"
    )
    try:
        response = requests.request(
            method,
            f"{settings.deployment_controller_url.rstrip('/')}{path}",
            headers=headers,
            timeout=30,
            **kwargs,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response else 502
        try:
            detail = exc.response.json().get("detail")
        except (AttributeError, ValueError):
            detail = None
        if status_code == 409:
            raise ValueError(detail or "Deployment runtime conflict.") from exc
        if status_code == 404:
            raise HTTPException(
                status_code=404,
                detail=detail or "Deployment runtime was not found.",
            ) from exc
        logger.error(
            "Deployment controller rejected a runtime request (%s)",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=502,
            detail=detail or "Deployment runtime operation failed.",
        ) from exc
    except requests.RequestException as exc:
        logger.error("Deployment controller is unavailable (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Deployment controller is unavailable.",
        ) from exc

    try:
        return response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Deployment controller returned an invalid response.",
        ) from exc


def is_legacy_deployment(deployment: Deployment) -> bool:
    runtime = (deployment.configuration or {}).get("runtime")
    return bool(
        not runtime
        and getattr(deployment, "host_port", None) == settings.legacy_host_port
        and settings.legacy_model_uri
        and (deployment.configuration or {}).get("model_uri")
        == settings.legacy_model_uri
    )


def deployment_endpoint(deployment: Deployment) -> str:
    runtime = (deployment.configuration or {}).get("runtime") or {}
    endpoint = runtime.get("internal_endpoint_url")
    if endpoint:
        return endpoint.rstrip("/")
    if is_legacy_deployment(deployment):
        return settings.model_serving_url.rstrip("/")
    raise ValueError("Deployment runtime is not configured.")


def create_deployment_runtime(deployment: Deployment):
    model_uri = (deployment.configuration or {}).get("model_uri")
    if not model_uri:
        raise ValueError("Deployment model URI is missing.")
    return _controller_request(
        "POST",
        f"/deployments/{deployment.id}",
        json={
            "deployment_id": deployment.id,
            "model_uri": model_uri,
            "host_port": deployment.host_port,
        },
    )


def inspect_deployment_runtime(deployment: Deployment):
    if is_legacy_deployment(deployment):
        return _controller_request("GET", "/legacy")
    return _controller_request("GET", f"/deployments/{deployment.id}")


def operate_deployment_runtime(deployment: Deployment, action: str):
    if action not in {"start", "stop", "restart"}:
        raise ValueError("Unsupported deployment runtime operation.")
    if is_legacy_deployment(deployment):
        return _controller_request("POST", f"/legacy/{action}")
    return _controller_request(
        "POST",
        f"/deployments/{deployment.id}/{action}",
    )


def remove_deployment_runtime(deployment: Deployment):
    if is_legacy_deployment(deployment):
        return None
    return _controller_request(
        "DELETE",
        f"/deployments/{deployment.id}",
    )
