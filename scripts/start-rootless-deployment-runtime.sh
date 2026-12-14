#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTANCE_NAME="automlops-deployments"
ROOTLESS_CONTEXT="lima-${INSTANCE_NAME}"
DOCKER_DESKTOP_CONTEXT="${DOCKER_DESKTOP_CONTEXT:-desktop-linux}"
VM_DIR="${HOME}/.lima/${INSTANCE_NAME}"

if ! command -v limactl >/dev/null 2>&1; then
    printf 'Lima is required. Install it with: brew install lima\n' >&2
    exit 1
fi

if ! limactl list --format '{{.Name}}' | grep -Fxq "${INSTANCE_NAME}"; then
    limactl --tty=false start \
        --name="${INSTANCE_NAME}" \
        --vm-type=vz \
        --cpus=4 \
        --memory=6 \
        --disk=60 \
        --mount-none \
        template:docker
else
    VM_MEMORY="$(limactl list --format '{{.Name}} {{.Memory}}' | awk -v name="${INSTANCE_NAME}" '$1 == name {print $2}')"
    if [ "${VM_MEMORY}" != "6442450944" ]; then
        limactl stop "${INSTANCE_NAME}"
        limactl edit --memory=6 "${INSTANCE_NAME}"
    fi
    limactl --tty=false start "${INSTANCE_NAME}"
fi

if lsof -nP -iTCP:8001 -sTCP:LISTEN >/dev/null 2>&1 \
    && ! curl --connect-timeout 2 --max-time 3 -fsS \
        http://127.0.0.1:8001/health | grep -Fq '"model_loaded":true'; then
    printf 'Host port 8001 is occupied by a different service; refusing to continue.\n' >&2
    exit 1
fi

if ! docker context inspect "${ROOTLESS_CONTEXT}" >/dev/null 2>&1; then
    docker context create "${ROOTLESS_CONTEXT}" \
        --docker "host=unix://${VM_DIR}/sock/docker.sock"
fi

GUEST_UID="$(limactl shell "${INSTANCE_NAME}" id -u)"
export LIMA_GUEST_UID="${GUEST_UID}"

docker --context "${DOCKER_DESKTOP_CONTEXT}" build \
    --tag automlops-ai-model-serving:latest \
    --file "${ROOT_DIR}/app/Dockerfile" \
    "${ROOT_DIR}/app"
docker --context "${DOCKER_DESKTOP_CONTEXT}" build \
    --tag automlops-ai-deployment-controller:latest \
    --file "${ROOT_DIR}/deployment_controller/Dockerfile" \
    "${ROOT_DIR}/deployment_controller"

docker --context "${DOCKER_DESKTOP_CONTEXT}" image save \
    automlops-ai-model-serving:latest \
    automlops-ai-deployment-controller:latest \
    | docker --context "${ROOTLESS_CONTEXT}" image load

docker --context "${ROOTLESS_CONTEXT}" compose \
    --project-name automlops-rootless \
    --env-file "${ROOT_DIR}/.env" \
    --file "${ROOT_DIR}/deployment_controller/compose.yaml" \
    up -d

ready=false
for attempt in $(seq 1 60); do
    if curl --connect-timeout 2 --max-time 3 -fsS -o /dev/null \
        http://127.0.0.1:19000/health \
        && curl --connect-timeout 2 --max-time 3 -fsS -o /dev/null \
            http://127.0.0.1:8001/health; then
        ready=true
        break
    fi
    sleep 2
done

if [ "${ready}" != "true" ]; then
    printf 'Rootless controller or legacy model serving is unhealthy.\n' >&2
    exit 1
fi

printf 'Rootless deployment runtime is running in Lima instance %s.\n' \
    "${INSTANCE_NAME}"
