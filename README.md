# AutoMLOps AI

AutoMLOps AI is a FastAPI application for tabular dataset profiling, model
training and comparison, approval workflows, prediction serving, and
prediction/drift monitoring. PostgreSQL stores application records, MinIO
stores datasets and MLflow artifacts, and MLflow tracks experiments and model
artifacts.

> **Current deployment limitation:** the Compose stack runs one model-serving
> process with a fixed `MODEL_URI`. Deployment API records and their
> start/stop actions do not launch or switch per-deployment containers. Health
> checks and predictions use that single serving process. Do not treat this
> setup as multi-model or production deployment orchestration.

## Architecture

```text
Client
  └── FastAPI (`api`, port 8000)
        ├── PostgreSQL (`postgres`, port 5432): datasets, analysis, training,
        │   approvals, registry metadata, deployments, prediction/drift reports
        ├── MinIO/S3 (`minio`, ports 9000 and 9001): uploaded datasets and
        │   MLflow artifacts
        ├── MLflow (`mlflow`, port 5001): tracking and model artifacts
        └── Internal model-serving API (`model-serving`, port 8001):
            loads the Compose-configured MLflow model URI
```

The model-serving port is available to other Compose services but is not
published on the host. The Compose file also publishes PostgreSQL, MinIO, and
MLflow ports on host interfaces; restrict those ports with host firewall rules
or change the bindings before using the stack on a shared or public network.

## Technology

- Python 3.12, FastAPI, Pydantic
- PostgreSQL and SQLAlchemy
- MLflow tracking and model artifacts
- MinIO/S3-compatible object storage
- pandas, NumPy, scikit-learn, XGBoost
- Docker Compose

## Prerequisites

- Docker Engine and the Docker Compose plugin
- Git
- At least one CSV or Excel tabular dataset for the upload workflow

## Configure and start

1. Copy the example environment file and replace the database and MinIO
   passwords with unique, strong secrets:

   ```sh
   cp .env.example .env
   ```

   Set `POSTGRES_PASSWORD` and `MINIO_ROOT_PASSWORD` in `.env`. For any
   non-development environment, also set a strong `API_ACCESS_TOKEN` and
   change `ENVIRONMENT` from `development`. The optional OpenAI settings are
   only needed for integrations that use them.

2. Validate Compose configuration and build/start the services:

   ```sh
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   ```

   The database and MinIO data are stored in named Docker volumes. Avoid
   `docker compose down -v`: the `-v` option removes those persistent volumes.
   Startup creates missing SQLAlchemy tables, but there are no schema
   migrations; `create_all` does not evolve an existing schema.

3. Check API readiness and database table visibility:

   ```sh
   curl --fail-with-body http://localhost:8000/health/live
   curl --fail-with-body http://localhost:8000/health/ready
   curl --fail-with-body http://localhost:8000/api/v1/system/database
   ```

   Readiness requires PostgreSQL, MinIO, MLflow, and the configured
   model-serving service to be reachable and healthy. `/api/v1/system/database`
   returns the connected database's table names.

The web console is at <http://localhost:3000>. It provides overview health cards, dataset upload/profile/target selection, training-plan and training controls, candidate review, registered-model viewing, deployment records, a JSON prediction console, prediction monitoring, and drift-history views. The frontend proxies API traffic through its own nginx service, so its browser requests do not require direct cross-origin API access.

The API is documented at <http://localhost:8000/docs> and its OpenAPI schema is
at <http://localhost:8000/openapi.json>. MLflow is at
<http://localhost:5001>. The MinIO console is at <http://localhost:9001>; use
the MinIO credentials from `.env`.

### Authentication

In `ENVIRONMENT=development`, `/api/*` routes do not require a token. Outside
development, the API requires `API_ACCESS_TOKEN` at startup and requires
`Authorization: Bearer <API_ACCESS_TOKEN>` for `/api/*` routes. This is a
single shared bearer token, not user-level authentication or authorization.
The middleware does not protect the root, health, or interactive API-document
routes; put the service behind an appropriately configured proxy/firewall for
production use. Do not commit `.env` or put real credentials in source control.

## Dataset workflow

Uploads accept `.csv`, `.xlsx`, and `.xls`. The upload response includes the
dataset ID, filename, dimensions, byte size, column names, missing-value counts,
and inferred data types. The upload route is:

```sh
curl -X POST http://localhost:8000/api/v1/datasets/upload \
  -F "file=@./data.csv"
```

Use the returned `id` for subsequent steps:

1. Profile and assess data quality:

   ```sh
   curl -X POST http://localhost:8000/api/v1/analysis/<dataset-id>
   ```

2. Review available target candidates and suggested problem types in the
   analysis response, then select a target:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/target-selection \
     -H 'Content-Type: application/json' \
     -d '{"target_column":"label","problem_type":"classification"}'
   ```

3. Inspect the generated feature and validation plan:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/training-plan
   ```

4. Start model training and comparison:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/train
   ```

   The API also provides `GET /api/v1/analysis/{dataset_id}` and
   `GET /api/v1/analysis/{dataset_id}/history`.

The workflow uses dataset columns and inferred types rather than requiring
fixed column names. Upload parsing and training currently read datasets into
memory; uploads have no configured size limit or streaming/chunked processing,
so large files may exhaust API memory.

## Training, tracking, and approval

Training candidates and their metrics are persisted and logged to MLflow.
Preprocessing is performed through scikit-learn pipelines, so transforms are
fitted as part of training/cross-validation rather than globally before the
split. Inspect training runs with
`GET /api/v1/datasets/{dataset_id}/training-runs` and candidate results with
`GET /api/v1/training-runs/{training_run_id}/candidates`.

The application has candidate-level review and a separate production-release
approval workflow:

- Review a candidate with
  `POST /api/v1/model-candidates/{candidate_id}/approval`.
- Request release approval with `POST /api/v1/model-releases/request` and a
  JSON body containing `candidate_id` and `requested_by`.
- Record the approval decision with
  `POST /api/v1/model-releases/{approval_id}/decision`. The request uses
  `decision` (`approved` or `rejected`) and `reviewed_by`; `comments` is
  optional.

The release route registers application-level model metadata only after an
approved decision. This application registry is stored in PostgreSQL; it
should not be assumed to perform MLflow Model Registry stage transitions.

## Deployment and predictions

Create a deployment record using a registered model:

```sh
curl -X POST http://localhost:8000/api/v1/deployments \
  -H 'Content-Type: application/json' \
  -d '{
    "registry_id":"<registry-id>",
    "deployment_name":"example",
    "environment":"development",
    "host_port":8001
  }'
```

Then call `POST /api/v1/deployments/{deployment_id}/health` to check the
configured serving process and mark the deployment record healthy. The
deployment start/stop endpoints update application state; they do not
orchestrate Docker containers or dynamically load the model referenced by an
arbitrary registry record. The process loads the URI configured as
`MODEL_URI` in `docker-compose.yaml`. Change that configuration deliberately
and restart only the serving service when switching the singleton model.

The prediction route accepts one or more records:

```sh
curl -X POST http://localhost:8000/api/v1/deployments/<deployment-id>/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "records":[
      {"feature_a":1.2,"feature_b":"blue"},
      {"feature_a":0.8,"feature_b":"green"}
    ]
  }'
```

Feature names and values must match the model's training schema. The response
includes predictions, request monitoring (success/failure and latency), and a
drift-monitoring result. View aggregate prediction metrics at
`GET /api/v1/deployments/{deployment_id}/monitoring`.

## Drift monitoring

Successful prediction requests with at least 30 records are compared with the
registered model's saved baseline using Population Stability Index (PSI).
Requests with fewer records are reported as `insufficient_data`; they do not
create a drift report. Drift history is available at
`GET /api/v1/deployments/{deployment_id}/drift-history`.

Classification thresholds are:

- PSI `< 0.1`: stable
- PSI `>= 0.1` and `< 0.2`: moderate drift
- PSI `>= 0.2`: significant drift

Numerical, categorical, and missing-value distributions are considered.
Drift-monitoring failures are logged and reported separately from prediction
success; they do not turn a successful prediction into a failed prediction.
The local synthetic validation command does not call the live API:

```sh
docker compose exec -w /app api python validate_drift.py
```

The script's `--api` mode sends live predictions and writes prediction
monitoring/drift history. Do not use that mode against an active deployment
unless those writes are intended.

## Tests and verification

Run the automated tests in the API container:

```sh
docker compose exec -w /app api env PYTHONPATH=/app pytest -q tests
```

To follow service logs:

```sh
docker compose logs -f api model-serving mlflow
```

## Troubleshooting

- **API is not ready:** inspect `curl http://localhost:8000/health/ready` and
  `docker compose logs api model-serving postgres minio mlflow`. Readiness
  reports dependency states and requires the serving model to load.
- **Database tables are missing:** check the startup logs and database
  connectivity, then query `/api/v1/system/database`. Startup creates missing
  tables only; it does not migrate existing ones.
- **Dataset upload fails:** check CSV/Excel format, file validity, MinIO
  health/credentials, and available memory. Only CSV, XLSX, and XLS are
  accepted.
- **MLflow artifacts are unavailable:** confirm MLflow and MinIO are running,
  the two artifact buckets were initialized, and the MLflow service has the
  MinIO credentials from `.env`.
- **Model serving is unhealthy:** check the fixed `MODEL_URI`, MLflow
  connectivity, and `docker compose logs model-serving`. The serving API is
  internal to the Compose network and has no host-published port.
- **Build/download failure:** rebuild with `docker compose up -d --build` after
  network access to the configured package registries is restored.
