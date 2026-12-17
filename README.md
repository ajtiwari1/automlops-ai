# AutoMLOps AI

AutoMLOps AI is a FastAPI application for tabular dataset profiling, model
training and comparison, approval workflows, prediction serving, and
prediction/drift monitoring. PostgreSQL stores application records, MinIO
stores datasets and MLflow artifacts, and MLflow tracks experiments and model
artifacts.

> **Runtime security:** managed deployments run under rootless Docker in a
> dedicated Lima Linux VM. The VM has no host filesystem mounts; the controller
> runs inside it with access only to that VM's rootless Docker socket. This
> prevents the controller from controlling Docker Desktop or mounting Mac
> files. A controller compromise can still control containers and files
> available to the unprivileged VM user. Serving containers use separate
> networks, read-only roots, dropped capabilities, no-new-privileges, and
> resource limits.

## Architecture

```text
Browser/client
  └── Frontend nginx (`frontend`, port 3000; same-origin `/api` proxy)
        └── FastAPI (`api`, port 8000)
        ├── PostgreSQL (`postgres`, port 5432): datasets, analysis, training,
        │   approvals, registry metadata, deployments, prediction/drift reports
        ├── MinIO/S3 (`minio`, ports 9000 and 9001): uploaded datasets and
        │   MLflow artifacts
        ├── MLflow (`mlflow`, port 5001): tracking and model artifacts
        └── Lima rootless Docker VM (no host mounts)
              ├── Deployment controller (port 19000, host-loopback only)
              │     └── rootless Docker socket inside the VM
              └── One isolated model-serving container/network per deployment
                    loads that deployment's registered MLflow model URI
```

All host-published service ports bind to `127.0.0.1`; they are not exposed to
other machines on the LAN. The frontend proxies browser API requests on the
same origin, so the API does not enable cross-origin browser access. PostgreSQL,
MinIO, and MLflow share a private data network; the frontend and API share a
separate private network; only the API has an additional egress network. The
frontend also joins a dedicated ingress network so Docker can publish its
loopback-only port without making the data network externally reachable.
PostgreSQL, MinIO, and MLflow use a separate host-access network with outbound
masquerading disabled for their loopback-only administrative ports.
Managed serving ports are forwarded from the Lima VM to loopback on the Mac.
The deployment record and model URI for port 8001 are preserved; its serving
container now runs in the rootless VM. Each additional deployment gets its own
container, network, model URI, and loopback host port (default 8002).

## Technology

- Python 3.12, FastAPI, Pydantic
- PostgreSQL and SQLAlchemy
- MLflow tracking and model artifacts
- MinIO/S3-compatible object storage
- pandas, NumPy, scikit-learn, XGBoost
- Docker Compose

## Prerequisites

- Docker Engine and the Docker Compose plugin
- Homebrew and Lima (`brew install lima`) for isolated rootless deployments
- Git
- At least one CSV or Excel tabular dataset for the upload workflow

## CI/CD

GitHub Actions runs on pull requests and pushes to any branch or version tags
(`v*`). It runs the API and deployment-controller tests, builds the frontend,
validates both Compose configurations, and builds all Docker images. Pull
requests and non-`main` branch pushes only build images; pushes to `main` and
version tags publish them to GitHub Container Registry (GHCR) after every
check passes. Published packages are named
`ghcr.io/ajtiwari1/automlops-ai-api`,
`ghcr.io/ajtiwari1/automlops-ai-model-serving`,
`ghcr.io/ajtiwari1/automlops-ai-frontend`,
`ghcr.io/ajtiwari1/automlops-ai-mlflow`, and
`ghcr.io/ajtiwari1/automlops-ai-deployment-controller`, tagged with the branch
or version and commit SHA.

The workflow uses GitHub's short-lived `GITHUB_TOKEN` to publish packages; it
does not need application secrets and does not deploy to a running
environment. GHCR package visibility and access are controlled in the
repository's GitHub package settings. The local Lima runtime can still be
started with `scripts/start-rootless-deployment-runtime.sh`.

## Configure and start

1. Copy the example environment file and configure distinct secrets. Generate
   a new value for each password and token with `openssl rand -hex 32`; do not
   reuse the same output:

   ```sh
   cp .env.example .env
   ```

   Set `POSTGRES_PASSWORD`, `MINIO_ROOT_PASSWORD`, `API_ACCESS_TOKEN`,
   `API_READONLY_TOKEN`, and `DEPLOYMENT_CONTROLLER_TOKEN` in `.env`. Set
   `MINIO_ROOT_USER` to a non-default username (the example uses `automlops`).
   All API/controller tokens must be distinct and at least 32 characters; the
   database password must be at least 16 characters, and the MinIO password at
   least 24. Startup rejects missing, placeholder, weak, or reused secrets.
   The optional OpenAI settings are only needed for integrations that use them.

2. Start the Docker Desktop data services, initialize storage, and then start
   the MLflow service:

   ```sh
   docker compose config --quiet
   docker compose up -d --build postgres minio
   docker compose run --rm minio-init
   docker compose up -d --build mlflow
   ```

   The database and MinIO data are stored in named Docker volumes. Avoid
   `docker compose down -v`: the `-v` option removes those persistent volumes.
   Startup creates missing SQLAlchemy tables, but there are no schema
   migrations; `create_all` does not evolve an existing schema.

3. Start the rootless deployment VM and its controller, then start the API and
   frontend:

   ```sh
   ./scripts/start-rootless-deployment-runtime.sh
   docker compose up -d --build api frontend
   docker compose ps
   docker --context lima-automlops-deployments ps
   ```

4. Check API readiness and database table visibility:

   ```sh
   curl --fail-with-body http://localhost:8000/health/live
   curl --fail-with-body http://localhost:8000/health/ready \
     -H "Authorization: Bearer <API_ACCESS_TOKEN>"
   curl --fail-with-body http://localhost:8000/api/v1/system/database \
     -H "Authorization: Bearer <API_ACCESS_TOKEN>"
   ```

   Readiness requires PostgreSQL, MinIO, MLflow, the rootless controller, and
   the port-8001 model service to be reachable and healthy.
   `/api/v1/system/database` returns the connected database's table names.
   Replace `<API_ACCESS_TOKEN>` with the admin token from `.env`.

The web console is at <http://localhost:3000>. It provides overview health cards, dataset upload/profile/target selection, training-plan and training controls, candidate review, registered-model viewing, deployment records, a JSON prediction console, prediction monitoring, and drift-history views. The frontend proxies API traffic through its own nginx service, so its browser requests do not require direct cross-origin API access.

The API documentation and OpenAPI schema are available at
<http://localhost:8000/docs> and <http://localhost:8000/openapi.json>; enter a
bearer token using Swagger UI's **Authorize** control. MLflow is at
<http://localhost:5001>. The MinIO console is at <http://localhost:9001>; use
the MinIO credentials from `.env`.

### Authentication

Every environment requires strong, distinct API and controller tokens at
startup. All `/api/*` routes, `/health/ready`, and API documentation routes
require bearer authentication; `/health/live` remains public and exposes only
liveness. `API_ACCESS_TOKEN` has admin access. `API_READONLY_TOKEN` may call
GET/HEAD routes only; attempts to write return 403. These are shared
role-specific tokens, not individual user accounts. The frontend uses the
admin token and keeps it in browser `sessionStorage`. Do not commit `.env`;
terminate remote traffic at a TLS reverse proxy with suitable access controls.
Use `Authorization: Bearer <API_ACCESS_TOKEN>` for admin requests or
`Authorization: Bearer <API_READONLY_TOKEN>` for read-only requests.

## UI walkthrough: dataset to production

Follow these steps in order to upload a dataset, train and review a model,
approve its production release, deploy it, and verify predictions. The console
is at <http://localhost:3000>. Start the application first using
[Configure and start](#configure-and-start).

### 1. Connect the console

1. Open the console and choose **Settings** at the bottom of the left sidebar.
2. Paste the `API_ACCESS_TOKEN` value from your local `.env` file into
   **Admin API bearer token** and choose **Save settings**. The browser keeps
   this credential in session storage for the current browser session.
3. Return to **Overview**. Confirm that platform status becomes **Operational**
   and that dependency health shows connected services. If the console reports
   `401 Unauthorized`, check the token and save it again.

Do not paste a token into screenshots, chat, or a shared browser profile.

### 2. Upload and profile a dataset

1. Choose **Datasets** in the sidebar.
2. Under **Upload dataset**, choose a `.csv`, `.xlsx`, or `.xls` file, then
   choose **Upload dataset**. The current upload limit is 100 MiB.
3. Select the uploaded dataset in the **Datasets** list. Confirm its row and
   column counts and file size look right.
4. In **Dataset workflow**, choose **Run analysis**. Review the reported row
   count, duplicate rows, missing values, inferred types, and target candidates.
5. Choose the column you want the model to predict under **Target column**.
   Choose **Classification** when the target is a category/label, or
   **Regression** when it is a numeric quantity. Choose **Select target**.

The target column is the answer the model learns to predict; do not use an
identifier or information that would not be available at prediction time.
Resolve data-quality or target-selection problems before moving on.

### 3. Generate a plan and train

1. Choose **Training** in the sidebar.
2. Select the dataset used in the previous step.
3. Configure the feature-selection mode and thresholds, then choose
   **Analyze features**. Review selected/excluded columns, exclusion reasons,
   warnings, the target, algorithms, and cross-validation folds. In
   **approval based** mode, explicitly approve the selected feature list before
   training; in **manual** mode, choose the features yourself.
4. Choose **Start training**. Training runs in the background; the Training
   screen shows queued/running status and displays a completion or failure
   message when the WebSocket receives the final update. The training worker
   runs in a separate container so model memory use does not consume the API
   container's memory limit.
5. Select the completed row in **Training runs** to load its candidates.
   Compare each candidate's algorithm, rank, cross-validation metric and score,
   and approval status. Prefer the candidate that meets your evaluation
   requirements, not automatically the one with the highest score.

### 4. Review the candidate

In the **Candidates** panel, choose **Approve** for the candidate you have
reviewed, or **Reject** if it is not suitable. The console approval is a
candidate review; it does not by itself register a model for deployment.
Approve only a candidate whose validation results and intended use have been
reviewed.

### 5. Request and decide production release

The current console does not yet have screens for requesting or deciding a
production release. Use **API docs** in the console header (or
<http://localhost:8000/docs>) for this part. In Swagger UI, choose **Authorize**
and enter the same admin API token.

1. Find the candidate ID for the approved candidate. Use
   `GET /api/v1/datasets/{dataset_id}/training-runs` to get its training-run ID,
   then `GET /api/v1/training-runs/{training_run_id}/candidates` to find the
   candidate ID. Match it using the algorithm and metrics reviewed in the
   console.
2. Execute `POST /api/v1/model-releases/request` with a body like:

   ```json
   {
     "candidate_id": "<approved-candidate-id>",
     "requested_by": "your-name",
     "comments": "Reviewed validation results for production release"
   }
   ```

3. Copy the `approval_id` from the response. A release reviewer then executes
   `POST /api/v1/model-releases/{approval_id}/decision` with:

   ```json
   {
     "decision": "approved",
     "reviewed_by": "reviewer-name",
     "comments": "Approved for production"
   }
   ```

   Use `"rejected"` instead of `"approved"` to reject the release. Approval
   registers the model; rejection does not. Do not proceed to deployment unless
   the response confirms an approved decision and registered model.

The API currently authenticates with shared role tokens rather than separate
user accounts, so `requested_by` and `reviewed_by` are recorded labels, not
independently verified identities. Use your organization's required review
controls before approving a production release.

### 6. Deploy first to development, then production

1. Return to the console and choose **Registry**. Refresh and confirm that the
   approved model appears with stage **registered**. If it is missing, verify
   the release decision above succeeded.
2. Choose **Deployments**. Under **Create deployment**, select the registered
   model, enter a descriptive deployment name, set environment to
   **development**, and use an available port such as `8002`. Choose
   **Create deployment**.
3. In the deployment list, use **Status** and **Health**. Continue only when
   the deployment is healthy. For the development deployment, use **Predict**
   to validate representative input and output.
4. After validation, create a second deployment from the same registered model
   with environment **production** and a different unused port, such as
   `8003`. Port `8001` is reserved for the existing deployment. Each deployment
   needs a unique available host port.
5. Use **Status** and **Health** on the production deployment and verify it is
   healthy before routing production traffic to it.

The UI's **production** environment is a deployment label and lifecycle
selection; it does not publish the service to the internet. Host service ports
are bound to loopback. For external production traffic, configure an
appropriately authenticated TLS reverse proxy and operational access controls.
Keep the development deployment until production verification is complete, then
stop it from the **Deployments** page if it is no longer needed.

### 7. Run a prediction in the console

1. Choose **Predict**. Select the healthy production deployment.
2. Enter a non-empty JSON array of records. Use the exact feature names and
   value types used by the selected model, and **omit the target column**.
   For example, replace these sample fields with the actual features from your
   dataset:

   ```json
   [
     {"feature_a": 1.2, "feature_b": "blue"},
     {"feature_a": 0.8, "feature_b": "green"}
   ]
   ```

3. Submit the prediction and inspect the response. One object is a single-record
   request; multiple objects form a batch. If prediction fails, check the
   selected deployment's health and confirm every record has the expected
   feature names and compatible types.

### 8. Check monitoring and drift

1. Choose **Monitoring** and select the production deployment.
2. Review request count, success rate, and prediction metrics. Prediction
   requests update these metrics.
3. Drift detection requires at least 30 production records in a batch. Send
   enough representative production-like records before expecting a drift
   report; a smaller batch is insufficient and should not be interpreted as
   proof that the data is stable.
4. Review drift history after an eligible batch. Investigate feature-level and
   dataset-level drift before deciding whether to keep the model in service,
   retrain, or roll back.

### Before calling the model production-ready

- Confirm the dataset and target are appropriate and training completed.
- Record the candidate review and separate production release decision.
- Confirm the production deployment is healthy and predictions use the intended
  model and feature schema.
- Confirm monitoring is receiving production traffic and investigate drift
  reports.
- Keep secrets private and arrange TLS, access controls, backups, and an
  operational rollback plan before exposing traffic outside localhost.

## Dataset workflow

Uploads accept `.csv`, `.xlsx`, and `.xls`, with a 100 MiB file limit enforced
by the API. nginx caps the full multipart request at 101 MiB to allow its
encoding overhead. The upload response includes the
dataset ID, filename, dimensions, byte size, column names, missing-value counts,
and inferred data types. The upload route is:

```sh
curl -X POST http://localhost:8000/api/v1/datasets/upload \
  -H 'Authorization: Bearer <API_ACCESS_TOKEN>' \
  -F "file=@./data.csv"
```

Use the returned `id` for subsequent steps:

1. Profile and assess data quality:

   ```sh
   curl -X POST http://localhost:8000/api/v1/analysis/<dataset-id> \
     -H 'Authorization: Bearer <API_ACCESS_TOKEN>'
   ```

2. Review available target candidates and suggested problem types in the
   analysis response, then select a target:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/target-selection \
     -H 'Authorization: Bearer <API_ACCESS_TOKEN>' \
     -H 'Content-Type: application/json' \
     -d '{"target_column":"label","problem_type":"classification"}'
   ```

3. Inspect the generated feature and validation plan:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/training-plan \
     -H 'Authorization: Bearer <API_ACCESS_TOKEN>'
   ```

4. Start model training and comparison:

   ```sh
   curl -X POST http://localhost:8000/api/v1/datasets/<dataset-id>/training-jobs \
     -H 'Authorization: Bearer <API_ACCESS_TOKEN>'
   ```

   The response contains a `job_id` and `websocket_path`. The console uses the
   WebSocket for live status and falls back to `GET
   /api/v1/training-jobs/{job_id}` if the connection drops. WebSocket clients
   must offer `automlops.v1` and `token.<API_ACCESS_TOKEN>` as subprotocols;
   the credential is not placed in the URL. The existing synchronous
   `POST /api/v1/datasets/{dataset_id}/train` endpoint remains available for
   compatibility.
   Training job state is stored in PostgreSQL. The worker has a separate
   memory limit configured with `TRAINING_WORKER_MEMORY_LIMIT` (default `3g`)
   and a CPU limit configured with `TRAINING_WORKER_CPU_LIMIT` (default
   `2.0`). If a worker restarts during training, the interrupted job is marked
   failed and can be restarted from the console. Categorical features use
   sparse one-hot encoding for compatible candidates. A
   `HistGradientBoosting` candidate is skipped when its estimated dense training
   matrix exceeds 512 MiB; other candidates continue normally.
   For datasets with at least 100,000 training rows, cross-validation uses
   three folds and Random Forest candidates use 50 trees to keep training
   practical. Logs report each fold's start, completion time, and score.
   To follow step-by-step worker progress, run
   `docker compose logs -f --tail=100 training_worker`.

   The API also provides `GET /api/v1/analysis/{dataset_id}` and
   `GET /api/v1/analysis/{dataset_id}/history`.

The workflow uses dataset columns and inferred types rather than requiring
fixed column names. Upload parsing and training read datasets into memory, so
the 100 MiB upload cap does not guarantee low peak memory use when parsing wide
or compressed files.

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

### Automatic feature selection

The training planner analyzes feature values rather than excluding columns
solely by name. It reports constant, duplicate, near-zero-variance,
high-missingness, likely identifier, unusable, and exact target-copy features.
Identifier candidates require both high uniqueness and structural evidence;
high-cardinality categorical features are retained with a warning. Strong
numeric correlations are reported but do not automatically remove either
feature. The target column remains separate from the feature matrix.

Selection modes are:

- `automatic`: apply rule-based exclusions before training.
- `approval_based`: review the recommendations, select features, and confirm
  the list before training.
- `manual`: explicitly choose included features; constant, duplicate,
  unusable, and exact target-leaking columns cannot be selected.

The missing-value and correlation thresholds, rule toggles, and optional
held-out permutation importance are configurable in **Training**. Date
features are converted to UTC epoch values; booleans and categoricals are
imputed and encoded within the training pipeline. Preprocessing remains fitted
inside each cross-validation fold. Permutation importance is computed only
when enabled and is reported for review; low importance alone never removes a
feature.

Each training report stores the feature-selection configuration, final
selected/excluded feature lists, reasons, warnings, and any importance scores.
The same information is logged to MLflow as a
`feature_selection/feature_selection_report.json` artifact. The original
uploaded dataset is not modified. Identifier detection and target-leakage
detection are conservative heuristics; review the report before approving a
feature list.

## Deployment and predictions

Create a deployment using a registered model. The API asks the private
deployment controller to create an isolated serving container that loads the
model URI from that registry record. Container name, ID, and internal endpoint
are recorded in the existing deployment `configuration` JSON; no database
schema migration is required.

```sh
curl -X POST http://localhost:8000/api/v1/deployments \
  -H 'Authorization: Bearer <API_ACCESS_TOKEN>' \
  -H 'Content-Type: application/json' \
  -d '{
    "registry_id":"<registry-id>",
    "deployment_name":"example",
    "environment":"development",
    "host_port":8002
  }'
```

The existing deployment record and model URI on port 8001 are preserved. Its
serving process is managed in the Lima rootless runtime. Port 8001 is reserved
for it; use a unique, available host port for each additional deployment.
Ports are checked against active deployment records and Docker's port binding
when the container starts. A Docker bind conflict marks the new record failed
and returns an error.

Use the per-deployment lifecycle operations:

- `POST /api/v1/deployments/{deployment_id}/health` checks that deployment's
  private serving endpoint and confirms its deployment identity.
- `GET /api/v1/deployments/{deployment_id}/status` reconciles container and
  application status.
- `POST /api/v1/deployments/{deployment_id}/start`
- `POST /api/v1/deployments/{deployment_id}/stop`
- `POST /api/v1/deployments/{deployment_id}/restart`

Predictions are routed to the endpoint stored for that exact deployment.
Managed containers run in separate rootless Docker networks and use the fixed
serving image, configured MLflow tracking URI, a restart policy, read-only
filesystem, dropped capabilities, no-new-privileges, and resource caps of
1 CPU and 2 GiB memory (`DEPLOYMENT_CPU_LIMIT` and `DEPLOYMENT_MEMORY_LIMIT`
can be adjusted). Model loading uses a deployment-specific Docker volume for
temporary files, so MLflow can stage large
model artifacts without consuming the serving container's memory limit. The
temporary volume is removed with its deployment.

For an existing installation, configure `API_READONLY_TOKEN` before applying
the update. The Compose data/network changes recreate app containers but do not
delete the named PostgreSQL or MinIO volumes. Use the same startup sequence in
[Configure and start](#configure-and-start). The rootless-runtime script
builds and transfers the serving/controller images, starts the controller,
and verifies the legacy deployment's health. It never removes the prior
Docker Desktop port-8001 container; after the rootless service is healthy, keep
that old container stopped for rollback rather than deleting it:

```sh
docker --context desktop-linux stop \
  automlops-model-serving automlops-deployment-controller \
  automlops-docker-socket-proxy
```

The old container is stopped only after the rootless port-8001 health check
passes. No database rows, MLflow runs/models, or named volumes are removed.
Do not run `docker compose down -v`.

The prediction route accepts one or more records:

```sh
curl -X POST http://localhost:8000/api/v1/deployments/<deployment-id>/predict \
  -H 'Authorization: Bearer <API_ACCESS_TOKEN>' \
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

For batch files, upload a CSV to the CSV prediction endpoint. It returns a
downloadable CSV containing the original rows and a `prediction` column:

```sh
curl -X POST \
  http://localhost:8000/api/v1/deployments/<deployment-id>/predict/csv \
  -H 'Authorization: ******' \
  -F 'file=@records.csv' \
  -o predictions.csv
```

The CSV must contain the model's feature columns, and the endpoint rejects
files that already have a `prediction` column rather than overwriting data.
Prediction CSV uploads are limited to 100 MiB.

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
docker compose logs -f api mlflow
docker --context lima-automlops-deployments logs -f \
  automlops-rootless-deployment-controller
docker --context lima-automlops-deployments logs -f automlops-model-serving
```

## Troubleshooting

- **API is not ready:** inspect `/health/ready` with the admin bearer token.
  Check `docker compose logs api postgres minio mlflow` and the rootless
  controller/model logs above. Readiness reports dependency states and requires
  the serving model to load.
- **Database tables are missing:** check the startup logs and database
  connectivity, then query `/api/v1/system/database`. Startup creates missing
  tables only; it does not migrate existing ones.
- **Dataset upload fails:** check CSV/Excel format, file validity, MinIO
  health/credentials, and available memory. Only CSV, XLSX, and XLS are
  accepted.
- **MLflow artifacts are unavailable:** confirm MLflow and MinIO are running,
  the two artifact buckets were initialized, and the MLflow service has the
  MinIO credentials from `.env`.
- **Model serving is unhealthy:** check the deployment's registry model URI,
  MLflow connectivity, and that container's logs in the Lima Docker context.
  Serving ports are forwarded to host loopback only.
- **API returns 401:** enter the `API_ACCESS_TOKEN` admin token in the console
  Settings page, or include it as a bearer token in the request header.
- **Read-only API returns 403:** use the admin token for a write operation;
  `API_READONLY_TOKEN` is restricted to GET and HEAD requests.
- **Build/download failure:** after package-registry access is restored, rebuild
  only the affected service. Run the rootless runtime script to rebuild and
  transfer the isolated controller and serving images.
- **Startup rejects secrets:** configure separate random values for all API,
  controller, database, and storage credentials in `.env`; placeholders and
  defaults are rejected. Never paste secrets into support logs.
- **Large dataset upload fails:** the maximum accepted file size is 100 MiB;
  larger uploads receive HTTP 413.
