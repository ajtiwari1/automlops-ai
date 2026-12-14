# Post-Drift Monitoring Action Plan

## Purpose

Use this plan when a prediction batch produces a drift report. Drift is a
signal that the production feature distribution differs from the training
baseline; it does not, by itself, prove that model quality has declined.
Investigate the data and model performance before retraining, changing traffic,
or stopping a deployment.

## What this project measures

- Drift is calculated with Population Stability Index (PSI) against the
  registered model's saved training baseline.
- After a prediction succeeds, the app automatically runs drift detection if
  that request's batch contains **30 or more records**. Each request is checked
  independently; records from separate smaller requests are not combined.
- Batches below 30 records still produce predictions but do not run drift
  detection or create a drift report.
- `stable`: average PSI is below `0.1`.
- `moderate_drift`: average PSI is at least `0.1` and below `0.2`.
- `significant_drift`: average PSI is at least `0.2`, or a feature is missing.
- Reports include per-feature PSI/status, the names of drifted features, and
  the production row count. The current Monitoring screen shows the summary;
  use the drift-history API response to inspect feature-level details.
- Monitoring failures and batches below the minimum size are not evidence of
  stable data. They do not create a completed drift report.

Endpoint:

```text
GET /api/v1/deployments/{deployment_id}/drift-history
```

Authorize with the admin API token. The endpoint returns recent reports,
including `feature_results`, `drifted_features`, `average_psi`, and
`production_rows`.

## Response workflow

### 1. Confirm the report is usable

1. In **Monitoring**, select the correct production deployment and note the
   latest report time, status, average PSI, and batch size.
2. Confirm that at least 30 records were included and the report status is
   completed. Drift detection runs automatically after a successful prediction
   request with 30 or more records. If it says `insufficient_data`, wait for or
   send a larger representative batch in a single request. Do not interpret
   that as "no drift."
3. If monitoring failed or has no report, check deployment health, model
   serving, logs, and the saved baseline before making a model decision.
4. Record the deployment ID, model/version, report ID, time window, batch size,
   summary status, and PSI.

### 2. Check data and feature-level causes

For moderate or significant drift, inspect `feature_results` and identify
which inputs moved. Check:

- Input schema, feature names, data types, units, and preprocessing changes.
- Missing values, unexpected categories, invalid ranges, duplicates, and
  upstream data-source or collection changes.
- Whether the batch represents a temporary event, a seasonal shift, or the
  normal population the service is intended to handle.
- Whether the target column was accidentally sent as a feature, or an expected
  model feature is missing.
- Whether the comparison batch is representative and large enough for a
  meaningful assessment.

Fix data pipeline or schema defects at their source. Do not modify model
features or production inputs merely to force a lower PSI.

### 3. Check actual model outcomes

PSI measures input-distribution change, not prediction correctness. When
ground-truth outcomes become available, compare current model results with the
training/validation baseline using the metrics appropriate to the task. Review
performance by relevant cohorts and check for unequal error rates or harmful
impacts. Follow applicable privacy, fairness, and human-review requirements.

Do not treat a stable PSI as proof of good model performance, and do not treat
high PSI alone as proof that the model is failing.

### 4. Choose an action

| Report/result | Recommended response |
|---|---|
| Stable (`PSI < 0.1`) | Keep serving. Continue routine monitoring and performance checks. |
| Moderate (`0.1 <= PSI < 0.2`) | Investigate affected features and data quality. Compare the next representative batch and outcome metrics. Keep serving if inputs are valid and performance remains acceptable; set a review date. |
| Significant (`PSI >= 0.2`) or missing feature | Escalate to the model/data owner. Verify schema and upstream data immediately, validate predictions and ground-truth performance, and consider limiting or pausing affected use cases if impact is unacceptable. Decide whether to retrain or roll back based on evidence. |
| Insufficient batch or monitoring failed | Make no drift conclusion. Restore monitoring or gather an eligible batch, then reassess. |

Any pause, rollback, or traffic change should be approved by the production
owner and follow the team's incident process.

### 5. Retrain only when justified

If investigation confirms a sustained, legitimate population change or
declining outcome quality:

1. Assemble recent, representative data with verified labels. Keep the
   prediction target out of features and remove identifiers that should not be
   model inputs.
2. Validate schema, label quality, missingness, class balance, and the time
   window. Prevent future information or target leakage from entering features.
3. Upload the dataset, analyze it, choose the correct target, generate a
   training plan, and train candidate models.
4. Compare candidates with the current production model on a suitable,
   time-aware holdout and relevant cohorts. Review quality, calibration where
   applicable, operational constraints, and fairness requirements.
5. Approve a candidate only after review. Request and approve the separate
   production release so the model appears in **Registry**.
6. Deploy the new registered version to development, test representative
   predictions and health, then prepare a separate production deployment.
7. Keep the existing deployment and its records available until the new
   version is verified and the traffic cutover is confirmed.

## Future plan: automated retraining

Automated retraining is a proposed workflow, not a feature currently provided
by this application. Training, candidate review, production release approval,
and deployment are currently separate UI-driven steps. Drift detection does
not start training automatically.

### Goals and safety boundaries

- Automate repeatable data checks, candidate training, and evaluation.
- Treat drift as a review signal, not sufficient evidence on its own to train
  or replace a model. Prefer verified, recent labels and measured outcome
  quality.
- Never overwrite or remove the incumbent production model during training.
- Keep candidate approval and production release as explicit review gates.
  Do not automatically route production traffic until a separately approved
  rollout and rollback mechanism exists.
- Make every run traceable to its trigger, source data window, code/config
  version, evaluation results, and reviewer decisions.

### Proposed workflow

1. **Trigger and deduplicate:** create a retraining evaluation job when an
   owner-approved policy is met, such as sustained significant drift across
   multiple eligible reports, verified outcome-quality degradation, or a
   scheduled review. A single PSI report should not trigger a production
   replacement. Apply a cooldown and allow only one active job per model.
2. **Check eligibility:** verify the deployment and baseline identity, data
   freshness, sufficient labeled rows, schema compatibility, label quality,
   missingness, class balance, and an approved time window. Stop with a visible
   reason when checks fail. Do not combine prediction batches to meet the
   current 30-row drift-report minimum; training data eligibility should have
   its own validated minimum.
3. **Build a reproducible dataset:** snapshot the exact source records and
   labels, exclude target leakage and inappropriate identifiers, and record
   lineage. Restrict access and retention to the minimum required data.
4. **Train an isolated candidate:** use the existing training-plan and
   candidate-training flow without changing the registered or deployed
   incumbent. Record the run and its configuration.
5. **Evaluate against the incumbent:** use a time-aware holdout and compare
   task-appropriate quality metrics, relevant cohorts, calibration where
   applicable, and operational constraints. Fail closed if data, metrics, or
   required fairness checks are missing or outside owner-approved guardrails.
6. **Request review:** present the trigger, data window, run, comparisons,
   guardrail results, and rollback plan to authorized reviewers. A passing run
   can request a release; it must not self-approve or silently enter
   production.
7. **Deploy and verify:** after release approval, deploy to a non-production
   environment and run schema, health, and representative prediction checks.
   Production rollout requires an explicitly approved traffic mechanism,
   staged rollout criteria, monitoring, and a tested rollback path.
8. **Close the run:** retain a decision record for success, rejection,
   cancellation, or failure. Alert the owner on failures and avoid retry loops;
   retries must be bounded and safe to repeat.

### Rollout phases

1. **Observe-only:** generate eligibility decisions and reports without
   starting training. Validate trigger quality and alert volume.
2. **Automated candidate training:** enable training only after eligibility
   checks pass; keep release and deployment approvals manual.
3. **Approved staged release:** add controlled non-production and canary
   verification only after traffic routing, guardrails, and rollback are
   implemented and tested.

### Minimum acceptance criteria

- Each job is idempotent and has a unique run ID, trigger, data snapshot,
  model/version, status, timestamps, logs, and terminal reason.
- Invalid, unlabeled, stale, undersized, or schema-incompatible data cannot
  produce a release-ready candidate.
- Candidate comparison uses the same documented evaluation protocol and
  owner-approved thresholds; failures never appear as successes.
- Permissions, reviewer identity, audit history, alerts, cancellation, and
  bounded retries are tested.
- Production traffic is unchanged unless the authorized release and rollout
  gates pass; rollback can restore the prior known-good version.

## Rollback and traffic safety

This application manages deployment containers, but the **production**
environment label does not route external traffic. The UI can create, start,
stop, restart, and health-check deployments; it does not provide an automatic
traffic switch or PSI-triggered rollback.

Before production use, document the actual traffic-routing mechanism and who
can change it. To roll back, first confirm the previous registered model and
deployment are healthy, switch traffic back using the configured router/client,
verify predictions and monitoring, and only then stop the affected deployment
if appropriate. Do not stop a deployment as a substitute for switching
traffic.

## Decision record

Record one entry for each reviewed drift event:

```text
Date/time:
Deployment name and ID:
Model name and version:
Drift report ID:
Batch time window and row count:
Status and average PSI:
Drifted features and feature-level findings:
Data/schema checks:
Ground-truth performance checks:
Decision (continue / investigate / retrain / limit use / rollback):
Rationale and evidence:
Owner and approver:
Follow-up action and due date:
Outcome at follow-up:
```

## Completion criteria

Close the event only when the cause and impact have been reviewed, the chosen
action and owner are recorded, any approved model or traffic change has been
verified, and a follow-up monitoring date is set. If evidence is insufficient,
keep the event open rather than marking it stable.
