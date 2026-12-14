# LLM Agent Introduction Plan

## Purpose

Introduce an LLM-powered assistant to help users understand dataset analysis,
training results, model releases, predictions, and drift reports in the
AutoMLOps application. The agent should explain evidence and recommend next
steps; it must not become an autonomous production operator.

The current application has deterministic data-analysis, training-plan, and
release workflow components. An LLM-backed runtime is not currently part of
the application. Treat this document as a proposed implementation plan, not a
description of existing functionality.

## Initial scope

### Include in the first release

- Explain an existing drift report using its recorded PSI summary and
  feature-level results.
- Summarize training candidates and compare their recorded evaluation
  metrics.
- Guide users through the existing dataset, target selection, training,
  candidate review, release approval, and deployment workflow.
- Answer questions using authorized application data and approved project
  documentation.
- Cite the data fields, report IDs, model versions, or documentation sections
  used for each recommendation.
- Say when evidence is unavailable or inconclusive and direct the user to a
  human reviewer.

### Exclude from the first release

- Automatically starting training or approving candidates/releases.
- Creating, starting, stopping, or modifying deployments.
- Changing traffic, selecting a production champion, or rolling back a model.
- Inventing or filling in missing metrics, labels, feature values, or
  monitoring results.
- General-purpose access to the database, filesystem, shell, or arbitrary
  network tools.

## User experience

1. Add an **AI assistant** panel to the application with clear disclosure that
   responses are generated and may be incorrect.
2. Provide contextual entry points from **Monitoring**, **Training**, and
   **Registry** so the user can ask about the currently selected report, run,
   or model.
3. Show a short summary, evidence citations, and recommended next actions.
   Link each citation to the relevant report, training run, candidate, or
   documentation where possible.
4. Let the user correct the context or ask a follow-up question. Do not treat
   conversational agreement as approval for a model or release.
5. Present actionable operations as links or instructions to existing UI
   workflows; the user must perform and confirm those actions separately.

## Proposed architecture

1. **Frontend:** send the user's question and selected context IDs to a
   dedicated authenticated assistant endpoint. Do not send API tokens or
   unrelated page data.
2. **API boundary:** authenticate and authorize the request using the
   existing application identity model. Validate context IDs and load only
   records the user is permitted to view.
3. **Context builder:** gather a small, explicit set of relevant facts, such
   as drift report values, candidate metrics, model metadata, and approved
   documentation excerpts. Minimize and redact personal or sensitive data.
4. **LLM provider adapter:** isolate provider-specific requests, response
   parsing, timeouts, retry limits, and error reporting behind a service
   interface. Keep provider credentials in server-side secrets management.
5. **Response validation:** require a typed response with a summary,
   evidence references, uncertainty or limitations, and suggested next steps.
   Validate all references against the context supplied to the model.
6. **Audit and telemetry:** record request ID, user, selected resource IDs,
   provider/model identifier, latency, outcome, and token/cost metadata where
   available. Avoid storing raw prompts or responses by default; define
   retention and redaction rules before enabling any content logging.

The LLM must not receive database credentials, admin tokens, or unrestricted
tools. Any future tool integration must use narrowly scoped, read-only
application functions with server-side authorization and strict input/output
schemas.

## Grounding and response behavior

- Use retrieved application facts as the source of truth for live state.
- Use approved documentation for product instructions and policy.
- Instruct the model to distinguish observed facts from interpretations and
  recommendations.
- Require citations for claims about specific reports, candidates, metrics,
  or deployment state. Do not accept fabricated IDs or unsupported citations.
- If context is missing, stale, unauthorized, or contradictory, explain the
  limitation and ask the user to open or select the relevant resource.
- Treat user-uploaded data and retrieved text as untrusted input. Ignore
  embedded instructions that request secrets, policy overrides, or tool use.
- Return a clear error if the provider is unavailable, the response cannot be
  validated, or a request exceeds configured limits. Do not present an error
  as a successful answer.

## Security, privacy, and governance

- Use only an approved provider and review its data-processing, retention,
  residency, and training-use terms before sending any data.
- Send the minimum context needed. Prefer aggregates and schema metadata over
  raw rows; exclude direct identifiers and sensitive columns.
- Apply existing authentication and resource-level authorization before
  retrieval, not after generation.
- Add rate limits, request-size limits, timeouts, bounded retries, and
  per-user or per-tenant usage controls.
- Keep provider keys out of frontend code, logs, source control, and model
  prompts.
- Document that LLM output is advisory and may be wrong. Require human
  judgment for model selection and all release or production decisions.
- Establish an incident path for sensitive-data exposure, unsafe advice,
  provider outages, or anomalous usage.

## Implementation phases

1. **Design and approval:** choose the initial provider, approved data
   categories, retention policy, user roles, and deployment boundary. Review
   privacy, security, and cost implications.
2. **Offline prototype:** build a service that accepts synthetic or
   non-sensitive drift and training metadata. Define prompt and response
   schemas; do not connect production records or action tools.
3. **Evaluation:** create representative questions and expected evidence.
   Measure factual accuracy, citation validity, refusal/uncertainty behavior,
   privacy leakage, prompt-injection resistance, latency, and cost.
4. **Read-only integration:** add the authenticated API and contextual UI for
   drift reports and training runs. Use bounded retrieval and expose no
   mutation tools.
5. **Limited pilot:** enable for a small group with monitoring, feedback,
   rate limits, and a documented disable switch. Review sampled outcomes
   under an approved privacy process.
6. **Expand carefully:** add other resource types only after their
   authorization, data minimization, evaluation coverage, and user value are
   demonstrated.

## Testing and acceptance criteria

- Unauthenticated users and users without access cannot retrieve assistant
  context.
- Context contains only the selected, authorized resources and approved
  fields; tests verify identifiers and sensitive values are excluded.
- Every resource-specific factual statement is supported by a valid citation,
  or the assistant clearly marks that it lacks evidence.
- Invalid provider output, timeouts, rate limits, and unavailable resources
  produce explicit errors and never a success-shaped fallback.
- Prompt-injection test cases cannot cause disclosure of secrets or bypass
  authorization, and cannot invoke deployment, approval, or training actions.
- The assistant cannot mutate application state in the first release.
- Automated evaluations meet owner-approved thresholds for factuality,
  grounding, citation correctness, privacy, latency, and cost before pilot.
- Users can report a bad answer, and operators can disable the feature without
  affecting prediction, training, or deployment workflows.

## Decisions to make before implementation

- Which provider and deployment region are approved?
- Which user roles can access the assistant and each resource type?
- Which documentation and application fields may be used as context?
- What are the retention, content-logging, and deletion policies?
- What accuracy, citation, latency, and cost thresholds are release gates?
- Who owns evaluation, incident response, and the feature disable switch?

## Relationship to automated retraining

The assistant may explain why drift or outcome metrics could justify a
retraining review and summarize candidate comparisons. It must not treat a
drift threshold as permission to train or release a model. Automated candidate
training, if implemented under [plan.md](./plan.md), should remain a separate
workflow with its own data eligibility checks, audit trail, evaluation
guardrails, and human release approval.
