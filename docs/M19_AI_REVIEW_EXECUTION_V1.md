# M19 bounded AI review execution v1

This workflow executes the existing M19 AI executor against one immutable license cohort from a successful upstream acquisition artifact. It does not rebuild or rewrite the source queue. The workflow itself never triggers paid model calls from ordinary code pushes.

## Required GitHub Actions configuration

Create these repository Actions variables:

- `M19_AI_REVIEWER_A_MODEL`
- `M19_AI_REVIEWER_B_MODEL`
- `M19_AI_ADJUDICATOR_MODEL`

Reviewer A and B must use different provider/model identities. The adjudicator is a separate invocation and receives both completed primary reviews.

Create either a shared secret `M19_AI_API_KEY` (or `OPENAI_API_KEY`) or role-specific secrets:

- `M19_AI_REVIEWER_A_API_KEY`
- `M19_AI_REVIEWER_B_API_KEY`
- `M19_AI_ADJUDICATOR_API_KEY`

Optional Actions variables configure `M19_AI_PROVIDER`, `M19_AI_BASE_URL`, `M19_AI_TIMEOUT_SECONDS`, and role-specific provider/base-URL overrides. Provider endpoints must use HTTPS and support the OpenAI-compatible chat-completions JSON response format used by the executor. Keep credentials in GitHub Secrets; never commit them, place them in request files, or print them.

The current repository variable/secret configuration is not verified by this workflow PR. A real provider run fails before any paid call when required configuration is missing.

## Explicit request-file trigger

The M19 workflow is intentionally **not** exposed as a generic `workflow_dispatch` button. The repository's default branch is `main`, which remains unchanged; relying on a manual-dispatch UI button for a workflow that exists only on `dev` is not a dependable dev-only control.

After the workflow PR is merged to `dev`, the repository owner `qingjian0` creates exactly one new JSON file under `ops/m19-review-requests/`. The workflow checks the authenticated push sender against the repository owner and rejects requests from other writers. A push to `dev` that adds that file triggers one bounded run. Editing an existing request file, pushing ordinary code, or adding no request file does not trigger provider calls.

Example request:

```json
{
  "schema_version": "m19-ai-review-request-v1",
  "request_id": "20261201-cc0-batch-01",
  "cost_authorized": true,
  "acquisition_run_id": 46668558253,
  "license_cohort": "cc0",
  "batch_limit": 5,
  "resume_run_id": null
}
```

Save it as `ops/m19-review-requests/20261201-cc0-batch-01.json`. The request ID must match the filename. The workflow rejects any request that does not explicitly set `cost_authorized: true`.

Fields:

- `acquisition_run_id`: a successful same-repository `upstream-classical-candidate-acquisition` run that uploaded `classical-16-m19-review-queue`. The fresh 2026-12-01 acquisition is run `46668558253`; its queue artifact expires on 2027-03-01.
- `license_cohort`: `cc0` or `cc_by_sa_4_0`. Exactly one cohort is processed per request.
- `batch_limit`: integer from 1 to 25 new tasks. Each task makes three provider calls (reviewer A, reviewer B, adjudicator). Five tasks means at most fifteen calls; the hard maximum is seventy-five calls per request.
- `resume_run_id`: null for a new output, or a prior completed M19 review run from the same repository whose cohort artifact contains the output and append-only invocation journal. Resume is accepted only for the same immutable acquisition manifest and cohort; the executor revalidates every completed row against its pinned queue task and three invocation checkpoints.

The request file is a cost-bearing operation authorization. Do not add it unless the provider configuration, model selection, acquisition run, cohort and call budget have been checked and the operator explicitly approves that run.

## Execution and outputs

The workflow:

1. Requires a push to `dev` adding exactly one new request file.
2. Validates the request schema, request ID, explicit cost authorization, license cohort, acquisition run ID and 1–25 task limit.
3. Verifies the acquisition run is completed successfully in the same repository, then downloads its immutable queue artifact.
4. Optionally restores a prior cohort output/checkpoint artifact and asks the executor to verify queue, task, packet, sidecar and journal bindings before resuming.
5. Checks all required model variables, API-key secrets, distinct reviewer identities and HTTPS endpoints **before** invoking a provider.
6. Runs only the selected license cohort and uploads the append-only output, per-call journal, request snapshot and summary.

The workflow publishes `m19-ai-review-<cohort>` with:

- the append-only reviewed JSONL output;
- `.invocations.jsonl`, the per-call checkpoint journal;
- the exact request JSON snapshot;
- `summary.json`, containing counts and non-sensitive execution metadata.

A failed run uploads partial output/checkpoints when present. Resume only from a completed M19 workflow artifact produced by this repository. A mismatched queue, manifest, task, packet or journal fails closed.

## Admission boundary

The queue executor is an auditable AI content-review mechanism. It does not authenticate a printed edition or source witness, grant reuse rights, create M2 semantic spans, assign train/dev/locked-test splits, admit Gold, or make material training-eligible. AI review results for today's 756 `source_unverified` packets remain non-Gold until independent source verification, applicable human-authorized source-specific rights receipts, M2 evidence and M62 gates pass.

CI uses fake providers and never calls live model APIs. A successful CI run therefore proves implementation tests, not that a real model reviewed any ancient-text row.