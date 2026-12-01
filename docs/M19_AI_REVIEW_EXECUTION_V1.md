# M19 bounded AI review execution v1

This workflow runs the existing M19 AI executor against one immutable license cohort from a successful upstream acquisition artifact. It does not rebuild or rewrite the source queue.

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

Optional Actions variables configure `M19_AI_PROVIDER`, `M19_AI_BASE_URL`, `M19_AI_TIMEOUT_SECONDS`, and role-specific provider/base-URL overrides. Provider endpoints must use HTTPS and support the OpenAI-compatible chat-completions JSON response format used by the executor. Keep credentials in GitHub Secrets; never commit them or paste them into source files.

## Run

Open **Actions → bounded M19 AI content review → Run workflow** on `dev`.

Inputs:

- `acquisition_run_id`: a successful **manual (`workflow_dispatch`)** run of `upstream-classical-candidate-acquisition`, launched from `dev`, that uploaded `classical-16-m19-review-queue`. After this workflow change is merged to `dev`, create a fresh artifact using **Actions → upstream-classical-candidate-acquisition → Run workflow** on `dev`. PR-triggered acquisition runs (including the older run `46331513894`) are not valid M19 inputs and are rejected.
- `license_cohort`: `cc0` or `cc_by_sa_4_0`. Exactly one cohort is processed per run.
- `batch_limit`: 1–25 new queue tasks. Each task makes three provider calls (reviewer A, reviewer B, adjudicator); the default is five tasks / fifteen calls.
- `resume_run_id`: optional prior **completed manual (`workflow_dispatch`) M19 review run from `dev` in this repository**. Its cohort-specific output and append-only invocation journal are restored, then the workflow and executor validate the run origin, pinned manifest, queue tasks, packet digests and invocation bindings before resuming.

A failed run uploads the partial output and invocation journal when those files exist. Resume only from an artifact produced by this workflow on `dev`; PR-triggered runs, runs from other branches, and artifacts from other workflows are rejected. Keep the acquisition run and license cohort unchanged. A mismatched queue or journal fails closed.

## Output and limits

The workflow publishes `m19-ai-review-<cohort>` with:

- the append-only reviewed JSONL output;
- `.invocations.jsonl`, the per-call checkpoint journal;
- `summary.json`, containing counts and non-sensitive execution metadata.

This is an operational convenience, not a trust boundary. Repository workflow permissions and provider usage limits still apply. Do not run both cohorts concurrently against the same output. The workflow serializes each cohort.

CI and the test fake-provider do not make live provider calls. A successful AI review run still does not create source/witness authentication, rights authorization, M2 semantic spans, dataset splits, Gold admission or training eligibility. Those remain separate gates under the existing project contracts.
