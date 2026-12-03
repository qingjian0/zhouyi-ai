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
  "acquisition_run_id": 46671393464,
  "acquisition_pr_number": 664,
  "license_cohort": "cc0",
  "batch_limit": 5,
  "resume_run_id": null
}
```

Save it as `ops/m19-review-requests/20261201-cc0-batch-01.json`. The request ID must match the filename. The example uses the verified final-head acquisition run `46671393464`; the workflow accepts it only after PR #664 is merged into `dev` and its merge commit is present in the current `dev` branch. The workflow rejects any request that does not explicitly set `cost_authorized: true`.

Fields:

- `acquisition_run_id`: a successful run of the canonical `upstream-classical-candidate-acquisition` workflow from a same-repository PR targeting `dev`. The PR must be merged, the acquisition run must use its final head SHA (not an earlier superseded commit), and the merge commit must still be contained in current `dev`. The verified current queue run is `46671393464`.
- `acquisition_pr_number`: the exact PR number that created `acquisition_run_id`. This is required because GitHub may return an empty `pull_requests` association for a workflow run after its PR is merged. The workflow therefore checks this explicit PR number against the run's head branch/SHA, the merged PR's base/head metadata, and the presence of the PR merge commit in current `dev`. For the current artifact, use PR `664`.
- The queue artifact is retained for 90 days.
- `license_cohort`: `cc0` or `cc_by_sa_4_0`. Exactly one cohort is processed per request.
- `batch_limit`: integer from 1 to 25 new tasks. Each task makes three provider calls (reviewer A, reviewer B, adjudicator). Five tasks means at most fifteen calls; the hard maximum is seventy-five calls per request.
- The executor runs up to four independent queue tasks concurrently by default. Each task still performs reviewer A, reviewer B, then adjudication in order; primary reviews remain blind. A thread-safe append-only invocation journal records each successful call, and completed output rows are persisted in canonical queue order. Transient HTTP 408/429/5xx and network failures receive bounded retry/backoff. The worker count is bounded to 1–16, with the production workflow fixed at four.
- Schema drift is handled conservatively and auditably: non-string layer descriptions become deterministic string labels; an `accept` without explicit `shared_basis` is downgraded to `conditional`; a conditional result missing scope conditions receives a restrictive scope note; invalid or missing model evidence IDs force abstention and are replaced only by the exact M1 references supplied to the model as reviewed context. Raw model output remains in the append-only journal, and every normalization is digest-bound in the result sidecar.
- When output annotations are normalized after adjudication, the final packet stores `adjudication_input_sha256` separately. It binds the adjudicator invocation to the exact raw blind-review outputs in the append-only journal, while the packet exposes normalized annotations for downstream validation.
- `resume_run_id`: null for a new output, or a prior completed M19 review run generated by the canonical M19 workflow from a `push` to `dev` in this repository. Resume is accepted only for the same immutable acquisition manifest and cohort; the executor revalidates every completed row against its pinned queue task and three invocation checkpoints.

The request file is a cost-bearing operation authorization. Only the repository owner account `qingjian0` can trigger a paid run. Do not add it unless the provider configuration, model selection, final-head merged acquisition run, cohort and call budget have been checked and the owner explicitly approves that run.

Submit only one request per license cohort at a time. The push commit message must include the matching marker `[m19-cohort=cc0]` or `[m19-cohort=cc_by_sa_4_0]`; GitHub Actions serializes runs by that marker, while allowing the two distinct license cohorts to execute in parallel. Wait for the current run for a cohort to complete before creating its next request. For a continuation batch, set `resume_run_id` to the completed prior run so its output and invocation journal are restored and revalidated.

## Execution and outputs

The workflow:

1. Requires a push to `dev` adding exactly one new request file with the matching license-cohort concurrency marker in the commit message.
2. Validates the request schema, request ID, explicit cost authorization, license cohort, acquisition run ID and 1–25 task limit.
3. Verifies the acquisition run came from the canonical PR acquisition workflow, the PR targeted `dev` and has been merged, the run used the final PR head, and the merge commit is present in current `dev`; then downloads its immutable queue artifact.
4. Optionally restores a prior cohort output/checkpoint artifact and asks the executor to verify queue, task, packet, sidecar and journal bindings before resuming.
5. Checks all required model variables, API-key secrets, distinct reviewer identities and HTTPS endpoints **before** invoking a provider.
6. Runs only the selected license cohort with up to four concurrent tasks and uploads the append-only output, per-call journal, request snapshot and summary.

The workflow publishes `m19-ai-review-<cohort>` with:

- the append-only reviewed JSONL output;
- `.invocations.jsonl`, the per-call checkpoint journal;
- the exact request JSON snapshot;
- `summary.json`, containing counts and non-sensitive execution metadata.

A failed run uploads partial output/checkpoints when present. Resume only from a completed canonical M19 workflow artifact produced by a `dev` push in this repository. A mismatched queue, manifest, task, packet or journal fails closed.

## Admission boundary

The queue executor is an auditable AI content-review mechanism. It does not authenticate a printed edition or source witness, grant reuse rights, create M2 semantic spans, assign train/dev/locked-test splits, admit Gold, or make material training-eligible. AI review results for today's 756 `source_unverified` packets remain non-Gold until independent source verification, applicable human-authorized source-specific rights receipts, M2 evidence and M62 gates pass.

CI uses fake providers and never calls live model APIs. A successful CI run therefore proves implementation tests, not that a real model reviewed any ancient-text row.

## Pending-claim extraction semantics (2026-12-02)

For packets whose `claim_kind` is `pending_claim_extraction`, the AI review task is now explicitly claim extraction plus review, not a provenance-only summary.

- Each blind reviewer must propose one minimal substantive proposition actually expressed by the supplied passage, preferably an explicit image/relation/象类 statement. The `claim` field must not merely describe missing provenance, packet metadata, the review task, or the absence of a prior claim.
- Reviewers distinguish 经, 彖, 象, 文言 and later commentary in `text_layer`; they do not merge layers or infer causal force unsupported by the text.
- If a mixed, duplicated, corrupt, or otherwise unsuitable record has no defensible proposition, the reviewer must abstain and explain why rather than manufacture a claim.
- The separate adjudicator resolves the candidate propositions under the same rule. An accept/conditional decision means only that the candidate annotation is textually supportable within scope; it never authenticates the edition/witness, clears rights, admits Gold, or grants training eligibility.
- M1 references still establish byte-integrity provenance only; they are not M2 semantic spans.

The executor now transmits an explicit `claim_extraction_mode` flag and task instruction in the review payload; the invocation prompt digest covers the complete system prompt and payload. Both primary-review and adjudication prompts define the task boundary. A regression test asserts this contract and preserves blind-review isolation.

This is a prompt/protocol correction, not a re-review of existing outputs. Previously completed rows retain their original prompt hashes and invocation journals; do not mutate or silently relabel them. Any future provider run must use a newly authorized bounded request, and the changed prompt digest will bind its new invocations. The existing five Zhouyi outputs remain historical candidate annotations, not newly validated extracted claims.
