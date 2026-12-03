# Bounded classical-claim G1 AI review — 2026-12-03

## Decision and scope reduction

The existing 16 unreviewed claim suggestions are consolidated into 13 review units. The grouping is fixed and version-controlled in `prototype/classical_g1_claim_review.py`:

- Three Xunzi Zhengming interpretations share one exact quote span and are reviewed together as one evidence locus.
- Two Lüshi Chunqiu Yingtong claims overlap and are reviewed together; the longer and shorter quotation are not counted as independent evidence.
- The remaining 11 suggestions each form one unit.

This avoids paying to re-review duplicate/overlapping evidence while preserving every candidate ID and claim text in the review input/output.

## Review tier

The workflow applies schema-v5 **G1** content review:

- One blind AI reviewer invocation per deduplicated source/evidence group.
- No second primary reviewer and no adjudicator; neither is part of G1.
- The prompt receives the complete source-record transcription, every grouped candidate proposition, exact quote text and its M1 evidence reference IDs.
- The output contains the single AI review attestation with model/provider, invocation ID, prompt/input/output digests and UTC timestamp.
- The output decision is limited to textual support and scope. A conditional/accept result is not source authentication or permission to train.

The model is pinned to the previously used DeepSeek `deepseek-flash` profile. Output is capped at 512 tokens by default. The executor estimates the cost of the **entire** 13-unit batch at conservative peak rates plus a 20% buffer before making the first call. The workflow rejects a budget above CNY 5 and aborts before provider invocation if the profile or budget preflight fails. It makes at most 13 calls.

## Immutable evidence validation

Before review, the executor checks:

1. The 16 suggestion IDs exactly match the fixed grouping policy, with no missing, extra, or multiply assigned suggestions.
2. Every source task exists in the pinned acquisition queue and its M19 packet transcription equals the acquisition text.
3. The complete UTF-8 text hashes to the source record SHA-256 and exactly matches its absolute M1 record span.
4. Every quote's absolute M1 byte offsets select the exact UTF-8 quote from that source record.
5. Each quote's M1 chunk list matches the canonical queue references, its subspans are contiguous and complete, and each subspan digest matches the exact source bytes.
6. AI output cites only the M1 reference IDs supplied in that group; accept/conditional/abstain schema constraints are enforced.

The append-only invocation journal binds each call to the immutable unit digest, queue-manifest digest, prompt digest, input digest and invocation ID. A completed output row is never re-called on resume.

## Outputs

The canonical workflow uploads one artifact named `classical-g1-review-<request_id>` containing:

- `g1-reviewed.jsonl`: one G1 annotation result per review unit, retaining all candidate suggestion IDs and claims;
- `g1-invocations.jsonl`: append-only provider invocation checkpoints;
- `g1-review-units.jsonl`: exact deterministic review inputs;
- `summary.json`: decision counts, budget preflight and checkpoint counts;
- the immutable cost-authorization request snapshot.

All rows explicitly remain `gold_admitted=false` and `training_eligible=false`.

## Gates that remain separate

This reduced G1 path does **not**:

- authenticate a physical facsimile, edition or manuscript witness;
- verify the transcription diplomatically against page images;
- issue a human-authorized, source-specific, purpose-specific rights receipt;
- create M2 semantic evidence-span records;
- assign source-family-disjoint train/dev/locked-test splits;
- admit text as formal Gold or authorize Classiang training.

G1 still requires the applicable human-authorized rights receipt for `classiang_text_span_training`, exact source-object provenance and source-span integrity. Rights evidence cannot be replaced by an AI result. This workflow is therefore a batch of **G1 AI content reviews**, not a completed Gold dataset.

## Reproducibility

Run locally with fake providers in tests:

```bash
python -m unittest tests.test_classical_g1_claim_review
python -m unittest tests.test_m19_ai_review_executor
```

Live execution is accepted only on `dev` through a newly added, owner-authored request under `ops/classical-g1-review-requests/`. The workflow pins the successful acquisition run `46673848238` and its merged PR `#665`, validates the final PR head/merge ancestry, checks the DeepSeek provider profile, and applies the hard CNY 5 cost ceiling before any model call.


## DeepSeek JSON-mode safeguards and one-unit probe

The 2026-12-03 first G1 execution completed its workflow but produced 13 abstentions because the provider response parser received no valid nonblank JSON completion. No AI review attestation or successful invocation checkpoint was created. The output artifact recorded a conservative whole-batch peak estimate of CNY 0.8653464; exact provider usage was unavailable in that run, so this amount is a reserve estimate, not a confirmed charge.

The current adapter and workflow therefore apply the DeepSeek JSON Output requirements explicitly:

- The G1 system prompt contains the lowercase word `json` and a complete sample object with all required fields.
- `response_format={"type":"json_object"}` remains enabled.
- `thinking={"type":"disabled"}` is sent explicitly so reasoning tokens cannot consume the bounded final-output budget.
- `max_tokens` is set to the request's bounded output limit.
- If the provider returns blank/non-JSON content, the adapter preserves only safe diagnostic metadata: finish reason, content length, provider invocation ID/model when supplied, and reported token usage. It does not log the raw response body, reasoning content, API keys or request headers.

Live execution uses two phases under one remaining CNY 4.00 ceiling after conservatively reserving CNY 0.8653464 for the first malformed-response batch:

1. **Probe request**: the executor still validates and cost-preflights all 13 units, but invokes only the first unit. It produces a valid G1 review and exactly one append-only invocation checkpoint or the run stops without expanding the batch.
2. **Resumed batch request**: it verifies the successful probe's uploaded artifact, request identity, single reviewer attestation, model/thinking profile, invocation ID and prompt/input digest binding. The executor then reloads the same output and append-only journal and runs the remaining 12 units without repeating the probe call.

The resumable request digest binds the acquisition queue, all 13 unit digests, G1 system-prompt SHA-256, provider, configured model, HTTPS base URL, thinking mode, max output tokens and budget. Any change rejects prior checkpoints rather than silently reusing an annotation generated from a different prompt or model configuration.

The probe is not itself Gold admission. All results continue to carry `gold_admitted=false` and `training_eligible=false`; rights receipts, M2 spans and source-family-safe splits remain independent gates.


### Provider protocol references

The provider safeguards are based on the current official DeepSeek documentation:

- [JSON Output](https://api-docs.deepseek.com/guides/json_mode/): JSON mode requires `response_format=json_object`, the literal word `json` plus a desired output example in the prompt, and a suitable `max_tokens` limit. The API may replace unrecognized non-JSON output with spaces, leaving blank content even when `finish_reason=stop`.
- [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/): Chat Completions supports `thinking: {"type":"enabled"|"disabled"}`; thinking is enabled by default.
- [Build a Chatbot / protocol and model endpoint](https://api-docs.deepseek.com/guides/build_a_chatbot/): documents the current Chat Completions endpoint and `deepseek-flash` model.

The first malformed-response batch cannot be conclusively attributed to one cause because it did not retain the original response body or usage. The prompt-format and thinking-mode changes are mitigations required by the current provider contract, not proof that either single omission was the sole cause of the earlier failure.
