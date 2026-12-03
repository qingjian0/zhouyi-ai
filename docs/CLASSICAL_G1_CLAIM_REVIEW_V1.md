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
