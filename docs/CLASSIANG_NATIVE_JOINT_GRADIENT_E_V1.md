# Stage E — Native language/structure joint gradient path v1

Status: joint optimizer primitive and provenance-bound batch loader implemented; exact-head CI pending. This is not a completed end-to-end corpus training run.

## Existing components reused

- NativeClassiangLanguageModel remains the from-scratch UTF-8 byte causal language branch with recurrent blocks and Classiang slot workspace.
- NativeStructureEncoder remains the authoritative role-bound slot/all-pairs/n-way structural encoder and classification head.
- M19/M1/M2 admitted examples, M2 byte spans, SQLiteEvidenceRefResolver, and training-rights receipts remain the admission/provenance source of truth.
- No Transformer, pretrained language model, parallel corpus, or duplicate Gold store is introduced.

## Joint gradient path

TorchNativeStructureEncoder mirrors the existing NativeStructureEncoder feature contract and imports its exact token/relation/role/position/slot/output parameters. It emits:
- structural class logits for the existing three-way label;
- a differentiable structural vector projected to the language model latent dimension;
- typed-vocabulary coverage.

One optimizer owns both the NativeClassiangLanguageModel and TorchNativeStructureEncoder parameters. Each joint step combines:
1. byte-level causal language-model loss;
2. supervised structural composition loss;
3. contrastive text/structure alignment loss.

The step rejects batches without at least two admitted examples, non-train split, duplicate adjudicated groups, missing dual-purpose optimizer parameters, low typed-vocabulary coverage, non-finite loss, zero gradient flow into either branch, or changed admission/rights snapshots. After the optimizer step, the updated shared parameters are synchronized back into the existing NativeStructureEncoder object.

## Evidence and rights boundary

The joint text-batch loader:
- requires train-only AdmittedCompositionExample objects;
- reuses the existing full native Gold preflight report;
- runs the existing three-split training-rights preflight separately for native language-model training and native structural-model training;
- requires both rights checks to bind the same train/validation/locked-test admission and rights-receipt snapshots;
- re-verifies each M2 record against its NativeGoldAdmissionReceipt;
- resolves every candidate M2 span against immutable M1 bytes, checks exact byte offsets and SHA-256, and only then tokenizes;
- records the selected M1 chunk ID, M2 span digest, admission digest, rights receipt digest, and native preflight digest.

The batch loader assumes its examples were created by the existing build_examples_from_verified_admission path and that the supplied native preflight report is the actual output of _run_native_gold_preflight. It does not mint or promote Gold records.

## Validation

Focused tests compare the differentiable structural mirror against the existing encoder logits/coverage and verify non-zero gradients in both language and structural branches after one synthetic optimizer step. These are software/gradient-path tests only.

## Remaining acceptance

- Add an epoch-level trainer and deterministic train/dev/locked-test orchestration that calls the existing preflight once and never tunes on locked test.
- Add a loader that directly materializes examples and per-example M2 spans from the repository's canonical admission bundle, rather than requiring callers to pass prebuilt objects.
- Add resume-safe joint checkpoint loading and optimizer-state checkpointing.
- Run on real M19-adjudicated examples only after independent source transcription, two independent reviews, adjudication, and rights clearance.
- Report multi-seed metrics, calibration, ablations, failure cases, and comparison against the separate native branches.

No real historical Gold or training-eligible data is created by this implementation.
