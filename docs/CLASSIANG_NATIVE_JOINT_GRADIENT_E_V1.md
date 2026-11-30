# Stage E — Native language/structure joint gradient path v1

Status: canonical M19/M1/M2 admission-builder adapter, split-aware provenance-bound loader, joint optimizer, validation-selected epoch trainer, locked-test-once evaluation, and model/optimizer checkpoint restore implemented. This is not a completed real-corpus training run.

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

## Checkpoint boundary

- The checkpoint contains optimizer state and restores both native branches for a continued run.
- The current runner writes its checkpoint after a completed run; automatic mid-epoch recovery and scheduler-state restoration are not claimed.
- A checkpoint whose locked test has already been evaluated must not be used to tune against that same test set.

## Remaining acceptance

- Run on real M19-adjudicated examples only after source/edition rights clearance, independent transcription review, and adjudication.
- Report multi-seed metrics, calibration, ablations, failure cases, and comparisons against the separate native branches and M58.

No real historical Gold or training-eligible data is created by this implementation.


## File-based one-shot training entrypoint

\`prototype.classiang_native_joint\` now exposes \`python -m prototype.classiang_native_joint train\` and an internal \`evaluate\` subcommand. The train process loads only train/validation examples and split graph projections. It writes the best validation checkpoint and SHA-256 before invoking a fresh evaluator process for locked-test.

The evaluator repeats the native M19/M1/M2 plus dual-purpose rights preflight, verifies every source artifact digest against the pre-training snapshot, claims a checkpoint-bound exclusive evaluation receipt, and only then loads locked-test labels and text spans. The marker prevents accidental repeat evaluation for the same checkpoint/test pairing. A failed or interrupted evaluation leaves a started marker and requires a new sealed run rather than silently reusing the same locked test.

The training API retains optional in-process test arguments for existing controlled tests, but the production CLI deliberately omits them. Its checkpoint's embedded training report records \`test_evaluation_count=0\`; the final run report records exactly one isolated locked-test evaluation. The CLI does not bypass empty-Gold gates and is not runnable against candidate-only corpora.
