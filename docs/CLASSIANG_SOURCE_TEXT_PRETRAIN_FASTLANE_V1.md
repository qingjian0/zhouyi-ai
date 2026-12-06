# Classiang source-text pretraining fast lane v1

Status: native byte-language-model training over an exact, source-rights-admitted train/dev subset. Open-license labels alone do not grant implicit pretraining admission.

## Exact admitted package

The workflow joins the pinned source-text seed and immutable M19 queue to the active AI-delegated internal source-use decisions. Each row must match text SHA-256, UTF-8 byte count, upstream repository/commit/record URI, M1 document ID, byte offsets and span SHA-256. The source seed and original M1 objects remain unchanged; CI creates a separate derived package.

The verified current scope is **619 train/dev records**:
- CC0-1.0: 398 (386 train, 12 dev), selected from the 409 approved Gujilab M19 records. The 126 mixed-document records in Zhouyi/Shangshu remain held; all ctext-derived material stays excluded. Ten approved queue records are not present in the current source seed and are not synthesized.
- CC BY-SA 4.0: 221 (201 train, 20 dev), from ECT-KRP across seven works. The cohort is trained separately and preserves attribution, source/license link, modification notice and share-alike obligations.

A CC0 record assigned to locked-test is omitted based on the manifest assignment only; the locked-test file is never opened or copied. The derived package contains train/dev only, a per-record JSONL admission ledger, and pinned rights/seed/M19 provenance digests.

## Training-duration follow-up experiment

The full pretraining workflow keeps the existing two-epoch 32/1/8 baseline and two-epoch 64/2/16 capacity candidates unchanged. It now adds a paired four-epoch 64/2/16 candidate for each isolated license cohort using the identical admitted train/dev rows, byte window, optimizer settings and 0.25 parallel-span loss weight.

The generated `classiang-native-training-duration-sweep.json` compares held-out dev next-byte perplexity, parallel-span metrics, greedy repetition and cross-prompt overlap. It is a validation-only capacity/training-duration experiment; four-epoch candidates are exploratory, are not promoted automatically, and do not change the training default. UTF-8 validity and output-diversity diagnostics do not establish semantic language quality.

## Model and rights boundary

The byte-LM is trained from scratch on separate CC0 and CC BY-SA cohorts. Its report binds the derived manifest, original source-seed manifest and exact admission-ledger digests. This is internal source-use admission only: it does not change the original seed `training_eligible` status, promote semantic Gold, authenticate a physical witness, or prove CPG-EI reasoning capability. Preserve ECT-KRP/Kanseki Repository attribution and CC BY-SA conditions; checkpoint/model public release is a separate scope assessment.

