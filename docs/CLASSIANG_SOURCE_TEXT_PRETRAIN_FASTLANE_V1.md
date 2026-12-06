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



## 2026-12-06 controlled training-duration comparison

Both license cohorts were trained from the same exact 619-row admitted subset with the same 64-dimension, two-layer, 16-slot model, 128-byte stream chunks, EOS-boundary-masked parallel spans and parallel loss weight 0.25. Four epochs reduced dev next-byte perplexity but degraded five-prompt greedy diversity/repetition diagnostics:

| Cohort | 2-epoch PPL | 4-epoch PPL | 2-epoch unique-char ratio | 4-epoch unique-char ratio | 4-epoch trigram repeat |
|---|---:|---:|---:|---:|---:|
| CC0 | 41.87 | 14.79 | 67.99% | 36.26% | 46.51% |
| CC BY-SA 4.0 | 13.85 | 11.07 | 38.89% | 23.33% | 16.54% |

The CC0 pairwise common-span ratio rose from 0.617 to 0.879; the CC BY-SA ratio rose from 0.843 to 0.872, and distinct outputs fell from five to four. These are only five greedy prompts, not semantic benchmarks. Four epochs are **not promoted**: lower teacher-forced loss alone is insufficient evidence of better free-running language generation. Keep two epochs as the conservative baseline until larger-data experiments and semantic Gold evaluation are complete.

The parallel-span weight comparison also retains 0.25 as the current default. Weight 1.0 slightly improved parallel-span Top-1 (CC0 10.79% to 11.81%; CC BY-SA 15.36% to 16.36%) but worsened the primary next-byte PPL (CC0 41.87 to 42.66; CC BY-SA 13.85 to 14.24).

## 2026-12-06 expanded source-text train/dev scope

A second exact-scope package is being added alongside the original 619-row pilot. It preserves 25 Gujilab CC0 source families (9,666 train / 147 dev after excluding four ctext-derived rows and adding 12 already receipt-authorized Zhouyi spans plus the separate Shuogua and Xici-Lower G1 objects) and 45 ECT-KRP CC BY-SA 4.0 source families (561 train / 79 dev after excluding 296 NoPuzzle/Wikisource transcription rows). Total: 10,453 separately licensed train/dev rows. Every source-seed row is rechecked against the pinned candidate-manifest identity, upstream commit, URI, text digest and exact M1 byte span. The M1 SQLite evidence is opened immutable/read-only. Existing G1 receipt scopes are reused for the twelve Zhouyi spans and two Ten-Wings objects; all unlisted bytes remain excluded.

The source-seed ZIP is extracted through a fixed seven-member allowlist: candidate metadata, M1 evidence, seed manifest and train/dev files only. Locked-test members are never opened or extracted. The upstream acquisition workflow now publishes only those train/dev files, not locked-test files. CC0 and CC BY-SA remain isolated; ECT-KRP attribution, license link, modification notice and share-alike conditions are preserved. This is internal project-use admission only: semantic Gold and general training eligibility remain false, and public distribution is a separate review.

## Purpose mapping: byte-LM pretraining

`unsupervised_byte_lm_pretraining` is the concrete operation label emitted by this pipeline. Its authority scope is the already-delegated `native_language_model_training` purpose in the pinned source-use decision and applicable G1 receipts. This mapping does not widen source families, commits, M1 objects, byte ranges, splits, or license cohorts; the builders fail closed unless the parent native-language-model use is present in the decision-level `required_use`, each cohort matches its exact pinned source scope, and every reused G1 receipt independently lists the parent use. The derived package records both the operation (`allowed_use`) and the authority basis (`authorized_by_use` / `authority_scope`) so later audits do not mistake an implementation label for a new external rights grant.
