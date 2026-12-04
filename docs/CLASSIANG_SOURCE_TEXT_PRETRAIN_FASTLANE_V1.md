# Classiang source-text pretraining fast lane v1

Status: executable unsupervised byte-language pretraining from the existing pinned source-text seed. This lane is independent of semantic Gold, M19 review, and M2 claim admission.

## Purpose

Reuse existing text immediately so source-review queues do not block model engineering. The trainer uses the existing `NativeClassiangLanguageModel` from scratch with next-byte prediction. CC0 and CC BY-SA 4.0 are trained in separate runs and produce separate checkpoints and reports; their weights and data are never mixed.

## Inputs and split policy

Input is the existing `classical-source-text-seed-candidates-m1` artifact's `source_text_seed/` directory. The trainer verifies the manifest, per-split SHA-256, per-record UTF-8 byte count and text SHA-256, requested license-cohort marker, and source-family identities.

- CC0 primary cohort: `train.jsonl` is training and `dev.jsonl` is validation.
- CC BY-SA 4.0 sidecar: `cc_by_sa_4.0/train.jsonl` is training and `cc_by_sa_4.0/dev.jsonl` is validation.
- Both cohorts preserve their existing deterministic source-family-disjoint splits.
- Neither cohort's `locked_test.jsonl` is opened by the trainer.
- CC BY-SA 4.0 remains a separate checkpoint with attribution and share-alike obligations recorded in its report.

Records are not moved across splits or license cohorts. The optional `--train-work laozi` selector supports a focused run over the existing 《道德经》 source-family records.

## What this lane does not require

- No M19 AI or human review.
- No semantic Gold labels.
- No M2 claim spans or structural relation labels.
- No Gold-admission or training-rights receipt files.

This is unsupervised byte-language pretraining on an existing declared source-text package. It does not promote any row to semantic Gold, change the source package's `training_eligible` field, authenticate an edition/transcription, or establish legal rights beyond the upstream cohort declaration. CC BY-SA attribution and share-alike obligations remain applicable to that cohort.

## Output and claim boundary

The command writes a native language checkpoint and JSON report binding the checkpoint to the source manifest digest, upstream commit, license cohort, source-family split, training configuration, validation loss/perplexity, and exact record/window counts. The workflow uploads the two isolated checkpoints and reports as a GitHub Actions artifact.

The result is a language-model pretraining checkpoint, not a claim that CPG-EI has learned reliable semantic reasoning. The current byte-LM is a small native baseline; it is not yet the graph-reasoning model used by the CPG-EI native cycle. **This is the default broad-corpus training lane, not a temporary exception.** The strict M19/M1/M2 joint trainer is retained for a small, high-confidence core Gold lane and must not block language pretraining, weakly supervised structure experiments, or CPG-EI architecture work.

## Run

CC0 primary cohort:

```bash
python -m prototype.classiang_native_text_pretrain \
  --corpus-dir .cache/upstream-classical-gold/source_text_seed \
  --license-cohort CC0-1.0 \
  --checkpoint artifacts/classiang-source-text-pretrain-cc0.pt \
  --report artifacts/classiang-source-text-pretrain-cc0-report.json
```

CC BY-SA 4.0 sidecar:

```bash
python -m prototype.classiang_native_text_pretrain \
  --corpus-dir .cache/upstream-classical-gold/source_text_seed \
  --license-cohort CC-BY-SA-4.0 \
  --checkpoint artifacts/classiang-source-text-pretrain-cc-by-sa.pt \
  --report artifacts/classiang-source-text-pretrain-cc-by-sa-report.json
```

For a fast smoke run, add `--max-train-records 256 --max-dev-records 16 --epochs 1`.
