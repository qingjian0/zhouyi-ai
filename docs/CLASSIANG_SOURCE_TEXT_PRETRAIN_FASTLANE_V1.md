# Classiang source-text pretraining fast lane v1

Status: executable unsupervised byte-language pretraining from the existing pinned source-text seed. This lane is independent of semantic Gold, M19 review, and M2 claim admission.

## Purpose

Reuse existing text immediately so source-review queues do not block model engineering. The CC0 and CC BY-SA cohorts are consumed in separate, independently reported runs in \`source_text_seed/\` and trains the existing \`NativeClassiangLanguageModel\` from scratch with next-byte prediction.

## Inputs and split policy

Input is the existing \`classical-source-text-seed-candidates-m1\` artifact's \`source_text_seed/\` directory. The trainer verifies the manifest, per-split SHA-256, per-record UTF-8 byte count and text SHA-256, requested license-cohort marker, and source-family identities.

- \`train.jsonl\`: training only.
- \`dev.jsonl\`: validation only.
- \`locked_test.jsonl\`: never opened by the trainer.
- \`cc_by_sa_4.0/\`: not loaded by this first lane; its attribution/share-alike cohort remains physically separate.

The existing deterministic source-family-disjoint split is preserved. Records are not moved across splits.

## What this lane does not require

- No M19 AI or human review.
- No semantic Gold labels.
- No M2 claim spans or structural relation labels.
- No Gold-admission or training-rights receipt files.

This is unsupervised byte-language pretraining on an existing declared source-text package. It does not promote any row to semantic Gold, change the source package's \`training_eligible\` field, authenticate an edition/transcription, or establish legal rights beyond the upstream cohort declaration.

## Output and claim boundary

The command writes a native language checkpoint and JSON report binding the checkpoint to the source manifest digest, upstream commit, cohort, source-family split, training configuration, validation loss/perplexity, and exact record/window counts.

The result is a language-model pretraining checkpoint, not a claim that CPG-EI has learned reliable semantic reasoning. Structural supervision and semantic Gold remain separate optional work and must not block this text-only training path.

## Run

CC0 primary cohort:

\`\`\`bash
python -m prototype.classiang_native_text_pretrain \\
  --corpus-dir .cache/upstream-classical-gold/source_text_seed \\
  --checkpoint artifacts/classiang-source-text-pretrain.pt \\
  --report artifacts/classiang-source-text-pretrain-report.json
\`\`\`

For a fast smoke run, add \`--max-train-records 256 --max-dev-records 16 --epochs 1\`.
