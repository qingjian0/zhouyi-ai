# Native Classiang language training from verified Gold

This entrypoint trains the native UTF-8 byte model from M1 source chunks only after the existing M19/M2/M1 native admission path has verified every composition example and its evidence mapping.

## Reused trust boundary

- Reuses the existing native operator admission pipeline; caller-supplied receipt strings are never trusted.
- Derives training text only from exact M2 Gold byte spans after resolving their M1 EvidenceRef chunks and rechecking each span digest.
- Train, validation and locked-test use separate admission files and the existing isolated native Gold preflight. The learner loads train/validation only.
- The checkpoint is SHA-256 sealed before a separate evaluator process opens locked-test labels/admissions and resolves locked-test M1 text.
- Source-family disjointness is enforced by preflight and checked again for train/validation.

## Run

```bash
python -m prototype.classiang_native_language_train train \
  --graph artifacts/native-train-graph.json \
  --test-graph artifacts/native-test-graph.json \
  --train-labels artifacts/train-labels.jsonl \
  --validation-labels artifacts/dev-labels.jsonl \
  --test-labels artifacts/test-labels.jsonl \
  --train-admission artifacts/train-admission.jsonl \
  --validation-admission artifacts/dev-admission.jsonl \
  --test-admission artifacts/test-admission.jsonl \
  --m1-database artifacts/m1-evidence.sqlite3 \
  --checkpoint artifacts/classiang-native-language.pt \
  --report artifacts/classiang-native-language-report.json
```

The trainer resolves each distinct M1 chunk once per epoch, slices only the exact M2 byte spans, rechecks their SHA-256 digests, and uses overlapping byte windows. Window overlap preserves every adjacent next-byte target. Batch memory is bounded by batch_size multiplied by max_seq_len.

## Scope

This is an admitted-data language training route, not a cross-modal joint trainer. It does not train on upstream candidates, fabricate text/structure pairs, or claim that lower perplexity proves historical understanding. The structure encoder currently uses a separate manual-gradient implementation; formal differentiable alignment/joint optimization remains a distinct E-stage gate.
