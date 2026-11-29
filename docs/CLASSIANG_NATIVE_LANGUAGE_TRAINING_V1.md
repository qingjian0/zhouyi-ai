# Native Classiang language training from verified Gold

This document specifies the shared source-rights contract used by both the native UTF-8 byte language model and the native structural Classiang operator. Both consume M1 text or source-derived Gold labels through the same M19/M2/M1 admission boundary.

## Reused trust boundary

- Reuses the existing native operator admission pipeline; caller-supplied M19/M2/M1 receipt strings are never trusted.
- The same typed rights verifier is mandatory for `train_verified_native_model` structural backends (recurrent, parallel sparse hyperedge, and foundation), the UTF-8 byte-LM trainer, and the retained legacy role-binding baseline in `classiang_native_train.py`. The legacy baseline checks train/dev receipts before M1 admission. No native model training backend may rely on M19/M1/M2 alone.
- Requires separate source-specific rights receipts for every M1 document referenced by every M2 record `EvidenceRef` that the verifier resolves, including references without their own Gold span; every Gold span must itself refer to one of those record references. A dedicated subprocess checks all three split receipts against the full M2 `EvidenceRef` read set before the M1/M2 byte-verification preflight opens any source text. Each receipt binds the M1 manifest version and M2 work/edition/witness lineage, exact text object/layer, license basis, the exact requested purpose, evidence URIs, two reviewers and an independent adjudicator.
- Missing, pending, denied, revoked, expired, scope-mismatched, scan/facsimile, or CC BY-NC-SA/non-commercial-only rights receipts fail closed. A public-domain scan does not clear a separately created transcription; an upstream dataset's license declaration does not automatically clear every aggregated source. Language-model permission does not imply structural-model permission, or vice versa.
- Rights receipts are auditable human-reviewed attestations, not cryptographic proof of reviewer identity. Their exact file digests and receipt IDs are preserved in the training report.
- Derives training text only from exact M2 Gold byte spans after resolving their M1 EvidenceRef chunks and rechecking each span digest.
- Train, validation and locked-test use separate admission files and the existing isolated native Gold preflight. The learner loads train/validation only.
- The checkpoint is SHA-256 sealed before a separate evaluator process opens locked-test labels/admissions and resolves locked-test M1 text. The locked-test rights receipt is checked against M2 metadata before that evaluator resolves any M1 text.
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
  --train-rights-receipts artifacts/train-rights.jsonl \
  --validation-rights-receipts artifacts/dev-rights.jsonl \
  --test-rights-receipts artifacts/test-rights.jsonl \
  --m1-database artifacts/m1-evidence.sqlite3 \
  --checkpoint artifacts/classiang-native-language.pt \
  --report artifacts/classiang-native-language-report.json
```

The trainer resolves each distinct M1 chunk once per epoch, slices only the exact M2 byte spans, rechecks their SHA-256 digests, and uses overlapping byte windows. Window overlap preserves every adjacent next-byte target. Batch memory is bounded by batch_size multiplied by max_seq_len.

## Scope

This is an admitted-data language training route, not a cross-modal joint trainer. It does not train on upstream candidates, fabricate text/structure pairs, or claim that lower perplexity proves historical understanding. The structure encoder currently uses a separate manual-gradient implementation; formal differentiable alignment/joint optimization remains a distinct E-stage gate.


## Rights receipt format

Each JSONL row is a schema-v1 `TrainingRightsReceipt` with:
- `receipt_id`, `document_id`, and exact `source_version` (`manifest-sha256:<64 lowercase hex>`);
- `source_lineage` as the M2 work/edition/witness triple;
- `object_kind` (`project_transcription`, `licensed_dataset_text`, `public_domain_text`, or `database_text`), `object_id`, and `textual_layer`;
- `license_id`, `decision: approved`, `allowed_uses` including the exact requested model purpose (`native_language_model_training` or `native_structural_model_training`), and a documented `rights_basis`;
- authoritative `evidence_uris`, at least two distinct `reviewer_ids`, an independent `adjudicator_id`, timezone-aware `reviewed_at`, optional `expires_at` / `revoked_at`, and `noncommercial_only`.

The train, validation, and locked-test receipt files are separate. An isolated shared rights-preflight process checks all three before the native M1/M2 evidence preflight resolves source text. The native structural preflight independently repeats the check, and the locked-test evaluator opens only the test receipt after checkpoint sealing and checks its digest before and after evaluation. Receipt coverage must exactly match the M1 documents backing the split's Gold spans.

The gate is deliberately conservative: it rejects non-commercial-only licenses for unrestricted training. It does not infer permission from a scan's public-domain status, an upstream repository's broad declaration, or an M19 adjudication. A human rights reviewer must make the source-object-specific decision and retain supporting evidence. This schema does not authenticate reviewer identity cryptographically; it records an auditable review decision.
