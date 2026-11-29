# Classiang Gold Dataset Admission Contract v2

## Purpose and trust boundaries

This is the mandatory admission contract for source-grounded Classiang text corpora. Train, dev and locked-test records remain in three physically separate files; the learner loads train/dev only and a separate evaluator reads locked-test only after checkpoint sealing.

The v2 manifest no longer accepts **license_verified** or **training_use_allowed** booleans. Those declarations are not proof of a rights decision. Every source object used in every split must have an exact, purpose-specific human-reviewed rights receipt. This text-manifest contract is separate from the M1/M2 document-and-witness receipts used by the native model path; do not substitute one for the other.

A receipt is an auditable human attestation, not cryptographic proof of reviewer identity and not independent legal advice. Source authenticity, transcription accuracy, copyright/licensing, annotation correctness and model-use scope remain separate decisions.

## Manifest schema

The UTF-8 JSON manifest contains exactly:

- schema_version: 2
- datasets: exactly train, dev, locked_test; each with path and sha256
- split_policy: source_family_disjoint_v2
- sources[]: exact immutable source-object metadata:
  - source_id, source_family_id, source_uri
  - source_object_id, source_version (sha256: plus 64 lowercase hex digits)
  - textual_layer, edition_witness_id, license_id
- groups[]: group_id, source_id, split, annotation_status
- rights_receipts: path and sha256 for a UTF-8 JSONL receipt file

The source URI must be an absolute HTTP(S) URI. The object version is the digest of the immutable project transcription/object, not the split JSON file. Dataset manifests continue to digest each exact split file separately.

## Source-rights receipt JSONL

There must be exactly one receipt for each (source_id, split) pair referenced by groups, and no extra receipts. A receipt contains exactly:

- Identity: schema_version 1, receipt_id, source_id, source_family_id, source_object_id, source_version, textual_layer, edition_witness_id, license_id.
- Decision: decision approved, allowed_uses containing only the exact purpose classiang_text_span_training, split_scope equal to train/dev/locked_test, and a non-empty rights_basis.
- Evidence and review: non-empty absolute HTTP(S) evidence_uris, at least two distinct reviewer_ids, and an independent adjudicator_id.
- Lifecycle: timezone-aware reviewed_at, nullable expires_at, nullable revoked_at, and noncommercial_only false.

The receipt's source identity fields must match the source entry byte-for-byte. Missing, extra, pending, denied, expired, revoked, non-commercial-only, wrong-purpose, wrong-split or mismatched receipts fail closed. A permission for this span learner does not authorize the structural learner, a language-model family, or a downstream use.

## Preflight and execution

Run the metadata-only rights check before any split text is opened:

\`\`\`bash
python -m prototype.source_rights_receipts preflight-manifest --manifest path/to/manifest.json
python -m prototype.classiang_dataset_manifest path/to/manifest.json --json
\`\`\`

Then train:

\`\`\`bash
python -m prototype.classiang_gold_train path/to/manifest.json \\
  --checkpoint artifacts/classiang-gold-text.json \\
  --report artifacts/classiang-gold-training-report.json
\`\`\`

The admission process checks source receipts before reading split data. The learner rechecks the exact manifest/receipt digests before and after loading train/dev and before checkpoint sealing. The separate locked-test evaluator rechecks the same manifest and rights snapshot before and after opening locked-test data.

The locked evaluator receives the manifest path, sealed manifest digest, rights receipt path/digest, locked-test dataset digest, and checkpoint digest. Any snapshot mutation fails closed. The learner process never reads locked-test records.

## Existing code reuse

Do not create another Gold store or evidence pipeline. Reuse streaming_evidence_ingest, evidence_ref_resolver, m2_extraction_dataset, m2_gold_evidence_verifier, and current M19/M1/M2 admission interfaces for their existing responsibilities. This source-rights module is the additional receipt contract for the manifest-v2 and graph+labels paths that do not carry M1/M2 identity tuples.

## Standalone SymbolGraph + labels CLI

Pure in-memory learner functions remain usable by synthetic unit tests. The file-based CLI now requires an explicit --input-profile:

- synthetic_research: labels the input as synthetic/research data; no historical Gold claim is made.
- source_rights_admitted: requires --rights-receipts; every evidence source in the graph and every evidence ID consumed by label files must be covered by one graph_input receipt whose only allowed use is classiang_native_graph_label_training.

Every graph artifact must declare input_profile=synthetic_research or input_profile=source_rights_admitted to match the selected CLI profile. Every graph evidence item in the source-rights profile must include source_object_id, source_version, textual_layer, and edition_witness_id in addition to its stable source identity. The rights gate runs in a short-lived subprocess before graph/label loading and seals graph, labels and receipt digests. Inputs without sufficient identity metadata are untrusted and cannot pass the source-rights profile.

Synthetic example:

\`\`\`bash
python -m prototype.classiang_native_learning graph.json labels.jsonl --input-profile synthetic_research
\`\`\`

Use --input-profile source_rights_admitted --rights-receipts rights.jsonl only when every source-specific receipt has been reviewed and issued for the structural graph/label training purpose.

Synthetic fixtures remain synthetic. They must never be promoted to historical Gold by a manifest flag, generated interpretation, or passing CI run.
