# Classiang Gold source-rights admission v3
> **Current policy update (2026-12-03):** Source-use authorization is now AI-delegated under the project owner's authority. This v1 document remains historical for its original wording; apply [AI Rights Authorization v2](CLASSIANG_AI_RIGHTS_AUTHORIZATION_V2.md) wherever it describes human rights reviewers or prohibits AI-issued internal authorization.


This document describes the non-M1/M2 source-rights gate for the text-span Gold trainer and the native graph/label CLI.

## Text-span Gold manifest v3

Manifest v2 is not training-authorizing. The validator rejects v2 manifests; the two booleans `license_verified` and `training_use_allowed` are no longer accepted as rights evidence.

A v3 manifest contains:
- three physically separate datasets: `train`, `dev`, and `locked_test`;
- a source row for every source used by the splits;
- a relative path and SHA-256 for each exact source transcription object;
- source identity, family, source URI, license identifier, textual layer, and edition/witness identity;
- a separate `rights_receipts` JSONL path and SHA-256;
- `source_start_byte` and `source_end_byte` on every example, proving that its `text` is the exact UTF-8 slice of the declared source object.

Each source row has exactly these fields:

```json
{
  "source_id": "stable-source-id",
  "source_family_id": "stable-source-family",
  "source_uri": "https://catalog.example/source",
  "license_id": "CC0-1.0",
  "source_object_path": "source-objects/source.txt",
  "source_object_id": "transcription-object-id",
  "source_content_sha256": "64 lowercase hex characters",
  "textual_layer": "diplomatic-transcription",
  "edition_or_witness_id": "edition-or-witness-id"
}
```

Eligible text layers are `received-base-text-only`, `diplomatic-transcription`, `critical-edition-text`, and `normalized-text`. Scans/facsimiles are not text-training objects. Non-commercial-only licenses and receipts are rejected.

Each JSONL receipt repeats the exact source identity and object digest, and adds:
- an explicit `split_scope` bound to exactly one of `train`, `dev`, or `locked_test` for text data (native graph training uses `graph_input`); a source receipt cannot be carried into another split without re-review.
- `decision: approved`;
- `allowed_uses` containing the exact purpose `classiang_text_span_training`;
- a rights basis and one or more HTTP(S) evidence URIs;
- two distinct reviewers and a separate adjudicator;
- a timezone-aware review time, optional expiry, and revocation time;
- `noncommercial_only: false`.

Missing, extra, mismatched, expired, revoked, pending, denied, wrong-purpose, mutated, or non-commercial-only receipts fail closed. Each example's source byte offsets are checked against the actual transcription bytes; a record cannot merely claim a source ID while carrying fabricated or altered text. The validator hashes the exact source-object bytes and receipt JSONL bytes. It checks receipts in a short-lived admission process before the trainer loads train/dev text. The trainer rechecks the manifest and receipt snapshots; the independent locked-test evaluator revalidates the source objects and rights receipts before and after loading/evaluating locked-test.

## Native graph + label CLI

The low-level native CLI requires an explicit `--input-profile`:

- `source_rights_admitted`: requires `--rights-manifest`. The separate `prototype.classiang_native_graph_rights` preflight binds graph and label byte digests, all EvidenceRef IDs, source identity/family/license, exact source-object bytes, and receipts for `classiang_native_graph_training`. The preflight is rerun before parsing, after parsing, and after training.
- `synthetic_fixture`: requires `--synthetic-fixture-reason`, forbids a rights manifest, and accepts only `synthetic:` evidence source IDs and source-family IDs. Reports explicitly set `historical_gold_claim: false`.
- `untrusted`: rejected for training.

The graph-rights manifest has schema version 1, profile `source_rights_admitted_graph`, graph/label SHA-256 values (and validation graph/label hashes when supplied), source rows with exact `evidence_ids`, and a source-rights receipt JSONL descriptor. A receipt for one source or training purpose cannot authorize another. A text-span training grant alone does not authorize candidate graph export or native graph training; each must appear explicitly in `allowed_uses`.

Pure in-memory algorithm functions remain available for synthetic engineering tests. They do not confer historical Gold provenance.

## Trust boundary

These are auditable human-reviewed attestations, not cryptographic proof of reviewer identity, ownership, or legal interpretation. A successful gate proves that the supplied records are internally consistent with the declared source objects, evidence, purpose, and review process; it does not independently establish legal title or semantic truth. No source is automatically promoted to Gold by code.


## Generic research text learner boundary

The generic file-based research/feedback entrypoints are deliberately not alternate Gold admission paths:

- `python -m prototype.classiang_learning` requires `--input-profile synthetic_fixture` and every record's `source_id` must use the `synthetic:` namespace.
- `train_deploy_workflow(..., input_profile="synthetic_fixture")` applies the same check to both the base dataset and reviewed-feedback records. Its report states `historical_gold_claim: false`.
- Source-derived or historical text is rejected by these file-based research entrypoints. It must enter through `classiang_dataset_manifest.py` schema v3 and `classiang_gold_train.py`, with exact source-object bytes, byte spans, rights receipts and split scopes.
- The `synthetic_fixture` profile and `synthetic:` namespace are caller-declared guardrails, not cryptographic or independent proof of synthetic origin, ownership or rights. They prevent accidental routing of ordinary source IDs through this research path; intentionally relabeling source text as synthetic remains prohibited and is not a rights workaround.
- Pure in-memory algorithm primitives remain available for controlled synthetic engineering tests; using them does not confer source provenance, rights admission or Gold status.
