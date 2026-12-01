# Classiang Gold Dataset Admission Contract v2 (historical)

> **Deprecated; schema v2 is rejected by the current validator.** This document is retained to explain the former human-reviewed manifest format. Do not create new manifests from this contract or use its v2 example for training. The current file-based pipeline accepts schema v3/v4 as legacy human-review formats and schema v5 for AI content review. New content-review data must use schema v5 and the G1/G2/G3 policy in [Classiang Gold tiered admission v1](CLASSIANG_GOLD_ADMISSION_TIERS_V1.md). Source-specific rights authorization remains a separate human-authorized gate in every version.

## Historical purpose

This document records the former v2 pre-training contract for source-grounded Classiang text corpora. Version 2 corrected a critical isolation flaw in the previous single-file layout: train, dev, and locked-test records had to live in three physically separate files. The learner process never opened the locked-test file.

The validator checks declared provenance, dataset digests, human-review status, source identity, and split isolation. It does **not** independently establish copyright ownership, interpret a license, verify annotation truth, or prove semantic generalization. Those remain human/legal review responsibilities.

## Manifest format

A UTF-8 JSON manifest contains exactly these top-level fields:

- `schema_version: 2`
- `datasets`: exactly `train`, `dev`, and `locked_test`; each entry contains `path` and `sha256`.
- `split_policy: "source_family_disjoint_v2"`
- `sources[]`: each source declares `source_id`, `source_family_id`, `source_uri`, `license_id`, `license_verified: true`, and `training_use_allowed: true`.
- `groups[]`: each document/near-duplicate group declares `group_id`, `source_id`, `split`, and `annotation_status: "human_reviewed"`.

Each split file uses the Classiang text dataset schema (`schema_version: 1`, `examples[]`). Every record must declare `group_id` explicitly. Its `source_id` must match the manifest group. All records for a group must appear in its assigned split file. Source families may appear in only one split. Dataset paths must be relative to the manifest, remain inside its directory, and point to three different files. The validator rejects digest mismatches, missing/unused sources or groups, mixed source identities, split leakage, unreviewed groups, and implicit group IDs.

Example shape:

```json
{
  "schema_version": 2,
  "datasets": {
    "train": {"path": "train.json", "sha256": "<64 lowercase hex characters>"},
    "dev": {"path": "dev.json", "sha256": "<64 lowercase hex characters>"},
    "locked_test": {"path": "locked-test.json", "sha256": "<64 lowercase hex characters>"}
  },
  "split_policy": "source_family_disjoint_v2",
  "sources": [
    {
      "source_id": "source-train",
      "source_family_id": "work-family-train",
      "source_uri": "https://example.invalid/source",
      "license_id": "public_domain",
      "license_verified": true,
      "training_use_allowed": true
    }
  ],
  "groups": [
    {
      "group_id": "train-group-001",
      "source_id": "source-train",
      "split": "train",
      "annotation_status": "human_reviewed"
    }
  ]
}
```

The example is illustrative only; a complete manifest must reference all three splits and all records.

## Historical command shape (not valid for schema v2 today)

The commands below are retained for historical context only. The current trainer rejects schema v2; use a schema-v5 manifest and the tiered admission contract linked above.

```bash
python -m prototype.classiang_dataset_manifest path/to/manifest.json --json

python -m prototype.classiang_gold_train path/to/manifest.json \\
  --checkpoint artifacts/classiang-gold-text.json \\
  --report artifacts/classiang-gold-training-report.json
```

The Gold trainer invokes the validator as a separate process before constructing the model. The trainer then loads **only** train and dev files, fits on train, evaluates on dev, saves the checkpoint, and fixes its SHA-256. Only after that does a separate read-only evaluator process load the locked-test file and the sealed checkpoint.

Locked evaluation is performed by:

```bash
python -m prototype.classiang_gold_evaluate \\
  --dataset path/to/locked-test.json \\
  --checkpoint artifacts/classiang-gold-text.json \\
  --expected-dataset-sha256 <manifest locked_test sha256> \\
  --expected-checkpoint-sha256 <sealed checkpoint sha256> \\
  --report artifacts/locked-test-report.json
```

A changed dataset or checkpoint digest fails closed. The evaluator does not update model parameters. The trainer's report records which splits each process loaded and the checkpoint/dataset digests.

## Admission policy

1. No v2 manifest validation, no Gold training.
2. No exact dataset digest match, no run.
3. No verified source license and explicit training-use approval, no admission.
4. No human-reviewed annotation group, no Gold admission.
5. No explicit group IDs, source identity match, or source-family isolation, no run.
6. Train/dev/locked-test must be different files; a single file containing all splits is not accepted.
7. The learner process must not load locked-test records. The locked evaluator runs only after checkpoint sealing.
8. Synthetic fixtures remain an engineering smoke-test tier and must never be promoted to historical Gold.

## Current data status

This v2 document is historical and no longer accepted by the current validator. The isolated training/evaluation entrypoints are executable engineering assets, but they do **not** imply that the repository contains a qualifying historical Gold corpus. Existing candidate sources and synthetic fixtures remain ineligible until AI content review at the applicable tier, source/witness and edition verification, exact evidence spans, source-specific human-authorized rights receipts, and split isolation are satisfied.

