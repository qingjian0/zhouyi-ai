# Classiang Gold tiered admission v1

Status: schema v4 implementation. This policy adds a practical first admission tier without weakening source identity, exact-text integrity, split isolation, or explicit training-use authorization.

## Why tiers

The previous file-based manifest v3 required the same heavy annotation and rights-review cardinality for every use. That is appropriate for a high-confidence benchmark, but it unnecessarily blocks lower-risk, exploratory supervised training. Schema v4 distinguishes the intended level of evidence instead of treating every record as either fully adjudicated or unusable.

## Tiers

| Tier | Minimum annotation review | Context / source evidence | Permitted interpretation |
|---|---|---|---|
| G1 — practical | One named human reviewer; no adjudicator | Supplied excerpt is checked against the immutable UTF-8 source object and exact byte span. Full-context and scan/witness verification are not mandatory. | Exploratory training only; not benchmark Gold |
| G2 — reviewed | Two distinct reviewers and a separate adjudicator | Full-context review is recorded. A scan is not mandatory where the declared source/transcription chain is otherwise sufficiently reliable. | Higher-confidence supervised training; not automatically benchmark-grade |
| G3 — source-verified | G2 review | Source witness / edition correspondence is explicitly verified. | Eligible to support benchmark-grade locked-test evaluation |

The tier is explicit per review group. A source referenced by groups at more than one tier receives a rights attestation at the highest tier required by those groups.

## Requirements retained at every tier

- An immutable source transcription object with exact SHA-256, work/source identity, source-family identity, edition/witness identity, textual layer and source URI.
- Each training example's text must equal the exact UTF-8 source-object byte slice identified by source_start_byte and source_end_byte.
- A source-specific, purpose-specific rights receipt must explicitly approve classiang_text_span_training, identify its rights basis and supporting HTTP(S) evidence, and remain unexpired and unrevoked.
- The receipt's split scope must exactly match the source's split; a permission for one purpose or split does not authorize another.
- Train, dev and locked-test remain three physically separate files; source families remain disjoint across splits.
- Reviewer identities are recorded, not synthesized. Missing approval, missing rights evidence, non-commercial-only restrictions, changed source bytes, or split leakage still fail admission.

G1 relaxes the number of reviewers and the context/edition corroboration required for an exploratory annotation. It does not turn an AI suggestion into a human review, authorize unlicensed material, or accept invented/altered source text.

## Manifest schema v4

Schema v4 adds:

- top-level tier_policy: "classiang-gold-tiers-v1";
- each groups row carries admission_tier, reviewer_ids, adjudicator_id, context_reviewed, and witness_verified;
- each source rights receipt uses one reviewer and a null adjudicator for G1; G2/G3 retain two distinct rights reviewers plus a separate adjudicator.

Example G1 group:

```json
{
  "group_id": "laozi-chapter-01",
  "source_id": "laozi-received-text",
  "split": "train",
  "annotation_status": "human_reviewed",
  "admission_tier": "G1",
  "reviewer_ids": ["reviewer-01"],
  "adjudicator_id": null,
  "context_reviewed": false,
  "witness_verified": false
}
```

Schema v3 remains supported with its existing strict behavior. Schema v2 remains rejected. The trainer and isolated locked-test evaluator accept v3 and v4 and report the policy used. For v4, only a locked-test set whose every group is G3 is reported as benchmark; G1/G2 locked-test metrics are exploratory_only.

## Training

Validate:

```bash
python -m prototype.classiang_dataset_manifest path/to/manifest-v4.json --json
```

Train:

```bash
python -m prototype.classiang_gold_train path/to/manifest-v4.json \
  --checkpoint artifacts/classiang-gold-text.json \
  --report artifacts/classiang-gold-training-report.json
```

The trainer still loads train/dev only. It seals the checkpoint and delegates locked-test evaluation to a separate read-only process. Tier metadata is carried into both reports.

## Boundary with M1/M2 native training

This v4 contract applies to the file-based text/span learner (classiang_gold_train.py). It does not downgrade the separate M19/M1/M2 native language/structural training gates. Those paths continue to require byte-exact M2 evidence spans and their purpose-specific source-rights receipts under the existing native admission contracts.

## Migration and current data

Existing v3 manifests continue to validate under the original strict rules. New v4 manifests must explicitly record actual human review and source-rights decisions. No existing source candidate, AI pre-screen result, M19 queue packet, or synthetic fixture is automatically promoted by this schema change.

Current upstream candidate counts therefore remain candidate counts until actual G1/G2/G3 review records and valid source-specific permissions are supplied. In particular, the 141 AI-generated classical candidate claims remain non-Gold until individually reviewed and backed by eligible source objects and rights receipts.
