# Classiang Gold tiered admission v1
> **Current policy update (2026-12-03):** Source-use authorization is now AI-delegated under the project owner's authority. This v1 document remains historical for its original wording; apply [AI Rights Authorization v2](CLASSIANG_AI_RIGHTS_AUTHORIZATION_V2.md) wherever it describes human rights reviewers or prohibits AI-issued internal authorization.


Status: schema v5 adds AI content review while preserving source provenance, source-specific rights authorization, split isolation and the existing G1/G2/G3 quality thresholds. Schemas v3/v4 remain supported as historical human-review formats.

## Decision

Content/semantic review is performed by AI, not by mandatory human annotators. The G1/G2/G3 review cardinality remains unchanged, with AI reviewers and an AI adjudicator replacing the former human content-review roles. **Rights authorization is a separate gate and is not converted into AI approval.** The existing human rights-review and source-specific receipt process remains in force.

## Tiers

| Tier | AI content review | Context / source evidence | Permitted interpretation |
|---|---|---|---|
| G1 — practical | One blind AI reviewer; no adjudicator | Exact UTF-8 source-object byte span is checked. Full-context and witness verification are not mandatory. | Exploratory training only; not benchmark Gold |
| G2 — reviewed | Two blind AI reviews from distinct invocations, then a separate AI adjudicator | Full-context review is recorded. A scan is not mandatory where the declared source/transcription chain is sufficiently reliable. | Higher-confidence supervised training; not automatically benchmark-grade |
| G3 — source-verified | G2 AI review | Source witness / edition correspondence is explicitly verified from an identified, traceable source. | Eligible to support benchmark-grade locked-test evaluation |

The tier is explicit per review group. A source referenced by groups at more than one tier receives a rights attestation at the highest tier required by those groups. The rights receipt's reviewer cardinality is unchanged: G1 uses one named human rights reviewer; G2/G3 use two distinct human rights reviewers plus a separate rights adjudicator.

## Requirements retained at every tier

- An immutable source transcription object with exact SHA-256, work/source identity, source-family identity, edition/witness identity, textual layer and source URI.
- Each training example's text must equal the exact UTF-8 source-object byte slice identified by source_start_byte and source_end_byte.
- AI review evidence records role, reviewer ID, provider/model/version, invocation ID, prompt/input/output SHA-256, timestamp, result digest, and whether earlier reviews were visible.
- Primary AI reviews are blind to each other's result. The adjudicator is a separate invocation and receives both completed primary results.
- For G2/G3, two distinct AI reviewer identities and invocations plus a separate AI adjudication are mandatory. For G1, one AI reviewer and no adjudication are required.
- G2/G3 retain full-context review; G3 also retains explicit witness/edition verification.
- A source-specific, purpose-specific **human-authorized rights receipt** must explicitly approve `classiang_text_span_training`, identify its rights basis and supporting HTTP(S) evidence, and remain unexpired and unrevoked.
- The receipt's split scope must exactly match the source's split; a permission for one purpose or split does not authorize another.
- Train, dev and locked-test remain three physically separate files; source families remain disjoint across splits.

AI invocation metadata and hashes provide traceability and detect content changes. They do not cryptographically prove that a model ran, establish model identity, authenticate a printed edition, establish copyright ownership, or grant permission. Missing rights approval, missing rights evidence, non-commercial-only restrictions, changed source bytes, invalid AI review evidence, or split leakage still fail admission.

## Manifest schema v5

Schema v5 retains top-level `tier_policy: "classiang-gold-tiers-v1"`. Each group records:

- `annotation_status: "ai_reviewed"`;
- `admission_tier`, `context_reviewed`, and `witness_verified`;
- `ai_review_attestations`, containing the required independent reviewer(s) and, for G2/G3, a separate adjudicator.

Every primary review input digest is bound to the exact source-object digest and the group's dataset examples. The adjudicator input digest is bound to that same review input plus the primary output digests. Each output digest is recomputed over its structured result. The validator rejects reused invocation IDs, visible prior reviews during primary review, missing reviewer/adjudicator roles, and changed inputs/results.

Example v5 G1 group (attestation fields abbreviated):

```json
{
  "group_id": "laozi-chapter-01",
  "source_id": "laozi-received-text",
  "split": "train",
  "annotation_status": "ai_reviewed",
  "admission_tier": "G1",
  "context_reviewed": false,
  "witness_verified": false,
  "ai_review_attestations": [
    {
      "role": "independent_reviewer",
      "reviewer_id": "ai-reviewer-01",
      "provider": "provider-id",
      "model_id": "model-id",
      "model_version": "pinned-version",
      "invocation_id": "unique-invocation-id",
      "prompt_sha256": "…",
      "input_sha256": "…",
      "output_sha256": "…",
      "reviewed_at": "2026-12-01T06:00:00Z",
      "prior_reviews_visible": false,
      "result": {}
    }
  ]
}
```

Schema v3/v4 remain accepted with their historical human-review semantics. Schema v2 remains rejected. The trainer and isolated locked-test evaluator accept v3, v4 and v5. For v4/v5, only a locked-test set whose every group is G3 is reported as benchmark; G1/G2 locked-test metrics are `exploratory_only`.

## Training

Validate:

```bash
python -m prototype.classiang_dataset_manifest path/to/manifest-v5.json --json
```

Train:

```bash
python -m prototype.classiang_gold_train path/to/manifest-v5.json \
  --checkpoint artifacts/classiang-gold-text.json \
  --report artifacts/classiang-gold-training-report.json
```

The trainer still loads train/dev only. It seals the checkpoint and delegates locked-test evaluation to a separate read-only process. Tier and content-review-mode metadata are carried into reports.

## Boundary with M1/M2 native training

Schema v5 covers the file-based text/span learner (`classiang_gold_train.py`). The native M19/M1/M2 route uses its own AI review packet and state machine, but still requires source verification, byte-exact M2 evidence spans, separate human-authorized source-rights receipts and M62 admission. AI content adjudication does not bypass these gates.

## Migration and current data

Existing v3/v4 manifests continue to validate under their original human-review contracts. New v5 manifests use AI content review. Rights receipts retain their existing human authorization requirements in all versions. No source candidate, AI pre-screen result, M19 queue packet, or synthetic fixture is automatically promoted by this schema change.

Current upstream candidate counts remain candidate counts until each record has valid AI review evidence, verified source provenance, exact evidence spans, and valid source-specific rights authorization. The existing 141 AI-generated classical candidate claims remain non-Gold until those conditions are met.
