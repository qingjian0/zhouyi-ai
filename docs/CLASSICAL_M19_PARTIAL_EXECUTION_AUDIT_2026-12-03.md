# M19 partial execution audit — 2026-12-03

## Executive result

The existing 16-work M19 queue and its M1 evidence were reused. The two resumed license-cohort executions produced **21 complete M19 review packets** before the DeepSeek API began returning HTTP 402 (Insufficient Balance):

- CC0: 12 complete packets.
- CC BY-SA 4.0: 9 complete packets.
- Every complete packet contains two primary AI review attestations and a separate adjudicator invocation.
- All 21 packets remain `source_unverified`, with `source_not_verified` as the remaining M19 blocker.
- Gold admitted: **0**. Training eligible: **0**.

This is a partial, checkpoint-preserving execution result. It is not a claim that the 756-row queue is complete.

## Immutable queue and M1 baseline

The acquisition artifact from workflow run [46673848238](https://github.com/qingjian0/zhouyi-ai/actions/runs/46673848238) pins the existing queue:

| Measure | Result |
|---|---:|
| Works | 16 |
| Queue records | 756 |
| CC0-1.0 records | 535 |
| CC BY-SA 4.0 records | 221 |
| M1 document manifests recomputed | 104/104 |
| M1 evidence chunks checked | 7,992 |
| Queue records reconstructed byte-for-byte | 756/756 |
| Missing chunks / broken record spans / manifest mismatches | 0 |

The immutable acquisition manifest is not rewritten to reflect later execution. This report records the subsequent partial execution separately.

## Resumed M19 execution artifacts

| Cohort | Workflow run | Artifact | Complete rows | Result |
|---|---:|---:|---:|---|
| CC0 | [47083048126](https://github.com/qingjian0/zhouyi-ai/actions/runs/47083048126) | `15706702780` | 12 | HTTP 402 after partial completion |
| CC BY-SA 4.0 | [47083066609](https://github.com/qingjian0/zhouyi-ai/actions/runs/47083066609) | `15706373537` | 9 | HTTP 402 after partial completion |

Artifact-level checks:

- 21 completed rows across both cohorts.
- 21/21 completed rows have two primary review records and a separate adjudicator invocation ID.
- 12/12 CC0 rows and 9/9 CC BY-SA rows have `m19_assessment.status=source_unverified`.
- All 21 have `gold_admitted=false` and `training_eligible=false`.
- No duplicate completed `case_id` values were found.
- The two append-only invocation journals contain 92 unique invocation IDs: 46 reviewer-A calls, 25 reviewer-B calls and 21 adjudicator calls.
- The journals cover 46 distinct queue cases. The remaining checkpoints are partial role calls for tasks that did not reach a complete adjudicated packet.
- Provider usage-token and per-call cost fields are absent from these journals. Do not interpret missing usage as zero cost.

The run logs identify the stopping failure as HTTP 402 / Insufficient Balance. This is a provider-account balance failure, not a schema or network retry condition. No further paid model retries should be launched until the existing cost ceiling can be reconciled and provider balance is restored or a separately authorized provider is configured.

## Reuse of completed G1 and M2 work

The existing G1 run [47031086532](https://github.com/qingjian0/zhouyi-ai/actions/runs/47031086532) completed:

- 16 candidate suggestions grouped into 13 review units.
- 13/13 AI content reviews completed.
- 13 conditional decisions.
- 0 Gold-admitted and 0 training-eligible.

The corrected M2 import run [47066685614](https://github.com/qingjian0/zhouyi-ai/actions/runs/47066685614) persisted 13 typed `SemanticUnitCandidate` events and read back 13 receipts. All remain unresolved:

- `kind=UNKNOWN`
- `grounding_status=UNRESOLVED`
- `epistemic_status=UNKNOWN`
- `truth_status=UNKNOWN`

The existing [G1 supplemental AI audit](CLASSICAL_G1_SUPPLEMENTAL_AI_AUDIT_2026-12-03.md) already records the 13-unit / 16-suggestion claim-level review and exact-span corrections. It is explicitly non-blind and is not relabelled as formal G2.

## Rights and source-provenance holds

The M19 outputs correctly preserve source uncertainty. A byte-exact M1 match does not authenticate a historical edition or physical witness.

The pinned Gujilab repository license declares the structured `output/` data CC0 and describes the underlying classical source texts as public domain. Its README also identifies ctext.org as the source of some Zhouyi and Shangshu gap fills. The six exact ctext-filled M1 records documented in [the ctext lineage audit](CLASSICAL_M1_CTEXT_LINEAGE_RIGHTS_HOLDS_2026-12-03.md) remain held; four map to the current M19 queue. Do not let the repository-wide CC0 declaration silently override those exact lineage exceptions.

ECT-KRP's pinned repository declares CC BY-SA 4.0. Any project authorization must retain attribution, license links and modification notices, and must preserve the ShareAlike condition if an adapted material is publicly shared. Creative Commons' current AI-training guidance explains that whether license conditions apply to training and model outputs depends on the rights exercised, jurisdiction and whether an adaptation is shared. This report therefore does not convert the source declaration into unconditional legal clearance.

## Budget and execution guard

The user previously set a **CNY 5 maximum** for the 756-record AI-review effort. The 92 successful invocation checkpoints above do not contain provider usage or per-call cost, so the exact spend and remaining budget cannot be calculated from these artifacts. Do not start another paid batch or retry until cost reconciliation is available. This report makes no claim that the CNY 5 ceiling has been met.

## Next executable path

1. Preserve and reuse all 21 completed M19 packets and all 92 invocation checkpoints; never rerun completed calls.
2. Resolve the exact four in-queue ctext-filled records separately; keep them held until an independent source lineage is established.
3. Complete source-specific AI rights due diligence for the pinned CC0 and CC BY-SA source objects under the owner's delegated project decision authority, without claiming that an AI receipt grants third-party rights or overrides license terms.
4. Establish the G2-eligible digital source/transcription chain for records where a physical scan is not required; keep G3 witness verification separate.
5. Create formal M2 `GoldUnitEvidenceSpan` records and leakage-safe source-family splits only after the required source, rights and review gates pass.
6. Resume only unfinished M19 tasks after the provider balance and the CNY 5 cost ledger are reconciled.

## Trust boundary

AI review can make the project's internal content and source-use decisions under the owner's delegation. It cannot create third-party copyright permission, authenticate an unseen physical witness, or turn an unresolved source into a verified one. A receipt records the project's evidence-based decision and exact scope; it is not a grant of rights from an external rightsholder.
