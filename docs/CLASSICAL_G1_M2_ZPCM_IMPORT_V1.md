# Classical G1 → M2 ZPCM candidate import — 2026-12-03

## Purpose

Persist the 13 conditional G1 content-review results as typed M2 `SemanticUnitCandidate` events in the existing append-only ZPCM domain-event store. This is a deliberately lower-cost handoff than creating formal Gold extraction annotations: candidates remain unresolved, and no training split or Gold status is assigned.

## Immutable inputs

The import workflow pins:
- successful G1 run `47031086532`, request `20261203-classical-g1-claims-resume-02`;
- successful M1 acquisition run `46673848238`, artifact `classical-source-text-seed-candidates-m1`.

The request is owner-authored on `dev`. Before import, the workflow verifies that both runs succeeded, the exact G1 and M1 artifacts exist and are unexpired, and the acquisition PR #665 is merged into `dev`.

## Import contract

- Revalidate all 13 G1 results against their single blind-review attestation and append-only invocation journal.
- Recompute each annotation result digest and bind it to the exact invocation ID, prompt digest, input digest and G1 request digest.
- Verify the complete M1 document manifest for every referenced source document.
- Re-resolve canonical M1 chunks and recompute exact absolute UTF-8 quote bytes, chunk identity, chunk bounds, contiguous subspans and subspan SHA-256.
- Build 13 typed `SemanticUnitCandidate` objects using the existing M2 contract.
- Persist them in one bounded call to `PersistentSemanticUnitCandidateStore.record_candidates` under ZPCM scope `classical-g1-candidates`.
- Read every candidate and receipt back from the ZPCM store before the workflow can succeed.

## Candidate state

All imported candidates are:
- `kind=UNKNOWN`
- `grounding_status=UNRESOLVED`
- `epistemic_status=UNKNOWN`
- `truth_status=UNKNOWN`
- no canonical key, inferred relation or calibrated probability.

The G1 claim is retained as a typed text attribute with the same M1 EvidenceRefs. Exact quote-level spans and G1 source lineage are preserved in a sidecar because the M2 semantic-unit candidate contract references immutable chunks rather than itself acting as a formal GoldUnitEvidenceSpan.

## Explicit non-admission boundary

This import does not:
- produce `AnnotatedExtractionRecord` or `GoldUnitEvidenceSpan` records;
- authenticate a physical edition or manuscript witness;
- provide a human-authorized, source-specific rights receipt;
- assign train/dev/locked-test splits;
- admit Gold or make any record training-eligible.

The 13 G1 decisions are all conditional. The import keeps them as unresolved M2 candidates instead of converting conditional text claims into facts.

## Known source-span anomaly

The existing Xici lower candidate span begins with `易》穷则变` and omits the opening title bracket `《` in the candidate quote selection. The source bytes are not modified. The sidecar carries an explicit locator anomaly requiring correction/review before any later Gold span admission.

## Output artifact

The canonical workflow emits:
- `m2-g1-candidates-zpcm.sqlite3`: persisted ZPCM domain-event database;
- `m2-semantic-unit-candidates.jsonl`: 13 typed M2 candidate objects;
- `m2-candidate-store-receipts.jsonl`: 13 append/read-back receipts;
- `m2-g1-candidate-review-sidecar.jsonl`: quote spans, M1 subspans, G1 attestations, source lineage and locator anomaly;
- G1 output, unit input, invocation journal and request snapshot;
- exact M1 SQLite database and a summary.

A successful import proves that these 13 unresolved candidate events exist in ZPCM and that their M1 references replay. It does not prove formal Gold admission or rights clearance.
