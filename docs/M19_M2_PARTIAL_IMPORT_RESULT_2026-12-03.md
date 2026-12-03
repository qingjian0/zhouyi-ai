# M19 → M2 partial import result (2026-12-03)

## Execution provenance

- Import workflow run: [47096527274](https://github.com/qingjian0/zhouyi-ai/actions/runs/47096527274) — completed successfully.
- Import request: `20261203-m19-m2-partial-02`.
- Output artifact: `m19-m2-candidates-20261203-m19-m2-partial-02` (artifact ID `15712193935`).
- Artifact ZIP SHA-256: `168a06b27be76eee38276a0c4c21b586d5bf028ddde619eb482bcb30ead2d244`.
- Queue manifest SHA-256: `8d2927917cb56b0d89838c29cb768f48849601b620fee30299844b36ebe057e3`.
- Acquisition: run `46673848238`, merged PR `#665`.
- CC0 M19 review: run `47083048126`, request `20261203-cc0-batch-05`.
- CC BY-SA 4.0 M19 review: run `47083066609`, request `20261203-cc-by-sa-batch-04`.

## Verified import totals

| Check | Result |
|---|---:|
| Completed M19 output rows validated | 21 |
| Invocation checkpoints validated | 92 |
| Decision: accept | 13 |
| Decision: conditional | 7 |
| Decision: abstain | 1 |
| M1 document manifests fully reverified | 2 |
| M1 complete-record spans reverified | 21 |
| M2 unresolved SemanticUnitCandidate records persisted | 20 |
| Append-only ZPCM candidate events | 20 |
| Candidate-store receipts | 20 |
| Non-candidate outcomes retained | 1 |

The two M1 documents are:

- `upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578` — manifest SHA-256 `5c0c97d89e353c64856c7a3a5e76ea584ff5abfe75af996201cff9acf14502b0`.
- `upstream-candidate:ect-krp:xunzi:ece9ea6485737152` — manifest SHA-256 `bc94384f1915509386f6605e8fa1c75f51bd9775341f4b848ce3ac404ca9b715`.

The single abstention is `classical16:zhouyi_jing:zhouyi#2`; it is retained in `m19-noncandidate-outcomes.jsonl`, not silently discarded or imported as a positive candidate.

## Independent artifact read-back

The downloaded ZIP was inspected after workflow success:

- 20 candidate JSONL rows, 20 sidecars, 20 receipts and 20 unique record IDs.
- All 20 candidates have `kind=UNKNOWN`, `grounding_status=UNRESOLVED`, `epistemic_status=UNKNOWN`, and `truth_status=UNKNOWN`.
- SQLite `PRAGMA integrity_check` returned `ok`.
- SQLite contains exactly 20 `m2_semantic_unit_candidate` events in scope `classical-m19-candidates`.
- All 20 event IDs match the candidate IDs; all 20 payload digests match; all 20 event IDs match the exported candidate-store receipts.
- Importer read-back checks for every candidate and receipt completed successfully before artifact upload.

## Admission boundary

This import is an M2 candidate-persistence milestone, **not Gold admission**:

- Gold-admitted: 0.
- Claim-level `GoldUnitEvidenceSpan` records admitted: 0.
- Training-eligible: 0.
- Physical witnesses authenticated: 0.
- Rights receipts attached to this import: 0.

All candidates remain unresolved. Source/witness authentication, source-specific rights authorization, exact claim-level byte spans, annotation review/adjudication, split assignment and Gold/M62 admission remain separate gates. The import does not assert that the received digital text is a verified edition or witness.

## Corrective change

The first import attempt stopped because the importer compared the full internal `ReviewAssessment` object (which includes `case_id`) against the compact five-field snapshot intentionally emitted by the M19 executor. PR [#693](https://github.com/qingjian0/zhouyi-ai/pull/693) added an explicit serializer matching that snapshot and a regression test. The retry reused the existing pinned M19 artifacts; it made no additional provider calls.


## Rights-bound retry (request 03)

A second import of the same pinned M19 results was run after the source-specific rights ledger and importer binding were merged.

- Workflow: [47100124201](https://github.com/qingjian0/zhouyi-ai/actions/runs/47100124201) — completed successfully.
- Request: `20261203-m19-m2-partial-03`.
- Artifact: `m19-m2-candidates-20261203-m19-m2-partial-03` (ID `15715532933`).
- Artifact ZIP SHA-256: `6d036b316d1b00822b9512cd40496cc09ccd0ce99c37c7c3616f90eab3388aeb`.
- Rights ledger SHA-256: `04714000e642cba1b892a88ccd0e9f5314e63b2a2251a304e0ab9f011fabd997`.

| Rights binding check | Result |
|---|---:|
| Valid source-specific G1 receipts in ledger | 8 |
| Exact M1 source documents matched for this batch | 2 |
| M2 candidates with an attached rights receipt | 20/20 |
| Zhouyi candidates bound to Gujilab CC0 receipt | 11 |
| Xunzi candidates bound to ECT-KRP CC BY-SA 4.0 receipt | 9 |

The candidate derivation references now include the matched receipt ID and the SHA-256 of the exact rights ledger file. The importer validates the complete ledger for the required text-span-training use, then matches each candidate's M1 document ID, manifest version, work ID and pinned upstream commit before attaching a receipt.

Independent artifact read-back confirmed 20 candidate records, 20 sidecars, 20 append-only ZPCM receipts, 20 ZPCM events, SQLite integrity `ok`, exact event/receipt ID equality and matching payload digests.

**Admission status is unchanged:** 0 Gold-admitted, 0 claim-level `GoldUnitEvidenceSpan` records admitted, 0 training-eligible, 0 physical witnesses authenticated. All 20 candidates remain `kind=UNKNOWN`, `grounding_status=UNRESOLVED`, `epistemic_status=UNKNOWN`, `truth_status=UNKNOWN`. Rights authorization is now bound and verified; it does not authenticate the historical edition or witness and cannot replace source verification or claim-level Gold adjudication. No new model-provider calls were made; the retry reused the pinned M19 outputs.
