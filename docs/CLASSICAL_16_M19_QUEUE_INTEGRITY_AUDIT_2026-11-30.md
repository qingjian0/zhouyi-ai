# Classical 16-work M19 queue: independent artifact integrity audit

Date: 2026-11-30  
Status: **Artifact integrity and candidate joins independently checked; all review tasks remain unreviewed and non-Gold.**

## Pinned artifact

- Workflow run: #4459 (run ID `46331513894`)
- Artifact: `classical-16-m19-review-queue` (artifact ID `15338166999`)
- Downloaded archive SHA-256: `5fc053aaa20c60b8326c41eb2d308993d6968cbc5274e021f6f8c0b52ab0896c`
- Queue ID: `zhouyi-ai.classical-16-m19-review-queue-v1`
- Candidate manifest SHA-256: `a6695aaaddaec6180cceb29304612f2f1cffed46edac15b88d03f88b42b2c84b`

The downloaded archive SHA-256 matches the digest already pinned in `data/classical_ai_candidate_m19_membership_audit_v1.json`.

## Queue integrity results

| Check | Result |
|---|---:|
| Review packets | 756 |
| Distinct case IDs | 756 |
| Works | 16 |
| CC0-1.0 records | 535 |
| CC BY-SA 4.0 records | 221 |
| Per-file SHA-256 / byte length vs manifest | Pass |
| Per-record UTF-8 byte length vs text | Pass, 756/756 |
| Per-record text SHA-256 | Pass, 756/756 |
| M1 record-span length and digest vs record text | Pass, 756/756 |
| M19 packet transcription equals record text | Pass, 756/756 |
| Duplicate case IDs / integrity errors | 0 / 0 |

The M1 record-span metadata is internally consistent with each record's text. This independent archive check did not download the M1 SQLite database, so it does not independently re-read the underlying chunk BLOBs; the original queue generator's M1 chunk verification remains a separately recorded generation result.

## 141 AI candidate claims: independent offset and membership check

Four pinned candidate datasets were checked against their embedded source records:

| Dataset | Claims | In current 16-work queue | Outside current queue |
|---|---:|---:|---:|
| Laozi | 15 | 15 | 0 |
| Six-work ECT-KRP batch | 30 | 30 | 0 |
| Twelve-work batch A | 48 | 0 | 48 |
| Twelve-work batch B | 48 | 0 | 48 |
| **Total** | **141** | **45** | **96** |

For all 141 claims, the quoted text equals the source-record slice at the declared Unicode code-point offsets, and the declared UTF-8 byte offsets recompute exactly. All 45 in-scope claims map to the expected `classical16:{work_id}:{source_record_id}` case IDs and agree with the pinned membership audit. Those 45 claims resolve to 39 distinct source-task case IDs.

The 96 out-of-scope claims remain explicitly outside the current 16-work queue. They are not treated as missing reviews or submitted tasks.

## Existing-claim reuse artifact is a separate dataset

The same workflow artifact also contains reuse suggestions for the older `classical_xiang_corpus.v0.1.json` dataset (43 source records / 52 claims). It is not the 141-claim AI candidate batch above.

Its alignment audit reports:

- 14 normalized M1-matched source records;
- 1 ambiguous normalized match, deliberately not attached;
- 12 records without a unique normalized match;
- 16 records outside the 16-work scope;
- 16 unreviewed claim suggestions.

All 16 suggestion quote hashes and exact M1 span lengths match the normalized M1 source text they bind to. These suggestions preserve their unreviewed status; they are not M19 annotations.

## Review and admission boundary

The artifact manifest reports 756 `source_unverified` packets. Every packet remains blocked by both `source_not_verified` and `fewer_than_two_independent_reviewers`.

- Independent reviews: 0
- Adjudications: 0
- M2 Gold evidence spans: 0
- Gold-admitted records: 0
- Training-eligible records: 0

This audit establishes archive integrity, exact text/offset consistency, and queue membership only. It does not authenticate printed editions, prove transcription fidelity against scans, review semantic claims, create human reviewer identities, issue rights receipts, or promote any record to Gold.

## Reproduction scope

The independent checks were performed against the downloaded workflow artifact ZIP and the four pinned candidate JSON files in the repository. The archive and source-file digests are recorded above. No source text was rewritten and no review/admission state was changed.
