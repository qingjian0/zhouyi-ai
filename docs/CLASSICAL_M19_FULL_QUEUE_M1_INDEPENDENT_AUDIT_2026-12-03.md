# Independent M1 integrity audit of the full 16-work M19 queue — 2026-12-03

## Result

The immutable acquisition artifact from run [46673848238](https://github.com/qingjian0/zhouyi-ai/actions/runs/46673848238) was independently checked against the M1 SQLite evidence store.

| Check | Result |
|---|---:|
| M1 ingest documents | 104 |
| Complete documents | 104 |
| Canonical document manifests recomputed and matched | 104/104 |
| M1 evidence chunks | 7,992 |
| Distinct M1 documents referenced by the queue | 25 |
| CC0 queue records reconstructed byte-for-byte | 535/535 |
| CC BY-SA 4.0 queue records reconstructed byte-for-byte | 221/221 |
| Total queue records reconstructed byte-for-byte | **756/756** |
| Missing chunks / broken record spans / manifest mismatches | **0** |

## Reproduction method

For every complete M1 document, recompute each chunk SHA-256 from its stored UTF-8 bytes; recompute each chunk ID as:

`sha256("zhouyi-evidence-chunk-v1\\0" + document_id + "\\0" + ordinal + "\\0" + chunk_sha256)`

Then recompute the document manifest using the canonical prefix `zhouyi-evidence-document-manifest-v1\\0` and ordered row material:

`ordinal:byte_start:byte_end:chunk_id:chunk_sha256\\n`

The result is compared with the persisted `manifest-sha256:<digest>`, chunk count, byte count and final byte offset.

For each of the 756 queue rows, resolve the exact M1 chunks referenced by its `m1_evidence_refs`, verify each stored chunk's content hash and canonical metadata, slice the absolute `m1_record_span`, and compare the reconstructed UTF-8 bytes with the complete queue `text`, `text_sha256`, and record-span digest.

The verification script used for this audit is preserved in the accompanying audit bundle; it does not modify the source database or queue.

## Cohort and work coverage

The queue contains 535 CC0 rows from Gujilab / Gujilab Ten Wings and 221 CC BY-SA 4.0 rows from ECT-KRP. Across both cohorts it covers 16 work IDs. The queue generator keeps the license cohorts separate and the Ten Wings as distinct candidate layers.

## What this establishes — and what it does not

This is a reproducible source-object integrity result. It establishes that the M19 queue's full-record text and byte locators match the pinned M1 database, whose chunk hashes and document manifests are internally consistent.

It does **not** authenticate the transcription against a physical edition, scan, manuscript or printed witness; resolve mixed canonical/commentarial layers; approve source-specific training rights; complete M19 AI review; create M2 `GoldUnitEvidenceSpan` records; assign leakage-safe splits; admit Gold; or authorize training.

All 756 packets remain subject to the existing source/witness verification and rights gates. A byte-perfect copy of an upstream digital transcription is not proof that the transcription itself is diplomatically accurate.
