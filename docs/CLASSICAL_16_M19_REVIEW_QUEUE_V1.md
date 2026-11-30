# 16部古籍 M19 批量审阅队列 v1

Status: Stage C review-task generation implemented. The queue is a source-grounded, M1-byte-verified **human review workload**, not adjudicated Gold and not training-authorized.

## Scope

The fixed 16-work tranche is:

| Work | M1 candidate records |
|---|---:|
| 周易经 | 69 |
| 周易十翼（十层分别保留） | 10 |
| 尚书 | 57 |
| 诗经 | 305 |
| 论语 | 20 |
| 孟子 | 14 |
| 中庸 | 1 |
| 礼记 | 47 |
| 左传 | 12 |
| 荀子 | 22 |
| 老子·道德经（通行本） | 81 |
| 庄子 | 33 |
| 墨子 | 15 |
| 韩非子 | 20 |
| 管子 | 24 |
| 吕氏春秋 | 26 |
| **Total** | **756** |

《周易经》与《周易十翼》保持不同 work ID 和文本层；十翼按十个候选层保留父记录关系。帛书、郭店简及王弼/河上公注不与通行本混并。

## Reused infrastructure

- Reuses the pinned Stage B candidate manifest and M1 SQLite evidence store.
- Resolves each candidate's existing M1 chunks through \`SQLiteEvidenceRefResolver\`; verifies chunk hashes, exact UTF-8 byte coverage, record byte length, and record SHA-256.
- Emits one M19 \`ReviewPacket\` skeleton per source record and runs the existing \`assess_review_packet\` state machine.
- Keeps CC0-declared and CC BY-SA 4.0 records in separate JSONL files with per-row license, upstream commit, source URI, and M1 evidence references.
- Does not create a second evidence store, annotation schema, or Gold admission path.

## Reuse of existing claim work

The acquisition workflow also reuses the repository's existing `data/classical_xiang_corpus.v0.1.json` (43 candidate source records / 52 unreviewed claims). It aligns only records that belong to the 16-book scope and only attaches a claim when its source excerpt has one unique match in the corresponding M1-bound text. Matching supports punctuation/whitespace normalization and an OpenCC simplified-to-traditional pass; ellipses remain hard boundaries. Exact and normalized matches are distinguished, and unmatched or ambiguous records remain in a separate audit file. The acquisition workflow installs the optional OpenCC matcher so the artifact is reproducible.

Each reused claim suggestion preserves its original claim object and review status, links to the M19 source-task `case_id`, and carries an exact UTF-8 M1 byte span plus per-chunk M1 span hashes. Commentarial and non-target works are excluded rather than silently mapped into a canonical book. These are pre-existing unreviewed suggestions, not new M19 annotations or Gold labels.

## M19 status and limits

All 756 packets intentionally start as:

- \`source_status=unverified_transcription\`;
- zero independent annotations;
- no final adjudication;
- M19 status \`source_unverified\`;
- blockers \`source_not_verified\` and \`fewer_than_two_independent_reviewers\`.

The queue generator verifies that the candidate text bytes match the already-ingested M1 evidence. That is an integrity check, **not** an edition/witness authentication, transcription review, or semantic judgment. No claim, relation, positive label, negative label, or counterexample is invented. Unreviewed material is never treated as a negative example.

Known source-quality audits are copied into each applicable review row and condensed into `source_review_warnings` plus the M19 verification note. In particular, the Zhouyi queue flags `zhouyi#2` as a merged hexagram record, `zhouyi#68` as a duplicate 屯 occurrence, missing edition/imprint/page/witness locators across the current upstream file, and the fact that several Ten-Wing layers remain embedded in the base Zhouyi file. The ten derived-wing tasks are separately flagged as derived layers requiring independent witness/layer review. These warnings are prompts for human source verification; the queue never repairs, deduplicates, or silently rewrites the source text.

The current source seed contains 10,688 records across 78 works, in separate license cohorts. The 16-work tranche is a subset with 756 records. The clean seed excludes mixed-layer Zhouyi and derived Ten Wings; those two are retained in the 16-work review queue as isolated candidate layers and must not be silently merged into the clean seed.

## Run

\`\`\`bash
python -m prototype.classical_gold_review_queue \\
  --candidate-manifest .cache/upstream-classical-gold/candidate_manifest.json \\
  --m1-database .cache/upstream-classical-gold/m1-evidence.sqlite3 \\
  --output-dir .cache/upstream-classical-gold/m19_review_queue
\`\`\`

Outputs:

- \`cc0.jsonl\`: CC0-declared cohort;
- \`cc_by_sa_4.0.jsonl\`: CC BY-SA 4.0 cohort;
- \`manifest.json\`: exact counts, per-work counts, source manifest digest, file digests, M1 verification count and M19 blocker totals.

The acquisition workflow uploads the review queue as a separate artifact. The existing M1 candidate artifact remains independently available.

## Admission boundary

M19 source verification, two independent annotations, and a separate final adjudicator are still required before a packet can be exported to M8. M2 byte-exact semantic evidence spans, source-specific rights receipts, and M62 admission remain required before native training. A completed queue is not a completed Gold corpus.
