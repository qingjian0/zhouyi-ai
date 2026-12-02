# Classical Gold candidate-claim and M1 span audit — 2026-12-03

## Scope

This audit reuses the existing 16-row `existing_claim_suggestions.jsonl` from the pinned 16-work M19 acquisition queue. It independently re-resolves the quoted spans against the M1 SQLite evidence database. It also records the result of the bounded single-pass triage run completed on 2026-12-03.

This is an evidence-integrity and workflow audit only. It does **not** promote any suggestion or triage result to M19-reviewed, Gold-admitted, or training-eligible status.

## Bounded triage result

Request: `20261203-classical-one-pass-resume-01`  
Commit: [d58bf4a](https://github.com/qingjian0/zhouyi-ai/commit/d58bf4a421a26fe1b489386b74cc7bcd6716185c)  
Actions run: [46984309903](https://github.com/qingjian0/zhouyi-ai/actions/runs/46984309903)  
Uploaded artifact: `classical-one-pass-review-20261202` (artifact ID `15661418805`)

| Measure | Result |
|---|---:|
| Target scope | 10 works / 308 records |
| Completed output rows | 308 / 308 |
| Reused stronger existing M19 rows | 4 |
| New single-pass result rows | 304 |
| Pass | 135 |
| Conditional | 113 |
| Abstain due unusable provider response | 56 |
| Accounted peak-rate cost | CNY 1.381504 |
| Explicit hard budget | CNY 5.00 |
| Gold-admitted | 0 |
| Training-eligible | 0 |

The 56 abstentions include the previously attempted `zhouyi#12` call from the 2026-12-02 run. Its missing/unusable response was conservatively accounted as an abstention and was not called again. The other 55 unusable responses belong to the resumed run. The output contains 308 unique task IDs and no duplicate rows.

The four reused M19 outputs belong to `zhouyi#1` through `zhouyi#4`. They retain their original prompt and invocation evidence; they were not rewritten as results from the newer claim-extraction prompt.

Work-level triage counts:

| Work | Pass | Conditional | Abstain | Reused M19 |
|---|---:|---:|---:|---:|
| 《老子》 | 78 | 1 | 2 | 0 |
| 《论语》 | 15 | 3 | 2 | 0 |
| 《孟子》 | 12 | 0 | 2 | 0 |
| 《周易》经文候选 | 1 | 59 | 5 | 4 |
| 《周易》十翼候选 | 3 | 4 | 3 | 0 |
| 《墨子》 | 2 | 10 | 3 | 0 |
| 《韩非子》 | 1 | 13 | 6 | 0 |
| 《荀子》 | 0 | 10 | 12 | 0 |
| 《庄子》 | 23 | 0 | 10 | 0 |
| 《管子》 | 0 | 13 | 11 | 0 |

The triage scope intentionally omitted six queue works: `liji` (47), `shangshu` (57), `shijing` (305), `zhongyong` (1), `zuozhuan` (12), and `lvshi_chunqiu` (26), totaling 448 records. In particular, the existing 《吕氏春秋》 claim suggestions are separate from this triage scope and remain unreviewed.

A `pass` is only a single-pass triage classification. It is not a blind G1/G2/G3 review, source-witness verification, M2 annotation, rights approval, or Gold admission.

## Existing candidate claims rechecked against M1

The queue artifact's `existing_claim_suggestions.jsonl` contains 16 existing, unreviewed claim suggestions. This audit independently resolved every M1 evidence reference using `SQLiteEvidenceRefResolver` and rechecked the complete stored document manifest, chunk digest, absolute UTF-8 byte span, quote digest and matched text.

| Measure | Result |
|---|---:|
| Existing suggestions | 16 |
| Exact M1 span validations | 16 / 16 |
| Unique M1 source documents | 7 |
| CC0-declared candidate rows | 3 |
| CC BY-SA 4.0-declared candidate rows | 13 |
| Punctuation/whitespace-only matches | 6 |
| OpenCC + punctuation/whitespace matches | 10 |
| Semantic claim review | 0 |
| M19 adjudication | 0 |
| M2 Gold spans admitted | 0 |

Distribution by work: `xunzi` 6, `mozi` 3, `zhouyi_shiyi` 3, `lvshi_chunqiu` 2, `guan_zi` 1, and `zhuangzi` 1.

### Duplicate and overlap controls

- Three Xunzi suggestions point to the exact same 54-byte passage in the same source document and at the same offsets. They describe different interpretations of the same sentence. They must be reviewed as one shared evidence locus; they are not three independent textual observations.
- Two Lüshi Chunqiu suggestions overlap within the same passage. The larger passage includes the shorter quotation. They must be adjudicated together and not counted as independent evidence examples.
- The 16 suggestions originate from only two source families in this queue snapshot: ECT-KRP and Gujilab Ten Wings. These suggestions alone cannot populate three source-family-disjoint train/dev/locked-test partitions.

The report deliberately preserves every source span, quote, claim ID and candidate status. It does not auto-deduplicate or silently rewrite any claim.

## Source, rights and admission boundaries

1. M1 chunk and span verification proves byte integrity and exact location in the pinned M1 object. It does not authenticate a physical edition or witness, validate the transcription, or establish the textual layer.
2. The CC BY-SA 4.0 label is a source-dataset declaration, not a substitute for a purpose-specific rights review and receipt. The Gujilab Ten Wings CC0 declaration likewise does not on its own authenticate every upstream transcription and witness.
3. Schema-v5 G1 review requires one blind AI reviewer and no adjudicator, but still requires the source-specific human-authorized rights receipt, immutable source object, exact spans and split isolation. G2/G3 require two blind AI reviews plus an independent AI adjudicator; G2/G3 also require full-context review. G3 additionally requires explicit source-witness verification.
4. Locked-test evaluation is benchmark-grade only when every locked-test group is G3.
5. No human rights review, reviewer identity, legal permission, source verification, M19 annotation or M2 Gold span was fabricated by this audit.

## Reproducibility

The new `prototype.classical_gold_claim_span_audit` command accepts:
- the extracted `existing_claim_suggestions.jsonl` from the pinned queue artifact; and
- the same M1 SQLite evidence database.

It verifies the complete M1 manifest for each referenced document, resolves the exact chunk references, checks every quote byte slice and digest, and reports duplicate/overlapping spans. The command and regression tests are separate from model-review and Gold-admission logic.

## Current conclusion

The 308-row triage task is complete within its CNY 5 budget, and all 16 reused candidate quote spans have passed independent M1 byte-integrity verification. The next useful Gold operation is claim-level blind AI review of the 16 suggestions, with the duplicate/overlap groups kept together, followed by source-specific rights review and construction of leakage-safe splits from at least three independent source families.

**Formal Gold-admitted works remain 0; training-eligible works remain 0.**
