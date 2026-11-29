# Upstream classical source acquisition v3

The first-stage source corpus reuses two pinned public GitHub collections through the existing M1 evidence store. It now stages **95 source work items**: 30 Gujilab files, all 64 ECT-KRP files, and one derived Ten-Wings layer. Empty ECT-KRP placeholder rows are retained by ID in the raw source audit but skipped from M1 text spans. Alternate ECT witnesses map back to canonical catalog work IDs rather than creating duplicate canonical works.

## Sources

- **Gujilab CC0-declared structured JSON:** 30 per-work files at `09a6873e46760f20027e20bf48814f5c5cc05d66`. Includes the core classics, Four Books, Shisanjing additions, fifteen histories and Zizhi Tongjian.
- **ECT-KRP CC BY-SA 4.0:** all 64 per-work JSONL sources at `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`. The repository README lists 64 titles and the repository LICENSE assigns CC BY-SA 4.0 to Kanseki texts. Each source is retained as a separate M1 document with series and record IDs, exact UTF-8 byte spans, text hashes, attribution and share-alike metadata.
- **Derived Ten-Wings candidate:** ten separate candidate layers extracted from the pinned Gujilab Zhouyi records, with parent record references.

Where ECT-KRP overlaps an existing Gujilab work, its alternate text remains available in the M1 candidate pool and is not duplicated into the seed. Unique ECT-KRP texts are exported to a physically separate CC BY-SA 4.0 seed cohort. Laozi/Dao De Jing has one canonical work ID (`laozi`); the legacy `daodejing` ID is a non-independent alias. ECT-KRP KR5c0057 is a received-text candidate only. Mawangdui B remains a separate rights-pending witness candidate; Guodian slips remain discovery-only until an exact source is acquired. Heshanggong and Wang Bi commentaries are separate, currently un-ingested layers.

## Provisional source-text seed

CI exports two license cohorts, each with `train.jsonl`, `dev.jsonl`, and `locked_test.jsonl`:

- CC0 primary corpus: the existing 28-work cohort with exact source text, M1 anchors and deterministic source-family splits.
- CC BY-SA 4.0 sidecar: **705 non-empty records across 50 unique ECT-KRP works**. The 14 ECT-KRP alternate-witness work items overlapping Gujilab works are retained in M1 for comparison but excluded from the seed to avoid duplicate-work leakage. All 64 source files remain staged. Empty upstream placeholder rows are preserved by ID in candidate metadata, not fabricated into text spans.

Every seed row preserves exact UTF-8 text hash, M1 document ID, byte offsets, source record ID, license cohort and source lineage. Split family assignments are disjoint within each license cohort.

The seed is a source-text package, **not adjudicated semantic Gold** and not a training-authorized dataset. Gold admission remains false until the project's existing evidence/rights receipts and annotation/adjudication path is completed.

## Source caveats retained

- ECT-KRP preprocessing removes paratext, punctuation, whitespace and non-Chinese characters. Treat as cleaned textual candidates, not diplomatic transcriptions.
- Gujilab's Zhouyi record contains mixed textual layers, so Zhouyi and the derived Ten-Wings set are withheld from the clean seed.
- Gujilab Guliang has a Wikisource CC BY-SA lineage; it remains excluded from the CC0 cohort.
- Shuowen records containing `□` are kept in M1 but excluded from the clean seed.
- Nanshi vols 2/7/68/74 have Wikisource source lineage.
- Zizhi Tongjian vol 258 has a known `寀`/`宋` source issue; preserve and flag rather than silently correcting.
- ECT-KRP overlaps are alternate witnesses, not extra independent canonical source families.

## Run

```bash
python -m prototype.upstream_classical_corpus
python -m prototype.classical_text_seed --candidate-dir .cache/upstream-classical-gold --output-dir .cache/upstream-classical-gold/source_text_seed
```

The workflow validates the complete 95-item tranche, all 64 ECT-KRP series, source-family split isolation, M1 byte spans, artifact digests and explicit zero Gold/training admission.
