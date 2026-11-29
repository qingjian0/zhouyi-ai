# Upstream classical source acquisition v2

This batch reuses pinned public GitHub corpora and the existing M1 evidence store. It expands the first-stage source pool from 16 to 38 work items without creating a parallel catalog, evidence store, or admission pipeline. Catalog `candidate_not_ingested` denotes no promotion into the authoritative source/Gold catalog; it does not mean the text has not been staged in the separate M1 candidate evidence store.

## Coverage: 38 work items

- **30 Gujilab structured JSON sources, pinned at `09a6873e46760f20027e20bf48814f5c5cc05d66`:** 周易经、周易十翼（从周易候选层拆分）、尚书、诗经、论语、孟子、中庸、礼记、左传、大学、尔雅、公羊传、穀梁传、孝经、说文解字、史记、汉书、后汉书、三国志、晋书、宋书、南齐书、梁书、陈书、魏书、北齐书、周书、南史、北史、隋书、资治通鉴（其中周易十翼为派生工作项，因此独立原始文件数是30）。
- **7 ECT-KRP JSONL sources, pinned at `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`:** 荀子、老子（道德经通行本）、庄子、墨子、韩非子、管子、吕氏春秋。上游声明 CC BY-SA 4.0；采集时保留署名与相同方式共享提示，仍不自动授予项目 Gold/训练资格。
- **1 Ten-Wings derivative:** 从固定 Gujilab《周易》记录按十翼标记拆出十个候选层，保留父记录 ID 与字节摘要；此为候选整理，不代表经传层已完成校勘。

## Fast source-text seed

CI additionally creates `source_text_seed/` with a **CC0 primary cohort** (`train.jsonl`, `dev.jsonl`, `locked_test.jsonl`) plus a physically separate `cc_by_sa_4.0/` cohort with its own three splits. The CC0 cohort contains 9,983 records across 28 works; the CC BY-SA cohort contains 221 records across seven ECT-KRP works. The combined provisional source-text package contains 10,204 records across 35 works. Every split is source-family-disjoint and separately hash-manifested. Each row preserves the source record ID, text hash, M1 document ID, exact M1 byte offsets, license ID, source pin and applicable attribution.

The first seed deliberately excludes:
- 《周易经》 and its derived《周易十翼》 because the source records contain mixed textual layers and unresolved record-boundary problems.
- 《春秋穀梁传》 from the CC0-only seed because the upstream README traces it to Wikisource; its CC BY-SA lineage is preserved in M1 candidate metadata pending separate license handling.
- Any 《说文解字》 record containing the upstream placeholder `□`; all raw records remain in the M1 candidate store.
- ECT-KRP CC BY-SA texts are included in a physically separate `cc_by_sa_4.0/` text-seed cohort. The seven works (221 records) carry source attribution, series IDs, upstream pin and share-alike notices; they are not merged into the CC0 cohort.

The upstream Gujilab README documents 12,005 records / about 17.2M characters across 30 works. Its inventory reports 356 unresolved placeholder glyphs in Shuowen; this project's pinned-file scan finds 1,945 Shuowen records containing `□` (a record-hit count, not a glyph count) and excludes those records from the clean-text cohort while retaining them in M1. Other source notes include Nanshi volumes 2/7/68/74 sourced from Wikisource and a known volume-258 character error in Zizhi Tongjian (`寀` vs `宋`). No silent source correction is applied.

## Reuse and supplemental discoveries

- [gujilab/chinese-classical-corpus](https://github.com/gujilab/chinese-classical-corpus) — CC0-declared structured output corpus; all 30 source files are pinned.
- [direct-phonology/ect-krp](https://github.com/direct-phonology/ect-krp) — CC BY-SA 4.0; the seven selected classical texts have a pinned per-work JSONL map.
- [tt24h/laozi](https://github.com/tt24h/laozi) — CC0-declared supplemental reading. Its README says the text is selected across Wang Bi, Mawangdui, Guodian and Peking University witnesses with Wang Bi chapter divisions. It is a composite reading, not a single recension, so it remains a separately identified supplemental candidate.
- [hanzhaodeng/chinese-ancient-text](https://github.com/hanzhaodeng/chinese-ancient-text) — many JSON books, but no explicit data license was found; discovery-only quarantine.
- LibreBook's 2026 classical datasets distinguish public-domain source text from CC BY-SA annotation/commentary layers; useful as a future supplementary source, not imported into this batch.

## Execute and validate

```bash
python -m prototype.upstream_classical_corpus
python -m prototype.classical_text_seed --candidate-dir .cache/upstream-classical-gold --output-dir .cache/upstream-classical-gold/source_text_seed
```

The acquisition workflow validates 38 work items, 30 Gujilab files, 7 ECT-KRP sources and 1 derived Ten-Wings item. It exports the M1 database, candidate manifest, CC0 seed, separately licensed CC BY-SA seed and split manifests as a 90-day artifact.

## Admission boundary

The fast seed reduces the initial transcription/review scope, but does not bypass the project's schema-v3 rights receipts or semantic Gold gates. Every upstream record remains a candidate. A source-text package is not an adjudicated claim dataset; do not set `gold_admitted` or `training_eligible` on the basis of download success, CC0 declaration, or CI success alone.
