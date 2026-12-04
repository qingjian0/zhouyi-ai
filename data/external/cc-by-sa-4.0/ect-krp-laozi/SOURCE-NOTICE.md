# ECT-KRP Laozi text candidate — source and reuse notice

## Identity

- Canonical work: `laozi` (《老子》 / 《道德經》; aliases are not separate works).
- Witness asset: `ect_krp_kr5c0057_cleaned_v1`.
- Source family: `kanripo_kr5c0057`.
- Text layer: received-text candidate, cleaned computational transcription.
- Status: archived UTF-8 candidate text; not a diplomatic transcription, not Gold, and not independently edition-authenticated.
- Gold admitted: false.
- Training eligible: false pending the repository's source-object/purpose-specific rights receipt and admission checks.
- OCR/image recognition: none used to acquire this text asset.

## Exact upstream source

- Repository: https://github.com/direct-phonology/ect-krp
- Immutable commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Path: `jsonl/KR5c0057.jsonl`
- Upstream Git blob SHA-1: `14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5`
- Pinned URL: https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/jsonl/KR5c0057.jsonl
- Archived project path: `data/external/cc-by-sa-4.0/ect-krp-laozi/KR5c0057.jsonl`
- Structure: 81 ordered JSONL records, `KR5c0057_001` through `KR5c0057_081`.
- Attribution: Early Chinese Texts / Kanseki Repository (ECT-KRP); underlying source record `KR5c0057`.

## License and transformation

The pinned upstream repository declares CC BY-SA 4.0 for its corpus and includes the license text in its `LICENSE` file. This notice applies to the archived ECT-KRP JSONL asset only; it does not relicense unrelated repository code or other classical texts. Preserve attribution and the applicable ShareAlike terms for adaptations.

The upstream README states that the corpus is computationally preprocessed: paratext/commentaries, punctuation, whitespace, and non-Chinese characters are removed. The archived file is therefore a cleaned computational text, not a diplomatic transcription and not a substitute for a page/folio-anchored edition.

## Lineage and non-duplication

- The canonical Laozi work remains `laozi`; `daodejing` and title variants are aliases, not separate works.
- This ECT-KRP/Kanripo asset is one source-family candidate. Alternative packaging of the same 81 chapter sequence is not a second independent witness.
- The separately audited TLS TEI asset is an interpretative composite whose source note describes multiple components (ZhengTong Daozang/Wang Bi main text, Sibu Congkan/Heshang Gong main text, and Heshang Gong commentary). Do not collapse those components into this ECT-KRP source family or count the TLS packaging as an independent manuscript/print witness without component-level evidence.
- Mawangdui Laozi A and B, Guodian A/B/C, Heshanggong and Wang Bi textual traditions must remain separate witness/source-family candidates when their actual text assets and provenance are verified. No such text is silently synthesized into this file.

## Use boundary

This archive preserves an existing text version for reproducible comparison and future rights-gated use. It does not itself create M1/M2 evidence, independent reviews, adjudication, a training-rights receipt, Gold admission, or training eligibility. The 81 records must remain grouped under the same canonical work/source-family split group to prevent near-duplicate version leakage across train/dev/locked-test.
