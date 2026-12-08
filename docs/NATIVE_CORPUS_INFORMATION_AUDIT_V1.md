# Native corpus information audit v1 — expanded source package v2

## Research question

Measure the effective information and source/work concentration of the exact admitted native-language train/dev corpus before spending more compute on larger models. This audit is descriptive and does not open locked-test data.

## Measures

- Exact and NFC/whitespace-normalized duplicate records and pairs.
- Normalized unique content bytes and record fraction.
- UTF-8 byte and Unicode codepoint entropy.
- Unique codepoint coverage and character 2/3/4-gram repeat fractions.
- Record-length distribution.
- Byte-weighted source-family concentration (HHI, effective equal-share family count, top-five share).
- Work-level record- and byte-weighted concentration.
- Per-family record counts and BOS/EOS boundary-token pressure, assuming the current trainer's two boundary tokens per record.
- Exact and normalized dev-to-train record matches.
- Source-family split overlap.

CC0 and CC BY-SA 4.0 are audited separately. The workflow downloads the pinned v2 train/dev package and never loads locked-test files.

## Expanded v2 results

Source package: Actions run `47710920998`, artifact `classiang-source-text-pretraining-admitted-expanded-seed-v2`.

Audit CI: the initial expanded-v2 run `47989784558` passed for both cohorts; the extended work/boundary audit `47990185350` also passed, with the upgraded schema and tests.

| Cohort | Train rows / families | Train byte HHI / effective families | Top-5 byte share | Dev rows / families | Dev byte HHI / effective families | Train duplicate records |
|---|---:|---:|---:|---:|---:|---:|
| CC0-1.0 | 9,666 / 25 | 0.14261 / 7.01 | 65.75% | 147 / 3 | 0.46181 / 2.17 | 9 |
| CC BY-SA 4.0 | 561 / 40 | 0.04515 / 22.15 | 37.02% | 79 / 5 | 0.25320 / 3.95 | 0 |

There are zero exact or normalized train/dev record matches and zero source-family overlap in either cohort. CC0's nine duplicate records are within the Shuowen Jiezi family; the dev set has no duplicate records. The CC BY-SA cohort has no exact or normalized duplicate records in train or dev.

### A hidden imbalance: work records are not equal units

CC0 work-level record HHI is **0.66865**, equivalent to only **1.50 equally sized works** by record count; the top five works account for **90.45%** of records. Shuowen Jiezi alone contributes **7,886 of 9,666 rows (81.59%)**, but only about **0.71%** of training bytes. CC0 work-level record HHI is **0.66865** (only **1.50** equally sized works); the top five works account for **90.45%** of records. Conversely, Zizhi Tongjian contributes about **31.17%** of training bytes through 292 rows.

This difference matters because the current stream trainer encodes every record with BOS and EOS. The estimated boundary-token rate is about **49.2 BOS/EOS tokens per 1,000 content bytes** for Shuowen Jiezi, versus **0.042 per 1,000 bytes** for Zizhi Tongjian. This is a roughly 1,180× within-cohort difference. It is a potential sampling/objective confound, not proof of the cause of poor generation. Byte-based source-family balancing does not remove this within-family record-boundary imbalance.

CC BY-SA is much more even by record count: work record HHI **0.04850**, equivalent to **20.62** equally sized works; the top five works account for **35.83%** of records. It is still not perfectly balanced.

## Research consequences

1. Do not treat raw record count as independent knowledge volume. Track work count, byte count, record count and source-family lineage separately.
2. Do not treat 147 CC0 dev records as 147 independent sources: they come from only three families, and byte HHI corresponds to about 2.17 equally weighted families.
3. Do not rely on byte-only family temperature sampling to fix record-boundary pressure. Test a controlled within-work packing/segmentation policy, while preserving explicit document boundaries and preventing cross-document target leakage.
4. Run v2 model comparisons with multiple seeds and report per-family metrics. Keep CC0 and CC BY-SA separate.
5. Reserve locked-test data; no result in this report uses it.

## Interpretation and falsification

Character entropy and n-gram uniqueness are surface statistics, not semantic information measures. Exact deduplication does not detect paraphrases or near-duplicates. Source-family disjointness does not guarantee edition-level or semantic independence. Work IDs may still hide related editions or derivative texts.

If a model improves byte loss but still generates incoherent text, the cause may be objective mismatch, boundary distribution, insufficient semantic supervision, model capacity, optimization, or decoding. This audit alone cannot distinguish them.

## Historical v1 baseline

The earlier v1 package had 386 CC0 train rows across 4 families and 12 dev rows from 1 family; CC BY-SA had 201 train rows across 6 families and 20 dev rows from 1 family. Those figures are retained as historical diagnostics only. The expanded v2 package supersedes v1 as the current corpus baseline.

## Reproduction

Run the Native corpus information audit workflow with source run ID `47710920998`. It downloads the exact v2 artifact, verifies that locked-test files are absent, runs deterministic unit tests, audits both cohorts separately, and uploads JSON reports.

## Claim boundary

Train/dev-only corpus audit. It does not train a model, change corpus admission, infer license rights, open locked-test data, promote a checkpoint, or establish semantic reasoning or general intelligence.
