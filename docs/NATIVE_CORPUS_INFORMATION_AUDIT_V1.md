# Native corpus information audit v1

## Research question

The current native-language experiments have an objective/architecture bottleneck, but the effective information content of the admitted corpus has not been quantified in one reproducible report. This audit measures train/dev surface statistics before spending additional compute on larger models.

## Measures

- Exact duplicate records and duplicate pairs.
- NFC and whitespace-normalized duplicate records and pairs.
- Normalized unique content bytes and record fraction.
- UTF-8 byte and Unicode codepoint entropy.
- Unique codepoint coverage and character 2/3/4-gram repeat fractions.
- Record-length distribution.
- Byte-weighted source-family concentration (HHI, effective equal-share family count, top-five share).
- Exact and normalized dev-to-train record matches.
- Source-family split overlap.

The audit runs separately for CC0 and CC BY-SA 4.0 cohorts. It reuses the pinned admitted train/dev package and never loads locked-test files.

## Interpretation and falsification

These are descriptive diagnostics, not direct measurements of semantic information, truth, learnability or independent knowledge. High character entropy can be noise; repeated n-grams can be legitimate grammar; exact deduplication does not detect paraphrase; source-family disjointness does not guarantee edition-level independence.

Interpret the report alongside model learning curves and held-out source-family evaluation. If duplicate rates are low but a model still fails to beat exposure-matched n-gram baselines, data may be poorly aligned with the objective, too small, too heterogeneous, or the architecture/optimization may be deficient. If family concentration is high, evaluate family-balanced sampling as a separate controlled intervention rather than silently changing the baseline.

## Reproduction

The workflow downloads the exact classiang-source-text-pretraining-admitted-seed-v1 artifact from source run 47710920998, audits CC0 and CC BY-SA independently, and uploads JSON reports. Change the run ID only when intentionally auditing a newer pinned source package.

## Claim boundary

Train/dev-only corpus audit. It does not train a model, change corpus admission, infer license rights, open locked-test data, promote a checkpoint, or establish semantic reasoning or general intelligence.
