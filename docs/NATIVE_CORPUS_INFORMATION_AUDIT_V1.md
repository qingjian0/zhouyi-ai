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


## First pinned-package results (Actions run 47987494148)

The audit passed for both isolated cohorts:

| Cohort | Train rows / families | Train effective family count | Dev rows / families | Exact / normalized duplicate records |
|---|---:|---:|---:|---:|
| CC0-1.0 | 386 / 4 | 2.64 | 12 / 1 | 0 / 0 |
| CC BY-SA 4.0 | 201 / 6 | 4.86 | 20 / 1 | 0 / 0 |

Additional findings:
- CC0 train normalized-unique content is 96.87% of raw bytes; CC BY-SA train is 100%.
- Both dev cohorts have source-family HHI = 1.0 because each dev set contains one source family.
- There are zero exact or normalized dev-to-train record matches, and train/dev source-family IDs are disjoint.
- The locked-test boundary was preserved.

## Consequence for evaluation

The current admitted corpus is not primarily suffering from obvious exact-record duplication. The more serious limitation exposed here is narrow source-family coverage: only four CC0 training families and six CC BY-SA training families, with one family in each dev split. A large number of windows sampled from one held-out family does not create an equally large number of independent family-level observations.

Therefore, current validation metrics should be treated as within-family/source-pool diagnostics, not robust cross-family generalization evidence. The next data milestone is to admit multiple additional independent source families and reserve at least several families for development, then report family-level bootstrap intervals. Do not weaken source-family isolation to inflate sample counts.
