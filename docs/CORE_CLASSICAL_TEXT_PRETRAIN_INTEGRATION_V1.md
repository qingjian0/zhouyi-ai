# Core classical text pretraining integration v1

## Scope

This change integrates the already M1-verified NoPuzzle/zhiyi 《周易》 text witness into the existing provisional source-text seed. It does not create a second corpus, M1 database, or Gold path.

## Data flow

1. The acquisition workflow stages the pinned NoPuzzle/zhiyi JSON source files into M1 using the existing `prototype.nopuzzle_zhouyi_witness` adapter.
2. The adapter emits 12 immutable text layers and 296 source records, each with a fixed Wikisource revision, text SHA-256, M1 document ID, byte offsets and span digest.
3. `prototype.classical_text_seed` accepts that verified witness manifest and adds the 296 records to the existing CC BY-SA 4.0 text cohort. The 12 layers remain separately identified through `upstream_series_id`; they share one source-family ID because they derive from the same digital witness.
4. The existing ECT-KRP 《老子》 81-chapter source family remains in the same license cohort and is already present in the previously generated 705-record / 50-work CC BY-SA seed. The newly archived repository copy is an immutable source mirror, not a second training copy.
5. Native Classiang source-text pretraining consumes the generated seed through its existing loader. CC0 and CC BY-SA 4.0 remain physically isolated; attribution and ShareAlike obligations are preserved.

## Split isolation

Split grouping now uses connected components of canonical work identity and source-family identity:

- All versions/witnesses of one canonical work share a split.
- All records from one source family share a split.
- If a source family spans multiple works, those works share the same split group.
- `train`, `dev` and `locked_test` remain disjoint. The training process reads only train/dev; locked-test remains unopened.

This avoids the earlier failure mode where two editions of one canonical work could be assigned independently by source-family hash.

## Expected current cohort

The NoPuzzle addition contributes 296 records and one canonical work to the existing CC BY-SA cohort:

- CC BY-SA 4.0: 1,001 records / 51 canonical works / 51 source families.
- NoPuzzle 《周易》 family: `nopuzzle_zhiyi_wikisource`; expected split: `train`.
- ECT-KRP 《老子》 remains a separate source family and canonical work.
- The CC0 cohort is unchanged.

The workflow verifies these values and asserts the NoPuzzle family is in train. The pretraining workflow also checks that the 《周易》 witness is included. These are source-text language-model experiments, not semantic Gold admission or evidence that the model has learned correct 易学 reasoning.

## Admission boundary

All imported records remain `semantic_gold_admitted=false` and `training_eligible=false` in the formal evidence/Gold registry. The experimental byte-LM fast lane may consume the provisional source-text seed under its separate license-cohort controls. Gold, rights receipts, M19 adjudication and formal model admission are unchanged.
