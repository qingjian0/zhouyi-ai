# Native Classiang operator model: training and inference

This document describes the native relational-composition learner in
`prototype/classiang_native_operator_model.py`. It is distinct from the
legacy `NativeRoleBindingModel` scorer and from the older
`prototype.classiang_native_train` manifest/export wrapper.

## Training inputs

The operator learner requires all of the following:

- One schema-v1 native graph JSON containing the relations/symbols/evidence
  referenced by both train and validation annotations.
- Train and validation JSONL labels using M19 annotation schema v2, including
  explicit `composition_order` and `composition_order_evidence_ids`.
- Separate train and validation admission JSONL files.
- The M1 SQLite evidence database used to re-verify immutable evidence and M2
  byte spans at training time.

The admission verifier must confirm each label against M19 adjudication, M1
evidence references, and M2 exact byte spans. The training path rejects
non-human-reviewed labels, missing order evidence, split leakage, and
validation/test examples in the fit set. Validation-only graph features are
excluded from vocabulary initialization and parameter fitting.

## Train

From the repository root:

```bash
python -m prototype.classiang_native_operator_model \
  --graph artifacts/classiang-native-combined-graph.json \
  --train-labels artifacts/gold/train.jsonl \
  --validation-labels artifacts/gold/validation.jsonl \
  --train-admission artifacts/admission/train.jsonl \
  --validation-admission artifacts/admission/validation.jsonl \
  --m1-database artifacts/evidence/m1.sqlite \
  --checkpoint artifacts/classiang-native-operator.json \
  --report artifacts/classiang-native-operator-report.json \
  --dimension 24 --epochs 80 --learning-rate 0.025 --seed 17
```

The command writes a schema-versioned checkpoint and a report containing input
hashes, split/family counts, loss, raw predicted-class confusion matrix,
selective confusion matrix, abstention count by Gold class, decision coverage,
selective accuracy, and the known evaluation limitations. Abstentions are
excluded from the selective confusion matrix and are never counted as predicted
class 2. A successful
run proves only that the supplied, independently admitted dataset trained and
validated through this pipeline; it does not by itself prove broad semantic
generalization.

## Inference

Supply the graph used to resolve the requested relation IDs and a compatible
operator checkpoint. Relation order is explicit and is treated as an inference
hypothesis, not as adjudicated historical fact.

```bash
python -m prototype.classiang_native_infer \
  --graph artifacts/classiang-native-combined-graph.json \
  --checkpoint artifacts/classiang-native-operator.json \
  --relation-id relation:step-1 \
  --relation-id relation:step-2 \
  --context season:spring
```

The JSON result separates `predicted_class` (raw three-class argmax) from
`decision` (the selective output, which is `null` on abstention) and emits
`decision_status` plus the abstention reason. Thus an adjudicated-unknown class
(label 2) is not conflated with a model rejection. The result also includes the
relation/role trace, shared-symbol composition links, path-completeness flag,
evidence IDs and review status, explicit `gold_status=not_gold`, and hashes of
the graph and checkpoint. An unreviewed candidate may be scored for exploration
but is never promoted to Gold by inference.

## Model boundary

This is a trainable native symbolic-relational composition model with typed
relation/role/symbol embeddings, ordered recurrent composition, context and
shared-symbol link projections, a three-way decision head, and evidence-aware
abstention. It is not an autoregressive language model and does not yet
constitute a general-purpose natural-language foundation model.

A credible release additionally requires authorized primary-source corpus
ingestion, independent M19 adjudication, verified M1/M2 evidence, locked
cross-family/compositional-OOD/reversal/counterfactual evaluation, and a
reproducible report on those held-out sets. Synthetic fixtures and unreviewed
catalog entries are engineering tests, not historical Gold training data.
