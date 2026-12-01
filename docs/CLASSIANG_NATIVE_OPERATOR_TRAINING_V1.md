# Native Classiang operator model: training and inference

This document describes the native relational-composition learner in
`prototype/classiang_native_operator_model.py`. It is distinct from the
legacy `NativeRoleBindingModel` scorer and from the older
`prototype.classiang_native_train` manifest/export wrapper.

## Connect the existing Classiang text-learning path

The repository already provides `classiang_learning_workflow`: its
text-span learner emits evidence-grounded `classiang_engine.Observation`
objects. These can be converted into the native relational graph without
creating a second text encoder:

```python
from prototype.classiang_native import symbol_graph_from_observations
from prototype.classiang_learning import TrainableTextEncoder

encoder = TrainableTextEncoder.load("artifacts/classiang-text.json")
observation = encoder.predict(
    observation_id="query-1",
    subject_id="object-1",
    domain="mechanical",
    source_id="licensed-source-1",
    text="A pump transfers water through a pipe.",
)
graph = symbol_graph_from_observations(
    (observation,),
    evidence_catalog={
        # Keys are the Observation source-reference strings; values are
        # immutable native M1 EvidenceRef objects for the referenced chunks.
        # Fill this mapping from the verified M1 resolver, not from guesses.
    },
)
```

The adapter creates one subject node per observation and one feature node per
explicit FeatureCandidate, with evidence-bound `has_observed_feature` edges.
Feature nodes are observation-scoped rather than merged by equal labels, so
their provenance cannot silently mix across samples. Shared feature labels
remain explicit attributes for the learner; no semantic equivalence is
asserted. The adapter does not infer semantic relations, causal links, or
relation order. Source references are mapped to their M1 evidence IDs; evidence
not yet admitted by M19/M1/M2 remains candidate-only. Ordered composition is
supplied by explicit M19 schema-v2 AI adjudication.

## AI review queue integrity

Each native relation-pair queue item is content-addressed by a canonical
snapshot of the selected relation records, all referenced symbol fields
(including attributes, context, version and evidence IDs), and underlying
evidence locators, source families and rights metadata. The AI review item ID
therefore changes if the graph semantics or provenance changes, even when a
symbol or relation ID is accidentally reused.

The importer verifies both the item snapshot digest and the snapshot against
the current graph before it accepts an M19 AI adjudication. A changed symbol,
relation, evidence locator or source-family mapping invalidates the old queue
item and requires a fresh review. The queue digest protects the queue file as a
whole; the item digest separately binds each AI adjudication to the reviewed
graph content. This remains a candidate-review protocol, not a Gold shortcut:
M19/M1/M2 admission is still required.

## Training and evaluation inputs

The operator learner requires all of the following:

- One schema-v1 native graph JSON containing the relations/symbols/evidence
  referenced by all three data partitions.
- Train, calibration-validation, and locked-test JSONL labels using M19
  annotation schema v2. Every native Gold label uses `ai_reviewed_pair`,
  carries exactly two AI reviewer IDs and a SHA-256 of the complete M19 AI
  packet, and preserves explicit `composition_order` plus
  `composition_order_evidence_ids`.
- Separate M19/M1/M2 admission JSONL files for train, validation, and test.
- The M1 SQLite evidence database used to re-verify immutable evidence and M2
  byte spans at execution time.
- Separate source-specific rights receipts authorizing
  `native_structural_model_training` for the exact source objects and split.

Every label is re-admitted against the actual M19 packet, including both blind
AI reviews and the separate AI adjudication. The M19 packet digest must match
the digest embedded in the native label and carried by the M2 admission
receipt. M1 SQLite references and M2 byte-exact spans are re-verified. The
split gate rejects reuse of case IDs, source lineage, or M1 documents across
the three partitions. Source families and adjudication groups must also be
mutually disjoint.

The content-review path is AI-only. Source/witness verification and rights
authorization are separate gates: human approval remains required for the
existing source-rights receipts, and an AI content decision cannot create or
replace a rights receipt.

The roles of each partition are intentionally different and process-isolated:

- **Preflight process:** validates all three M19/M1/M2 partitions and confirms
  case, lineage, M1-document, source-family, and adjudication-group separation.
  It returns digests and aggregate counts only; it does not train.
- **Training process:** opens train and validation only. Train is the only
  partition used for parameter fitting and vocabulary initialization.
- **Validation:** calibrates the selective-classification confidence threshold
  only. No final accuracy claim is computed on this partition.
- **Locked-test evaluator process:** only starts after the checkpoint is saved
  and SHA-256 sealed. It then opens test labels/admission, re-verifies M1/M2,
  loads the sealed checkpoint read-only, and computes final test metrics. The
  training process never opens or parses the test label/admission files.

## Train and evaluate

From the repository root:

```bash
python -m prototype.classiang_native_operator_model \
  --graph artifacts/classiang-native-combined-graph.json \
  --train-labels artifacts/gold/train.jsonl \
  --validation-labels artifacts/gold/validation.jsonl \
  --test-labels artifacts/gold/test.jsonl \
  --train-admission artifacts/admission/train.jsonl \
  --validation-admission artifacts/admission/validation.jsonl \
  --test-admission artifacts/admission/test.jsonl \
  --m1-database artifacts/evidence/m1.sqlite \
  --checkpoint artifacts/classiang-native-operator.json \
  --report artifacts/classiang-native-operator-report.json \
  --dimension 24 --epochs 80 --learning-rate 0.025 --seed 17
```

The command writes a schema-versioned checkpoint and a report containing input
hashes, partition/family counts, training loss, calibration threshold, locked
test confusion matrices, test abstention count by Gold class, test decision
coverage, and selective test accuracy. Raw predicted classes and accepted
decisions are reported separately. Abstentions are excluded from the selective
confusion matrix and are never counted as predicted class 2.

A successful run proves only that the supplied, AI-adjudicated dataset trained,
calibrated, and evaluated through this pipeline. The report records that the
trainer did not load locked-test files, identifies the separate preflight and
evaluation processes, and binds test evaluation to the checkpoint and dataset
hashes. It does not by itself prove broad semantic generalization.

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
ingestion, AI M19 review/adjudication, verified M1/M2 evidence, independent
source-rights authorization, locked cross-family/compositional-OOD/reversal/
counterfactual evaluation, and a reproducible report on those held-out sets.
Synthetic fixtures and unreviewed catalog entries are engineering tests, not
historical Gold training data.
