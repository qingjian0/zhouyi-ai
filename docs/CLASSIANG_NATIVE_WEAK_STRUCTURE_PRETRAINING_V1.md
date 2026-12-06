# Native Classiang weak structural pretraining v1

Status: experimental weak-only training lane; not a Gold admission path and not a promotion path.

## What is trained

`NativeClassiangWeakStructurePretrainer` uses the existing differentiable
`TorchNativeStructureEncoder` and the existing byte-language model's
Classiang workspace. The weak objective updates:

- relation, role and token embeddings in the native structure encoder;
- positional embeddings, slot projection, coordinate-wise all-pairs features,
  full-order n-way interaction readout and structure-to-shared-space projection;
- a separate weak-only classification head.

The native structural readout receives its own confidence-weighted auxiliary
classification loss. This prevents the native all-pairs/n-way readout from
remaining an untrained side branch.

By default the byte-language model is frozen. Structural vectors still pass
through its Classiang workspace, so gradients flow from the weak readout back
through the structural representation. Updating the language workspace is an
explicit opt-in and requires a distinct `native_language_model_training`
authorization reference in addition to the structural
`classiang_native_graph_training` authorization. The two references cannot be
the same identifier.

## Data and isolation contract

A `NativeWeakStructureBatch` binds the examples to one exact manifest digest,
source repository, commit/revision, license cohort, explicit allowed-use set,
and attribution/share-alike obligations. Each example must independently
declare training permission and match those source bindings.

The validation graph and validation batch are separate from the train graph
and train batch. The structure vocabulary is initialized from train only.
Source-family, group and example identities must be disjoint across train and
validation. Evidence IDs must exactly equal the provenance reachable from the
queried relations and their member symbols; additional or missing evidence is
rejected. Locked-test is not an accepted weak-training or validation split.

A weak batch must have an explicit structural authorization reference. The
existing `prototype/classiang_native_graph_rights.py` preflight is the source of
truth for exact graph/label/source-object and receipt-file verification; run it
before building training batches. This model API records those supplied
reference IDs but does not independently parse or validate the receipt file.
An optional language update requires its own separate authorization reference.
Nothing here creates or infers third-party permissions.

## Checkpoints and inference

`save_checkpoint()` persists the native structure state, weak head, language
workspace state, source/license provenance, separate purpose references and
weight digests. `load_checkpoint()` accepts only the expected weak-only model
type and validates the exact language, structure and complete-model digests.
A checkpoint whose Gold status or annotation status has been changed is
rejected.

`predict_native_classiang_weak_structure_query()` returns
`decision_status=hypothesis_only`, `gold_status=not_gold` and
`annotation_status=weak_only`. It never creates a PredictionCommit, Evidence
Reveal, semantic Gold record, or candidate promotion.

## Verification

Run:

```bash
python -m unittest tests.test_classiang_native_weak_structure -v
```

The tests cover train/validation source-family isolation, exact evidence
binding, native structure/readout parameter updates, a frozen language
workspace by default, explicit dual-purpose authorization for language
updates, rejection of modified or Gold-trained starting encoders, locked-test
rejection, weak-checkpoint round-trip, exact weight digests and refusal of a
tampered Gold label.

## Claim boundary

This lane demonstrates a trainable native structural encoder under weak
supervision. It does not make weak labels semantic Gold, prove source
authentication, establish out-of-distribution semantic transfer, or validate
the full CPG-EI model. Compare it against random-init, structure-only,
language-only and matched symbolic baselines on source-family-held-out
evaluation before making capability claims.
