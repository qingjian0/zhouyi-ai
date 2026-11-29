# Native Classiang parallel sparse hyperedge model v1

## Purpose

This is the first trainable non-autoregressive composition operator alongside
`NativeRelationalCompositionModel`. It does not replace the recurrent
operator; both are retained for controlled comparison on the same admitted
examples and split policy.

## Computation

For an ordered sparse relation tuple of length n (2 ≤ n ≤ max_order):

1. Each relation is encoded independently from the existing native typed
   vocabulary (predicate, role names, role-bound symbol type/domain/attributes,
   conditions and context).
2. Every slot is projected through the same low-rank factors plus a
   slot-position bias. No slot reads a previous slot's hidden state.
3. The composition representation contains:
   - each individual slot projection;
   - a factorized interaction for every pair i < j, not only adjacent pairs;
   - one full-order n-way interaction formed by multiplying the projected
     slots in each latent factor.
4. A three-class softmax predicts explicit-negative, positive, or adjudicated
   unknown. Low vocabulary coverage and low predictive confidence are separate abstention causes; neither is converted into class 2. Confidence calibration targets decision coverage only among examples that pass the vocabulary-coverage gate.

The factorized representation avoids materializing a dense n-way tensor.
For latent rank r, its interaction cost and classifier parameter count are both O(n²r),
plus O(r² + nr) for the shared factors and position projections. Candidate relation tuples are
sparse inputs; this scorer does not enumerate the power set of all graph
relations.

## Why this is non-autoregressive

The relation slots are encoded independently and all pair/full-order
interactions are functions of that common slot tensor. There is no recurrent
transition from slot i to slot i+1, no next-candidate feedback, and no
requirement for a connected adjacent-symbol path. An ordered tuple can contain
non-adjacent or disconnected relations; order remains explicit through
slot-position bias and must not be mistaken for adjudicated historical order.

The current reference implementation uses deterministic Python loops to
construct the factorized operations. Its dependency graph is parallelizable,
but this version does **not** claim multi-core/GPU execution or measured
hardware speedup. Kernel/vectorization work and compute-matched benchmarks are
separate acceptance requirements.

## Training and evidence boundary

`fit` accepts only typed `AdmittedCompositionExample` values, checks the
schema-v2 adjudicated order, reviewed label contract, and train split, and
rejects weak co-occurrence proxies. The method itself does not execute the
isolated Gold preflight or re-verify M1 byte spans. Production training is now
wired through `train_verified_native_model --model-backend parallel_sparse_hyperedge`:
that path performs the existing separate M19/M1/M2 preflight, builds examples
with `build_examples_from_verified_admission`, fits on train only, calibrates
on validation only, seals the checkpoint, and delegates locked-test to the
isolated evaluator. The evaluator dispatches by the checkpoint's exact model
type. Hand-constructed receipts in unit tests are optimizer fixtures, not Gold
evidence. The model has no API that writes Gold annotations.

The existing recurrent native operator remains the sequential baseline. The
new head is a research comparison model, not a completed CPG-EI engine,
general-purpose language model, or proof of Yi-Xiang semantic validity.

## Tests

`tests/test_classiang_native_parallel.py` covers order sensitivity,
independent slot projections, non-adjacent high-order composition, Gold-free
inference, admitted training, parameter updates, checkpoint round-trip and
order-preserving query scoring.

## Remaining evaluation

- Compare with the recurrent operator and M58 on identical M19/M1/M2-admitted
  train/dev/locked-test examples.
- Include order reversal, disconnected/non-adjacent relation tuples, 3–8 way
  combinations, composition OOD and counterfactual negatives.
- Match parameter count, training data, seeds, wall time and memory budget.
- Add a vectorized execution backend only after scalar reference equivalence
  tests exist; report actual CPU/GPU utilization and throughput.
- Do not claim broad cognition or a native foundation model from synthetic
  fixtures or CI success.


## Verified Gold training integration

From the repository root, use the existing native Gold inputs and add:

```bash
python -m prototype.classiang_native_operator_model \
  --graph artifacts/native-train-validation-graph.json \
  --test-graph artifacts/native-locked-test-graph.json \
  --train-labels artifacts/gold/train.jsonl \
  --validation-labels artifacts/gold/validation.jsonl \
  --test-labels artifacts/gold/locked-test.jsonl \
  --train-admission artifacts/admission/train.jsonl \
  --validation-admission artifacts/admission/validation.jsonl \
  --test-admission artifacts/admission/locked-test.jsonl \
  --m1-database artifacts/evidence/m1.sqlite \
  --model-backend parallel_sparse_hyperedge \
  --max-order 8 --dimension 24 --epochs 80 \
  --checkpoint artifacts/classiang-parallel-hyperedge.json \
  --report artifacts/classiang-parallel-hyperedge-report.json
```

This command is an interface integration, not a claim that a qualifying real
Gold corpus is currently present. It will fail closed if the existing admission
inputs are absent, unreviewed, invalid, or split-leaking.
