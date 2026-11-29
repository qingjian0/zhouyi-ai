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
For k selected relation slots and latent width d, pair/full-order interaction
construction costs O(k²d); slot projection costs O(kd²). The classifier has
O(K²d) weights for configured maximum order K, in addition to O(Vd + d² + Kd)
embedding, factor and position parameters. Candidate relation tuples are sparse
inputs; this scorer does not enumerate the power set of all graph relations.

## Why this is non-autoregressive

The relation slots are encoded independently and all pair/full-order
interactions are functions of that common slot tensor. There is no recurrent
transition from slot i to slot i+1, no next-candidate feedback, and no
requirement for a connected adjacent-symbol path. An ordered tuple can contain
non-adjacent or disconnected relations; order remains explicit through
slot-position bias and must not be mistaken for adjudicated historical order.

The dependency-free Python implementation remains the scalar reference. An
optional NumPy execution path now vectorizes the selected relation-slot
projection, triangular all-pairs interaction tensor and all-slot hyperedge
product within one composition; this is not merely a loop over independent
candidate batches. The backend is selected with `predict_query(...,
backend="numpy")` or `predict_many(..., backend="numpy")`. Exact feature and
prediction parity against the scalar path is tested to 1e-12. NumPy is already
installed by the repository's test workflow but remains an optional runtime
dependency. This establishes vectorized CPU execution, not GPU/multi-core
parallelism or a measured speedup; paired performance and resource benchmarks
remain required.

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
independent slot projections, non-adjacent high-order composition and isolated
full-order-channel gradient updates, evidence-bound local counterexample
revision, Gold-free
inference, admitted training, parameter updates, checkpoint round-trip and
order-preserving query scoring.

## Reproducible CPU inference benchmark

A paired scalar/NumPy query benchmark is available:

```bash
python -m benchmarks.benchmark_classiang_parallel \
  --dimensions 16,32 --orders 2,4,8 \
  --warmup 10 --repeats 100 \
  --output artifacts/classiang-parallel-cpu-benchmark.json
```

It uses the same deterministic synthetic graph, model parameters and query
for both backends, reports median/p95 end-to-end query latency and the
NumPy-over-Python median speed ratio, and records the runtime environment.
NumPy import/warm-up is excluded from timed samples. The benchmark is a CPU
inference microbenchmark only: it does not measure training throughput,
semantic accuracy, GPU execution, or multi-core parallelism. Results must be
reported from the actual target machine; no speedup is assumed in advance.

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


## Reusing YiXiang and dynamic-state representations

`prototype/classiang_native_context.py` is a thin adapter over the existing
`yixiang_encoding.py` and `dynamic_analogy.py` types. It does not implement a
second state machine or analogy engine.

- `yixiang_state_context` preserves the bottom-to-top six-line convention,
  binary state ID and lower/upper trigram identities.
- `yixiang_transition_context` preserves before/after states, exact moving
  line indices and the XOR change mask.
- `dynamic_transition_context` encodes explicit source/target relation-kind
  and context deltas while deliberately excluding opaque entity IDs.

The returned strings are context features accepted by the existing native
learner's `CompositionLabel.conditions` / `NativeCompositionQuery.context`
path. They are not annotations and do not establish a Yi-Xiang correspondence.
A training example may use these tokens only when the corresponding state
facts are part of the reviewed, evidence-admitted source record. The existing
train-only vocabulary initialization ensures validation/test-only context
values remain out of the learned vocabulary.

Tests: `tests/test_classiang_native_parallel.py` also checks NumPy/scalar
feature and prediction parity; `tests/test_classiang_native_context.py` checks
encoding convention,
transition deltas, canonical validation and rejection of unregistered dynamic
transitions.


## Evidence-bound counterexample revision

The parallel head reuses the existing `CounterexampleRevision` DTO and adds
`revise_from_counterexample`. It requires a train-split M19/M1/M2-admitted,
explicit positive/negative example that contradicts the current top prediction.
The caller must name the responsible relation slot from the adjudicated order.
The update propagates through that slot's unary feature, every incident
all-pairs interaction and the all-slot hyperedge channel; other slot embeddings
and position biases are not directly modified. Shared factors and classifier
parameters remain shared. The revision record binds the exact evidence IDs,
source lineage and M2 verification digest. This is local parameter revision,
not causal identification; counterfactual claims still require controlled
interventions and held-out evaluation.


## First measured CI CPU benchmark (2026-11-29)

The exact PR head `118a37f0c807868afd51d1a8753d85df27354804` produced
workflow artifact `classiang-parallel-cpu-inference-benchmark` in Actions
[#46222272646](https://github.com/qingjian0/zhouyi-ai/actions/runs/46222272646).
Environment: GitHub-hosted Linux x86_64, Python 3.11.18, NumPy available,
100 timed samples per backend/configuration after 10 warmups. Values below
are end-to-end query latency in milliseconds; speed ratio is Python median /
NumPy median (>1 means NumPy faster).

| Dimension | Relations | Python median / P95 | NumPy median / P95 | NumPy speed ratio |
|---:|---:|---:|---:|---:|
| 16 | 2 | 0.2218 / 0.2298 | 0.2265 / 0.2370 | 0.979x |
| 16 | 4 | 0.3008 / 0.3102 | 0.1694 / 0.1805 | 1.776x |
| 16 | 8 | 0.3319 / 0.3394 | 0.1928 / 0.2179 | 1.721x |
| 32 | 2 | 0.2737 / 0.2801 | 0.2198 / 0.2291 | 1.245x |
| 32 | 4 | 0.4141 / 0.4206 | 0.2346 / 0.2450 | 1.765x |
| 32 | 8 | 0.6899 / 1.1577 | 0.2663 / 0.3737 | 2.591x |

The measured NumPy path is **not universally faster**: at dimension 16 / two
relations it is about 2.1% slower by median. It is 1.25–2.59x faster in the
other five configurations on this hosted runner. This is preliminary
microbenchmark evidence, not a stable cross-machine performance guarantee.
It uses a deterministic synthetic graph and makes no semantic-accuracy,
training-throughput, GPU, or multi-core claim. The artifact expires after
30 days. Target laptop and Android measurements remain outstanding.
