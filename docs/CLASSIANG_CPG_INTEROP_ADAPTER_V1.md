# Classiang Native ↔ CPG-EI Interop v1

## Purpose

This adapter connects the native ordered relational-composition operator to the
repository's existing `prototype/cpg_interop.py` exchange contract. It does not
introduce a second candidate registry, commit ledger, evidence reveal store or
visibility policy.

## Mapping

- A native graph slice plus an explicitly ordered `NativeCompositionQuery`
  becomes an immutable `CandidateProposal`. Its definition digest binds the
  model version, graph relations, role-bound symbols, evidence metadata,
  context and relation order.
- A native inference becomes a `PredictionCommit` with canonical JSON,
  deterministic commit ID, input digest, episode/track/split context and model
  version.
- The shared `InferenceResult` records ranked hypothesis refs, evidence refs
  and caller-measured integer budget counters.
- Positive class 1 maps to `IDENTIFIED`; explicit-negative class 0 maps to
  `INCONSISTENT`; adjudicated-unknown class 2 maps to `UNKNOWN`; selective
  abstention maps to `ABSTAINED`. Unknown is never conflated with abstention.
- A later outcome can be attached as an `EvidenceReveal`; the adapter uses
  `validate_reveal_binding(..., require_context=True)` to bind it to the exact
  commit, episode, learner track and split.

## API

```python
from prototype.cpg_interop import EvidenceSplit
from prototype.classiang_native_interop import build_native_interop_exchange

exchange = build_native_interop_exchange(
    model, graph, query,
    query_id="query-001",
    scope="worldline:example",
    episode_id="episode-001",
    learner_track="classiang-native",
    split=EvidenceSplit.SUPPORT,
    budget_used={"relation_evaluations": 12},
)
```

The model output must preserve the query's explicit relation order and the
complete evidence slice. Evidence references not present in the graph are
rejected. Candidate identity changes when relation order or graph evidence
changes. The adapter does not promote predictions or evidence to Gold.

## Capability boundary

This is a transport/contract adapter, not a generator or a new inference
engine. The native model still scores an explicitly supplied relation-order
hypothesis and may abstain. It does not autonomously discover semantic
relations from raw historical text. Real-source Gold admission and independent
OOD/role-reversal/counterfactual evaluation remain separate release gates.
