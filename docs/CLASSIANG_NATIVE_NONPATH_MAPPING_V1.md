# Native Classiang Non-Path Mapping v1

## Purpose

This adapter connects native evidence-bound SymbolGraphs to the repository's
existing M57/M58 non-path relational-mapping benchmark and exact solver.
It reuses M58 search rather than creating a second combinatorial search engine.

## Structural mapping

- Native symbols become M58 typed nodes.
- Two-role native relations become directed binary constraints.
- Three-or-more-role relations become ordered n-ary hyperedge constraints.
- Relation predicates include the native relation type and its ordered role
  names, so swapping role semantics cannot pass as a match.
- Mapping is injective across distinct source symbols.
- Optional source/target type projections are explicit inputs and are included
  in the resulting content digest.
- The M58 solver supplies MRV search, an explicit state budget, and unique /
  ambiguous / no-solution / budget-exhausted outcomes.

## Evidence and open-world boundary

The adapter retains source relation and referenced-symbol evidence, plus target
evidence for each mapped symbol and exactly matched target relation. It carries
the reviewed flag and never promotes any mapping to Gold.

Only positive binary and n-ary facts are constraints in v1. Missing relations
in a text-derived target graph are unknown, not asserted negatives. We do not
silently add forbidden relations or global counts. Native conditions, contexts
and attributes remain in the hashed original graph snapshots but are not hard
constraints in this initial adapter.

Ambiguous outcomes are lower bounds because M58 stops after the requested
solution cap. A budget-exhausted outcome is not equivalent to no-solution.

Each mapping can be projected into the shared CPG-EI CandidateProposal DTO via
`to_cpg_candidate_proposal`; the aggregate search result maps to the shared
InferenceResult DTO via `to_cpg_inference_result`. The adapter therefore reuses
the single cross-track candidate and inference contracts rather than creating
another registry or result protocol.
The adapter checks finite structural correspondence only. Under the open-world
policy, no supported mapping becomes UNKNOWN rather than INCONSISTENT; only an
explicitly adjudicated contradiction could justify an inconsistent status. The
adapter does not establish semantic equivalence, historical interpretation,
causality or valid analogy.

## Reproducible API

```python
from prototype.classiang_native_nonpath_mapping import search_native_nonpath_mappings

result = search_native_nonpath_mappings(
    source_graph,
    target_graph,
    max_states=250_000,
    max_solutions=2,
)
```

