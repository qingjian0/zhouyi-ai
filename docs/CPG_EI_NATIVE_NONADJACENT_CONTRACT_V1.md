# Native Classiang non-adjacent composition contract v1

## Purpose

Verify that the native CPG-EI inference path can represent an explicitly ordered
composition whose members are non-adjacent in the available relation inventory.
The fixture contains relations a, b, c, d, e; the query uses a-c-e and must not
silently insert b or d.

## Contract under test

- The native structure encoder accepts a three-member query with gaps in the
  graph's relation inventory.
- The caller-supplied order is preserved; reversing the query is not silently
  canonicalized.
- Evidence provenance contains only evidence reachable from the selected
  relations.
- The shared native Classiang inference adapter handles the query without
  manufacturing Gold admission; the result remains `gold_status=not_gold`.
- Duplicate and unknown relation IDs are rejected.

## Claim boundary

This is an inference-contract regression test, not a learning or OOD accuracy
benchmark. It does not establish that the model can infer unseen semantic
compositions, transfer across held-out source families, or reason over
natural-language Yi-Xue material. Those claims require a separately trained
model, family-disjoint data, held-out labels, and locked evaluation.

## Run

```bash
python -m unittest tests.test_classiang_native_nonadjacent_composition -v
```
