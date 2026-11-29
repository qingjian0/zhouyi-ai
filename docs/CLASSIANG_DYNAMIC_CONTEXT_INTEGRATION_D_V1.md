# Stage D — Dynamic context and counterexample integration v1

Status: implementation adapter added; exact-head CI pending. This is an engineering integration, not a real-domain generalization result.

## Scope

Stage D must keep the context in which a class/analogy was accepted explicit and versioned. A change of task, domain, active/excluded dimensions, or assumptions must not silently preserve claims that were only valid under the prior context.

The implementation reuses existing components rather than creating another ledger:

- M22 `yixiang_context_revision_m22.py` remains the authoritative context-revision audit and stale-claim calculator.
- M30 remains the typed cross-context stability/transfer gate.
- M33 remains the intervention-design audit; it does not certify causal truth.
- M1/M2 EvidenceRefs and M19/M62 admission continue to govern evidence and Gold.
- `classiang_native_context.py` now adapts an M22 revision into deterministic native context tokens.
- `classiang_native_intervention_eval.py` can bind a held-out context-intervention pair to that explicit M22 revision.

## Native context adapter

`context_revision_context(revision, claim_id=...)` emits:

- revision kind/status/reviewed flag and version delta;
- before/after domain and goal;
- added/retired active and excluded dimensions;
- added/retired assumptions;
- counts of trigger evidence, affected/revalidated/stale claims;
- a claim-specific state: stale, revalidated, affected-pending, or unaffected.

Claim identifiers and evidence identifiers are not emitted as learned tokens. A claim ID is used only to select its status; evidence references remain in the separate provenance layer. `semantic_validity_established` remains false. An unreviewed revision is represented as unreviewed, never silently promoted to trusted evidence.

## Held-out intervention binding

When a `ContextInterventionPair` supplies an M22 revision, it must also supply the affected `claim_id`. The intervened example must contain every deterministic M22 revision token, and the base example must contain none of those later-version tokens. Every M22 trigger EvidenceRef must also resolve inside the union of the pair's admitted M1/M2 evidence receipts. The existing pair validator still requires:
- one held-out split;
- same adjudicated group and exact source lineage;
- same relation order and order evidence;
- same independent review/adjudication/scope;
- exact declared context symmetric difference.

This prevents a context-change evaluation from testing arbitrary token edits while omitting the context revision that explains them.

## Tests

Focused tests cover M22 expansion/revision state serialization, goal/dimension/assumption deltas, stale/revalidated/unaffected claim states, identifier non-leakage, deterministic ordering, unreviewed status preservation, malformed revision rejection, and exact placement of revision tokens on the intervened pair.

## Acceptance boundary

The adapter and evaluator test only the software contract. A new comparison harness reports the parallel sparse-hyperedge predictor, the existing recursive relational-composition predictor, and an M58 exact-mapping control. M58 currently has no context-token input, so it is explicitly reported as a context-agnostic structural control—not a context-aware predictor and not evidence of invariance. These synthetic fixture comparisons do not establish that a revised context is correct, that a stale claim is semantically false, or that a transfer generalizes. Real-domain acceptance still requires:
1. edition-verified source evidence and exact M1/M2 spans;
2. independent M19 annotations and adjudication;
3. source-family/object-family/context-family held-out cases;
4. static-context, no-revalidation, selective-revalidation, and full-revalidation baselines;
5. comparison against the existing recursive composition baseline and M58 mapping path under matched inputs/budgets;
6. multi-seed results, uncertainty, review cost, and failure cases.

No synthetic fixture or CI pass may be described as real historical Gold or scientific proof.
