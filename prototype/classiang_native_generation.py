"""Bounded, order-sensitive proposal generation for native Classiang graphs.

This is a deterministic breadth-first, non-autoregressive structural proposal
operator. It enumerates complete relation sequences from sparse shared-symbol
transitions; it does not infer causal direction or treat a proposal as Gold.
Every candidate retains role-bound hop links and evidence provenance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

from prototype.classiang_native import SymbolGraph


@dataclass(frozen=True)
class OrderedCompositionCandidate:
    ordered_relation_ids: tuple[str, ...]
    symbol_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    shared_symbol_hops: tuple[tuple[tuple[str, str, str], ...], ...]
    depth: int
    evidence_reviewed: bool
    definition_digest: str


@dataclass(frozen=True)
class OrderedCompositionGenerationResult:
    candidates: tuple[OrderedCompositionCandidate, ...]
    evaluated_states: int
    expanded_prefixes: int
    truncated: bool
    reason: str


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generate_ordered_compositions(
    graph: SymbolGraph,
    *,
    min_depth: int = 2,
    max_depth: int = 4,
    max_candidates: int = 256,
    max_states: int = 100_000,
) -> OrderedCompositionGenerationResult:
    """Generate bounded ordered relation sequences over shared-symbol hops.

    Each adjacent relation pair must share at least one symbol. Both traversal
    directions are considered: graph storage order and relation IDs never
    determine semantic order. Repeated relations are forbidden within a
    sequence. The result is a proposal set, not an adjudicated order, causal
    path, semantic analogy, or Gold annotation.

    Search proceeds breadth-first by sequence depth. All proposals at a depth
    are generated from the previous frontier before moving to the next depth,
    so no candidate is selected autoregressively from a model's previous
    candidate score. Explicit state and candidate budgets bound combinatorial
    growth; truncation is reported rather than hidden.
    """
    graph.validate(require_reviewed=False)
    for name, value, minimum in (
        ("min_depth", min_depth, 2),
        ("max_depth", max_depth, 2),
        ("max_candidates", max_candidates, 1),
        ("max_states", max_states, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if min_depth > max_depth:
        raise ValueError("min_depth cannot exceed max_depth")

    relation_by_id = {item.relation_id: item for item in graph.relations}
    symbol_by_id = {item.symbol_id: item for item in graph.symbols}
    evidence_by_id = {item.evidence_id: item for item in graph.evidence}
    relation_ids = tuple(sorted(relation_by_id))

    symbols_by_relation = {
        relation_id: {
            symbol_id: role
            for role, symbol_id in relation_by_id[relation_id].roles
        }
        for relation_id in relation_ids
    }

    # Sparse directed adjacency. Each edge records the shared symbol and the
    # role it occupies in both relation records; it does not assume role names
    # imply temporal or causal direction.
    adjacency: dict[str, tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...]] = {}
    for left_id in relation_ids:
        edges = []
        left_roles = symbols_by_relation[left_id]
        for right_id in relation_ids:
            if left_id == right_id:
                continue
            right_roles = symbols_by_relation[right_id]
            shared = tuple(
                sorted(
                    (symbol_id, left_roles[symbol_id], right_roles[symbol_id])
                    for symbol_id in set(left_roles) & set(right_roles)
                )
            )
            if shared:
                edges.append((right_id, shared))
        adjacency[left_id] = tuple(edges)

    candidates: dict[tuple[str, ...], OrderedCompositionCandidate] = {}
    frontier: list[tuple[str, ...]] = [(relation_id,) for relation_id in relation_ids]
    evaluated_states = 0
    expanded_prefixes = 0
    truncated = False
    reason = "SEARCH_COMPLETED_WITHIN_DECLARED_BOUND"

    for depth in range(2, max_depth + 1):
        next_frontier: list[tuple[str, ...]] = []
        for prefix in frontier:
            expanded_prefixes += 1
            last_id = prefix[-1]
            for next_id, hop in adjacency[last_id]:
                if next_id in prefix:
                    continue
                if evaluated_states >= max_states:
                    truncated = True
                    reason = "STATE_BUDGET_EXHAUSTED"
                    break
                evaluated_states += 1
                sequence = prefix + (next_id,)

                if depth >= min_depth:
                    if sequence not in candidates:
                        if len(candidates) >= max_candidates:
                            truncated = True
                            reason = "CANDIDATE_BUDGET_EXHAUSTED"
                            break

                        selected_relations = [relation_by_id[item] for item in sequence]
                        selected_symbol_ids = tuple(sorted({
                            symbol_id
                            for relation in selected_relations
                            for _role, symbol_id in relation.roles
                        }))
                        selected_evidence_ids = {
                            evidence_id
                            for relation in selected_relations
                            for evidence_id in relation.evidence_ids
                        }
                        selected_evidence_ids.update(
                            evidence_id
                            for symbol_id in selected_symbol_ids
                            for evidence_id in symbol_by_id[symbol_id].evidence_ids
                        )
                        evidence_ids = tuple(sorted(selected_evidence_ids))
                        reviewed = all(
                            evidence_by_id[item].reviewed for item in evidence_ids
                        )
                        hop_rows = []
                        for left_id, right_id in zip(sequence, sequence[1:]):
                            left_roles = symbols_by_relation[left_id]
                            right_roles = symbols_by_relation[right_id]
                            hop_rows.append(tuple(sorted(
                                (symbol_id, left_roles[symbol_id], right_roles[symbol_id])
                                for symbol_id in set(left_roles) & set(right_roles)
                            )))
                        payload = {
                            "ordered_relation_ids": sequence,
                            "relations": [asdict(item) for item in selected_relations],
                            "symbols": [
                                asdict(symbol_by_id[item]) for item in selected_symbol_ids
                            ],
                            "evidence": [
                                asdict(evidence_by_id[item]) for item in evidence_ids
                            ],
                            "shared_symbol_hops": hop_rows,
                        }
                        candidates[sequence] = OrderedCompositionCandidate(
                            ordered_relation_ids=sequence,
                            symbol_ids=selected_symbol_ids,
                            evidence_ids=evidence_ids,
                            shared_symbol_hops=tuple(hop_rows),
                            depth=depth,
                            evidence_reviewed=reviewed,
                            definition_digest=_digest(payload),
                        )

                if depth < max_depth:
                    next_frontier.append(sequence)
            if truncated:
                break
        if truncated:
            break
        frontier = next_frontier
        if not frontier:
            break

    ordered = tuple(
        candidates[key]
        for key in sorted(candidates, key=lambda item: (len(item), item))
    )
    return OrderedCompositionGenerationResult(
        candidates=ordered,
        evaluated_states=evaluated_states,
        expanded_prefixes=expanded_prefixes,
        truncated=truncated,
        reason=reason,
    )
