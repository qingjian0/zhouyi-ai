"""Evidence-preserving adapter from native SymbolGraphs to M57/M58 non-path mapping.

The bounded M58 solver is reused as the search engine. This adapter supplies
native graph role/type/relation data and restores evidence lineage to each
mapping candidate. It uses positive binary and n-ary relations only: absence
from a text-derived graph is not converted into an explicit negative fact.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping

from prototype.classiang_native import Relation, SymbolGraph
from prototype.cpg_interop import (
    CandidateProposal,
    InferenceResult,
    InferenceStatus,
)
from prototype.yixiang_m58_autonomous_mapping import enumerate_mappings


@dataclass(frozen=True)
class NativeNonpathMappingCandidate:
    mapping_ref: str
    role_bindings: tuple[tuple[str, str], ...]
    matched_target_relation_ids: tuple[str, ...]
    source_evidence_ids: tuple[str, ...]
    target_evidence_ids: tuple[str, ...]
    evidence_reviewed: bool
    exact_structural_score: float = 1.0
    definition_digest: str = ""
    gold_status: str = "not_gold"


@dataclass(frozen=True)
class NativeNonpathMappingResult:
    status: str
    candidates: tuple[NativeNonpathMappingCandidate, ...]
    evaluated_states: int
    max_states: int
    solution_count_lower_bound: int
    more_solutions_may_exist: bool
    pattern_relation_ids: tuple[str, ...]
    target_relation_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    evidence_reviewed: bool
    pattern_graph_sha256: str
    target_graph_sha256: str
    type_projection_sha256: str
    gold_status: str = "not_gold"
    interpretation_ceiling: str = "structural_nonpath_mapping_hypothesis_not_semantic_equivalence"


def _canonical_digest(value: object) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _graph_digest(graph: SymbolGraph) -> str:
    return _canonical_digest(asdict(graph))


def _select_relations(
    graph: SymbolGraph,
    relation_ids: tuple[str, ...] | None,
    *,
    name: str,
) -> tuple[Relation, ...]:
    if relation_ids is None:
        selected = graph.relations
    else:
        if not isinstance(relation_ids, tuple) or not relation_ids:
            raise ValueError(f"{name} must be a non-empty tuple when supplied")
        if any(not isinstance(item, str) or not item.strip() for item in relation_ids):
            raise ValueError(f"{name} must contain non-empty relation IDs")
        if len(relation_ids) != len(set(relation_ids)):
            raise ValueError(f"{name} must contain unique relation IDs")
        by_id = {item.relation_id: item for item in graph.relations}
        missing = set(relation_ids) - set(by_id)
        if missing:
            raise ValueError(f"{name} references unknown relation IDs: {sorted(missing)}")
        selected = tuple(by_id[item] for item in relation_ids)
    return tuple(sorted(selected, key=lambda item: item.relation_id))


def _validate_type_projection(
    projection: Mapping[str, str] | None,
    *,
    name: str,
) -> dict[str, str]:
    if projection is None:
        return {}
    if not isinstance(projection, Mapping):
        raise ValueError(f"{name} must map symbol types to projected types")
    result: dict[str, str] = {}
    for key, value in projection.items():
        if (not isinstance(key, str) or not key.strip()
                or not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} keys and values must be non-empty strings")
        result[key] = value
    return dict(sorted(result.items()))


def _project_type(symbol_type: str, projection: Mapping[str, str]) -> str:
    return projection.get(symbol_type, symbol_type)


def _relation_predicate(relation: Relation) -> str:
    role_names = [role for role, _symbol_id in relation.roles]
    return relation.relation_type + "::roles=" + json.dumps(
        role_names, ensure_ascii=False, separators=(",", ":"),
    )


def _as_m58_graph(
    graph: SymbolGraph,
    relations: tuple[Relation, ...],
    *,
    type_projection: Mapping[str, str],
) -> dict:
    symbol_by_id = {item.symbol_id: item for item in graph.symbols}
    selected_symbol_ids = sorted({
        symbol_id
        for relation in relations
        for _role, symbol_id in relation.roles
    })
    nodes = {
        symbol_id: _project_type(symbol_by_id[symbol_id].symbol_type, type_projection)
        for symbol_id in selected_symbol_ids
    }
    binary_relations: list[dict[str, str]] = []
    hyperedges: list[dict] = []
    for relation in relations:
        predicate = _relation_predicate(relation)
        symbol_ids = [symbol_id for _role, symbol_id in relation.roles]
        if len(symbol_ids) == 2:
            binary_relations.append({
                "source": symbol_ids[0],
                "predicate": predicate,
                "target": symbol_ids[1],
            })
        elif len(symbol_ids) >= 3:
            hyperedges.append({
                "predicate": predicate,
                "nodes": symbol_ids,
            })
        else:
            raise ValueError("native relation must contain at least two roles")
    return {
        "nodes": nodes,
        "binary_relations": binary_relations,
        "hyperedges": hyperedges,
    }


def _evidence_for_relations(
    graph: SymbolGraph,
    relations: tuple[Relation, ...],
) -> tuple[str, ...]:
    symbol_by_id = {item.symbol_id: item for item in graph.symbols}
    evidence_ids = {
        evidence_id
        for relation in relations
        for evidence_id in relation.evidence_ids
    }
    evidence_ids.update(
        evidence_id
        for relation in relations
        for _role, symbol_id in relation.roles
        for evidence_id in symbol_by_id[symbol_id].evidence_ids
    )
    return tuple(sorted(evidence_ids))


def _matching_target_relations(
    source_relations: tuple[Relation, ...],
    target_relations: tuple[Relation, ...],
    role_bindings: Mapping[str, str],
) -> tuple[str, ...]:
    targets_by_signature: dict[tuple, list[str]] = {}
    for relation in target_relations:
        signature = (
            relation.relation_type,
            tuple((role, symbol_id) for role, symbol_id in relation.roles),
        )
        targets_by_signature.setdefault(signature, []).append(relation.relation_id)

    matches: list[str] = []
    for source in source_relations:
        mapped_roles = tuple(
            (role, role_bindings[symbol_id])
            for role, symbol_id in source.roles
        )
        matches.extend(targets_by_signature.get((source.relation_type, mapped_roles), ()))
    return tuple(sorted(set(matches)))


def search_native_nonpath_mappings(
    pattern_graph: SymbolGraph,
    target_graph: SymbolGraph,
    *,
    pattern_relation_ids: tuple[str, ...] | None = None,
    target_relation_ids: tuple[str, ...] | None = None,
    source_type_projection: Mapping[str, str] | None = None,
    target_type_projection: Mapping[str, str] | None = None,
    max_states: int = 250_000,
    max_solutions: int = 2,
) -> NativeNonpathMappingResult:
    """Find bounded injective mappings preserving binary and n-ary structure.

    Search delegates to the existing M58 exact symbolic solver. It never reads
    supplied candidate lists or evaluator truth. Positive structural features
    are required to match, but omitted target relations are not declared false.
    M58 stops after max_solutions, so ambiguous results carry a lower bound only.
    """
    if not isinstance(pattern_graph, SymbolGraph) or not isinstance(target_graph, SymbolGraph):
        raise ValueError("pattern_graph and target_graph must be SymbolGraph")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    if type(max_solutions) is not int or max_solutions < 2:
        raise ValueError("max_solutions must be an integer >= 2")

    pattern_graph.validate(require_reviewed=False)
    target_graph.validate(require_reviewed=False)
    source_projection = _validate_type_projection(
        source_type_projection, name="source_type_projection",
    )
    target_projection = _validate_type_projection(
        target_type_projection, name="target_type_projection",
    )
    source_relations = _select_relations(
        pattern_graph, pattern_relation_ids, name="pattern_relation_ids",
    )
    target_relations = _select_relations(
        target_graph, target_relation_ids, name="target_relation_ids",
    )
    if not source_relations:
        raise ValueError("pattern graph must contain at least one selected relation")
    if not target_relations:
        raise ValueError("target graph must contain at least one selected relation")

    pattern_payload = _as_m58_graph(
        pattern_graph, source_relations, type_projection=source_projection,
    )
    target_payload = _as_m58_graph(
        target_graph, target_relations, type_projection=target_projection,
    )
    source_symbol_ids = tuple(sorted(pattern_payload["nodes"]))
    source_evidence_ids = _evidence_for_relations(pattern_graph, source_relations)
    pattern_digest = _graph_digest(pattern_graph)
    target_digest = _graph_digest(target_graph)
    projection_digest = _canonical_digest({
        "source": source_projection,
        "target": target_projection,
    })
    common = {
        "max_states": max_states,
        "pattern_relation_ids": tuple(item.relation_id for item in source_relations),
        "target_relation_ids": tuple(item.relation_id for item in target_relations),
        "pattern_graph_sha256": pattern_digest,
        "target_graph_sha256": target_digest,
        "type_projection_sha256": projection_digest,
    }

    if len(source_symbol_ids) < 2:
        raise ValueError("non-path mapping requires at least two source symbols")
    if len(source_symbol_ids) > len(target_payload["nodes"]):
        evidence_map = {item.evidence_id: item for item in pattern_graph.evidence}
        return NativeNonpathMappingResult(
            status="no_solution",
            candidates=(),
            evaluated_states=0,
            solution_count_lower_bound=0,
            more_solutions_may_exist=False,
            evidence_ids=source_evidence_ids,
            evidence_reviewed=all(evidence_map[item].reviewed for item in source_evidence_ids),
            **common,
        )

    case = {
        "case_id": "native-nonpath-mapping",
        "pattern": {
            "roles": list(source_symbol_ids),
            "role_types": pattern_payload["nodes"],
            "binary_relations": pattern_payload["binary_relations"],
            # M58 deliberately uses role IDs on the pattern side and
            # mapped node IDs on the target side.
            "hyperedges": [
                {"predicate": edge["predicate"], "roles": edge["nodes"]}
                for edge in pattern_payload["hyperedges"]
            ],
            "forbidden_relations": [],
            "all_different": [list(source_symbol_ids)],
            "global_counts": [],
        },
        "target_graph": target_payload,
    }
    search = enumerate_mappings(
        case,
        mode="full_constraints",
        max_states=max_states,
        max_solutions=max_solutions,
    )

    source_evidence_map = {item.evidence_id: item for item in pattern_graph.evidence}
    target_evidence_map = {item.evidence_id: item for item in target_graph.evidence}
    target_symbol_map = {item.symbol_id: item for item in target_graph.symbols}
    target_relation_map = {item.relation_id: item for item in target_relations}
    candidates: list[NativeNonpathMappingCandidate] = []

    for mapping in search["solutions"]:
        bindings = tuple(sorted(mapping.items()))
        matched_relation_ids = _matching_target_relations(
            source_relations, target_relations, mapping,
        )
        mapped_target_symbol_ids = set(mapping.values())
        candidate_target_evidence = {
            evidence_id
            for symbol_id in mapped_target_symbol_ids
            for evidence_id in target_symbol_map[symbol_id].evidence_ids
        }
        candidate_target_evidence.update(
            evidence_id
            for relation_id in matched_relation_ids
            for evidence_id in target_relation_map[relation_id].evidence_ids
        )
        target_evidence_ids = tuple(sorted(candidate_target_evidence))
        reviewed = (
            all(source_evidence_map[item].reviewed for item in source_evidence_ids)
            and all(target_evidence_map[item].reviewed for item in target_evidence_ids)
        )
        mapping_digest = _canonical_digest({
            "pattern_graph_sha256": pattern_digest,
            "target_graph_sha256": target_digest,
            "pattern_relation_ids": common["pattern_relation_ids"],
            "target_relation_ids": common["target_relation_ids"],
            "type_projection_sha256": projection_digest,
            "role_bindings": [list(item) for item in bindings],
        })
        candidates.append(NativeNonpathMappingCandidate(
            mapping_ref=f"classiang-nonpath:{mapping_digest[:24]}@1",
            role_bindings=bindings,
            matched_target_relation_ids=matched_relation_ids,
            source_evidence_ids=source_evidence_ids,
            target_evidence_ids=target_evidence_ids,
            evidence_reviewed=reviewed,
            definition_digest=mapping_digest,
        ))

    aggregate_evidence_ids = tuple(sorted(
        set(source_evidence_ids)
        | {item for candidate in candidates for item in candidate.target_evidence_ids}
    ))
    aggregate_reviewed = (
        all(source_evidence_map[item].reviewed for item in source_evidence_ids)
        and all(
            target_evidence_map[item].reviewed
            for candidate in candidates
            for item in candidate.target_evidence_ids
        )
    )
    return NativeNonpathMappingResult(
        status=search["status"],
        candidates=tuple(candidates),
        evaluated_states=search["states"],
        solution_count_lower_bound=len(candidates),
        more_solutions_may_exist=search["status"] in ("ambiguous", "budget_exhausted"),
        evidence_ids=aggregate_evidence_ids,
        evidence_reviewed=aggregate_reviewed,
        **common,
    )


def to_cpg_candidate_proposal(
    candidate: NativeNonpathMappingCandidate,
    *,
    scope: str,
    track_id: str = "classiang-native-nonpath",
    grammar_version: str = "m57-m58-nonpath-v1",
    estimated_cost: float = 0.0,
) -> CandidateProposal:
    """Project one immutable non-path mapping into the shared CPG-EI candidate DTO."""
    if not isinstance(candidate, NativeNonpathMappingCandidate):
        raise ValueError("candidate must be NativeNonpathMappingCandidate")
    if not isinstance(candidate.definition_digest, str) or len(candidate.definition_digest) != 64:
        raise ValueError("candidate definition digest must be a full SHA-256")
    evidence_refs = tuple(sorted(set(
        candidate.source_evidence_ids + candidate.target_evidence_ids
    )))
    return CandidateProposal(
        candidate_ref=candidate.mapping_ref,
        track_id=track_id,
        scope=scope,
        grammar_version=grammar_version,
        definition_digest=candidate.definition_digest,
        evidence_refs=evidence_refs,
        estimated_cost=estimated_cost,
        complexity=max(1, len(candidate.role_bindings)),
    )


def to_cpg_inference_result(
    result: NativeNonpathMappingResult,
    *,
    query_id: str,
    scope: str,
    budget_name: str = "m58_search_states",
) -> InferenceResult:
    """Map M58 search statuses and budget use into the shared CPG-EI result DTO."""
    if not isinstance(result, NativeNonpathMappingResult):
        raise ValueError("result must be NativeNonpathMappingResult")
    status_map = {
        "unique": InferenceStatus.IDENTIFIED,
        "ambiguous": InferenceStatus.AMBIGUOUS,
        "no_solution": InferenceStatus.UNKNOWN,
        "budget_exhausted": InferenceStatus.BUDGET_EXHAUSTED,
    }
    try:
        status = status_map[result.status]
    except KeyError as exc:
        raise ValueError("unsupported native non-path mapping status") from exc
    ranked_refs = (
        tuple(item.mapping_ref for item in result.candidates)
        if status in (InferenceStatus.IDENTIFIED, InferenceStatus.AMBIGUOUS)
        else ()
    )
    return InferenceResult(
        query_id=query_id,
        scope=scope,
        status=status,
        ranked_hypothesis_refs=ranked_refs,
        evidence_refs=tuple(sorted(set(result.evidence_ids))),
        budget_used=((budget_name, result.evaluated_states),),
    )
