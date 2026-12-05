"""Executable CPG-EI inference slice from Yixiang to native Classiang.

Yixiang/SROK proposes hypotheses, typed CSG-GCR coordinates alternatives,
and native Classiang scores an explicit relation order. This function builds
immutable interop exchanges. Its optional in-process persistence parameter is
a test harness only; deployed observer, learner and evaluator processes use
the staged helpers in cpg_ei_native_lifecycle_ipc, followed by the isolated
E12-A6 writer. Hypotheses remain hypotheses and are never promoted to facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from prototype.classiang_native import Relation as NativeRelation, SymbolGraph
from prototype.classiang_native_context import (
    yixiang_state_context,
    yixiang_transition_context,
)
from prototype.classiang_native_interop import (
    NativeInteropExchange,
    build_native_interop_exchange,
)
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.cpg_ei_native_lifecycle import (
    NativeLifecycleIngestion,
    NativeLifecycleInProcessTestServices,
    persist_native_interop_exchange_in_process_for_tests,
)
from prototype.cpg_interop import EvidenceSplit
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.srok0_kernel import Node as SrokNode
from prototype.typed_csg_gcr import TypedCandidateCoordinator
from prototype.yixiang_analogy import Relation as YixiangRelation
from prototype.yixiang_csg_gcr_adapter import (
    YixiangCsgGcrResult,
    coordinate_yixiang_compositions,
)
from prototype.yixiang_role_transform import RoleTransform
from prototype.yixiang_encoding import HexagramState, HexagramTransition
from prototype.yixiang_srok_adapter import (
    YixiangCompositionResult,
    propose_yixiang_compositions,
)


@dataclass(frozen=True)
class CpgEiNativeCandidate:
    proposal_id: str
    relation_id: str
    exchange: NativeInteropExchange
    semantic_status: str = "HYPOTHESIS_ONLY"


@dataclass(frozen=True)
class CpgEiNativeCycleResult:
    yixiang: YixiangCompositionResult
    coordination: YixiangCsgGcrResult
    candidates: tuple[CpgEiNativeCandidate, ...]
    lifecycle_ingestions: tuple[NativeLifecycleIngestion, ...] = ()
    semantic_status: str = "HYPOTHESIS_ONLY"
    lifecycle_status: str = "NOT_PERSISTED"


def run_cpg_ei_native_cycle(
    relation: YixiangRelation,
    transform: RoleTransform,
    workspace_nodes: Sequence[SrokNode],
    base_graph: SymbolGraph,
    model: Any,
    *,
    context_relation_ids: tuple[str, ...],
    parent_state_ref: str,
    branch_id: str,
    query_id: str,
    scope: str,
    episode_id: str,
    learner_track: str,
    split: EvidenceSplit,
    in_process_test_services: NativeLifecycleInProcessTestServices | None = None,
    query_context: tuple[str, ...] = (),
    yixiang_state: HexagramState | None = None,
    yixiang_transition: HexagramTransition | None = None,
    node_scores: Mapping[str, float] | None = None,
    constraints: GlobalConstraints = GlobalConstraints(),
    coordinator: TypedCandidateCoordinator | None = None,
    srok_limit: int = 16,
    max_candidates_per_role: int = 32,
    max_expansions: int = 10_000,
) -> CpgEiNativeCycleResult:
    """Execute one bounded Yixiang → SROK → CSG-GCR → native-model cycle.

    context_relation_ids is an explicit ordered sequence supplied by the
    caller. The function never sorts or guesses semantic relation order.
    Every Yixiang alternative is evaluated separately after global
    coordination; alternatives are not combined as simultaneous facts.
    Supplying in_process_test_services enables the legacy in-process test
    harness only. Production roles must use the staged E09/E12-A6 IPC helpers;
    this parameter is not a deployment path.
    """
    if not isinstance(base_graph, SymbolGraph):
        raise TypeError("base_graph must be a SymbolGraph")
    if not isinstance(context_relation_ids, tuple) or not context_relation_ids:
        raise ValueError("context_relation_ids must be a non-empty ordered tuple")
    if any(not isinstance(item, str) or not item.strip() for item in context_relation_ids):
        raise ValueError("context_relation_ids must contain non-empty IDs")
    if len(context_relation_ids) != len(set(context_relation_ids)):
        raise ValueError("context_relation_ids must not contain duplicates")
    if not isinstance(query_context, tuple) or len(query_context) != len(set(query_context)):
        raise ValueError("query_context must be a tuple of unique values")
    if any(not isinstance(item, str) or not item.strip() for item in query_context):
        raise ValueError("query_context values must be non-empty strings")
    if not isinstance(split, EvidenceSplit):
        raise ValueError("split must be an EvidenceSplit")
    for name, value in (
        ("parent_state_ref", parent_state_ref),
        ("branch_id", branch_id),
        ("query_id", query_id),
        ("scope", scope),
        ("episode_id", episode_id),
        ("learner_track", learner_track),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty text")

    context_tokens = list(query_context)
    if yixiang_state is not None:
        context_tokens.extend(yixiang_state_context(yixiang_state))
    if yixiang_transition is not None:
        context_tokens.extend(yixiang_transition_context(yixiang_transition))
    if len(context_tokens) != len(set(context_tokens)):
        raise ValueError("query_context and encoded Yixiang context tokens must be unique")
    effective_context = tuple(context_tokens)

    base_graph.validate(require_reviewed=False)
    known_relation_ids = {item.relation_id for item in base_graph.relations}
    if not set(context_relation_ids) <= known_relation_ids:
        raise ValueError("context_relation_ids references an unknown base relation")

    yixiang = propose_yixiang_compositions(
        relation,
        transform,
        workspace_nodes,
        node_scores=node_scores,
        limit=srok_limit,
        max_candidates_per_role=max_candidates_per_role,
        max_expansions=max_expansions,
    )
    coordination = coordinate_yixiang_compositions(
        yixiang,
        parent_state_ref=parent_state_ref,
        branch_id=branch_id,
        constraints=constraints,
        coordinator=coordinator,
    )

    proposal_by_id = {
        item.proposal.proposal_id: item
        for item in coordination.proposals
    }
    known_symbols = {item.symbol_id for item in base_graph.symbols}
    known_evidence = {item.evidence_id for item in base_graph.evidence}
    outputs = []

    for coordinated in coordination.coordination.candidates:
        selected_ids = coordinated.coordinated.proposal_ids
        if len(selected_ids) != 1:
            raise ValueError(
                "one Yixiang search result must coordinate to exactly one alternative"
            )
        proposal_id = selected_ids[0]
        typed = proposal_by_id.get(proposal_id)
        if typed is None:
            raise ValueError("CSG-GCR returned a proposal outside the submitted Yixiang batch")

        roles = tuple(
            (binding.role, binding.member_id)
            for binding in typed.hyperedge.roles
        )
        member_ids = {member_id for _role, member_id in roles}
        if not member_ids <= known_symbols:
            raise ValueError("Yixiang proposal references symbols absent from the native graph")
        evidence_refs = tuple(sorted(set(typed.proposal.evidence_refs)))
        if not evidence_refs or not set(evidence_refs) <= known_evidence:
            raise ValueError("Yixiang proposal evidence must already exist in the native graph")

        relation_id = f"cpg-ei-yixiang:{proposal_id}"
        if relation_id in known_relation_ids:
            raise ValueError("generated Yixiang relation ID collides with the base graph")
        native_relation = NativeRelation(
            relation_id=relation_id,
            relation_type=typed.hyperedge.relation_type,
            roles=roles,
            evidence_ids=evidence_refs,
        )
        inference_graph = SymbolGraph(
            evidence=base_graph.evidence,
            symbols=base_graph.symbols,
            relations=base_graph.relations + (native_relation,),
            schema_version=base_graph.schema_version,
        )
        inference_graph.validate(require_reviewed=False)
        query = NativeCompositionQuery(
            ordered_relation_ids=context_relation_ids + (relation_id,),
            context=effective_context,
        )
        exchange = build_native_interop_exchange(
            model,
            inference_graph,
            query,
            query_id=f"{query_id}:{proposal_id}",
            scope=scope,
            episode_id=episode_id,
            learner_track=learner_track,
            split=split,
            budget_used={
                "csg_gcr_expanded_states": coordination.coordination.expanded_states,
                "native_relation_count": len(query.ordered_relation_ids),
            },
        )
        outputs.append(CpgEiNativeCandidate(
            proposal_id=proposal_id,
            relation_id=relation_id,
            exchange=exchange,
        ))

    lifecycle_ingestions = []
    lifecycle_status = "NOT_PERSISTED"
    if in_process_test_services is not None:
        if not outputs:
            lifecycle_status = "NO_CANDIDATES"
        else:
            feedback = in_process_test_services.feedback_by_evidence_id
            if not isinstance(feedback, Mapping):
                raise TypeError("lifecycle feedback_by_evidence_id must be a mapping")
            source_refs = {
                evidence_ref
                for item in outputs
                for evidence_ref in item.exchange.candidate.evidence_refs
            }
            missing = sorted(source_refs - set(feedback))
            if missing:
                raise ValueError(
                    "lifecycle evaluator feedback must cover exactly the cycle evidence "
                    f"slice; missing={missing}"
                )
            costs = in_process_test_services.measurement_cost_by_evidence
            if costs is not None and (
                not isinstance(costs, Mapping) or set(costs) - source_refs
            ):
                raise ValueError("lifecycle measurement costs may only reference cycle evidence")
            for item in outputs:
                item_refs = item.exchange.candidate.evidence_refs
                item_feedback = {ref: feedback[ref] for ref in item_refs}
                item_costs = (
                    None if costs is None
                    else {ref: costs[ref] for ref in item_refs if ref in costs}
                )
                try:
                    ingestion = persist_native_interop_exchange_in_process_for_tests(
                        item.exchange,
                        authority=in_process_test_services.authority,
                        e09_store=in_process_test_services.e09_store,
                        ledger=in_process_test_services.ledger,
                        domain_registry=in_process_test_services.domain_registry,
                        episode_id=episode_id,
                        observer_credential=in_process_test_services.observer_credential,
                        learner_credential=in_process_test_services.learner_credential,
                        evaluator_credential=in_process_test_services.evaluator_credential,
                        feedback_by_evidence_id=item_feedback,
                        measurement_cost_by_evidence=item_costs,
                        feature_schema_version=in_process_test_services.feature_schema_version,
                    )
                except Exception as exc:
                    completed = len(lifecycle_ingestions)
                    raise RuntimeError(
                        "native cycle lifecycle persistence failed for proposal "
                        f"{item.proposal_id}; {completed} earlier candidate(s) completed; "
                        "retrying the same cycle is safe through E09 event idempotency "
                        "and E12-A6 bundle replay"
                    ) from exc
                lifecycle_ingestions.append(ingestion)
            lifecycle_status = "PERSISTED"

    return CpgEiNativeCycleResult(
        yixiang=yixiang,
        coordination=coordination,
        candidates=tuple(outputs),
        lifecycle_ingestions=tuple(lifecycle_ingestions),
        lifecycle_status=lifecycle_status,
    )
