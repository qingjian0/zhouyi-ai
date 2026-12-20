"""ANC-native cognitive runtime: structural cognition, parallel critics, and durable memory.

This runtime composes existing Classiang cognition, bounded non-autoregressive
relation search, independent verification workers, adaptive counterexample
refinement, and the append-only ZPCM event log. It is a measurable cognitive
orchestration slice, not a claim of general intelligence or autonomous perception.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from typing import Mapping

from prototype.classiang_native import Composition, EvidenceRef, SymbolGraph
from prototype.classiang_native_learning import (
    NativeCompositionScorer, NativeRoleBindingModel,
)
from prototype.classiang_native_generation import (
    OrderedCompositionCandidate,
    generate_ordered_compositions,
)
from prototype.classiang_native_pipeline import (
    NativeClassiangCycleResult,
    run_native_classiang_cycle,
)
from prototype.classiang_pipeline import ClassiangCycleRequest
from prototype.zpcm_memory import ZPCMMemory, ZPCMError


@dataclass(frozen=True)
class ANCCognitionConfig:
    max_depth: int = 4
    max_candidates: int = 256
    max_states: int = 100_000
    max_workers: int = 3
    parallel_min_candidates: int = 16
    max_refinements: int = 64
    accept_threshold: float = 0.85
    learned_score_threshold: float = 0.5

    def validate(self) -> None:
        for name, value, minimum in (
            ("max_depth", self.max_depth, 2),
            ("max_candidates", self.max_candidates, 1),
            ("max_states", self.max_states, 1),
            ("max_workers", self.max_workers, 1),
            ("parallel_min_candidates", self.parallel_min_candidates, 1),
            ("max_refinements", self.max_refinements, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (isinstance(self.accept_threshold, bool)
                or not isinstance(self.accept_threshold, (int, float))
                or not 0.0 < self.accept_threshold <= 1.0):
            raise ValueError("accept_threshold must be in (0, 1]")
        if (isinstance(self.learned_score_threshold, bool)
                or not isinstance(self.learned_score_threshold, (int, float))
                or not 0.0 <= self.learned_score_threshold <= 1.0):
            raise ValueError("learned_score_threshold must be in [0, 1]")


@dataclass(frozen=True)
class AgentVerdict:
    agent: str
    candidate_id: str
    passed: bool
    score: float
    findings: tuple[str, ...]


@dataclass(frozen=True)
class ANCCandidateAssessment:
    candidate_id: str
    ordered_relation_ids: tuple[str, ...]
    decision: str
    support_score: float
    agent_verdicts: tuple[AgentVerdict, ...]
    refined: bool
    refinement_findings: tuple[str, ...]
    prior_decisions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ANCCognitionResult:
    task_id: str
    scope: str
    graph_digest: str
    cognition: NativeClassiangCycleResult
    search_states: int
    search_truncated: bool
    candidate_assessments: tuple[ANCCandidateAssessment, ...]
    accepted_count: int
    abstained_count: int
    rejected_count: int
    refinements_used: int
    memory_event_id: str | None
    memory_item_id: str | None
    memory_digest: str | None
    task_signature: str = ""
    memory_retrieved_count: int = 0
    memory_guided_refinements: int = 0
    parallel_agents_used: bool = False

    def to_report(self) -> dict:
        return {
            "schema_version": "anc-native-cognition-v1",
            "task_id": self.task_id,
            "scope": self.scope,
            "graph_digest": self.graph_digest,
            "task_signature": self.task_signature,
            "memory_retrieved_count": self.memory_retrieved_count,
            "memory_guided_refinements": self.memory_guided_refinements,
            "parallel_agents_used": self.parallel_agents_used,
            "search": {
                "evaluated_states": self.search_states,
                "truncated": self.search_truncated,
                "candidate_count": len(self.candidate_assessments),
            },
            "decisions": {
                "accepted": self.accepted_count,
                "abstained": self.abstained_count,
                "rejected": self.rejected_count,
            },
            "refinements_used": self.refinements_used,
            "candidates": [
                {
                    "candidate_id": item.candidate_id,
                    "ordered_relation_ids": list(item.ordered_relation_ids),
                    "decision": item.decision,
                    "support_score": item.support_score,
                    "refined": item.refined,
                    "refinement_findings": list(item.refinement_findings),
                    "prior_decisions": list(item.prior_decisions),
                    "agents": [
                        {
                            "agent": verdict.agent,
                            "passed": verdict.passed,
                            "score": verdict.score,
                            "findings": list(verdict.findings),
                        }
                        for verdict in item.agent_verdicts
                    ],
                }
                for item in self.candidate_assessments
            ],
            "memory": {
                "event_id": self.memory_event_id,
                "item_id": self.memory_item_id,
                "digest": self.memory_digest,
            },
            "evidence_boundary": (
                "candidate proposals and verifier scores are not semantic or causal truth"
            ),
        }


def _canonical_digest(value: object) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _candidate_id(candidate: OrderedCompositionCandidate) -> str:
    return _canonical_digest({
        "relations": candidate.ordered_relation_ids,
        "definition": candidate.definition_digest,
    })


def _explicit_conflicts(values: set[str]) -> tuple[str, ...]:
    conflicts = []
    for value in sorted(values):
        if value.startswith("not:") and value[4:] in values:
            conflicts.append(value[4:])
        elif value.startswith("! ") and value[2:] in values:
            conflicts.append(value[2:])
    return tuple(conflicts)


def _evidence_agent(
    candidate: OrderedCompositionCandidate, evidence: Mapping[str, EvidenceRef],
) -> AgentVerdict:
    candidate_id = _candidate_id(candidate)
    rows = [evidence.get(item) for item in candidate.evidence_ids]
    complete = bool(rows) and all(row is not None for row in rows)
    reviewed = complete and all(row.reviewed for row in rows if row is not None)
    families = {row.source_family for row in rows if row is not None}
    findings = []
    if not complete:
        findings.append("MISSING_EVIDENCE_REFERENCE")
    if complete and not reviewed:
        findings.append("UNREVIEWED_EVIDENCE")
    if len(families) > 1:
        findings.append("MULTIPLE_SOURCE_FAMILIES")
    if not findings:
        findings.append("ALL_REFERENCED_EVIDENCE_REVIEWED")
    return AgentVerdict(
        "provenance", candidate_id, bool(reviewed),
        1.0 if reviewed else 0.0, tuple(findings),
    )


def _role_agent(
    candidate: OrderedCompositionCandidate, graph: SymbolGraph,
) -> AgentVerdict:
    candidate_id = _candidate_id(candidate)
    relation_ids = set(candidate.ordered_relation_ids)
    relation_map = {row.relation_id: row for row in graph.relations}
    valid = relation_ids <= set(relation_map)
    valid_hops = 0
    if valid:
        for hop in candidate.shared_symbol_hops:
            if not hop:
                continue
            if all(
                symbol_id in candidate.symbol_ids
                and left_role.strip() and right_role.strip()
                for symbol_id, left_role, right_role in hop
            ):
                valid_hops += 1
    expected_hops = max(0, len(candidate.ordered_relation_ids) - 1)
    ratio = valid_hops / expected_hops if expected_hops else 0.0
    passed = valid and expected_hops > 0 and valid_hops == expected_hops
    findings = (
        ("ROLE_CONTINUITY_VALID",) if passed
        else ("ROLE_CONTINUITY_INCOMPLETE_OR_INVALID",)
    )
    return AgentVerdict("role_structure", candidate_id, passed, ratio, findings)


def _constraint_agent(
    candidate: OrderedCompositionCandidate, graph: SymbolGraph,
) -> AgentVerdict:
    candidate_id = _candidate_id(candidate)
    relation_map = {row.relation_id: row for row in graph.relations}
    rows = [relation_map[item] for item in candidate.ordered_relation_ids if item in relation_map]
    values = {value for row in rows for value in (*row.conditions, *row.context)}
    conflicts = _explicit_conflicts(values)
    passed = len(rows) == len(candidate.ordered_relation_ids) and not conflicts
    findings = tuple(
        ["EXPLICIT_CONDITION_OR_CONTEXT_CONFLICT:" + value for value in conflicts]
        or (["NO_EXPLICIT_CONTRADICTION_FOUND"] if passed else ["RELATION_REFERENCE_MISSING"])
    )
    return AgentVerdict(
        "constraint_consistency", candidate_id, passed,
        1.0 if passed else 0.0, findings,
    )


def _learned_structure_agent(
    candidate: OrderedCompositionCandidate,
    graph: SymbolGraph,
    model: NativeCompositionScorer | NativeRoleBindingModel,
    threshold: float,
) -> AgentVerdict:
    candidate_id = _candidate_id(candidate)
    if isinstance(model.trained_examples, bool) or model.trained_examples < 1:
        raise ValueError("structural_model must be trained on admitted reviewed examples")
    shared_symbols = tuple(sorted({
        symbol_id
        for hop in candidate.shared_symbol_hops
        for symbol_id, _left_role, _right_role in hop
    }))
    composition = Composition(
        relation_ids=candidate.ordered_relation_ids,
        symbol_ids=candidate.symbol_ids,
        evidence_ids=candidate.evidence_ids,
        shared_symbols=shared_symbols,
        depth=candidate.depth,
    )
    try:
        score = float(model.score(graph, composition))
    except ValueError as exc:
        return AgentVerdict(
            "learned_structure", candidate_id, False, 0.0,
            ("MODEL_VOCABULARY_OR_FEATURE_MISMATCH:" + str(exc),),
        )
    if not 0.0 <= score <= 1.0:
        raise ValueError("trained structural model must return a probability in [0, 1]")
    passed = score >= threshold
    return AgentVerdict(
        "learned_structure", candidate_id, passed, score,
        ("TRAINED_STRUCTURAL_SCORE_ACCEPTED" if passed else "TRAINED_STRUCTURAL_SCORE_BELOW_THRESHOLD",),
    )


def _counterexample_refinement(
    candidate: OrderedCompositionCandidate, graph: SymbolGraph,
) -> tuple[str, ...]:
    """Second-pass cross-relation scan used only when first-pass agents disagree."""
    relation_map = {row.relation_id: row for row in graph.relations}
    rows = [relation_map[item] for item in candidate.ordered_relation_ids if item in relation_map]
    findings = []
    for left, right in itertools.combinations(rows, 2):
        left_values = set((*left.conditions, *left.context))
        right_values = set((*right.conditions, *right.context))
        conflicts = _explicit_conflicts(left_values | right_values)
        for conflict in conflicts:
            if (conflict in left_values and "not:" + conflict in right_values
                    or conflict in right_values and "not:" + conflict in left_values):
                findings.append(
                    f"CROSS_RELATION_CONTRADICTION:{left.relation_id}:{right.relation_id}:{conflict}"
                )
    return tuple(sorted(set(findings))) or ("NO_CROSS_RELATION_COUNTEREXAMPLE_FOUND",)


def _verify_candidates(
    candidates: tuple[OrderedCompositionCandidate, ...],
    graph: SymbolGraph,
    evidence: Mapping[str, EvidenceRef],
    config: ANCCognitionConfig,
    structural_model: NativeCompositionScorer | NativeRoleBindingModel | None = None,
    prior_decisions: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[tuple[ANCCandidateAssessment, ...], int, bool]:
    provenance_agent = lambda c: _evidence_agent(c, evidence)
    role_agent = lambda c: _role_agent(c, graph)
    constraint_agent = lambda c: _constraint_agent(c, graph)
    agent_functions = [
        ("provenance", provenance_agent),
        ("role_structure", role_agent),
        ("constraint_consistency", constraint_agent),
    ]
    if structural_model is not None:
        agent_functions.append((
            "learned_structure",
            lambda c: _learned_structure_agent(
                c, graph, structural_model, config.learned_score_threshold,
            ),
        ))

    parallel_used = (
        config.max_workers > 1
        and len(candidates) >= config.parallel_min_candidates
        and len(agent_functions) > 1
    )

    def run_agent(agent):
        return tuple(agent(candidate) for candidate in candidates)

    if parallel_used:
        # Parallelize specialist critics, not nested per-candidate pools.
        # This caps concurrency at max_workers and avoids thread overhead on
        # small candidate sets (the measured four-candidate case favored serial).
        with ThreadPoolExecutor(
            max_workers=min(config.max_workers, len(agent_functions))
        ) as pool:
            futures = [pool.submit(run_agent, agent) for _, agent in agent_functions]
            verdict_groups = [future.result() for future in futures]
    else:
        verdict_groups = [run_agent(agent) for _, agent in agent_functions]

    by_candidate: dict[str, list[AgentVerdict]] = {}
    for group in verdict_groups:
        for verdict in group:
            by_candidate.setdefault(verdict.candidate_id, []).append(verdict)

    assessments = []
    refinements_used = 0
    for candidate in candidates:
        candidate_id = _candidate_id(candidate)
        verdicts = tuple(sorted(by_candidate[candidate_id], key=lambda row: row.agent))
        votes = {row.passed for row in verdicts}
        prior = tuple((prior_decisions or {}).get(candidate_id, ()))
        memory_trigger = any(value in {"abstain", "reject"} for value in prior)
        refined = False
        refinement_findings: tuple[str, ...] = ()
        if (len(votes) > 1 or memory_trigger) and refinements_used < config.max_refinements:
            refined = True
            refinements_used += 1
            refinement_findings = _counterexample_refinement(candidate, graph)

        evidence_ok = next(row.passed for row in verdicts if row.agent == "provenance")
        role_ok = next(row.passed for row in verdicts if row.agent == "role_structure")
        constraints_ok = next(row.passed for row in verdicts if row.agent == "constraint_consistency")
        if not evidence_ok:
            decision = "abstain"
        elif not role_ok or not constraints_ok:
            decision = "reject"
        elif all(row.passed for row in verdicts) and (
                sum(row.score for row in verdicts) / max(1, len(verdicts))
                >= config.accept_threshold):
            decision = "accept"
        else:
            decision = "abstain"
        if refined and any(item.startswith("CROSS_RELATION_CONTRADICTION:")
                           for item in refinement_findings):
            decision = "reject"
        if "reject" in prior and decision == "accept":
            decision = "abstain"
        score = sum(row.score for row in verdicts) / max(1, len(verdicts))
        assessments.append(ANCCandidateAssessment(
            candidate_id, candidate.ordered_relation_ids, decision,
            score, verdicts, refined, refinement_findings, prior,
        ))
    assessments.sort(key=lambda row: (
        {"accept": 0, "abstain": 1, "reject": 2}[row.decision],
        -row.support_score, row.ordered_relation_ids,
    ))
    return tuple(assessments), refinements_used, parallel_used


def run_anc_native_cognition(
    request: ClassiangCycleRequest,
    evidence_catalog: Mapping[str, EvidenceRef],
    *,
    task_id: str,
    scope: str,
    memory: ZPCMMemory | None = None,
    config: ANCCognitionConfig = ANCCognitionConfig(),
    structural_model: NativeCompositionScorer | NativeRoleBindingModel | None = None,
) -> ANCCognitionResult:
    """Run native cognition, bounded search, parallel verification, and memory commit."""
    config.validate()
    for name, value in (("task_id", task_id), ("scope", scope)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty text")
    if not isinstance(evidence_catalog, Mapping):
        raise TypeError("evidence_catalog must be a mapping")

    cognition = run_native_classiang_cycle(
        request, evidence_catalog,
        max_depth=min(config.max_depth, 4),
        max_candidates=config.max_candidates,
    )
    search = generate_ordered_compositions(
        cognition.graph, min_depth=2, max_depth=config.max_depth,
        max_candidates=config.max_candidates, max_states=config.max_states,
    )
    graph_digest = _canonical_digest(asdict(cognition.graph))
    task_signature = _canonical_digest({
        "class_id": request.class_id,
        "purpose": request.purpose,
        "validity_scope": request.validity_scope,
    })
    memory_prior_decisions: dict[str, tuple[str, ...]] = {}
    memory_retrieved_count = 0
    if memory is not None:
        retrieved = memory.retrieve(
            scope=scope,
            query_terms=(task_signature,),
            item_types=("anc_cognition_report",),
            max_items=64,
            max_bytes=262144,
        )
        prior_lists: dict[str, list[str]] = {}
        for item in retrieved["items"]:
            prior_report = item.get("content", {}).get("report", {})
            if prior_report.get("task_signature") != task_signature:
                continue
            if (prior_report.get("task_id") == task_id
                    and prior_report.get("graph_digest") == graph_digest):
                continue  # idempotent replay of the same task, not new experience
            memory_retrieved_count += 1
            for prior_candidate in prior_report.get("candidates", []):
                prior_decision = prior_candidate.get("decision")
                candidate_id = prior_candidate.get("candidate_id")
                if (isinstance(candidate_id, str)
                        and prior_decision in {"accept", "abstain", "reject"}):
                    # retrieve() orders equal-match items newest first; retain
                    # the latest outcome per candidate, not stale history.
                    prior_lists.setdefault(candidate_id, []).append(prior_decision)
        memory_prior_decisions = {
            candidate_id: (decisions[0],)
            for candidate_id, decisions in prior_lists.items()
        }
    assessments, refinements, parallel_agents_used = _verify_candidates(
        search.candidates, cognition.graph, evidence_catalog, config,
        structural_model=structural_model,
        prior_decisions=memory_prior_decisions,
    )
    memory_guided_refinements = sum(
        row.refined and any(
            decision in {"abstain", "reject"} for decision in row.prior_decisions
        )
        for row in assessments
    )
    accepted = sum(row.decision == "accept" for row in assessments)
    abstained = sum(row.decision == "abstain" for row in assessments)
    rejected = sum(row.decision == "reject" for row in assessments)

    result = ANCCognitionResult(
        task_id=task_id,
        scope=scope,
        graph_digest=graph_digest,
        cognition=cognition,
        search_states=search.evaluated_states,
        search_truncated=search.truncated,
        candidate_assessments=assessments,
        accepted_count=accepted,
        abstained_count=abstained,
        rejected_count=rejected,
        refinements_used=refinements,
        memory_event_id=None,
        memory_item_id=None,
        memory_digest=None,
        task_signature=task_signature,
        memory_retrieved_count=memory_retrieved_count,
        memory_guided_refinements=memory_guided_refinements,
        parallel_agents_used=parallel_agents_used,
    )

    if memory is not None:
        report = result.to_report()
        report_digest = _canonical_digest(report)
        event_id = "anc-native-event:" + _canonical_digest({
            "task_id": task_id, "scope": scope, "graph_digest": graph_digest,
        })
        event_payload = {
            "task_id": task_id,
            "graph_digest": graph_digest,
            "report_digest": report_digest,
            "accepted": accepted,
            "abstained": abstained,
            "rejected": rejected,
            "memory_retrieved_count": memory_retrieved_count,
            "memory_guided_refinements": memory_guided_refinements,
        }
        for attempt in range(4):
            try:
                # Serialize local writers; retry optimistic sequence races from
                # other processes against the same append-only ZPCM ledger.
                with memory.lock:
                    sequence = memory.latest_domain_sequence(
                        event_type="anc_native_cognition", scope=scope,
                    )
                    memory.append_domain_event(
                        event_type="anc_native_cognition",
                        event_id=event_id,
                        scope=scope,
                        payload=event_payload,
                        expected_sequence=sequence,
                    )
                break
            except ZPCMError as exc:
                if "stale domain sequence" not in str(exc) or attempt == 3:
                    raise
        item_key = _canonical_digest({"scope": scope, "report_digest": report_digest})
        item_event_id = "anc-native-memory-item:" + item_key
        item_id = "anc-native-report:" + item_key
        memory.append_item(
            item_id=item_id,
            item_type="anc_cognition_report",
            scope=scope,
            content={"parent_event_id": event_id, "report": report},
            source_event_id=item_event_id,
        )
        result = ANCCognitionResult(
            task_id, scope, graph_digest, cognition, search.evaluated_states,
            search.truncated, assessments, accepted, abstained, rejected,
            refinements, event_id, item_id, report_digest,
            task_signature, memory_retrieved_count, memory_guided_refinements,
            parallel_agents_used,
        )
    return result
