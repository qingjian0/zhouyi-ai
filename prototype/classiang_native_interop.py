"""Adapter from the native Classiang operator to the shared CPG-EI interop DTOs.

This module reuses the repository-wide CandidateProposal, PredictionCommit,
EvidenceReveal and InferenceResult contracts. It does not create a second
candidate registry or evidence ledger; the caller remains responsible for
persisting the returned immutable DTOs through the shared interop lifecycle.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from typing import Any

from prototype.cpg_interop import (
    CandidateProposal,
    EvidenceReveal,
    EvidenceSplit,
    InferenceResult,
    InferenceStatus,
    PredictionCommit,
    canonical_json,
    digest_json,
    validate_reveal_binding,
)
from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_operator_model import (
    MODEL_TYPE,
    NativeCompositionQuery,
)


@dataclass(frozen=True)
class NativeInteropExchange:
    """One immutable candidate, prediction commit and shared inference result."""

    candidate: CandidateProposal
    commit: PredictionCommit
    inference: InferenceResult
    prediction: dict[str, Any]
    input_payload_json: str

    def __post_init__(self) -> None:
        if self.candidate.candidate_ref != self.commit.candidate_ref:
            raise ValueError("candidate and prediction commit references differ")
        if self.commit.query_id != self.inference.query_id:
            raise ValueError("prediction commit and inference query IDs differ")
        if self.commit.scope != self.inference.scope:
            raise ValueError("prediction commit and inference scopes differ")
        if self.candidate.evidence_refs != self.inference.evidence_refs:
            raise ValueError("candidate and inference evidence references differ")
        try:
            input_payload = json.loads(self.input_payload_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("native input payload must be valid JSON") from exc
        if canonical_json(input_payload) != self.input_payload_json:
            raise ValueError("native input payload must use canonical JSON encoding")
        if digest_json(input_payload) != self.commit.input_digest:
            raise ValueError("native input payload digest does not match prediction commit")


def _graph_slice(graph: SymbolGraph, query: NativeCompositionQuery) -> dict[str, Any]:
    relation_by_id = {item.relation_id: item for item in graph.relations}
    symbol_by_id = {item.symbol_id: item for item in graph.symbols}
    evidence_by_id = {item.evidence_id: item for item in graph.evidence}

    selected_relations = [relation_by_id[item] for item in query.ordered_relation_ids]
    symbol_ids = {
        symbol_id
        for relation in selected_relations
        for _role, symbol_id in relation.roles
    }
    evidence_ids = {
        evidence_id
        for relation in selected_relations
        for evidence_id in relation.evidence_ids
    }
    evidence_ids.update(
        evidence_id
        for symbol_id in symbol_ids
        for evidence_id in symbol_by_id[symbol_id].evidence_ids
    )

    return {
        "ordered_relation_ids": list(query.ordered_relation_ids),
        "context": list(query.context),
        "relations": [asdict(item) for item in selected_relations],
        "symbols": [
            asdict(symbol_by_id[item]) for item in sorted(symbol_ids)
        ],
        "evidence": [
            asdict(evidence_by_id[item]) for item in sorted(evidence_ids)
        ],
    }


def _normalise_budget(
    budget_used: Mapping[str, int] | Sequence[tuple[str, int]],
) -> tuple[tuple[str, int], ...]:
    items = budget_used.items() if isinstance(budget_used, Mapping) else budget_used
    try:
        normalized = tuple(sorted((name, amount) for name, amount in items))
    except (TypeError, ValueError) as exc:
        raise ValueError("budget_used must be a mapping or sequence of (resource, amount) pairs") from exc
    if len({name for name, _amount in normalized}) != len(normalized):
        raise ValueError("budget_used resource names must be unique")
    return normalized


def build_native_interop_exchange(
    model: Any,
    graph: SymbolGraph,
    query: NativeCompositionQuery,
    *,
    query_id: str,
    scope: str,
    episode_id: str,
    learner_track: str,
    split: EvidenceSplit,
    budget_used: Mapping[str, int] | Sequence[tuple[str, int]] = (),
    candidate_ref: str | None = None,
    track_id: str = "classiang-native-operator",
    grammar_version: str | None = None,
    model_version: str | None = None,
    estimated_cost: float = 0.0,
    complexity: int | None = None,
) -> NativeInteropExchange:
    """Run native inference and encode it using the shared CPG-EI contracts.

    The query relation order is an explicit hypothesis, never an order inferred
    from evidence or sorted IDs. Class 1 maps to IDENTIFIED, class 0 to
    INCONSISTENT, class 2 to UNKNOWN, and selective abstention remains distinct.
    """
    if not isinstance(split, EvidenceSplit):
        raise ValueError("split must be a typed EvidenceSplit")
    for name, value in (
        ("query_id", query_id),
        ("scope", scope),
        ("episode_id", episode_id),
        ("learner_track", learner_track),
        ("track_id", track_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be non-empty text")

    graph.validate(require_reviewed=False)
    query.validate(graph)
    if not callable(getattr(model, "predict_query", None)):
        raise ValueError("model must expose predict_query(graph, query)")
    if not callable(getattr(model, "to_dict", None)):
        raise ValueError("model must expose to_dict() so the model version is immutable")

    model_payload = model.to_dict()
    if not isinstance(model_payload, dict):
        raise ValueError("model.to_dict() must return a dictionary")
    model_type = model_payload.get("model_type")
    resolved_grammar_version = grammar_version or model_type
    if not isinstance(resolved_grammar_version, str) or not resolved_grammar_version.strip():
        raise ValueError("grammar version must be declared by the model or caller")
    declared_model_version = model_version or model_type
    if not isinstance(declared_model_version, str) or not declared_model_version.strip():
        raise ValueError("model version must be declared by the model or caller")
    # Bind model identity to the complete serialized parameter snapshot, not
    # merely the architecture name. Two checkpoints of the same model type
    # must never share an immutable candidate version accidentally.
    model_digest = digest_json(model_payload)
    resolved_model_version = f"{declared_model_version}@sha256:{model_digest}"

    graph_slice = _graph_slice(graph, query)
    evidence_refs = tuple(sorted(row["evidence_id"] for row in graph_slice["evidence"]))
    definition_digest = digest_json({
        "model_version": resolved_model_version,
        "model_digest": model_digest,
        "grammar_version": resolved_grammar_version,
        "scope": scope,
        "graph_slice": graph_slice,
    })
    resolved_candidate_ref = candidate_ref or f"classiang-native:{definition_digest[:24]}@1"

    candidate = CandidateProposal(
        candidate_ref=resolved_candidate_ref,
        track_id=track_id,
        scope=scope,
        grammar_version=resolved_grammar_version,
        definition_digest=definition_digest,
        evidence_refs=evidence_refs,
        estimated_cost=estimated_cost,
        complexity=complexity if complexity is not None else len(query.ordered_relation_ids),
    )

    raw_prediction = model.predict_query(graph, query)
    if not isinstance(raw_prediction, dict):
        raise ValueError("native model prediction must be a dictionary")
    if tuple(raw_prediction.get("ordered_relation_ids", ())) != query.ordered_relation_ids:
        raise ValueError("native prediction relation order does not match the submitted query")
    predicted_evidence = tuple(sorted(set(raw_prediction.get("evidence_ids", ()))))
    if predicted_evidence != evidence_refs:
        raise ValueError("native prediction evidence references do not match the graph slice")

    decision_status = raw_prediction.get("decision_status")
    predicted_class = raw_prediction.get("predicted_class")
    decision = raw_prediction.get("decision")
    abstention_reason = raw_prediction.get("abstention_reason")
    if decision_status == "abstained":
        if decision is not None or not isinstance(abstention_reason, str) or not abstention_reason.strip():
            raise ValueError("native abstention must have decision=null and an explicit reason")
        inference_status = InferenceStatus.ABSTAINED
        ranked_refs: tuple[str, ...] = ()
        identifiable = False
        prediction_json = None
    elif decision_status == "classified":
        if isinstance(predicted_class, bool) or predicted_class not in (0, 1, 2):
            raise ValueError("native classified prediction must use class 0, 1 or 2")
        if decision != predicted_class:
            raise ValueError("native classified decision must match predicted_class")
        if abstention_reason is not None:
            raise ValueError("classified prediction cannot carry an abstention reason")
        inference_status = {
            0: InferenceStatus.INCONSISTENT,
            1: InferenceStatus.IDENTIFIED,
            2: InferenceStatus.UNKNOWN,
        }[predicted_class]
        ranked_refs = (resolved_candidate_ref,) if predicted_class == 1 else ()
        identifiable = True
        prediction_json = canonical_json({
            "candidate_ref": resolved_candidate_ref,
            "model_version": resolved_model_version,
            "model_digest": model_digest,
            "input_digest": digest_json({
                "query_id": query_id,
                "scope": scope,
                "graph_slice": graph_slice,
            }),
            "prediction": raw_prediction,
        })
    else:
        raise ValueError("native model decision_status must be classified or abstained")

    input_payload = {
        "query_id": query_id,
        "scope": scope,
        "candidate_ref": resolved_candidate_ref,
        "definition_digest": definition_digest,
        "graph_slice": graph_slice,
    }
    input_digest = digest_json(input_payload)
    commit_identity_digest = digest_json({
        "query_id": query_id,
        "candidate_ref": resolved_candidate_ref,
        "input_digest": input_digest,
        "episode_id": episode_id,
        "learner_track": learner_track,
        "split": split.value,
        "model_version": resolved_model_version,
    })
    commit_id = f"native-commit:{commit_identity_digest[:32]}"

    commit = PredictionCommit(
        commit_id=commit_id,
        candidate_ref=resolved_candidate_ref,
        query_id=query_id,
        scope=scope,
        input_digest=input_digest,
        identifiable=identifiable,
        prediction_json=prediction_json,
        abstention_reason=abstention_reason if not identifiable else None,
        episode_id=episode_id,
        learner_track=learner_track,
        split=split,
        model_version=resolved_model_version,
    )
    inference = InferenceResult(
        query_id=query_id,
        scope=scope,
        status=inference_status,
        ranked_hypothesis_refs=ranked_refs,
        evidence_refs=evidence_refs,
        budget_used=_normalise_budget(budget_used),
    )
    return NativeInteropExchange(
        candidate=candidate,
        commit=commit,
        inference=inference,
        prediction=raw_prediction,
        input_payload_json=canonical_json(input_payload),
    )


def bind_native_evidence_reveal(
    exchange: NativeInteropExchange,
    *,
    evidence_id: str,
    outcome: Any,
    source_ref: str,
) -> EvidenceReveal:
    """Bind a later evidence outcome to the exact native prediction commit."""
    if evidence_id not in exchange.inference.evidence_refs:
        raise ValueError("evidence reveal must reference evidence attached to the native candidate")
    reveal = EvidenceReveal(
        evidence_id=evidence_id,
        commit_digest=exchange.commit.commit_digest,
        query_id=exchange.commit.query_id,
        scope=exchange.commit.scope,
        split=exchange.commit.split,
        outcome_json=canonical_json(outcome),
        source_ref=source_ref,
        episode_id=exchange.commit.episode_id,
        learner_track=exchange.commit.learner_track,
    )
    validate_reveal_binding(exchange.commit, reveal, require_context=True)
    return reveal
