"""Role-separated process adapters for the native CPG-EI lifecycle.

Run each E09 stage in its owning service process and UID: observer writes
observations, learner commits predictions, evaluator writes reveals. The E09
Authority IPC server derives the role from SO_PEERCRED. The coordinator uses
only the E12-A6 writer client; it never receives evaluator labels, evidence
DTOs, credentials, stores, or ledger handles.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from prototype.classiang_native_interop import NativeInteropExchange
from prototype.cpg_interop import InferenceStatus, canonical_json
from prototype.e09_authority_ipc import E09RemoteEventReceipt
from prototype.e12a6_uds_writer_application import E12A6NativePredictionUDSWriterReceipt
from prototype.e12a6_lifecycle_contract import Candidate, CandidateState


_SPLIT = {
    "support": "SUPPORT",
    "gate_dev": "GATE_DEV",
    "gate_final": "GATE_FINAL",
    "locked_test": "LOCKED_TEST",
}


class NativeLifecycleIPCError(ValueError):
    """A staged native lifecycle artifact is invalid or does not bind."""


@dataclass(frozen=True)
class NativeObservationIPCReceipt:
    episode_id: str
    scope: str
    learner_track: str
    observation_id: str
    event: E09RemoteEventReceipt
    payload_ref: str


@dataclass(frozen=True)
class NativePredictionIPCReceipt:
    episode_id: str
    scope: str
    learner_track: str
    prediction_id: str
    event: E09RemoteEventReceipt
    observation_event_id: str


@dataclass(frozen=True)
class NativeRevealIPCReceipt:
    episode_id: str
    scope: str
    learner_track: str
    prediction_event_id: str
    event: E09RemoteEventReceipt
    source_evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class NativeLifecycleIPCIngestion:
    observation_event_id: str
    prediction_event_id: str
    reveal_event_ids: tuple[str, ...]
    candidate_id: str
    candidate_version: int
    writer_receipt: E12A6NativePredictionUDSWriterReceipt


def _require_methods(client: Any, names: tuple[str, ...], label: str) -> None:
    if any(not callable(getattr(client, name, None)) for name in names):
        raise TypeError(f"{label} must expose the narrow IPC methods")


def _context(exchange: NativeInteropExchange, episode_id: str) -> dict[str, Any]:
    if not isinstance(exchange, NativeInteropExchange):
        raise TypeError("exchange must be NativeInteropExchange")
    commit, proposal = exchange.commit, exchange.candidate
    if (commit.episode_id != episode_id or not commit.learner_track
            or commit.split is None or not commit.model_version):
        raise NativeLifecycleIPCError("native commit must bind episode, track, split and model")
    if proposal.scope != commit.scope:
        raise NativeLifecycleIPCError("candidate and prediction scopes differ")
    split = _SPLIT.get(commit.split.value)
    if split is None:
        raise NativeLifecycleIPCError("unsupported native evidence split")
    refs = proposal.evidence_refs
    if not refs or tuple(sorted(set(refs))) != refs:
        raise NativeLifecycleIPCError("source evidence refs must be sorted and unique")
    try:
        payload = json.loads(exchange.input_payload_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise NativeLifecycleIPCError("native input payload is invalid JSON") from exc
    if canonical_json(payload) != exchange.input_payload_json:
        raise NativeLifecycleIPCError("native input payload is not canonical")
    input_digest = hashlib.sha256(exchange.input_payload_json.encode("utf-8")).hexdigest()
    if input_digest != commit.input_digest:
        raise NativeLifecycleIPCError("input payload digest differs from committed digest")
    identity = hashlib.sha256(
        (commit.commit_id + ":" + commit.commit_digest).encode("utf-8")
    ).hexdigest()[:32]
    prediction_id = f"cpg-ei-native-{identity}"
    observation_id = f"cpg-ei-observation-{identity}"
    return {
        "commit": commit, "proposal": proposal, "split": split, "input_payload": payload,
        "source_refs": refs, "prediction_id": prediction_id,
        "candidate_id": f"cpg-ei-native-prediction:{identity}",
        "observation_id": observation_id,
        "observation_event_id": f"{episode_id}:observation:{observation_id}",
        "prediction_event_id": f"{episode_id}:prediction:{prediction_id}",
        "reveal_event_id": f"{episode_id}:reveal:{prediction_id}",
    }


def _check_receipt(receipt: Any, episode_id: str, event_id: str) -> E09RemoteEventReceipt:
    if (
        not isinstance(receipt, E09RemoteEventReceipt)
        or receipt.episode_id != episode_id
        or receipt.event_id != event_id
        or type(receipt.sequence_no) is not int
        or receipt.sequence_no < 1
        or not isinstance(receipt.payload_digest, str)
        or len(receipt.payload_digest) != 64
        or any(char not in "0123456789abcdef" for char in receipt.payload_digest)
        or type(receipt.replayed) is not bool
    ):
        raise NativeLifecycleIPCError("E09 IPC returned a malformed or mismatched event receipt")
    return receipt


def _check_writer_receipt(
    receipt: Any, *, candidate_id: str, candidate_version: int,
) -> E12A6NativePredictionUDSWriterReceipt:
    """Fail closed on malformed or cross-candidate writer acknowledgements."""
    if (
        not isinstance(receipt, E12A6NativePredictionUDSWriterReceipt)
        or not isinstance(receipt.native_prediction_receipt_id, str)
        or not receipt.native_prediction_receipt_id.strip()
        or not isinstance(receipt.submitter_workload_id, str)
        or not receipt.submitter_workload_id.strip()
        or receipt.candidate_id != candidate_id
        or type(receipt.candidate_version) is not int
        or receipt.candidate_version != candidate_version
        or type(receipt.replayed) is not bool
    ):
        raise NativeLifecycleIPCError(
            "E12-A6 writer returned a malformed acknowledgement or acknowledged another candidate"
        )
    return receipt


def append_native_observation_ipc(
    exchange: NativeInteropExchange, *, authority: Any, episode_id: str,
    feature_schema_version: str = "cpg-ei-native-input-v1",
) -> NativeObservationIPCReceipt:
    """Observer process: vault the input and append the Observation event."""
    _require_methods(authority, ("put_observation_input", "append_observation"), "observer IPC client")
    if not isinstance(feature_schema_version, str) or not feature_schema_version.strip():
        raise NativeLifecycleIPCError("feature_schema_version must be non-empty")
    ctx = _context(exchange, episode_id)
    commit = ctx["commit"]
    uploaded = authority.put_observation_input(
        episode_id=episode_id, scope=commit.scope, learner_track=commit.learner_track,
        feature_schema_version=feature_schema_version, payload=ctx["input_payload"],
    )
    if (not isinstance(uploaded, dict) or uploaded.get("payload_ref") != commit.input_digest
            or uploaded.get("feature_schema_version") != feature_schema_version):
        raise NativeLifecycleIPCError("E09 input vault returned a mismatched payload binding")
    event = authority.append_observation(
        episode_id=episode_id, event_id=ctx["observation_event_id"],
        idempotency_key=ctx["observation_event_id"],
        payload={
            "observation_id": ctx["observation_id"], "query_id": commit.query_id,
            "scope": commit.scope, "split": ctx["split"],
            "learner_track": commit.learner_track, **uploaded,
        },
    )
    return NativeObservationIPCReceipt(
        episode_id, commit.scope, commit.learner_track, ctx["observation_id"],
        _check_receipt(event, episode_id, ctx["observation_event_id"]), commit.input_digest,
    )


def append_native_prediction_commit_ipc(
    exchange: NativeInteropExchange, *, authority: Any,
    observation: NativeObservationIPCReceipt,
) -> NativePredictionIPCReceipt:
    """Learner process: append PredictionCommit caused by its exact Observation."""
    _require_methods(authority, ("append_prediction_commit",), "learner IPC client")
    ctx = _context(exchange, exchange.commit.episode_id)
    commit = ctx["commit"]
    if (not isinstance(observation, NativeObservationIPCReceipt)
            or observation.episode_id != commit.episode_id
            or observation.scope != commit.scope
            or observation.learner_track != commit.learner_track
            or observation.observation_id != ctx["observation_id"]
            or observation.event.event_id != ctx["observation_event_id"]
            or observation.payload_ref != commit.input_digest):
        raise NativeLifecycleIPCError("learner stage received a mismatched observer receipt")
    decision_status = (
        "ABSTAIN_BUDGET" if exchange.inference.status is InferenceStatus.BUDGET_EXHAUSTED
        else "ABSTAIN_AMBIGUOUS" if exchange.inference.status is InferenceStatus.ABSTAINED
        else "PREDICT"
    )
    if (commit.identifiable and decision_status != "PREDICT") or (
        not commit.identifiable and decision_status == "PREDICT"
    ):
        raise NativeLifecycleIPCError("inference status and prediction identifiability disagree")
    event = authority.append_prediction_commit(
        episode_id=commit.episode_id, event_id=ctx["prediction_event_id"],
        idempotency_key=ctx["prediction_event_id"],
        causation_refs=[ctx["observation_event_id"]],
        payload={
            "prediction_id": ctx["prediction_id"], "observation_id": ctx["observation_id"],
            "model_version": commit.model_version, "learner_track": commit.learner_track,
            "decision_status": decision_status, "query_id": commit.query_id,
            "scope": commit.scope, "split": ctx["split"],
            "input_digest": commit.input_digest,
            "interop_commit_digest": commit.commit_digest,
        },
    )
    return NativePredictionIPCReceipt(
        commit.episode_id, commit.scope, commit.learner_track, ctx["prediction_id"],
        _check_receipt(event, commit.episode_id, ctx["prediction_event_id"]),
        ctx["observation_event_id"],
    )


def append_native_evaluator_reveal_ipc(
    exchange: NativeInteropExchange, *, authority: Any,
    prediction: NativePredictionIPCReceipt,
    feedback_by_evidence_id: Mapping[str, Any],
    measurement_cost_by_evidence: Mapping[str, float] | None = None,
) -> NativeRevealIPCReceipt:
    """Evaluator process: append one reveal; raw feedback remains in E09."""
    _require_methods(authority, ("append_evidence_reveal",), "evaluator IPC client")
    ctx = _context(exchange, exchange.commit.episode_id)
    commit = ctx["commit"]
    if (not isinstance(prediction, NativePredictionIPCReceipt)
            or prediction.episode_id != commit.episode_id
            or prediction.scope != commit.scope
            or prediction.learner_track != commit.learner_track
            or prediction.prediction_id != ctx["prediction_id"]
            or prediction.event.event_id != ctx["prediction_event_id"]):
        raise NativeLifecycleIPCError("evaluator stage received a mismatched learner receipt")
    if not isinstance(feedback_by_evidence_id, Mapping) or set(feedback_by_evidence_id) != set(ctx["source_refs"]):
        raise NativeLifecycleIPCError("evaluator feedback must cover exactly the candidate evidence slice")
    for value in feedback_by_evidence_id.values():
        canonical_json(value)
    costs = {} if measurement_cost_by_evidence is None else measurement_cost_by_evidence
    if not isinstance(costs, Mapping) or set(costs) - set(ctx["source_refs"]):
        raise NativeLifecycleIPCError("measurement costs may only reference candidate evidence")
    for value in costs.values():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(float(value)) or value < 0):
            raise NativeLifecycleIPCError("measurement costs must be finite and non-negative")
    if not math.isfinite(math.fsum(float(value) for value in costs.values())):
        raise NativeLifecycleIPCError("total measurement cost must be finite")
    reveal_id = ctx["reveal_event_id"]
    event = authority.append_evidence_reveal(
        episode_id=commit.episode_id, event_id=reveal_id, idempotency_key=reveal_id,
        causation_refs=[ctx["prediction_event_id"]],
        payload={
            "prediction_id": ctx["prediction_id"], "learner_track": commit.learner_track,
            "target_or_feedback": {
                "source_evidence_refs": list(ctx["source_refs"]),
                "feedback_by_evidence_ref": dict(feedback_by_evidence_id),
                "measurement_cost_by_evidence_ref": {
                    key: float(value) for key, value in costs.items()
                },
            },
            "query_id": commit.query_id, "scope": commit.scope, "split": ctx["split"],
            "commit_digest": commit.commit_digest,
            "event_digest": prediction.event.payload_digest,
        },
    )
    return NativeRevealIPCReceipt(
        commit.episode_id, commit.scope, commit.learner_track,
        ctx["prediction_event_id"], _check_receipt(event, commit.episode_id, reveal_id),
        tuple(ctx["source_refs"]),
    )


def register_native_candidate_bundle_ipc(
    exchange: NativeInteropExchange, *, writer: Any,
    observation: NativeObservationIPCReceipt,
    prediction: NativePredictionIPCReceipt,
    reveal: NativeRevealIPCReceipt,
) -> NativeLifecycleIPCIngestion:
    """Coordinator: submit only a candidate; writer resolves signed Evidence from E09."""
    _require_methods(writer, ("submit_native_prediction_bundle",), "native E12-A6 writer client")
    ctx = _context(exchange, exchange.commit.episode_id)
    commit, proposal = ctx["commit"], ctx["proposal"]
    if (not isinstance(observation, NativeObservationIPCReceipt)
            or not isinstance(prediction, NativePredictionIPCReceipt)
            or not isinstance(reveal, NativeRevealIPCReceipt)
            or observation.event.event_id != ctx["observation_event_id"]
            or prediction.event.event_id != ctx["prediction_event_id"]
            or reveal.event.event_id != ctx["reveal_event_id"]
            or prediction.observation_event_id != observation.event.event_id
            or reveal.prediction_event_id != prediction.event.event_id
            or reveal.source_evidence_refs != tuple(ctx["source_refs"])
            or any(item.episode_id != commit.episode_id or item.scope != commit.scope
                   or item.learner_track != commit.learner_track
                   for item in (observation, prediction, reveal))):
        raise NativeLifecycleIPCError("role receipts do not form one exact native E09 event chain")
    definition = {
        "schema": "cpg-ei-native-prediction@1", "semantic_status": "HYPOTHESIS_ONLY",
        "candidate_ref": proposal.candidate_ref, "track_id": proposal.track_id,
        "scope": proposal.scope, "grammar_version": proposal.grammar_version,
        "definition_digest": proposal.definition_digest, "input_digest": commit.input_digest,
        "interop_commit_digest": commit.commit_digest,
        "inference_status": exchange.inference.status.value,
        "prediction": json.loads(commit.prediction_json) if commit.prediction_json else None,
        "abstention_reason": commit.abstention_reason,
        "source_evidence_refs": list(ctx["source_refs"]),
        "reveal_event_ids": [ctx["reveal_event_id"]],
    }
    candidate = Candidate(
        candidate_id=ctx["candidate_id"], version=1,
        canonical_expression=canonical_json(definition),
        proposer_family=proposal.track_id, supporting_families=(proposal.track_id,),
        input_types=("native_composition_query",), operator="CPG_EI_NATIVE_PREDICTION",
        uncertainty=1.0, complexity=proposal.complexity,
        proposal_cost=float(proposal.estimated_cost),
        evidence_ids=(ctx["reveal_event_id"],), state=CandidateState.OBSERVED,
    )
    writer_receipt = _check_writer_receipt(
        writer.submit_native_prediction_bundle(
            scope=commit.scope, episode_id=commit.episode_id, candidate=candidate,
            prediction_event_id=ctx["prediction_event_id"], learner_track=commit.learner_track,
        ),
        candidate_id=candidate.candidate_id,
        candidate_version=candidate.version,
    )
    return NativeLifecycleIPCIngestion(
        ctx["observation_event_id"], ctx["prediction_event_id"], (ctx["reveal_event_id"],),
        ctx["candidate_id"], 1, writer_receipt,
    )
