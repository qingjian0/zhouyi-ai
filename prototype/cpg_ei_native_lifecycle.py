"""Persist a native Classiang prediction through the shared E09/E12-A6 lifecycle.

This adapter owns no second ledger. E09 Authority persists observation,
prediction commit and evaluator reveals; the existing E09 resolver verifies
each reveal; E12-A6/ZPCM atomically registers the redacted evidence bundle.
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
from prototype.e09_authority_services import E09AuthorityService
from prototype.e09_domain_registry import E09DomainRegistry
from prototype.e09_e12a6_evidence_bridge import resolve_e09_reveal
from prototype.e12a6_lifecycle_contract import Candidate, CandidateState, Evidence
from prototype.e12a6_zpcm_persistence import LifecycleBundleReceipt, PersistentLifecycleLedger
from prototype.shared_evidence_protocol import SQLiteEvidenceStore


_SPLIT = {
    "support": "SUPPORT",
    "gate_dev": "GATE_DEV",
    "gate_final": "GATE_FINAL",
    "locked_test": "LOCKED_TEST",
}


class NativeLifecycleIngestionError(ValueError):
    """A native prediction cannot safely enter the shared evidence lifecycle."""


@dataclass(frozen=True)
class NativeLifecycleInProcessTestServices:
    """Test-only in-process harness; never inject into a deployed learner/coordinator."""

    authority: E09AuthorityService
    e09_store: SQLiteEvidenceStore
    ledger: PersistentLifecycleLedger
    domain_registry: E09DomainRegistry
    observer_credential: object
    learner_credential: object
    evaluator_credential: object
    feedback_by_evidence_id: Mapping[str, Any]
    measurement_cost_by_evidence: Mapping[str, float] | None = None
    feature_schema_version: str = "cpg-ei-native-input-v1"


@dataclass(frozen=True)
class NativeLifecycleIngestion:
    observation_event_id: str
    prediction_event_id: str
    reveal_event_ids: tuple[str, ...]
    candidate_id: str
    candidate_version: int
    bundle_receipt: LifecycleBundleReceipt
    verified_evidence_refs: tuple[str, ...]


def persist_native_interop_exchange_in_process_for_tests(
    exchange: NativeInteropExchange,
    *,
    authority: E09AuthorityService,
    e09_store: SQLiteEvidenceStore,
    ledger: PersistentLifecycleLedger,
    domain_registry: E09DomainRegistry,
    episode_id: str,
    observer_credential: object,
    learner_credential: object,
    evaluator_credential: object,
    feedback_by_evidence_id: Mapping[str, Any],
    measurement_cost_by_evidence: Mapping[str, float] | None = None,
    feature_schema_version: str = "cpg-ei-native-input-v1",
) -> NativeLifecycleIngestion:
    """Test-only direct persistence path; production uses role-separated IPC helpers.

    This fixture deliberately holds all roles and stores in one process so the
    integration tests can exercise the end-to-end contract. It is not a process
    security boundary and must not be used by learner/coordinator deployments.
    """
    if not isinstance(exchange, NativeInteropExchange):
        raise TypeError("exchange must be NativeInteropExchange")
    if not isinstance(authority, E09AuthorityService):
        raise TypeError("authority must be E09AuthorityService")
    if not isinstance(e09_store, SQLiteEvidenceStore):
        raise TypeError("e09_store must be SQLiteEvidenceStore")
    if getattr(authority, "_store", None) is not e09_store:
        raise NativeLifecycleIngestionError("E09 Authority and evidence resolver must share the same store")
    if getattr(authority, "_domain_registry", None) is not domain_registry:
        raise NativeLifecycleIngestionError("E09 Authority and evidence resolver must share the same trusted domain registry")
    if not isinstance(feature_schema_version, str) or not feature_schema_version.strip():
        raise NativeLifecycleIngestionError("feature_schema_version must be non-empty")
    if not isinstance(ledger, PersistentLifecycleLedger):
        raise TypeError("ledger must be PersistentLifecycleLedger")
    if domain_registry is None or not callable(getattr(domain_registry, "resolve", None)):
        raise NativeLifecycleIngestionError("trusted E09 domain registry is required")

    commit = exchange.commit
    candidate_proposal = exchange.candidate
    if (
        commit.episode_id != episode_id
        or not commit.learner_track
        or commit.split is None
        or not commit.model_version
    ):
        raise NativeLifecycleIngestionError(
            "native commit must bind episode, learner track, split and immutable model version"
        )
    if candidate_proposal.scope != commit.scope:
        raise NativeLifecycleIngestionError("candidate and prediction scopes differ")
    split = _SPLIT.get(commit.split.value)
    if split is None:
        raise NativeLifecycleIngestionError("unsupported native evidence split")

    source_refs = candidate_proposal.evidence_refs
    if not source_refs or tuple(sorted(set(source_refs))) != source_refs:
        raise NativeLifecycleIngestionError("native candidate requires sorted, unique source evidence refs")
    if not isinstance(feedback_by_evidence_id, Mapping):
        raise TypeError("feedback_by_evidence_id must be a mapping")
    if set(feedback_by_evidence_id) != set(source_refs):
        raise NativeLifecycleIngestionError(
            "evaluator feedback must cover exactly the native candidate evidence slice"
        )
    costs = {} if measurement_cost_by_evidence is None else measurement_cost_by_evidence
    if not isinstance(costs, Mapping) or set(costs) - set(source_refs):
        raise NativeLifecycleIngestionError("measurement costs may only reference candidate evidence")
    for value in feedback_by_evidence_id.values():
        canonical_json(value)
    for value in costs.values():
        if (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or value < 0
        ):
            raise NativeLifecycleIngestionError("measurement costs must be finite, non-negative numbers")
    total_measurement_cost = math.fsum(float(value) for value in costs.values())
    if not math.isfinite(total_measurement_cost):
        raise NativeLifecycleIngestionError("total measurement cost must be finite")

    try:
        input_payload = json.loads(exchange.input_payload_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise NativeLifecycleIngestionError("native exchange has no canonical input payload") from exc
    if canonical_json(input_payload) != exchange.input_payload_json:
        raise NativeLifecycleIngestionError("native input payload is not canonical")
    input_digest = hashlib.sha256(exchange.input_payload_json.encode("utf-8")).hexdigest()
    if input_digest != commit.input_digest:
        raise NativeLifecycleIngestionError("native input payload does not match committed input digest")

    try:
        authority.validate_adapter_workloads(
            episode_id=episode_id,
            scope=commit.scope,
            learner_track=commit.learner_track,
            observer_credential=observer_credential,
            learner_credential=learner_credential,
            evaluator_credential=evaluator_credential,
        )
    except Exception as exc:
        raise NativeLifecycleIngestionError(f"E09 workload validation failed: {exc}") from exc

    identity = hashlib.sha256(
        (commit.commit_id + ":" + commit.commit_digest).encode("utf-8")
    ).hexdigest()[:32]
    prediction_id = f"cpg-ei-native-{identity}"
    candidate_id = f"cpg-ei-native-prediction:{identity}"
    candidate_version = 1
    observation_id = f"cpg-ei-observation-{identity}"
    observation_event_id = f"{episode_id}:observation:{observation_id}"
    prediction_event_id = f"{episode_id}:prediction:{prediction_id}"

    try:
        uploaded = authority.put_observation_input(
            observer_credential,
            episode_id=episode_id,
            scope=commit.scope,
            learner_track=commit.learner_track,
            feature_schema_version=feature_schema_version,
            payload=input_payload,
        )
        if uploaded["payload_ref"] != commit.input_digest:
            raise NativeLifecycleIngestionError(
                "Authority payload-vault digest differs from the immutable prediction input digest"
            )
        authority.append_observation(
            observer_credential,
            episode_id=episode_id,
            event_id=observation_event_id,
            idempotency_key=observation_event_id,
            payload={
                "observation_id": observation_id,
                "query_id": commit.query_id,
                "scope": commit.scope,
                "split": split,
                "learner_track": commit.learner_track,
                **uploaded,
            },
        )
        decision_status = (
            "ABSTAIN_BUDGET"
            if exchange.inference.status is InferenceStatus.BUDGET_EXHAUSTED
            else "ABSTAIN_AMBIGUOUS"
            if exchange.inference.status is InferenceStatus.ABSTAINED
            else "PREDICT"
        )
        if (commit.identifiable and decision_status != "PREDICT") or (
            not commit.identifiable and decision_status == "PREDICT"
        ):
            raise NativeLifecycleIngestionError(
                "native inference status and prediction identifiability are inconsistent"
            )
        commit_receipt = authority.append_prediction_commit(
            learner_credential,
            episode_id=episode_id,
            event_id=prediction_event_id,
            idempotency_key=prediction_event_id,
            causation_refs=[observation_event_id],
            payload={
                "prediction_id": prediction_id,
                "observation_id": observation_id,
                "model_version": commit.model_version,
                "learner_track": commit.learner_track,
                "decision_status": decision_status,
                "query_id": commit.query_id,
                "scope": commit.scope,
                "split": split,
                "input_digest": commit.input_digest,
                "interop_commit_digest": commit.commit_digest,
            },
        )
        reveal_event_ids = []
        verified_evidence = []
        # E09 intentionally permits exactly one evaluator reveal per prediction.
        # Bundle all source-level feedback into that single immutable reveal.
        reveal_event_id = f"{episode_id}:reveal:{prediction_id}"
        authority.append_evidence_reveal(
            evaluator_credential,
            episode_id=episode_id,
            event_id=reveal_event_id,
            idempotency_key=reveal_event_id,
            causation_refs=[prediction_event_id],
            payload={
                "prediction_id": prediction_id,
                "learner_track": commit.learner_track,
                "target_or_feedback": {
                    "source_evidence_refs": list(source_refs),
                    "feedback_by_evidence_ref": dict(feedback_by_evidence_id),
                    "measurement_cost_by_evidence_ref": {
                        key: float(value) for key, value in costs.items()
                    },
                },
                "query_id": commit.query_id,
                "scope": commit.scope,
                "split": split,
                "commit_digest": commit.commit_digest,
                "event_digest": commit_receipt.payload_digest,
            },
        )
        verified = resolve_e09_reveal(
            e09_store,
            episode_id=episode_id,
            evidence_ref=reveal_event_id,
            scope=commit.scope,
            learner_track=commit.learner_track,
            measurement_cost=total_measurement_cost,
            domain_registry=domain_registry,
        )
        reveal_event_ids.append(reveal_event_id)
        verified_evidence.append(verified)
    except NativeLifecycleIngestionError:
        raise
    except Exception as exc:
        raise NativeLifecycleIngestionError(
            f"native E09 commit/reveal persistence or verification failed: {exc}"
        ) from exc

    candidate_definition = {
        "schema": "cpg-ei-native-prediction@1",
        "semantic_status": "HYPOTHESIS_ONLY",
        "candidate_ref": candidate_proposal.candidate_ref,
        "track_id": candidate_proposal.track_id,
        "scope": candidate_proposal.scope,
        "grammar_version": candidate_proposal.grammar_version,
        "definition_digest": candidate_proposal.definition_digest,
        "input_digest": commit.input_digest,
        "interop_commit_digest": commit.commit_digest,
        "inference_status": exchange.inference.status.value,
        "prediction": json.loads(commit.prediction_json) if commit.prediction_json else None,
        "abstention_reason": commit.abstention_reason,
        "source_evidence_refs": list(source_refs),
        "reveal_event_ids": list(reveal_event_ids),
    }
    candidate = Candidate(
        candidate_id=candidate_id,
        version=candidate_version,
        canonical_expression=canonical_json(candidate_definition),
        proposer_family=candidate_proposal.track_id,
        supporting_families=(candidate_proposal.track_id,),
        input_types=("native_composition_query",),
        operator="CPG_EI_NATIVE_PREDICTION",
        uncertainty=1.0,
        complexity=candidate_proposal.complexity,
        proposal_cost=float(candidate_proposal.estimated_cost),
        evidence_ids=tuple(sorted(reveal_event_ids)),
        state=CandidateState.OBSERVED,
    )
    try:
        bundle_receipt = ledger.register_candidate_bundle(candidate, tuple(verified_evidence))
    except Exception as exc:
        raise NativeLifecycleIngestionError(
            f"E12-A6 candidate/evidence bundle registration failed: {exc}"
        ) from exc

    return NativeLifecycleIngestion(
        observation_event_id=observation_event_id,
        prediction_event_id=prediction_event_id,
        reveal_event_ids=tuple(reveal_event_ids),
        candidate_id=candidate_id,
        candidate_version=candidate_version,
        bundle_receipt=bundle_receipt,
        verified_evidence_refs=tuple(reveal_event_ids),
    )
