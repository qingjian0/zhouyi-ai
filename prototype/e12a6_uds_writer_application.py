"""Production composition root for authenticated E12-A6 UDS candidate writes.

All identity claims are derived from SO_PEERCRED and a fixed server-owned
(uid, gid) map. JSON is a versioned data protocol, never an identity channel.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import socket
from pathlib import Path
from typing import Any, Callable, Mapping

from prototype.csg_branch_delta import BranchDelta, BranchSnapshot, DeltaOperation
from prototype.csg_gcr_coordinator import CandidateProposal, GlobalConstraints
from prototype.e12a6_unix_socket import (
    E12A6IPCError, E12A6PeerCredentials, E12A6UnixSocketServer,
)
from prototype.e12a6_writer_runtime import E12A6WriterRuntime
from prototype.e09_authority_services import E09Clock
from prototype.e12a6_lifecycle_contract import Candidate, CandidateState, Evidence, SplitRole
from prototype.e12a6_zpcm_persistence import _candidate_to_dict, _evidence_to_dict
from prototype.e12a6_writer_service import E12A6WorkloadAuthenticator
from prototype.typed_csg_gcr import TypedCandidateProposal
from prototype.typed_hypergraph_unifier import (
    HyperedgeProposal, RoleBinding, RoleRequirement, UnificationConstraints,
    VariableRef, VariableRelation, VariableSpec,
)


PROTOCOL_VERSION = 1
SUBMIT_OPERATION = "submit_authorized_merge_candidate"
SUBMIT_NATIVE_OPERATION = "submit_native_prediction_bundle"
_MAX_ITEMS = 4096
_MAX_STRING = 16_384
_MAX_DEPTH = 24
_MAX_NODES = 50_000


class E12A6UDSProtocolError(ValueError):
    """A UDS application request violates the strict versioned protocol."""


@dataclass(frozen=True)
class E12A6PeerWorkloadBinding:
    """Server-configured mapping from a kernel peer tuple to an auth credential."""
    uid: int
    gid: int
    credential: object


def _object(value: Any, required: set[str], optional: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise E12A6UDSProtocolError(f"{field} must be an object")
    keys = set(value)
    missing, unknown = required - keys, keys - required - optional
    if missing or unknown:
        raise E12A6UDSProtocolError(
            f"{field} schema mismatch; missing={sorted(missing)} unknown={sorted(unknown)}"
        )
    return value


def _text(value: Any, field: str, *, maximum: int = _MAX_STRING) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise E12A6UDSProtocolError(f"{field} must be a non-empty bounded string")
    return value


def _int(value: Any, field: str, *, minimum: int = 0, maximum: int = 2**31 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise E12A6UDSProtocolError(f"{field} must be an integer in range")
    return value


def _optional_int(value: Any, field: str) -> int | None:
    return None if value is None else _int(value, field)


def _sequence(value: Any, field: str, *, maximum: int = _MAX_ITEMS) -> list[Any]:
    if not isinstance(value, list) or len(value) > maximum:
        raise E12A6UDSProtocolError(f"{field} must be a bounded array")
    return value


def _unique_strings(value: Any, field: str, *, maximum: int = _MAX_ITEMS) -> tuple[str, ...]:
    rows = tuple(_text(item, field) for item in _sequence(value, field, maximum=maximum))
    if len(rows) != len(set(rows)):
        raise E12A6UDSProtocolError(f"{field} must not contain duplicates")
    return rows


def _json_value(value: Any, field: str, *, budget: list[int] | None = None, depth: int = 0) -> Any:
    """Validate bounded JSON values before handing them to domain constructors."""
    if budget is None:
        budget = [_MAX_NODES]
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_DEPTH:
        raise E12A6UDSProtocolError(f"{field} exceeds JSON complexity limits")
    if value is None or type(value) is bool:
        return value
    if type(value) is int:
        if value.bit_length() > 256:
            raise E12A6UDSProtocolError(f"{field} contains an oversized integer")
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise E12A6UDSProtocolError(f"{field} contains a non-finite number")
        return value
    if isinstance(value, str):
        if len(value) > _MAX_STRING:
            raise E12A6UDSProtocolError(f"{field} contains an oversized string")
        return value
    if isinstance(value, list):
        if len(value) > _MAX_ITEMS:
            raise E12A6UDSProtocolError(f"{field} contains an oversized array")
        return [_json_value(item, field, budget=budget, depth=depth + 1) for item in value]
    if isinstance(value, dict):
        if len(value) > _MAX_ITEMS or any(not isinstance(key, str) for key in value):
            raise E12A6UDSProtocolError(f"{field} contains an invalid object")
        return {
            _text(key, f"{field} key"): _json_value(item, field, budget=budget, depth=depth + 1)
            for key, item in value.items()
        }
    raise E12A6UDSProtocolError(f"{field} contains a non-JSON value")


def _variable_ref(raw: Any, field: str) -> VariableRef:
    obj = _object(raw, {"namespace", "name"}, set(), field)
    return VariableRef(_text(obj["namespace"], field), _text(obj["name"], field))


def _variable_spec(raw: Any) -> VariableSpec:
    obj = _object(raw, {"ref", "value_type"}, {"required"}, "variable")
    required = obj.get("required", True)
    if type(required) is not bool:
        raise E12A6UDSProtocolError("variable.required must be boolean")
    return VariableSpec(_variable_ref(obj["ref"], "variable.ref"),
                        _text(obj["value_type"], "variable.value_type"), required)


def _constraints(raw: Any) -> UnificationConstraints:
    obj = _object(raw, set(), {"equal", "not_equal", "role_requirements", "subtype_of"},
                  "unification_constraints")
    def relations(name: str) -> tuple[VariableRelation, ...]:
        rows = []
        for item in _sequence(obj.get(name, []), name):
            pair = _object(item, {"left", "right"}, set(), name)
            rows.append(VariableRelation(_variable_ref(pair["left"], name),
                                         _variable_ref(pair["right"], name)))
        return tuple(rows)
    requirements = []
    for item in _sequence(obj.get("role_requirements", []), "role_requirements"):
        row = _object(item, {"relation_type", "role"}, {"required", "allowed_member_types"},
                      "role_requirement")
        required = row.get("required", True)
        if type(required) is not bool:
            raise E12A6UDSProtocolError("role_requirement.required must be boolean")
        requirements.append(RoleRequirement(
            _text(row["relation_type"], "relation_type"),
            _text(row["role"], "role"),
            required,
            _unique_strings(row.get("allowed_member_types", []), "allowed_member_types"),
        ))
    subtype = []
    for item in _sequence(obj.get("subtype_of", []), "subtype_of"):
        if not isinstance(item, list) or len(item) != 2:
            raise E12A6UDSProtocolError("subtype_of entries must be two-element arrays")
        subtype.append((_text(item[0], "subtype child"), _text(item[1], "subtype parent")))
    return UnificationConstraints(relations("equal"), relations("not_equal"),
                                  tuple(requirements), tuple(subtype))


def _typed_proposal(raw: Any) -> TypedCandidateProposal:
    obj = _object(raw, {"proposal", "hyperedge", "variables"},
                  {"constraints", "semantic_status"}, "typed_proposal")
    p = _object(obj["proposal"], {"proposal_id", "parent_state_ref", "branch_id",
                                  "bindings", "evidence_refs"},
                {"requires", "excludes", "score", "cost", "candidate_kind"}, "proposal")
    bindings = []
    for pair in _sequence(p["bindings"], "proposal.bindings"):
        if not isinstance(pair, list) or len(pair) != 2:
            raise E12A6UDSProtocolError("proposal.bindings entries must be pairs")
        bindings.append((_text(pair[0], "binding key"), _text(pair[1], "binding value")))
    score = p.get("score", 0.0)
    if (type(score) not in (int, float)
            or (type(score) is int and score.bit_length() > 256)
            or (type(score) is float and not math.isfinite(score))):
        raise E12A6UDSProtocolError("proposal.score must be a bounded finite number")
    proposal = CandidateProposal(
        _text(p["proposal_id"], "proposal_id"),
        _text(p["parent_state_ref"], "parent_state_ref"),
        _text(p["branch_id"], "branch_id"), tuple(bindings),
        _unique_strings(p["evidence_refs"], "proposal.evidence_refs"),
        _unique_strings(p.get("requires", []), "proposal.requires"),
        _unique_strings(p.get("excludes", []), "proposal.excludes"),
        score, _int(p.get("cost", 1), "proposal.cost"),
        _text(p.get("candidate_kind", "UNSPECIFIED"), "candidate_kind"),
    )
    edge = _object(obj["hyperedge"], {"edge_id", "parent_state_ref", "branch_id",
                                      "relation_type", "roles", "evidence_refs"},
                   {"active_from", "active_until"}, "hyperedge")
    roles = []
    for item in _sequence(edge["roles"], "hyperedge.roles"):
        row = _object(item, {"role", "variable", "member_id", "member_type"}, set(), "role")
        roles.append(RoleBinding(_text(row["role"], "role"),
                                 _variable_ref(row["variable"], "role.variable"),
                                 _text(row["member_id"], "member_id"),
                                 _text(row["member_type"], "member_type")))
    variables = tuple(_variable_spec(item) for item in _sequence(obj["variables"], "variables"))
    variable_refs = tuple(item.ref for item in variables)
    if len(variable_refs) != len(set(variable_refs)):
        raise E12A6UDSProtocolError("variables must not contain duplicate refs")
    role_names = tuple(item.role for item in roles)
    if len(role_names) != len(set(role_names)):
        raise E12A6UDSProtocolError("hyperedge roles must not contain duplicates")
    semantic = _text(obj.get("semantic_status", "CANDIDATE"), "semantic_status")
    return TypedCandidateProposal(
        proposal,
        HyperedgeProposal(
            _text(edge["edge_id"], "edge_id"),
            _text(edge["parent_state_ref"], "edge.parent_state_ref"),
            _text(edge["branch_id"], "edge.branch_id"),
            _text(edge["relation_type"], "relation_type"),
            tuple(roles), _unique_strings(edge["evidence_refs"], "edge.evidence_refs"),
            _optional_int(edge.get("active_from"), "active_from"),
            _optional_int(edge.get("active_until"), "active_until"),
        ),
        variables, _constraints(obj.get("constraints", {})), semantic,
    )


def _branch_snapshot(raw: Any) -> BranchSnapshot:
    obj = _object(raw, {"parent_state_ref", "parent_state_hash", "branch_id",
                        "base_version", "delta_events", "read_set", "write_set",
                        "evidence_refs", "lineage"}, set(), "branch_snapshot")
    deltas = []
    for item in _sequence(obj["delta_events"], "delta_events"):
        row = _object(item, {"event_id", "operation", "target_ref", "before_hash",
                             "after_value", "evidence_refs", "causal_parent", "version"},
                      set(), "branch_delta")
        try:
            operation = DeltaOperation(_text(row["operation"], "delta.operation"))
        except ValueError as exc:
            raise E12A6UDSProtocolError("unsupported delta operation") from exc
        before_hash = row["before_hash"]
        if before_hash is not None:
            before_hash = _text(before_hash, "before_hash")
        causal_parent = row["causal_parent"]
        if causal_parent is not None:
            causal_parent = _text(causal_parent, "causal_parent")
        deltas.append(BranchDelta(
            _text(row["event_id"], "delta.event_id"), operation,
            _text(row["target_ref"], "delta.target_ref"), before_hash,
            _json_value(row["after_value"], "delta.after_value"),
            _unique_strings(row["evidence_refs"], "delta.evidence_refs"),
            causal_parent, _int(row["version"], "delta.version", minimum=1),
        ))
    return BranchSnapshot(
        _text(obj["parent_state_ref"], "parent_state_ref"),
        _text(obj["parent_state_hash"], "parent_state_hash"),
        _text(obj["branch_id"], "branch_id"),
        _int(obj["base_version"], "base_version"),
        tuple(deltas), _unique_strings(obj["read_set"], "read_set"),
        _unique_strings(obj["write_set"], "write_set"),
        _unique_strings(obj["evidence_refs"], "snapshot.evidence_refs"),
        _unique_strings(obj["lineage"], "lineage"),
    )


def _global_constraints(raw: Any) -> GlobalConstraints:
    obj = _object(raw, set(), {"required_bindings", "forbidden_bindings", "max_selected",
                              "max_cost", "max_states", "result_limit"}, "global_constraints")
    def pairs(name: str) -> tuple[tuple[str, str], ...]:
        result = []
        for item in _sequence(obj.get(name, []), name):
            if not isinstance(item, list) or len(item) != 2:
                raise E12A6UDSProtocolError(f"{name} entries must be pairs")
            result.append((_text(item[0], name), _text(item[1], name)))
        return tuple(result)
    return GlobalConstraints(
        pairs("required_bindings"), pairs("forbidden_bindings"),
        _int(obj.get("max_selected", 8), "max_selected", minimum=1, maximum=128),
        _int(obj.get("max_cost", 64), "max_cost", minimum=1, maximum=1_000_000),
        _int(obj.get("max_states", 10_000), "max_states", minimum=1, maximum=1_000_000),
        _int(obj.get("result_limit", 5), "result_limit", minimum=1, maximum=128),
    )


def _native_candidate(raw: Any) -> Candidate:
    fields = {
        "candidate_id", "version", "canonical_expression", "proposer_family",
        "supporting_families", "input_types", "operator", "conditions",
        "uncertainty", "complexity", "proposal_cost", "parent_refs",
        "evidence_ids", "state",
    }
    row = _object(raw, fields, set(), "native_candidate")
    def strings(name: str) -> tuple[str, ...]:
        return tuple(_text(item, f"candidate.{name}") for item in _sequence(row[name], f"candidate.{name}"))
    uncertainty = row["uncertainty"]
    cost = row["proposal_cost"]
    if (type(uncertainty) not in (int, float) or not math.isfinite(float(uncertainty))
            or type(cost) not in (int, float) or not math.isfinite(float(cost))):
        raise E12A6UDSProtocolError("native candidate numeric fields must be finite numbers")
    try:
        state = CandidateState(_text(row["state"], "candidate.state"))
    except ValueError as exc:
        raise E12A6UDSProtocolError("native candidate state is unsupported") from exc
    return Candidate(
        candidate_id=_text(row["candidate_id"], "candidate.candidate_id"),
        version=_int(row["version"], "candidate.version", minimum=1),
        canonical_expression=_text(row["canonical_expression"], "candidate.canonical_expression"),
        proposer_family=_text(row["proposer_family"], "candidate.proposer_family"),
        supporting_families=strings("supporting_families"),
        input_types=strings("input_types"),
        operator=_text(row["operator"], "candidate.operator"),
        conditions=strings("conditions"),
        uncertainty=float(uncertainty),
        complexity=_int(row["complexity"], "candidate.complexity", minimum=1),
        proposal_cost=float(cost),
        parent_refs=strings("parent_refs"),
        evidence_ids=strings("evidence_ids"),
        state=state,
    )


def _native_evidence(raw: Any) -> Evidence:
    fields = {
        "evidence_id", "episode_id", "world_family", "split_role",
        "observation_id", "outcome", "model_version", "measurement_cost",
        "prediction_commit_step", "label_visibility_step", "provenance",
        "domain_id", "domain_registry_id", "domain_registry_version",
    }
    row = _object(raw, fields, set(), "native_evidence")
    cost = row["measurement_cost"]
    if type(cost) not in (int, float) or not math.isfinite(float(cost)) or cost < 0:
        raise E12A6UDSProtocolError("native evidence measurement_cost must be finite and non-negative")
    try:
        split_role = SplitRole(_text(row["split_role"], "evidence.split_role"))
    except ValueError as exc:
        raise E12A6UDSProtocolError("native evidence split_role is unsupported") from exc
    return Evidence(
        evidence_id=_text(row["evidence_id"], "evidence.evidence_id"),
        episode_id=_text(row["episode_id"], "evidence.episode_id"),
        world_family=_text(row["world_family"], "evidence.world_family"),
        split_role=split_role,
        observation_id=_text(row["observation_id"], "evidence.observation_id"),
        outcome=_text(row["outcome"], "evidence.outcome"),
        model_version=_text(row["model_version"], "evidence.model_version"),
        measurement_cost=float(cost),
        prediction_commit_step=_optional_int(row["prediction_commit_step"], "evidence.prediction_commit_step"),
        label_visibility_step=_optional_int(row["label_visibility_step"], "evidence.label_visibility_step"),
        provenance=_text(row["provenance"], "evidence.provenance"),
        domain_id=_text(row["domain_id"], "evidence.domain_id"),
        domain_registry_id=_text(row["domain_registry_id"], "evidence.domain_registry_id"),
        domain_registry_version=_text(row["domain_registry_version"], "evidence.domain_registry_version"),
    )


def decode_native_submit_request(request: dict[str, Any]) -> dict[str, Any]:
    """Decode the closed, versioned native-prediction writer request."""
    bounded = _json_value(request, "native_request")
    obj = _object(
        bounded,
        {"version", "operation", "scope", "episode_id", "candidate", "prediction_event_id", "learner_track"},
        set(),
        "native_request",
    )
    if _int(obj["version"], "version", minimum=1, maximum=PROTOCOL_VERSION) != PROTOCOL_VERSION:
        raise E12A6UDSProtocolError("unsupported native writer protocol version")
    if _text(obj["operation"], "operation") != SUBMIT_NATIVE_OPERATION:
        raise E12A6UDSProtocolError("unsupported native writer operation")
    candidate = _native_candidate(obj["candidate"])
    return {
        "scope": _text(obj["scope"], "scope"),
        "episode_id": _text(obj["episode_id"], "episode_id"),
        "candidate": candidate,
        "prediction_event_id": _text(obj["prediction_event_id"], "prediction_event_id"),
        "learner_track": _text(obj["learner_track"], "learner_track"),
    }


def decode_submit_request(request: dict[str, Any]) -> dict[str, Any]:
    """Decode the only supported operation; reject every unknown schema field."""
    bounded = _json_value(request, "request")
    obj = _object(bounded, {"version", "operation", "scope", "grammar_version",
                            "proposals", "base_state", "branch_snapshots", "receipt"},
                  {"selected_proposal_ids", "constraints"}, "request")
    if _int(obj["version"], "version", minimum=1, maximum=PROTOCOL_VERSION) != PROTOCOL_VERSION:
        raise E12A6UDSProtocolError("unsupported protocol version")
    if _text(obj["operation"], "operation") != SUBMIT_OPERATION:
        raise E12A6UDSProtocolError("unsupported operation")
    proposals = tuple(_typed_proposal(item) for item in _sequence(obj["proposals"], "proposals"))
    proposal_ids = tuple(item.proposal.proposal_id for item in proposals)
    if len(proposal_ids) != len(set(proposal_ids)):
        raise E12A6UDSProtocolError("proposal IDs must be globally unique")
    snapshots = tuple(_branch_snapshot(item) for item in _sequence(obj["branch_snapshots"], "branch_snapshots"))
    snapshot_ids = tuple(item.branch_id for item in snapshots)
    if len(snapshot_ids) != len(set(snapshot_ids)):
        raise E12A6UDSProtocolError("branch snapshot IDs must be globally unique")
    delta_ids = tuple(delta.event_id for item in snapshots for delta in item.delta_events)
    if len(delta_ids) != len(set(delta_ids)):
        raise E12A6UDSProtocolError("branch delta event IDs must be globally unique")
    base = _json_value(obj["base_state"], "base_state")
    if not isinstance(base, dict):
        raise E12A6UDSProtocolError("base_state must be an object")
    receipt = _json_value(obj["receipt"], "receipt")
    if not isinstance(receipt, dict):
        raise E12A6UDSProtocolError("receipt must be an object")
    selected = obj.get("selected_proposal_ids")
    if selected is not None:
        selected = _unique_strings(selected, "selected_proposal_ids")
        if not selected:
            raise E12A6UDSProtocolError("selected_proposal_ids cannot be empty")
    return {
        "scope": _text(obj["scope"], "scope"),
        "grammar_version": _text(obj["grammar_version"], "grammar_version"),
        "proposals": proposals,
        "base_state": base,
        "branch_snapshots": snapshots,
        "receipt": receipt,
        "selected_proposal_ids": selected,
        "constraints": _global_constraints(obj.get("constraints", {})),
    }


class E12A6UDSWriterApplication:
    """Own writer runtime and authenticated UDS server with safe shutdown order.

    The caller supplies a fixed peer map and trusted cryptographic dependencies.
    It must run under a dedicated service UID; learner/runner UIDs must not be
    allowlisted and must not have filesystem access to the writer state.
    """

    def __init__(
        self,
        database_path: str | Path,
        socket_path: str | Path,
        *,
        scope: str,
        peer_bindings: tuple[E12A6PeerWorkloadBinding, ...],
        authenticator: E12A6WorkloadAuthenticator,
        receipt_signature_verifier: Callable[[str, str, bytes, str], bool],
        trusted_verifier_id: str,
        allowed_uids: set[int] | frozenset[int],
        clock: E09Clock | None = None,
        socket_parent_mode: int = 0o700,
        socket_mode: int = 0o600,
        socket_gid: int | None = None,
        native_receipt_issuer: Any | None = None,
        health_probe_uids: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a non-empty string")
        mapping: dict[tuple[int, int], object] = {}
        for binding in peer_bindings:
            if not isinstance(binding, E12A6PeerWorkloadBinding):
                raise TypeError("peer_bindings must contain E12A6PeerWorkloadBinding")
            key = (binding.uid, binding.gid)
            if any(type(value) is not int or value < 0 for value in key) or key in mapping:
                raise ValueError("peer UID/GID bindings must be unique non-negative integers")
            mapping[key] = binding.credential
        if not mapping:
            raise ValueError("at least one server-owned peer binding is required")
        self._scope = scope
        self._mapping = mapping
        self._allowed_uids = frozenset(allowed_uids)
        if frozenset(uid for uid, _ in mapping) != self._allowed_uids:
            raise ValueError("allowed_uids must exactly match the configured peer-binding UIDs")
        if not isinstance(health_probe_uids, (set, frozenset)):
            raise TypeError("health_probe_uids must be a set or frozenset")
        if any(type(uid) is not int or uid < 0 for uid in health_probe_uids):
            raise ValueError("health probe UIDs must be non-negative integers")
        if set(health_probe_uids) & self._allowed_uids:
            raise ValueError("health probe UIDs must be separate from writer submitter UIDs")
        if os.geteuid() in health_probe_uids:
            raise ValueError("health probe UIDs must be distinct from the E12-A6 writer service UID")
        self._health_probe_uids = frozenset(health_probe_uids)
        self._database_path = Path(database_path)
        self._socket_path = Path(socket_path)
        self._runtime: E12A6WriterRuntime | None = None
        self._server: E12A6UnixSocketServer | None = None
        self._authenticator = authenticator
        self._receipt_signature_verifier = receipt_signature_verifier
        self._trusted_verifier_id = trusted_verifier_id
        self._clock = clock
        self._socket_parent_mode = socket_parent_mode
        self._socket_mode = socket_mode
        self._socket_gid = socket_gid
        self._native_receipt_issuer = native_receipt_issuer

    def _dispatch(self, peer: E12A6PeerCredentials, request: dict[str, Any]) -> dict[str, Any]:
        if isinstance(request, dict) and request.get("operation") == "health":
            if set(request) != {"version", "operation"} or request.get("version") != PROTOCOL_VERSION:
                raise E12A6IPCError("writer health request schema is invalid")
            if peer.uid not in self._health_probe_uids:
                raise E12A6IPCError("kernel peer UID is not authorized for writer readiness probes")
            if self._runtime is None or self._runtime.service is None:
                raise E12A6IPCError("writer runtime is not available")
            try:
                self._runtime.health_check()
            except Exception as exc:
                raise E12A6IPCError("E12-A6 writer readiness probe failed") from exc
            return {
                "service": "e12a6-writer",
                "status": "ready",
                "version": PROTOCOL_VERSION,
            }
        credential = self._mapping.get((peer.uid, peer.gid))
        if credential is None:
            raise E12A6IPCError("kernel peer UID/GID has no configured workload binding")
        if self._runtime is None or self._runtime.service is None:
            raise E12A6IPCError("writer runtime is not available")
        if request.get("operation") == SUBMIT_NATIVE_OPERATION:
            decoded = decode_native_submit_request(request)
            result = self._runtime.service.submit_native_prediction_bundle(
                credential, **decoded,
            )
            return {
                "native_prediction_receipt_id": result.native_prediction_receipt_id,
                "submitter_workload_id": result.submitter_workload_id,
                "candidate_id": result.candidate_id,
                "candidate_version": result.candidate_version,
                "replayed": bool(result.lifecycle_receipt.replayed),
            }
        decoded = decode_submit_request(request)
        result = self._runtime.service.submit_authorized_merge_candidate(
            credential, **decoded,
        )
        return {
            "authorization_receipt_id": result.authorization_receipt_id,
            "submitter_workload_id": result.submitter_workload_id,
            "proposal_ids": list(result.proposal_ids),
            "replayed": bool(result.lifecycle_receipt.replayed),
        }

    def start(self) -> "E12A6UDSWriterApplication":
        if self._runtime is not None or self._server is not None:
            raise E12A6IPCError("UDS writer application is already started")
        runtime = E12A6WriterRuntime(
            self._database_path,
            authenticator=self._authenticator,
            receipt_signature_verifier=self._receipt_signature_verifier,
            trusted_verifier_id=self._trusted_verifier_id,
            scope=self._scope,
            clock=self._clock,
            native_receipt_issuer=self._native_receipt_issuer,
        )
        self._runtime = runtime
        try:
            self._server = E12A6UnixSocketServer(
                self._socket_path, self._dispatch,
                allowed_uids=frozenset(set(self._allowed_uids) | set(self._health_probe_uids)),
                parent_mode=self._socket_parent_mode,
                socket_mode=self._socket_mode,
                socket_gid=self._socket_gid,
            ).start()
        except Exception:
            self._runtime = None
            runtime.close()
            raise
        return self

    def close(self) -> None:
        server = self._server
        if server is not None:
            # If this raises because a dispatcher is still active, retain both
            # references and keep the SQLite runtime/lock alive for a retry.
            server.close()
            self._server = None
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.close()

    def __enter__(self) -> "E12A6UDSWriterApplication":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()



@dataclass(frozen=True)
class E12A6UDSWriterReceipt:
    """Redacted acknowledgement returned by the isolated E12-A6 writer."""

    authorization_receipt_id: str
    submitter_workload_id: str
    proposal_ids: tuple[str, ...]
    replayed: bool


@dataclass(frozen=True)
class E12A6NativePredictionUDSWriterReceipt:
    """Redacted acknowledgement for an atomically committed native prediction."""

    native_prediction_receipt_id: str
    submitter_workload_id: str
    candidate_id: str
    candidate_version: int
    replayed: bool


def _wire_variable_ref(ref: VariableRef) -> dict[str, str]:
    return {"namespace": ref.namespace, "name": ref.name}


def _wire_typed_proposal(item: TypedCandidateProposal) -> dict[str, Any]:
    if not isinstance(item, TypedCandidateProposal):
        raise TypeError("proposals must contain TypedCandidateProposal values")
    proposal, edge = item.proposal, item.hyperedge
    constraints = item.constraints
    return {
        "proposal": {
            "proposal_id": proposal.proposal_id,
            "parent_state_ref": proposal.parent_state_ref,
            "branch_id": proposal.branch_id,
            "bindings": [list(pair) for pair in proposal.bindings],
            "evidence_refs": list(proposal.evidence_refs),
            "requires": list(proposal.requires),
            "excludes": list(proposal.excludes),
            "score": proposal.score,
            "cost": proposal.cost,
            "candidate_kind": proposal.candidate_kind,
        },
        "hyperedge": {
            "edge_id": edge.edge_id,
            "parent_state_ref": edge.parent_state_ref,
            "branch_id": edge.branch_id,
            "relation_type": edge.relation_type,
            "roles": [{
                "role": role.role,
                "variable": _wire_variable_ref(role.variable),
                "member_id": role.member_id,
                "member_type": role.member_type,
            } for role in edge.roles],
            "evidence_refs": list(edge.evidence_refs),
            "active_from": edge.active_from,
            "active_until": edge.active_until,
        },
        "variables": [{
            "ref": _wire_variable_ref(spec.ref),
            "value_type": spec.value_type,
            "required": spec.required,
        } for spec in item.variables],
        "constraints": {
            "equal": [{
                "left": _wire_variable_ref(row.left),
                "right": _wire_variable_ref(row.right),
            } for row in constraints.equal],
            "not_equal": [{
                "left": _wire_variable_ref(row.left),
                "right": _wire_variable_ref(row.right),
            } for row in constraints.not_equal],
            "role_requirements": [{
                "relation_type": row.relation_type,
                "role": row.role,
                "required": row.required,
                "allowed_member_types": list(row.allowed_member_types),
            } for row in constraints.role_requirements],
            "subtype_of": [list(pair) for pair in constraints.subtype_of],
        },
        "semantic_status": item.semantic_status,
    }


def _wire_branch_snapshot(snapshot: BranchSnapshot) -> dict[str, Any]:
    if not isinstance(snapshot, BranchSnapshot):
        raise TypeError("branch_snapshots must contain BranchSnapshot values")
    return {
        "parent_state_ref": snapshot.parent_state_ref,
        "parent_state_hash": snapshot.parent_state_hash,
        "branch_id": snapshot.branch_id,
        "base_version": snapshot.base_version,
        "delta_events": [{
            "event_id": delta.event_id,
            "operation": delta.operation.value,
            "target_ref": delta.target_ref,
            "before_hash": delta.before_hash,
            "after_value": delta.after_value,
            "evidence_refs": list(delta.evidence_refs),
            "causal_parent": delta.causal_parent,
            "version": delta.version,
        } for delta in snapshot.delta_events],
        "read_set": list(snapshot.read_set),
        "write_set": list(snapshot.write_set),
        "evidence_refs": list(snapshot.evidence_refs),
        "lineage": list(snapshot.lineage),
    }


def _wire_global_constraints(value: GlobalConstraints) -> dict[str, Any]:
    if not isinstance(value, GlobalConstraints):
        raise TypeError("constraints must be GlobalConstraints")
    return {
        "required_bindings": [list(pair) for pair in value.required_bindings],
        "forbidden_bindings": [list(pair) for pair in value.forbidden_bindings],
        "max_selected": value.max_selected,
        "max_cost": value.max_cost,
        "max_states": value.max_states,
        "result_limit": value.result_limit,
    }


class E12A6UDSWriterClient:
    """Typed client for the isolated E12-A6 writer application.

    This client has no database or ledger handle. The kernel authenticates its
    peer UID/GID; the request carries only candidate data and a signed receipt.
    """

    def __init__(self, socket_path: str | Path, *, timeout: float = 5.0,
                 max_frame_bytes: int = 1_048_576) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        if type(max_frame_bytes) is not int or not 64 <= max_frame_bytes <= 16_777_216:
            raise ValueError("max_frame_bytes must be between 64 and 16777216")
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)
        self.max_frame_bytes = max_frame_bytes

    def health(self) -> bool:
        """Probe authenticated writer readiness with this client's bounded deadline."""
        request = json.dumps(
            {"version": PROTOCOL_VERSION, "operation": "health"},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8") + b"\n"
        response = bytearray()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(min(self.timeout, 1.0))
                client.connect(self.socket_path)
                client.sendall(request)
                while b"\n" not in response:
                    chunk = client.recv(min(4096, self.max_frame_bytes + 1 - len(response)))
                    if not chunk:
                        raise E12A6IPCError("writer closed before readiness response")
                    response.extend(chunk)
                    if len(response) > self.max_frame_bytes:
                        raise E12A6IPCError("writer readiness response exceeds frame limit")
        except OSError as exc:
            raise E12A6IPCError("E12-A6 writer readiness probe failed or timed out") from exc
        line, trailing = bytes(response).split(b"\n", 1)
        if trailing:
            raise E12A6IPCError("writer returned multiple readiness frames")
        try:
            envelope = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise E12A6IPCError("writer readiness response is invalid JSON") from exc
        expected = {
            "ok": True,
            "result": {
                "service": "e12a6-writer",
                "status": "ready",
                "version": PROTOCOL_VERSION,
            },
        }
        if envelope != expected:
            raise E12A6IPCError("writer readiness response schema is invalid")
        return True

    def submit_authorized_merge_candidate(
        self,
        *,
        scope: str,
        grammar_version: str,
        proposals: tuple[TypedCandidateProposal, ...] | list[TypedCandidateProposal],
        base_state: Mapping[str, Any],
        branch_snapshots: tuple[BranchSnapshot, ...] | list[BranchSnapshot],
        receipt: dict[str, Any],
        selected_proposal_ids: tuple[str, ...] | list[str] | None = None,
        constraints: GlobalConstraints = GlobalConstraints(),
    ) -> E12A6UDSWriterReceipt:
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a non-empty string")
        if not isinstance(grammar_version, str) or not grammar_version.strip():
            raise ValueError("grammar_version must be a non-empty string")
        if not isinstance(base_state, Mapping):
            raise TypeError("base_state must be a mapping")
        if not isinstance(receipt, dict):
            raise TypeError("receipt must be a dictionary")
        proposal_rows = tuple(proposals)
        snapshot_rows = tuple(branch_snapshots)
        request: dict[str, Any] = {
            "version": PROTOCOL_VERSION,
            "operation": SUBMIT_OPERATION,
            "scope": scope,
            "grammar_version": grammar_version,
            "proposals": [_wire_typed_proposal(item) for item in proposal_rows],
            "base_state": dict(base_state),
            "branch_snapshots": [_wire_branch_snapshot(item) for item in snapshot_rows],
            "receipt": receipt,
            "constraints": _wire_global_constraints(constraints),
        }
        if selected_proposal_ids is not None:
            request["selected_proposal_ids"] = list(selected_proposal_ids)
        try:
            raw = json.dumps(
                request, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise E12A6IPCError("writer request is not finite JSON data") from exc
        if len(raw) > self.max_frame_bytes:
            raise E12A6IPCError("writer request exceeds the configured frame limit")

        response = bytearray()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(self.timeout)
                client.connect(self.socket_path)
                client.sendall(raw)
                while b"\n" not in response:
                    chunk = client.recv(min(65536, self.max_frame_bytes + 1 - len(response)))
                    if not chunk:
                        raise E12A6IPCError("writer closed before returning a response frame")
                    response.extend(chunk)
                    if len(response) > self.max_frame_bytes:
                        raise E12A6IPCError("writer response exceeds the configured frame limit")
        except OSError as exc:
            raise E12A6IPCError("E12-A6 writer IPC request failed") from exc

        line, trailing = bytes(response).split(b"\n", 1)
        if trailing:
            raise E12A6IPCError("writer returned more than one response frame")
        try:
            envelope = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise E12A6IPCError("writer returned invalid JSON") from exc
        if not isinstance(envelope, dict) or set(envelope) != {"ok", "result"} or envelope["ok"] is not True:
            raise E12A6IPCError("E12-A6 writer rejected the request")
        result = envelope["result"]
        if not isinstance(result, dict) or set(result) != {
            "authorization_receipt_id", "submitter_workload_id", "proposal_ids", "replayed",
        }:
            raise E12A6IPCError("E12-A6 writer response schema is invalid")
        receipt_id = result["authorization_receipt_id"]
        workload_id = result["submitter_workload_id"]
        proposal_ids = result["proposal_ids"]
        replayed = result["replayed"]
        if (not isinstance(receipt_id, str) or not receipt_id
                or not isinstance(workload_id, str) or not workload_id
                or not isinstance(proposal_ids, list)
                or any(not isinstance(item, str) or not item for item in proposal_ids)
                or len(proposal_ids) != len(set(proposal_ids))
                or type(replayed) is not bool):
            raise E12A6IPCError("E12-A6 writer response values are invalid")
        return E12A6UDSWriterReceipt(
            receipt_id, workload_id, tuple(proposal_ids), replayed,
        )

    def submit_native_prediction_bundle(
        self,
        *,
        scope: str,
        candidate: Candidate,
        episode_id: str,
        prediction_event_id: str,
        learner_track: str,
    ) -> "E12A6NativePredictionUDSWriterReceipt":
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be a non-empty string")
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be Candidate")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if not isinstance(prediction_event_id, str) or not prediction_event_id.strip():
            raise ValueError("prediction_event_id must be a non-empty string")
        if not isinstance(learner_track, str) or not learner_track.strip():
            raise ValueError("learner_track must be a non-empty string")
        request = {
            "version": PROTOCOL_VERSION,
            "operation": SUBMIT_NATIVE_OPERATION,
            "scope": scope,
            "episode_id": episode_id,
            "candidate": _candidate_to_dict(candidate),
            "prediction_event_id": prediction_event_id,
            "learner_track": learner_track,
        }
        try:
            raw = json.dumps(
                request, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise E12A6IPCError("native writer request is not finite JSON data") from exc
        if len(raw) > self.max_frame_bytes:
            raise E12A6IPCError("native writer request exceeds the configured frame limit")
        response = bytearray()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(self.timeout)
                client.connect(self.socket_path)
                client.sendall(raw)
                while b"\n" not in response:
                    chunk = client.recv(min(65536, self.max_frame_bytes + 1 - len(response)))
                    if not chunk:
                        raise E12A6IPCError("writer closed before returning a native response")
                    response.extend(chunk)
                    if len(response) > self.max_frame_bytes:
                        raise E12A6IPCError("native writer response exceeds the configured frame limit")
        except OSError as exc:
            raise E12A6IPCError("E12-A6 native writer IPC request failed") from exc
        line, trailing = bytes(response).split(b"\n", 1)
        if trailing:
            raise E12A6IPCError("native writer returned more than one response frame")
        try:
            envelope = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise E12A6IPCError("native writer returned invalid JSON") from exc
        if (not isinstance(envelope, dict) or set(envelope) != {"ok", "result"}
                or envelope["ok"] is not True or not isinstance(envelope["result"], dict)):
            raise E12A6IPCError("E12-A6 native writer rejected the request")
        result = envelope["result"]
        expected = {
            "native_prediction_receipt_id", "submitter_workload_id",
            "candidate_id", "candidate_version", "replayed",
        }
        if set(result) != expected:
            raise E12A6IPCError("native writer response schema is invalid")
        receipt_id = result["native_prediction_receipt_id"]
        workload_id = result["submitter_workload_id"]
        candidate_id = result["candidate_id"]
        version = result["candidate_version"]
        replayed = result["replayed"]
        if (not isinstance(receipt_id, str) or not receipt_id
                or not isinstance(workload_id, str) or not workload_id
                or not isinstance(candidate_id, str) or not candidate_id
                or type(version) is not int or version < 1
                or type(replayed) is not bool):
            raise E12A6IPCError("native writer response values are invalid")
        return E12A6NativePredictionUDSWriterReceipt(
            receipt_id, workload_id, candidate_id, version, replayed,
        )
