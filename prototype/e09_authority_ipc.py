"""Narrow UID-authenticated IPC for the E09 Authority write/read boundary.

The Authority process owns the SQLite store and the only role credentials.
Callers identify themselves through Linux SO_PEERCRED; request bodies never
select a role, UID, PID, or credential. This module deliberately exposes only
the operations needed by the native lifecycle adapter.
"""
from __future__ import annotations

import hashlib
import json
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prototype.e09_authority_services import E09AuthorityService
from prototype.e09_evidence_access_service import E09EvidenceReadService
from prototype.e12a6_lifecycle_contract import Evidence, SplitRole
from prototype.e12a6_unix_socket import E12A6PeerCredentials, E12A6UnixSocketServer
from prototype.shared_evidence_protocol import EventReceipt


PROTOCOL_VERSION = "e09-authority-ipc@1"
MAX_FRAME_BYTES = 1_048_576


class E09AuthorityIPCError(RuntimeError):
    """The E09 Authority IPC request or response is invalid or unavailable."""


def _receipt_payload(receipt: EventReceipt) -> dict[str, Any]:
    if not isinstance(receipt, EventReceipt):
        raise TypeError("E09 Authority operation returned an invalid event receipt")
    return {
        "episode_id": receipt.episode_id,
        "event_id": receipt.event_id,
        "sequence_no": receipt.sequence_no,
        "payload_digest": receipt.payload_digest,
        "replayed": receipt.replayed,
    }


def _evidence_payload(evidence: Evidence) -> dict[str, Any]:
    return {
        "evidence_id": evidence.evidence_id,
        "episode_id": evidence.episode_id,
        "world_family": evidence.world_family,
        "split_role": evidence.split_role.value,
        "observation_id": evidence.observation_id,
        "outcome": evidence.outcome,
        "model_version": evidence.model_version,
        "measurement_cost": evidence.measurement_cost,
        "prediction_commit_step": evidence.prediction_commit_step,
        "label_visibility_step": evidence.label_visibility_step,
        "provenance": evidence.provenance,
        "domain_id": evidence.domain_id,
        "domain_registry_id": evidence.domain_registry_id,
        "domain_registry_version": evidence.domain_registry_version,
    }


class E09AuthorityAccessServer:
    """Expose narrow E09 operations through peer-UID authenticated local IPC.

    `credential_by_uid` is server-owned configuration. Each UID maps to one
    opaque credential understood by the configured E09 authenticator. E09
    remains responsible for role, scope, assignment, and split authorization.
    """

    _FIELDS = {
        "health": frozenset({"protocol_version", "operation"}),
        "put_observation_input": frozenset({
            "protocol_version", "operation", "episode_id", "scope",
            "learner_track", "feature_schema_version", "payload",
        }),
        "append_observation": frozenset({
            "protocol_version", "operation", "episode_id", "event_id",
            "idempotency_key", "payload",
        }),
        "append_prediction_commit": frozenset({
            "protocol_version", "operation", "episode_id", "event_id",
            "idempotency_key", "payload", "causation_refs",
        }),
        "append_evidence_reveal": frozenset({
            "protocol_version", "operation", "episode_id", "event_id",
            "idempotency_key", "payload", "causation_refs",
        }),
        "resolve_reveal": frozenset({
            "protocol_version", "operation", "episode_id", "evidence_ref",
            "scope", "learner_track",
        }),
        "issue_native_prediction_receipt": frozenset({
            "protocol_version", "operation", "episode_id", "prediction_event_id",
            "candidate_id", "candidate_version", "candidate_canonical_expression",
            "scope", "learner_track",
        }),
        "read_committed_execution_plan": frozenset({
            "protocol_version", "operation", "episode_id", "observation_event_id",
            "prediction_event_id", "scope", "learner_track",
        }),
    }

    def __init__(
        self,
        authority: E09AuthorityService,
        reader: E09EvidenceReadService,
        socket_path: str | Path,
        *,
        allowed_uids: set[int] | frozenset[int],
        credential_by_uid: Mapping[int, object],
        parent_mode: int = 0o700,
        socket_mode: int = 0o600,
        socket_gid: int | None = None,
        native_receipt_verifier: Any | None = None,
        native_receipt_uids: set[int] | frozenset[int] = frozenset(),
        health_probe_uids: set[int] | frozenset[int] = frozenset(),
    ) -> None:
        if not isinstance(authority, E09AuthorityService):
            raise TypeError("authority must be E09AuthorityService")
        if not isinstance(reader, E09EvidenceReadService):
            raise TypeError("reader must be E09EvidenceReadService")
        if getattr(authority, "_store", None) is not getattr(reader, "_store", None):
            raise ValueError("E09 Authority and evidence reader must share the exact SQLite store")
        if not isinstance(credential_by_uid, Mapping):
            raise TypeError("credential_by_uid must be a mapping")
        if any(type(uid) is not int or uid < 0 for uid in credential_by_uid):
            raise ValueError("credential_by_uid keys must be non-negative integer UIDs")
        if set(credential_by_uid) - set(allowed_uids):
            raise ValueError("credential mapping contains a UID outside the allowlist")
        if any(type(uid) is not int or uid < 0 for uid in native_receipt_uids):
            raise ValueError("native receipt UIDs must be non-negative integers")
        if set(native_receipt_uids) - set(allowed_uids):
            raise ValueError("native receipt UIDs must be included in the socket allowlist")
        if native_receipt_uids and not callable(
            getattr(native_receipt_verifier, "issue_native_prediction_receipt", None)
        ):
            raise TypeError("native receipt verifier must implement issue_native_prediction_receipt")
        if not native_receipt_uids and native_receipt_verifier is not None:
            raise ValueError("native receipt verifier requires an explicit writer UID allowlist")
        if not isinstance(health_probe_uids, (set, frozenset)):
            raise TypeError("health_probe_uids must be a set or frozenset")
        if any(type(uid) is not int or uid < 0 for uid in health_probe_uids):
            raise ValueError("health probe UIDs must be non-negative integers")
        if set(health_probe_uids) - set(allowed_uids):
            raise ValueError("health probe UIDs must be included in the socket allowlist")
        if set(health_probe_uids) & (set(credential_by_uid) | set(native_receipt_uids)):
            raise ValueError("health probe UIDs must not have business workload credentials")
        self._health_probe_uids = frozenset(health_probe_uids)
        self._authority = authority
        self._reader = reader
        self._credential_by_uid = dict(credential_by_uid)
        self._native_receipt_verifier = native_receipt_verifier
        self._native_receipt_uids = frozenset(native_receipt_uids)
        self._transport = E12A6UnixSocketServer(
            socket_path,
            self._dispatch,
            allowed_uids=allowed_uids,
            parent_mode=parent_mode,
            socket_mode=socket_mode,
            socket_gid=socket_gid,
            max_frame_bytes=MAX_FRAME_BYTES,
        )

    def _dispatch(
        self, peer: E12A6PeerCredentials, request: dict[str, Any],
    ) -> dict[str, Any]:
        if not isinstance(request, dict):
            raise E09AuthorityIPCError("request must be a JSON object")
        operation = request.get("operation")
        expected = self._FIELDS.get(operation)
        if expected is None or set(request) != expected:
            raise E09AuthorityIPCError("request does not match a supported exact schema")
        if request.get("protocol_version") != PROTOCOL_VERSION:
            raise E09AuthorityIPCError("unsupported E09 Authority IPC protocol version")
        if operation == "health":
            if peer.uid not in self._health_probe_uids:
                raise E09AuthorityIPCError("kernel peer UID is not authorized for readiness probes")
            try:
                self._authority.health_check()
            except Exception as exc:
                raise E09AuthorityIPCError("E09 Authority readiness probe failed") from exc
            return {
                "service": "e09-authority",
                "status": "ready",
                "protocol_version": PROTOCOL_VERSION,
            }
        if operation == "read_committed_execution_plan":
            credential = self._credential_by_uid.get(peer.uid)
            if credential is None:
                raise E09AuthorityIPCError("kernel peer UID has no server-side tool-executor credential")
            return self._authority.read_committed_execution_plan(
                credential,
                episode_id=request["episode_id"],
                observation_event_id=request["observation_event_id"],
                prediction_event_id=request["prediction_event_id"],
                scope=request["scope"],
                learner_track=request["learner_track"],
            )
        if operation == "issue_native_prediction_receipt":
            if peer.uid not in self._native_receipt_uids:
                raise E09AuthorityIPCError("kernel peer UID is not authorized to receive native evidence receipts")
            receipt = self._native_receipt_verifier.issue_native_prediction_receipt(
                episode_id=request["episode_id"],
                prediction_event_id=request["prediction_event_id"],
                candidate_id=request["candidate_id"],
                candidate_version=request["candidate_version"],
                candidate_canonical_expression=request["candidate_canonical_expression"],
                scope=request["scope"],
                learner_track=request["learner_track"],
            )
            if not isinstance(receipt, dict):
                raise E09AuthorityIPCError("native receipt verifier returned a malformed receipt")
            return {"receipt": receipt}

        credential = self._credential_by_uid.get(peer.uid)
        if credential is None:
            raise E09AuthorityIPCError("kernel peer UID has no server-side workload credential")

        if operation == "put_observation_input":
            return self._authority.put_observation_input(
                credential,
                episode_id=request["episode_id"],
                scope=request["scope"],
                learner_track=request["learner_track"],
                feature_schema_version=request["feature_schema_version"],
                payload=request["payload"],
            )
        if operation == "append_observation":
            return _receipt_payload(self._authority.append_observation(
                credential,
                episode_id=request["episode_id"],
                event_id=request["event_id"],
                idempotency_key=request["idempotency_key"],
                payload=request["payload"],
            ))
        if operation == "append_prediction_commit":
            return _receipt_payload(self._authority.append_prediction_commit(
                credential,
                episode_id=request["episode_id"],
                event_id=request["event_id"],
                idempotency_key=request["idempotency_key"],
                payload=request["payload"],
                causation_refs=request["causation_refs"],
            ))
        if operation == "append_evidence_reveal":
            return _receipt_payload(self._authority.append_evidence_reveal(
                credential,
                episode_id=request["episode_id"],
                event_id=request["event_id"],
                idempotency_key=request["idempotency_key"],
                payload=request["payload"],
                causation_refs=request["causation_refs"],
            ))
        evidence = self._reader.read_reveal(
            credential,
            episode_id=request["episode_id"],
            evidence_ref=request["evidence_ref"],
            scope=request["scope"],
            learner_track=request["learner_track"],
        )
        return _evidence_payload(evidence)

    @property
    def errors(self) -> tuple[str, ...]:
        return self._transport.errors

    def start(self) -> "E09AuthorityAccessServer":
        self._transport.start()
        return self

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "E09AuthorityAccessServer":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


@dataclass(frozen=True)
class E09RemoteEventReceipt:
    episode_id: str
    event_id: str
    sequence_no: int
    payload_digest: str
    replayed: bool = False


class E09AuthorityIPCClient:
    """Client for the narrow E09 Authority IPC protocol."""

    def __init__(self, socket_path: str | Path, *, timeout: float = 5.0) -> None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)

    def _request(self, operation: str, **fields: Any) -> dict[str, Any]:
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "operation": operation,
            **fields,
        }
        try:
            raw = json.dumps(
                request, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise E09AuthorityIPCError("request is not finite JSON data") from exc
        if len(raw) > MAX_FRAME_BYTES:
            raise E09AuthorityIPCError("request exceeds the E09 Authority IPC frame limit")

        response = bytearray()
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(self.timeout)
                client.connect(self.socket_path)
                client.sendall(raw)
                while b"\n" not in response:
                    chunk = client.recv(min(65536, MAX_FRAME_BYTES + 1 - len(response)))
                    if not chunk:
                        raise E09AuthorityIPCError("Authority IPC closed before a response frame")
                    response.extend(chunk)
                    if len(response) > MAX_FRAME_BYTES:
                        raise E09AuthorityIPCError("Authority IPC response exceeds frame limit")
        except OSError as exc:
            raise E09AuthorityIPCError("E09 Authority IPC request failed") from exc

        line, trailing = bytes(response).split(b"\n", 1)
        if trailing:
            raise E09AuthorityIPCError("Authority IPC returned more than one response frame")
        try:
            envelope = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise E09AuthorityIPCError("Authority IPC returned invalid JSON") from exc
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            raise E09AuthorityIPCError("E09 Authority request was rejected")
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise E09AuthorityIPCError("E09 Authority response result is malformed")
        return result

    def health(self) -> bool:
        """Probe authenticated Authority readiness with a maximum one-second deadline."""
        probe = E09AuthorityIPCClient(
            self.socket_path, timeout=min(self.timeout, 1.0),
        )
        result = probe._request("health")
        if result != {
            "service": "e09-authority",
            "status": "ready",
            "protocol_version": PROTOCOL_VERSION,
        }:
            raise E09AuthorityIPCError("E09 Authority readiness response is invalid")
        return True

    @staticmethod
    def _receipt(result: dict[str, Any]) -> E09RemoteEventReceipt:
        try:
            return E09RemoteEventReceipt(
                episode_id=result["episode_id"],
                event_id=result["event_id"],
                sequence_no=result["sequence_no"],
                payload_digest=result["payload_digest"],
                replayed=result["replayed"],
            )
        except (KeyError, TypeError) as exc:
            raise E09AuthorityIPCError("E09 event receipt response is malformed") from exc

    def put_observation_input(
        self, *, episode_id: str, scope: str, learner_track: str,
        feature_schema_version: str, payload: dict[str, Any],
    ) -> dict[str, str]:
        result = self._request(
            "put_observation_input",
            episode_id=episode_id, scope=scope, learner_track=learner_track,
            feature_schema_version=feature_schema_version, payload=payload,
        )
        if set(result) != {"payload_ref", "feature_schema_version"}:
            raise E09AuthorityIPCError("observation input response is malformed")
        return result

    def append_observation(
        self, *, episode_id: str, event_id: str, idempotency_key: str,
        payload: dict[str, Any],
    ) -> E09RemoteEventReceipt:
        return self._receipt(self._request(
            "append_observation", episode_id=episode_id, event_id=event_id,
            idempotency_key=idempotency_key, payload=payload,
        ))

    def append_prediction_commit(
        self, *, episode_id: str, event_id: str, idempotency_key: str,
        payload: dict[str, Any], causation_refs: list[str] | tuple[str, ...],
    ) -> E09RemoteEventReceipt:
        return self._receipt(self._request(
            "append_prediction_commit", episode_id=episode_id, event_id=event_id,
            idempotency_key=idempotency_key, payload=payload,
            causation_refs=list(causation_refs),
        ))

    def append_evidence_reveal(
        self, *, episode_id: str, event_id: str, idempotency_key: str,
        payload: dict[str, Any], causation_refs: list[str] | tuple[str, ...],
    ) -> E09RemoteEventReceipt:
        return self._receipt(self._request(
            "append_evidence_reveal", episode_id=episode_id, event_id=event_id,
            idempotency_key=idempotency_key, payload=payload,
            causation_refs=list(causation_refs),
        ))

    def read_committed_execution_plan(
        self, *, episode_id: str, observation_event_id: str, prediction_event_id: str,
        scope: str, learner_track: str,
    ) -> dict[str, Any]:
        """Read only the validated execution plan after its exact E09 commit."""
        result = self._request(
            "read_committed_execution_plan",
            episode_id=episode_id,
            observation_event_id=observation_event_id,
            prediction_event_id=prediction_event_id,
            scope=scope,
            learner_track=learner_track,
        )
        if set(result) != {"plan", "plan_digest", "input_digest", "prediction_event_id"}:
            raise E09AuthorityIPCError("committed execution plan response has an invalid schema")
        for field in ("plan_digest", "input_digest"):
            value = result.get(field)
            if (
                not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise E09AuthorityIPCError("committed execution plan response has an invalid digest")
        if (
            not isinstance(result.get("plan"), dict)
            or result.get("prediction_event_id") != prediction_event_id
        ):
            raise E09AuthorityIPCError("committed execution plan response is malformed or mismatched")
        try:
            plan_json = json.dumps(
                result["plan"], ensure_ascii=False, sort_keys=True,
                separators=(",", ":"), allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise E09AuthorityIPCError("committed execution plan is not finite JSON data") from exc
        if hashlib.sha256(plan_json).hexdigest() != result["plan_digest"]:
            raise E09AuthorityIPCError("committed execution plan digest verification failed")
        return result

    def issue_native_prediction_receipt(
        self, *, episode_id: str, prediction_event_id: str, candidate_id: str,
        candidate_version: int, candidate_canonical_expression: str,
        scope: str, learner_track: str,
    ) -> dict[str, Any]:
        result = self._request(
            "issue_native_prediction_receipt",
            episode_id=episode_id,
            prediction_event_id=prediction_event_id,
            candidate_id=candidate_id,
            candidate_version=candidate_version,
            candidate_canonical_expression=candidate_canonical_expression,
            scope=scope,
            learner_track=learner_track,
        )
        receipt = result.get("receipt")
        if not isinstance(receipt, dict):
            raise E09AuthorityIPCError("native prediction receipt response is malformed")
        return receipt

    def resolve_reveal(
        self, *, episode_id: str, evidence_ref: str, scope: str, learner_track: str,
    ) -> Evidence:
        result = self._request(
            "resolve_reveal", episode_id=episode_id, evidence_ref=evidence_ref,
            scope=scope, learner_track=learner_track,
        )
        try:
            return Evidence(
                evidence_id=result["evidence_id"],
                episode_id=result["episode_id"],
                world_family=result["world_family"],
                split_role=SplitRole(result["split_role"]),
                observation_id=result["observation_id"],
                outcome=result["outcome"],
                model_version=result["model_version"],
                measurement_cost=result["measurement_cost"],
                prediction_commit_step=result["prediction_commit_step"],
                label_visibility_step=result["label_visibility_step"],
                provenance=result["provenance"],
                domain_id=result["domain_id"],
                domain_registry_id=result["domain_registry_id"],
                domain_registry_version=result["domain_registry_version"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise E09AuthorityIPCError("E09 evidence response is malformed") from exc
