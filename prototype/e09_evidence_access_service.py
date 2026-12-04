"""Role-scoped E09 reveal access over authenticated local IPC.

Host this service in a dedicated OS process/account. Keep the E09 SQLite
state directory private (0700) to that account; expose only the UDS endpoint.
The transport binds requests to kernel peer UIDs, never request-supplied roles.
"""
from __future__ import annotations

import json
import socket
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from prototype.e09_authority_services import (
    E09AuthenticatedWorkload,
    E09AuthenticationError,
    E09AuthorizationError,
    E09LearnerBindingResolver,
    E09WorkloadAuthenticator,
)
from prototype.e09_domain_registry import E09DomainRegistry
from prototype.e09_e12a6_evidence_bridge import resolve_e09_reveal
from prototype.e12a6_lifecycle_contract import Evidence, SplitRole
from prototype.e12a6_unix_socket import E12A6PeerCredentials, E12A6UnixSocketServer
from prototype.shared_evidence_protocol import SQLiteEvidenceStore


class E09EvidenceAccessError(PermissionError):
    """A caller is unauthenticated, unauthorized, or cannot access this reveal."""


class E09EvidenceReadService:
    """Return only redacted E12-A6 evidence DTOs under split-aware role policy."""

    def __init__(
        self,
        store: SQLiteEvidenceStore,
        *,
        authenticator: E09WorkloadAuthenticator,
        domain_registry: E09DomainRegistry,
        learner_binding_resolver: E09LearnerBindingResolver | None = None,
    ) -> None:
        if not isinstance(store, SQLiteEvidenceStore):
            raise TypeError("store must be SQLiteEvidenceStore")
        if not callable(getattr(authenticator, "authenticate", None)):
            raise TypeError("authenticator must implement authenticate")
        if not callable(getattr(domain_registry, "resolve", None)):
            raise TypeError("domain_registry must implement resolve")
        if learner_binding_resolver is not None and not callable(
            getattr(learner_binding_resolver, "resolve", None)
        ):
            raise TypeError("learner_binding_resolver must implement resolve")
        self._store = store
        self._authenticator = authenticator
        self._domain_registry = domain_registry
        self._learner_binding_resolver = learner_binding_resolver

    @property
    def database_path(self) -> Path:
        """The exact SQLite path opened by this reader."""
        return Path(self._store.path)

    def read_reveal(
        self,
        credential: object,
        *,
        episode_id: str,
        evidence_ref: str,
        scope: str,
        learner_track: str,
    ) -> Evidence:
        for name, value in (
            ("episode_id", episode_id), ("evidence_ref", evidence_ref),
            ("scope", scope), ("learner_track", learner_track),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09EvidenceAccessError(f"{name} must be non-empty text")
        try:
            principal = self._authenticator.authenticate(credential)
        except Exception as exc:
            raise E09AuthenticationError("E09 evidence workload authentication failed") from exc
        if not isinstance(principal, E09AuthenticatedWorkload):
            raise E09AuthenticationError("E09 authenticator returned an invalid principal")
        if scope not in principal.scopes:
            raise E09AuthorizationError("workload is not authorized for the requested scope")

        access_roles = principal.roles.intersection({"learner", "selector", "evaluator"})
        if len(access_roles) != 1:
            raise E09AuthorizationError("workload must have exactly one evidence-read role")
        role = next(iter(access_roles))
        if role == "learner":
            if self._learner_binding_resolver is None:
                raise E09AuthorizationError("trusted learner assignment resolver is not configured")
            assigned = self._learner_binding_resolver.resolve(
                episode_id=episode_id, scope=scope, learner_track=learner_track,
            )
            if not isinstance(assigned, str) or principal.workload_id != assigned:
                raise E09AuthorizationError("learner workload is not assigned to this episode track")

        try:
            evidence = resolve_e09_reveal(
                self._store,
                episode_id=episode_id,
                evidence_ref=evidence_ref,
                scope=scope,
                learner_track=learner_track,
                domain_registry=self._domain_registry,
            )
        except Exception as exc:
            raise E09EvidenceAccessError("E09 reveal could not be resolved") from exc

        allowed = {
            "learner": {SplitRole.TRAIN},
            "selector": {SplitRole.TRAIN, SplitRole.GATE_DEV},
            "evaluator": set(SplitRole),
        }[role]
        if evidence.split_role not in allowed:
            raise E09AuthorizationError("evidence split is not visible to this workload role")
        return evidence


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


class E09EvidenceAccessServer:
    """Bind kernel peer UIDs to server-owned credentials and a split-aware reader."""

    _REQUEST_KEYS = frozenset({
        "operation", "episode_id", "evidence_ref", "scope", "learner_track",
    })

    def __init__(
        self,
        reader: E09EvidenceReadService,
        socket_path: str | Path,
        *,
        allowed_uids: set[int] | frozenset[int],
        credential_by_uid: Mapping[int, object],
        parent_mode: int = 0o700,
        socket_mode: int = 0o600,
        socket_gid: int | None = None,
    ) -> None:
        if not isinstance(reader, E09EvidenceReadService):
            raise TypeError("reader must be E09EvidenceReadService")
        if not isinstance(credential_by_uid, Mapping):
            raise TypeError("credential_by_uid must be a mapping")
        if any(type(uid) is not int or uid < 0 for uid in credential_by_uid):
            raise ValueError("credential_by_uid keys must be non-negative UIDs")
        if set(credential_by_uid) - set(allowed_uids):
            raise ValueError("credential mapping contains a UID outside the allowlist")
        self._reader = reader
        self._credential_by_uid = dict(credential_by_uid)
        self._transport = E12A6UnixSocketServer(
            socket_path,
            self._dispatch,
            allowed_uids=allowed_uids,
            parent_mode=parent_mode,
            socket_mode=socket_mode,
            socket_gid=socket_gid,
        )

    def _dispatch(
        self, peer: E12A6PeerCredentials, request: dict[str, Any],
    ) -> dict[str, Any]:
        if set(request) != self._REQUEST_KEYS:
            raise E09EvidenceAccessError("request must use the exact evidence-read schema")
        if request.get("operation") != "resolve_reveal":
            raise E09EvidenceAccessError("unsupported E09 evidence operation")
        credential = self._credential_by_uid.get(peer.uid)
        if credential is None:
            raise E09AuthorizationError("kernel peer UID has no E09 workload binding")
        evidence = self._reader.read_reveal(
            credential,
            episode_id=request["episode_id"],
            evidence_ref=request["evidence_ref"],
            scope=request["scope"],
            learner_track=request["learner_track"],
        )
        return _evidence_payload(evidence)

    def start(self) -> "E09EvidenceAccessServer":
        self._transport.start()
        return self

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> "E09EvidenceAccessServer":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


class E09EvidenceAccessRuntime:
    """Fail-closed lifecycle wrapper for a private E09 store and UID-authenticated UDS.

    Construct inside the dedicated Authority service process that owns the
    E09 database. The database directory must be service-owned mode 0700;
    the runtime hardens the database and existing SQLite sidecars to 0600
    before exposing the IPC endpoint. The caller must keep this process alive
    and close the runtime before closing the underlying SQLiteEvidenceStore.
    """

    def __init__(
        self,
        database_path: str | Path,
        reader: E09EvidenceReadService,
        socket_path: str | Path,
        *,
        allowed_uids: set[int] | frozenset[int],
        credential_by_uid: Mapping[int, object],
        parent_mode: int = 0o700,
        socket_mode: int = 0o600,
        socket_gid: int | None = None,
    ) -> None:
        if not isinstance(reader, E09EvidenceReadService):
            raise TypeError("reader must be E09EvidenceReadService")
        self.database_path = Path(database_path)
        reader_path = reader.database_path
        try:
            if (
                reader_path.is_symlink()
                or self.database_path.is_symlink()
                or reader_path.resolve(strict=True) != self.database_path.resolve(strict=True)
            ):
                raise E09EvidenceAccessError(
                    "runtime database path must identify the exact file opened by the reader"
                )
        except OSError as exc:
            raise E09EvidenceAccessError("runtime database path is unavailable") from exc
        self._server = E09EvidenceAccessServer(
            reader,
            socket_path,
            allowed_uids=allowed_uids,
            credential_by_uid=credential_by_uid,
            parent_mode=parent_mode,
            socket_mode=socket_mode,
            socket_gid=socket_gid,
        )

    def _secure_database_files(self) -> None:
        path = self.database_path
        try:
            parent_stat = path.parent.lstat()
            database_stat = path.lstat()
        except OSError as exc:
            raise E09EvidenceAccessError("private E09 database path is unavailable") from exc
        parent_absolute = Path(os.path.abspath(path.parent))
        try:
            parent_real = path.parent.resolve(strict=True)
        except OSError as exc:
            raise E09EvidenceAccessError("E09 database directory cannot be canonicalized") from exc
        if (
            parent_real != parent_absolute
            or not stat.S_ISDIR(parent_stat.st_mode)
            or stat.S_ISLNK(parent_stat.st_mode)
            or parent_stat.st_uid != os.geteuid()
            or stat.S_IMODE(parent_stat.st_mode) != 0o700
        ):
            raise E09EvidenceAccessError(
                "E09 database directory must be a real service-owned directory with mode 0700"
            )
        if (
            not stat.S_ISREG(database_stat.st_mode)
            or database_stat.st_uid != os.geteuid()
        ):
            raise E09EvidenceAccessError(
                "E09 database must be a regular file owned by the Authority service account"
            )
        for candidate in (
            path,
            path.with_name(path.name + "-wal"),
            path.with_name(path.name + "-shm"),
        ):
            try:
                current = candidate.lstat()
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise E09EvidenceAccessError("E09 SQLite file permissions cannot be verified") from exc
            if not stat.S_ISREG(current.st_mode) or current.st_uid != os.geteuid():
                raise E09EvidenceAccessError(
                    "E09 SQLite database and sidecars must be regular service-owned files"
                )
            try:
                os.chmod(candidate, 0o600, follow_symlinks=False)
            except OSError as exc:
                raise E09EvidenceAccessError(
                    "E09 SQLite database and sidecars must be restricted to mode 0600"
                ) from exc
            verified = candidate.lstat()
            if stat.S_IMODE(verified.st_mode) != 0o600:
                raise E09EvidenceAccessError("E09 SQLite file mode could not be restricted to 0600")

    def start(self) -> "E09EvidenceAccessRuntime":
        self._secure_database_files()
        self._server.start()
        return self

    def close(self) -> None:
        self._server.close()

    def __enter__(self) -> "E09EvidenceAccessRuntime":
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def request_e09_evidence(
    socket_path: str | Path,
    *,
    episode_id: str,
    evidence_ref: str,
    scope: str,
    learner_track: str,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Request one redacted reveal DTO; the caller cannot claim its own role."""
    request = {
        "operation": "resolve_reveal",
        "episode_id": episode_id,
        "evidence_ref": evidence_ref,
        "scope": scope,
        "learner_track": learner_track,
    }
    try:
        raw = json.dumps(
            request, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as exc:
        raise E09EvidenceAccessError("request is not finite JSON data") from exc
    if len(raw) > 1_048_576:
        raise E09EvidenceAccessError("request exceeds the E09 IPC frame limit")
    response = bytearray()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        try:
            client.connect(str(socket_path))
            client.sendall(raw)
            while b"\n" not in response:
                chunk = client.recv(min(65536, 1_048_577 - len(response)))
                if not chunk:
                    raise E09EvidenceAccessError("E09 IPC closed before a response frame")
                response.extend(chunk)
                if len(response) > 1_048_576:
                    raise E09EvidenceAccessError("E09 IPC response exceeds frame limit")
        except OSError as exc:
            raise E09EvidenceAccessError("E09 IPC request failed") from exc
    line, trailing = bytes(response).split(b"\n", 1)
    if trailing:
        raise E09EvidenceAccessError("E09 IPC returned more than one response frame")
    try:
        envelope = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise E09EvidenceAccessError("E09 IPC returned invalid JSON") from exc
    if not isinstance(envelope, dict) or envelope.get("ok") is not True:
        raise E09EvidenceAccessError("E09 evidence request was rejected")
    result = envelope.get("result")
    if not isinstance(result, dict):
        raise E09EvidenceAccessError("E09 IPC response result is malformed")
    return result
