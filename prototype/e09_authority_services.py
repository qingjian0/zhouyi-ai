"""Service-facing E09 authority and verifier contracts.

These classes are policy adapters around the SQLite reference store. They are
not an OS/process security boundary: production must host them in separate
services and expose only authenticated IPC, with database files inaccessible
to learner processes.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Protocol

from prototype.e09_e12a6_evidence_bridge import resolve_branch_merge_authorization, resolve_e09_reveal
from prototype.shared_evidence_protocol import (
    DOMAIN_BOUND_PROTOCOL_VERSION,
    STRICT_PROTOCOL_VERSION,
    EventReceipt,
    SQLiteEvidenceStore,
    canonical_json,
    digest_payload,
)
from prototype.observation_contract import record_digest
from prototype.e09_domain_registry import (
    E09DomainBinding, E09DomainRegistry, E09DomainRegistryError,
)


MAX_E09_OBSERVATION_INPUT_BYTES = 1_048_576


class E09ServiceError(PermissionError):
    """An E09 service request lacks an authenticated identity or permission."""


class E09AuthenticationError(E09ServiceError):
    """The configured workload authenticator rejected a credential."""


class E09AuthorizationError(E09ServiceError):
    """An authenticated workload is not permitted to perform the operation."""


@dataclass(frozen=True)
class E09AuthenticatedWorkload:
    """Identity claims emitted only by the configured transport authenticator."""

    workload_id: str
    issuer_id: str
    roles: frozenset[str]
    scopes: frozenset[str]
    identity_provider: str
    authentication_method: str
    credential_fingerprint: str

    def __post_init__(self) -> None:
        for field in (
            "workload_id", "issuer_id", "identity_provider",
            "authentication_method", "credential_fingerprint",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        for field in ("roles", "scopes"):
            values = getattr(self, field)
            if not isinstance(values, (set, frozenset, tuple, list)):
                raise TypeError(f"{field} must be a collection of strings")
            if not values or any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"{field} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{field} must not contain duplicates")
            object.__setattr__(self, field, frozenset(values))


class E09WorkloadAuthenticator(Protocol):
    """Authenticate transport credentials (e.g. an mTLS peer certificate)."""

    def authenticate(self, credential: object) -> E09AuthenticatedWorkload:
        ...


class E09GrantSigner(Protocol):
    """HSM/KMS-backed issuer signer; private key material stays outside E09."""

    def sign(self, issuer_id: str, message: bytes) -> str:
        """Return a strict Base64 Ed25519 signature."""
        ...


class E09Clock(Protocol):
    """Server-owned clock. Never accept verification time from a remote caller."""

    def now(self) -> datetime:
        ...


class SystemUTCClock:
    """Default host UTC clock; production must harden its time source."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


def _identity_metadata(principal: E09AuthenticatedWorkload) -> dict[str, Any]:
    return {
        "authenticated_workload": {
            "workload_id": principal.workload_id,
            "issuer_id": principal.issuer_id,
            "identity_provider": principal.identity_provider,
            "authentication_method": principal.authentication_method,
            "credential_fingerprint": principal.credential_fingerprint,
        }
    }


class E09LearnerBindingResolver(Protocol):
    """Resolve an assigned learner workload from trusted episode/scope/track policy."""

    def resolve(self, *, episode_id: str, scope: str, learner_track: str) -> str | None:
        ...


class StaticE09LearnerBindingResolver:
    """Immutable deployment/test binding table; request data never creates assignments."""

    def __init__(self, assignments: dict[tuple[str, str, str], str]) -> None:
        if not isinstance(assignments, dict):
            raise TypeError("assignments must be a dictionary")
        normalized: dict[tuple[str, str, str], str] = {}
        for key, workload_id in assignments.items():
            if (not isinstance(key, tuple) or len(key) != 3
                    or any(not isinstance(part, str) or not part.strip() for part in key)):
                raise ValueError("assignment keys must be (episode_id, scope, learner_track)")
            if not isinstance(workload_id, str) or not workload_id.strip():
                raise ValueError("assigned workload IDs must be non-empty strings")
            normalized[key] = workload_id
        self._assignments = normalized

    def resolve(self, *, episode_id: str, scope: str, learner_track: str) -> str | None:
        return self._assignments.get((episode_id, scope, learner_track))


class E09AuthorityService:
    """Narrow write facade deriving event roles from authenticated workload identity.

    It deliberately has no generic append method and never accepts actor_role
    from a request. This protects callers that use the facade correctly, but
    direct access to the underlying store remains possible in this process.
    """

    def __init__(
        self,
        store: SQLiteEvidenceStore,
        *,
        authenticator: E09WorkloadAuthenticator,
        signer: E09GrantSigner,
        clock: E09Clock | None = None,
        max_grant_ttl: timedelta = timedelta(minutes=5),
        domain_registry: E09DomainRegistry | None = None,
        learner_binding_resolver: E09LearnerBindingResolver | None = None,
    ) -> None:
        if not isinstance(store, SQLiteEvidenceStore):
            raise TypeError("store must be SQLiteEvidenceStore")
        if not callable(getattr(authenticator, "authenticate", None)):
            raise TypeError("authenticator must implement authenticate")
        if not callable(getattr(signer, "sign", None)):
            raise TypeError("signer must implement sign")
        if not isinstance(max_grant_ttl, timedelta) or max_grant_ttl <= timedelta(0):
            raise ValueError("max_grant_ttl must be a positive timedelta")
        self._store = store
        self._authenticator = authenticator
        self._signer = signer
        self._clock = clock or SystemUTCClock()
        self._max_grant_ttl = max_grant_ttl
        if domain_registry is not None and not callable(getattr(domain_registry, "resolve", None)):
            raise TypeError("domain_registry must implement resolve")
        self._domain_registry = domain_registry
        if learner_binding_resolver is not None and not callable(
            getattr(learner_binding_resolver, "resolve", None)
        ):
            raise TypeError("learner_binding_resolver must implement resolve")
        self._learner_binding_resolver = learner_binding_resolver

    def health_check(self) -> None:
        """Perform a bounded, read-only storage probe without exposing store details."""
        try:
            row = self._store.db.execute("SELECT 1").fetchone()
        except Exception as exc:
            raise E09AuthenticationError("E09 Authority storage is not ready") from exc
        if row is None or row[0] != 1:
            raise E09AuthenticationError("E09 Authority storage is not ready")

    def _principal(self, credential: object, *, role: str, scope: str) -> E09AuthenticatedWorkload:
        if not isinstance(scope, str) or not scope.strip():
            raise E09AuthorizationError("scope must be a non-empty string")
        try:
            principal = self._authenticator.authenticate(credential)
        except Exception as exc:
            raise E09AuthenticationError("workload authentication failed") from exc
        if not isinstance(principal, E09AuthenticatedWorkload):
            raise E09AuthenticationError("authenticator returned an invalid workload identity")
        if role not in principal.roles:
            raise E09AuthorizationError(f"workload lacks required role: {role}")
        if scope not in principal.scopes:
            raise E09AuthorizationError("workload is not authorized for the requested scope")
        return principal

    def _trusted_domain(self, scope: str) -> E09DomainBinding:
        if self._domain_registry is None:
            raise E09AuthorizationError("trusted E09 domain registry is not configured")
        try:
            binding = self._domain_registry.resolve(scope)
        except Exception as exc:
            raise E09AuthorizationError("trusted domain registration is missing or revoked") from exc
        if not isinstance(binding, E09DomainBinding) or not binding.active:
            raise E09AuthorizationError("trusted domain registry returned an invalid or revoked binding")
        return binding

    @staticmethod
    def _domain_payload(binding: E09DomainBinding) -> dict[str, str]:
        return {
            "domain_id": binding.domain_id,
            "world_family": binding.world_family,
            "domain_registry_id": binding.registry_id,
            "domain_registry_version": binding.registry_version,
        }

    def _assert_learner_assignment(
        self, principal: E09AuthenticatedWorkload, *, episode_id: str,
        scope: str, learner_track: str,
    ) -> None:
        if self._learner_binding_resolver is None:
            return
        assigned = self._learner_binding_resolver.resolve(
            episode_id=episode_id, scope=scope, learner_track=learner_track,
        )
        if not isinstance(assigned, str) or not assigned.strip() or principal.workload_id != assigned:
            raise E09AuthorizationError("learner workload is not assigned to this episode track")

    def validate_adapter_workloads(
        self,
        *,
        episode_id: str,
        scope: str,
        learner_track: str,
        observer_credential: object,
        learner_credential: object,
        evaluator_credential: object,
    ) -> None:
        """Fail fast unless the three authenticated roles are valid for this track."""
        if self._domain_registry is None:
            raise E09AuthorizationError("trusted E09 domain registry is not configured")
        if self._learner_binding_resolver is None:
            raise E09AuthorizationError("trusted learner assignment resolver is not configured")
        for name, value in (("episode_id", episode_id), ("scope", scope),
                            ("learner_track", learner_track)):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{name} must be a non-empty string")
        self._principal(observer_credential, role="observer", scope=scope)
        learner = self._principal(learner_credential, role="learner", scope=scope)
        self._principal(evaluator_credential, role="evaluator", scope=scope)
        assigned = self._learner_binding_resolver.resolve(
            episode_id=episode_id, scope=scope, learner_track=learner_track,
        )
        if not isinstance(assigned, str) or not assigned.strip() or learner.workload_id != assigned:
            raise E09AuthorizationError("learner credential is not assigned to the adapter track")

    def put_observation_input(
        self,
        credential: object,
        *,
        episode_id: str,
        scope: str,
        learner_track: str,
        feature_schema_version: str,
        payload: dict[str, Any],
    ) -> dict[str, str]:
        """Store immutable learner input under an Authority-resolved track assignment."""
        for field, value in (
            ("episode_id", episode_id), ("scope", scope),
            ("learner_track", learner_track),
            ("feature_schema_version", feature_schema_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{field} must be a non-empty string")
        self._principal(credential, role="observer", scope=scope)
        self._trusted_domain(scope)
        if not isinstance(payload, dict):
            raise E09AuthorizationError("observation input payload must be an object")
        try:
            payload_size = len(canonical_json(payload).encode("utf-8"))
        except Exception as exc:
            raise E09AuthorizationError("observation input payload must be canonical JSON data") from exc
        if payload_size > MAX_E09_OBSERVATION_INPUT_BYTES:
            raise E09AuthorizationError(
                f"observation input payload exceeds {MAX_E09_OBSERVATION_INPUT_BYTES} bytes"
            )
        if self._learner_binding_resolver is None:
            raise E09AuthorizationError("trusted learner assignment resolver is not configured")
        assigned = self._learner_binding_resolver.resolve(
            episode_id=episode_id, scope=scope, learner_track=learner_track,
        )
        if not isinstance(assigned, str) or not assigned.strip():
            raise E09AuthorizationError("no trusted learner workload is assigned to this episode/track")
        payload_ref = digest_payload(payload)
        try:
            self._store.put_payload(payload_ref, payload)
        except Exception as exc:
            raise E09AuthorizationError("Authority could not persist the immutable observation input") from exc
        return {
            "payload_ref": payload_ref,
            "feature_schema_version": feature_schema_version,
        }

    def append_observation(
        self,
        credential: object,
        *,
        episode_id: str,
        event_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        expected_sequence: int | None = None,
    ) -> EventReceipt:
        """Append a v0.4 observation with domain provenance derived by E09."""
        required = {"observation_id", "query_id", "scope", "split"}
        optional = {"learner_track", "payload_ref", "feature_schema_version"}
        if (not isinstance(payload, dict) or not required.issubset(payload)
                or not set(payload).issubset(required | optional)):
            raise E09AuthorizationError("observation request must use the exact v0.4 caller schema")
        if ("payload_ref" in payload) != ("feature_schema_version" in payload):
            raise E09AuthorizationError("payload_ref and feature_schema_version must be supplied together")
        if "payload_ref" in payload:
            payload_ref = payload["payload_ref"]
            feature_schema = payload["feature_schema_version"]
            if (not isinstance(payload_ref, str) or len(payload_ref) != 64
                    or any(char not in "0123456789abcdef" for char in payload_ref)):
                raise E09AuthorizationError("payload_ref must be a lowercase SHA-256 digest")
            if not isinstance(feature_schema, str) or not feature_schema.strip():
                raise E09AuthorizationError("feature_schema_version must be a non-empty string")
            try:
                self._store.get_payload(payload_ref)
            except Exception as exc:
                raise E09AuthorizationError(
                    "observation payload_ref must resolve to an existing digest-verified payload"
                ) from exc
        scope = payload.get("scope")
        principal = self._principal(credential, role="observer", scope=scope)
        binding = self._trusted_domain(scope)
        event_payload = {**payload, **self._domain_payload(binding)}
        if "learner_track" in payload and self._learner_binding_resolver is None:
            # Never persist a learner-track claim that downstream replay could
            # mistake for an Authority-owned workload assignment. Legacy v4/v6
            # observations without a learner_track remain readable, but are
            # deliberately unbound and cannot enter learner-scoped replay.
            raise E09AuthorizationError(
                "trusted learner assignment resolver is required for learner-track observations"
            )
        if self._learner_binding_resolver is not None:
            learner_track = payload.get("learner_track")
            if not isinstance(learner_track, str) or not learner_track.strip():
                raise E09AuthorizationError("secure learner binding requires learner_track")
            assigned = self._learner_binding_resolver.resolve(
                episode_id=episode_id, scope=scope, learner_track=learner_track,
            )
            if not isinstance(assigned, str) or not assigned.strip():
                raise E09AuthorizationError("no trusted learner workload is assigned to this episode/track")
            event_payload["learner_workload_id"] = assigned
        return self._store.append_event(
            episode_id=episode_id,
            event_id=event_id,
            event_type="observation",
            idempotency_key=idempotency_key,
            payload=event_payload,
            actor_role="observer",
            integrity_metadata=_identity_metadata(principal),
            payload_schema=(
                "observation@7" if self._learner_binding_resolver is not None and "payload_ref" in payload
                else "observation@6" if "payload_ref" in payload
                else "observation@5" if self._learner_binding_resolver is not None
                else "observation@4"
            ),
            expected_sequence=expected_sequence,
            protocol_version=DOMAIN_BOUND_PROTOCOL_VERSION,
        )

    def append_structure_version(
        self,
        credential: object,
        *,
        episode_id: str,
        event_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        causation_refs: tuple[str, ...] | list[str] = (),
        expected_sequence: int | None = None,
    ) -> EventReceipt:
        """Append a learner structure version bound to prior parents and support reveals."""
        required = {
            "structure_id", "version_id", "kind", "definition",
            "parent_version_ids", "support_evidence_ids", "learner_track", "scope",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise E09AuthorizationError("structure version request must use the exact secure schema")
        scope = payload["scope"]
        principal = self._principal(credential, role="learner", scope=scope)
        track = payload["learner_track"]
        if not isinstance(track, str) or not track.strip():
            raise E09AuthorizationError("structure learner_track must be non-empty")
        self._assert_learner_assignment(
            principal, episode_id=episode_id, scope=scope, learner_track=track,
        )
        trusted_domain = self._domain_payload(self._trusted_domain(scope))
        for field in ("structure_id", "version_id", "kind"):
            if not isinstance(payload[field], str) or not payload[field].strip():
                raise E09AuthorizationError(f"structure {field} must be non-empty")
        if not isinstance(payload["definition"], dict):
            raise E09AuthorizationError("structure definition must be an object")
        parents = payload["parent_version_ids"]
        supports = payload["support_evidence_ids"]
        if (not isinstance(parents, list) or not isinstance(supports, list)
                or any(not isinstance(v, str) or not v.strip() for v in parents + supports)
                or len(parents) != len(set(parents)) or len(supports) != len(set(supports))):
            raise E09AuthorizationError("structure parent/support references must be unique non-empty lists")
        if not isinstance(causation_refs, (tuple, list)) or any(
            not isinstance(ref, str) or not ref.strip() for ref in causation_refs
        ):
            raise E09AuthorizationError("structure causation refs must be non-empty strings")
        events = self._store.replay_episode(episode_id)
        required_causation: set[str] = set()
        for version_id in parents:
            matches = [
                event for event in events
                if event.get("event_type") == "structure_version"
                and event.get("payload", {}).get("version_id") == version_id
                and event.get("payload", {}).get("structure_id") == payload["structure_id"]
                and event.get("payload", {}).get("learner_track") == track
                and event.get("payload", {}).get("scope") == scope
                and event.get("protocol_version") == DOMAIN_BOUND_PROTOCOL_VERSION
            ]
            if len(matches) != 1:
                raise E09AuthorizationError("structure parent version is missing or ambiguous")
            if trusted_domain != {field: matches[0].get("payload", {}).get(field) for field in trusted_domain}:
                raise E09AuthorizationError("structure parent belongs to a different trusted domain version")
            required_causation.add(matches[0]["event_id"])
        for reveal_id in supports:
            matches = [
                event for event in events
                if event.get("event_type") == "evidence_reveal"
                and event.get("event_id") == reveal_id
                and event.get("payload", {}).get("learner_track") == track
                and event.get("payload", {}).get("scope") == scope
                and event.get("payload", {}).get("split") == "SUPPORT"
                and event.get("protocol_version") == DOMAIN_BOUND_PROTOCOL_VERSION
            ]
            if len(matches) != 1:
                raise E09AuthorizationError("structure support must reference a prior SUPPORT reveal")
            if trusted_domain != {field: matches[0].get("payload", {}).get(field) for field in trusted_domain}:
                raise E09AuthorizationError("structure support belongs to a different trusted domain version")
            required_causation.add(reveal_id)
        if (len(causation_refs) != len(set(causation_refs))
                or set(causation_refs) != required_causation):
            raise E09AuthorizationError("structure causation must exactly match its parent and support events")
        if not parents and supports:
            raise E09AuthorizationError("initial structure cannot cite support evidence without a parent")
        event_payload = {**payload, **trusted_domain}
        return self._store.append_event(
            episode_id=episode_id, event_id=event_id, event_type="structure_version",
            idempotency_key=idempotency_key, payload=event_payload, actor_role="learner",
            causation_refs=causation_refs, integrity_metadata=_identity_metadata(principal),
            payload_schema="structure_version@2", expected_sequence=expected_sequence,
            protocol_version=DOMAIN_BOUND_PROTOCOL_VERSION,
        )

    def append_revision(
        self,
        credential: object,
        *,
        episode_id: str,
        event_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        causation_refs: tuple[str, ...] | list[str],
        expected_sequence: int | None = None,
    ) -> EventReceipt:
        """Append a revision only when its trigger reveal and version transition are durable."""
        required = {
            "revision_id", "operation", "trigger_evidence_ids", "before_version_ids",
            "after_version_ids", "learner_track", "training_example_count",
            "candidate_evaluations", "scope",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise E09AuthorizationError("revision request must use the exact secure schema")
        scope = payload["scope"]
        principal = self._principal(credential, role="learner", scope=scope)
        track = payload["learner_track"]
        if not isinstance(track, str) or not track.strip():
            raise E09AuthorizationError("revision learner_track must be non-empty")
        self._assert_learner_assignment(
            principal, episode_id=episode_id, scope=scope, learner_track=track,
        )
        trusted_domain = self._domain_payload(self._trusted_domain(scope))
        for field in ("revision_id", "operation"):
            if not isinstance(payload[field], str) or not payload[field].strip():
                raise E09AuthorizationError(f"revision {field} must be non-empty")
        for field in ("training_example_count", "candidate_evaluations"):
            if type(payload[field]) is not int or payload[field] < 0:
                raise E09AuthorizationError(f"revision {field} must be a non-negative integer")
        triggers, before, after = (
            payload["trigger_evidence_ids"], payload["before_version_ids"], payload["after_version_ids"]
        )
        for values, field in ((triggers, "trigger_evidence_ids"), (before, "before_version_ids"),
                              (after, "after_version_ids")):
            if (not isinstance(values, list) or not values
                    or any(not isinstance(v, str) or not v.strip() for v in values)
                    or len(values) != len(set(values))):
                raise E09AuthorizationError(f"revision {field} must be a non-empty unique list")
        if len(before) != 1 or len(after) != 1:
            raise E09AuthorizationError("revision must identify exactly one before and after version")
        if not isinstance(causation_refs, (tuple, list)) or any(
            not isinstance(ref, str) or not ref.strip() for ref in causation_refs
        ):
            raise E09AuthorizationError("revision causation refs must be non-empty strings")
        events = self._store.replay_episode(episode_id)
        reveal_events = {
            event["event_id"]: event for event in events
            if event.get("event_type") == "evidence_reveal"
        }
        for reveal_id in triggers:
            reveal = reveal_events.get(reveal_id)
            if (reveal is None or reveal.get("payload", {}).get("learner_track") != track
                    or reveal.get("payload", {}).get("scope") != scope
                    or reveal.get("payload", {}).get("split") != "SUPPORT"
                    or reveal.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION):
                raise E09AuthorizationError("revision trigger must be a prior SUPPORT reveal for this track")
            if trusted_domain != {field: reveal.get("payload", {}).get(field) for field in trusted_domain}:
                raise E09AuthorizationError("revision trigger belongs to a different trusted domain version")
        structures = [
            event for event in events
            if event.get("event_type") == "structure_version"
            and event.get("payload", {}).get("learner_track") == track
            and event.get("payload", {}).get("scope") == scope
            and event.get("protocol_version") == DOMAIN_BOUND_PROTOCOL_VERSION
        ]
        before_events = [event for event in structures if event["payload"].get("version_id") == before[0]]
        after_events = [event for event in structures if event["payload"].get("version_id") == after[0]]
        if len(before_events) != 1 or len(after_events) != 1:
            raise E09AuthorizationError("revision before/after structure version is missing or ambiguous")
        before_event, after_event = before_events[0], after_events[0]
        expected_causation = {before_event["event_id"], after_event["event_id"], *triggers}
        if (len(causation_refs) != len(set(causation_refs))
                or set(causation_refs) != expected_causation):
            raise E09AuthorizationError("revision causation must exactly match trigger and both version events")
        before_payload = before_event["payload"]
        after_payload = after_event["payload"]
        if (before_payload.get("structure_id") != after_payload.get("structure_id")
                or before[0] not in after_payload.get("parent_version_ids", [])
                or not set(triggers).issubset(set(after_payload.get("support_evidence_ids", [])))):
            raise E09AuthorizationError("revision after-version does not descend from its before-version and trigger")
        for version_event in (before_event, after_event):
            if trusted_domain != {field: version_event.get("payload", {}).get(field) for field in trusted_domain}:
                raise E09AuthorizationError("revision version belongs to a different trusted domain version")
        event_payload = {**payload, **trusted_domain}
        return self._store.append_event(
            episode_id=episode_id, event_id=event_id, event_type="revision",
            idempotency_key=idempotency_key, payload=event_payload, actor_role="learner",
            causation_refs=causation_refs, integrity_metadata=_identity_metadata(principal),
            payload_schema="revision@2", expected_sequence=expected_sequence,
            protocol_version=DOMAIN_BOUND_PROTOCOL_VERSION,
        )

    def append_prediction_commit(
        self,
        credential: object,
        *,
        episode_id: str,
        event_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        causation_refs: tuple[str, ...] | list[str],
        expected_sequence: int | None = None,
    ) -> EventReceipt:
        """Append a learner commit while copying domain provenance from its observation."""
        required = {
            "prediction_id", "observation_id", "model_version", "learner_track",
            "decision_status", "query_id", "scope", "split", "input_digest",
            "interop_commit_digest",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise E09AuthorizationError("prediction commit request must use the exact v0.4 caller schema")
        principal = self._principal(credential, role="learner", scope=payload.get("scope"))
        if not isinstance(causation_refs, (tuple, list)) or not all(
            isinstance(ref, str) and ref.strip() for ref in causation_refs
        ):
            raise E09AuthorizationError("prediction commit causation refs must be non-empty strings")
        events = self._store.replay_episode(episode_id)
        matches = [
            event for event in events
            if event.get("event_type") == "observation"
            and event.get("payload", {}).get("observation_id") == payload["observation_id"]
        ]
        if len(matches) != 1:
            raise E09AuthorizationError("prediction commit requires exactly one prior E09 observation")
        observation = matches[0]
        if observation.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION:
            raise E09AuthorizationError("legacy v0.3 observations are quarantined from v0.4 commits")
        if observation.get("event_id") not in causation_refs:
            raise E09AuthorizationError("prediction commit must cite its observation event")
        observed = observation["payload"]
        input_digest = payload["input_digest"]
        if (not isinstance(input_digest, str) or len(input_digest) != 64
                or any(char not in "0123456789abcdef" for char in input_digest)
                or observed.get("payload_ref") != input_digest):
            raise E09AuthorizationError(
                "prediction input_digest must exactly match the prior Observation payload_ref"
            )
        if self._learner_binding_resolver is not None:
            assigned = self._learner_binding_resolver.resolve(
                episode_id=episode_id, scope=payload["scope"],
                learner_track=payload["learner_track"],
            )
            if (not isinstance(assigned, str) or not assigned.strip()
                    or observed.get("learner_track") != payload["learner_track"]
                    or observed.get("learner_workload_id") != assigned
                    or principal.workload_id != assigned):
                raise E09AuthorizationError("prediction workload is not assigned to this observation track")
        for field in ("query_id", "scope", "split"):
            if payload[field] != observed[field]:
                raise E09AuthorizationError(f"prediction commit {field} differs from observation")
        current_binding = self._trusted_domain(payload["scope"])
        if self._domain_payload(current_binding) != {
            field: observed[field] for field in (
                "domain_id", "world_family", "domain_registry_id", "domain_registry_version",
            )
        }:
            raise E09AuthorizationError("observation domain provenance is no longer trusted")
        event_payload = {**payload, **{field: observed[field] for field in (
            "domain_id", "world_family", "domain_registry_id", "domain_registry_version",
        )}}
        return self._store.append_event(
            episode_id=episode_id,
            event_id=event_id,
            event_type="prediction_commit",
            idempotency_key=idempotency_key,
            payload=event_payload,
            actor_role="learner",
            causation_refs=causation_refs,
            integrity_metadata=_identity_metadata(principal),
            payload_schema="prediction_commit@5",
            expected_sequence=expected_sequence,
            protocol_version=DOMAIN_BOUND_PROTOCOL_VERSION,
        )

    def read_committed_execution_plan(
        self,
        credential: object,
        *,
        episode_id: str,
        observation_event_id: str,
        prediction_event_id: str,
        scope: str,
        learner_track: str,
    ) -> dict[str, Any]:
        """Expose only a sealed, committed tool plan to the dedicated executor role.

        The caller must be an exclusively assigned tool_executor workload. The
        plan is read from the immutable observation payload vault only after a
        matching learner PredictionCommit has been durably appended.
        """
        for field, value in (
            ("episode_id", episode_id),
            ("observation_event_id", observation_event_id),
            ("prediction_event_id", prediction_event_id),
            ("scope", scope),
            ("learner_track", learner_track),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{field} must be non-empty text")
        principal = self._principal(credential, role="tool_executor", scope=scope)
        if principal.roles != frozenset({"tool_executor"}):
            raise E09AuthorizationError("tool executor workload must have exactly the tool_executor role")

        events = self._store.replay_episode(episode_id)
        observations = [
            event for event in events
            if event.get("event_id") == observation_event_id
            and event.get("event_type") == "observation"
        ]
        commits = [
            event for event in events
            if event.get("event_id") == prediction_event_id
            and event.get("event_type") == "prediction_commit"
        ]
        if len(observations) != 1 or len(commits) != 1:
            raise E09AuthorizationError("execution plan requires one exact Observation and PredictionCommit")
        observation, commit = observations[0], commits[0]
        if (
            observation.get("actor_role") != "observer"
            or commit.get("actor_role") != "learner"
            or observation.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION
            or commit.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION
            or commit.get("payload_schema") != "prediction_commit@5"
            or observation.get("sequence_no", 0) >= commit.get("sequence_no", 0)
        ):
            raise E09AuthorizationError("execution plan requires a valid ordered v0.4 event chain")
        observed = observation.get("payload", {})
        committed = commit.get("payload", {})
        if (
            observation_event_id not in commit.get("causation_refs", [])
            or committed.get("observation_id") != observed.get("observation_id")
            or committed.get("query_id") != observed.get("query_id")
            or committed.get("scope") != scope
            or observed.get("scope") != scope
            or committed.get("learner_track") != learner_track
            or observed.get("learner_track") != learner_track
            or committed.get("split") != observed.get("split")
            or committed.get("decision_status") != "PREDICT"
        ):
            raise E09AuthorizationError("PredictionCommit does not authorize this exact execution plan")
        current_domain = self._domain_payload(self._trusted_domain(scope))
        if current_domain != {
            field: observed.get(field) for field in current_domain
        } or current_domain != {
            field: committed.get(field) for field in current_domain
        }:
            raise E09AuthorizationError("execution plan domain provenance is no longer trusted")

        payload_ref = observed.get("payload_ref")
        input_digest = committed.get("input_digest")
        if (
            not isinstance(payload_ref, str)
            or len(payload_ref) != 64
            or any(char not in "0123456789abcdef" for char in payload_ref)
            or input_digest != payload_ref
            or not isinstance(observed.get("feature_schema_version"), str)
            or not observed["feature_schema_version"].strip()
        ):
            raise E09AuthorizationError("execution plan is not bound to an immutable input payload")
        try:
            input_payload = self._store.get_payload(payload_ref)
        except Exception as exc:
            raise E09AuthorizationError("committed execution input is unavailable or corrupt") from exc
        if not isinstance(input_payload, dict):
            raise E09AuthorizationError("committed execution input must be an object")
        plan = input_payload.get("execution_plan")
        required_plan_fields = {
            "schema", "plan_id", "tool_id", "arguments", "expected_output_schema", "budget",
        }
        if not isinstance(plan, dict) or set(plan) != required_plan_fields:
            raise E09AuthorizationError("committed input does not contain an exact execution plan")
        if plan.get("schema") != "cpg-ei-execution-plan@1":
            raise E09AuthorizationError("unsupported CPG-EI execution plan version")
        for field in ("plan_id", "tool_id"):
            value = plan.get(field)
            if (
                not isinstance(value, str) or not value or len(value) > 128
                or not value.isascii()
                or any(not (char.isalnum() or char in "._-:") for char in value)
            ):
                raise E09AuthorizationError(f"execution plan {field} is invalid")
        if not plan["plan_id"][0].isalnum() or not plan["tool_id"][0].isalpha():
            raise E09AuthorizationError("execution plan IDs must begin with safe identifier characters")
        if not isinstance(plan.get("arguments"), dict) or not isinstance(
            plan.get("expected_output_schema"), dict
        ):
            raise E09AuthorizationError("execution plan arguments and output schema must be objects")
        budget = plan.get("budget")
        if not isinstance(budget, dict) or set(budget) != {
            "max_output_bytes", "timeout_ms", "max_calls",
        }:
            raise E09AuthorizationError("execution plan budget must use the exact bounded schema")
        for field, maximum in (
            ("max_output_bytes", 1_048_576),
            ("timeout_ms", 60_000),
            ("max_calls", 1),
        ):
            value = budget.get(field)
            if type(value) is not int or not 1 <= value <= maximum:
                raise E09AuthorizationError(f"execution plan budget {field} is outside policy bounds")
        try:
            canonical_json(plan)
        except Exception as exc:
            raise E09AuthorizationError("execution plan must be finite canonical JSON data") from exc
        return {
            "plan": plan,
            "plan_digest": digest_payload(plan),
            "input_digest": input_digest,
            "prediction_event_id": prediction_event_id,
        }

    def append_evidence_reveal(
        self,
        credential: object,
        *,
        episode_id: str,
        event_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
        causation_refs: tuple[str, ...] | list[str],
        expected_sequence: int | None = None,
    ) -> EventReceipt:
        """Append a reveal; v0.4 domain provenance is copied from trusted observation."""
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary")
        scope = payload.get("scope")
        principal = self._principal(credential, role="evaluator", scope=scope)
        if self._domain_registry is None:
            # Compatibility path for quarantined v0.3 episodes only.
            return self._store.append_event(
                episode_id=episode_id,
                event_id=event_id,
                event_type="evidence_reveal",
                idempotency_key=idempotency_key,
                payload=payload,
                actor_role="evaluator",
                causation_refs=causation_refs,
                integrity_metadata=_identity_metadata(principal),
                expected_sequence=expected_sequence,
                protocol_version=STRICT_PROTOCOL_VERSION,
            )

        required = {
            "prediction_id", "learner_track", "target_or_feedback", "query_id",
            "scope", "split", "commit_digest", "event_digest",
        }
        if set(payload) != required:
            raise E09AuthorizationError("reveal request must use the exact v0.4 caller schema")
        if not isinstance(causation_refs, (tuple, list)) or not all(
            isinstance(ref, str) and ref.strip() for ref in causation_refs
        ):
            raise E09AuthorizationError("reveal causation refs must be non-empty strings")
        events = self._store.replay_episode(episode_id)
        commits = [
            event for event in events
            if event.get("event_type") == "prediction_commit"
            and event.get("payload", {}).get("prediction_id") == payload["prediction_id"]
            and event.get("payload", {}).get("learner_track") == payload["learner_track"]
        ]
        if len(commits) != 1:
            raise E09AuthorizationError("reveal requires exactly one prior prediction commit")
        commit = commits[0]
        if commit.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION:
            raise E09AuthorizationError("legacy v0.3 predictions are quarantined from v0.4 reveals")
        if commit.get("event_id") not in causation_refs:
            raise E09AuthorizationError("reveal must cite its prediction commit event")
        committed = commit["payload"]
        for field in ("query_id", "scope", "split"):
            if payload[field] != committed[field]:
                raise E09AuthorizationError(f"reveal {field} differs from prediction commit")
        current_binding = self._trusted_domain(scope)
        trusted = self._domain_payload(current_binding)
        if trusted != {field: committed[field] for field in trusted}:
            raise E09AuthorizationError("prediction domain provenance is no longer trusted")
        event_payload = {**payload, **trusted}
        return self._store.append_event(
            episode_id=episode_id,
            event_id=event_id,
            event_type="evidence_reveal",
            idempotency_key=idempotency_key,
            payload=event_payload,
            actor_role="evaluator",
            causation_refs=causation_refs,
            integrity_metadata=_identity_metadata(principal),
            payload_schema="evidence_reveal@4",
            expected_sequence=expected_sequence,
            protocol_version=DOMAIN_BOUND_PROTOCOL_VERSION,
        )

    def issue_branch_merge_authorization(
        self,
        credential: object,
        *,
        episode_id: str,
        scope: str,
        parent_state_ref: str,
        branch_ids: tuple[str, ...] | list[str],
        evidence_refs: tuple[str, ...] | list[str],
        ttl: timedelta = timedelta(minutes=2),
        authorization_id: str | None = None,
    ) -> EventReceipt:
        """Authenticate an authorizer, sign the exact next-sequence v2 envelope, append by CAS."""
        principal = self._principal(credential, role="authorizer", scope=scope)
        for name, value in (
            ("episode_id", episode_id), ("parent_state_ref", parent_state_ref),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{name} must be a non-empty string")
        for name, values in (("branch_ids", branch_ids), ("evidence_refs", evidence_refs)):
            if not isinstance(values, (tuple, list)) or not values:
                raise E09AuthorizationError(f"{name} must be a non-empty sequence")
            if any(not isinstance(item, str) or not item.strip() for item in values):
                raise E09AuthorizationError(f"{name} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise E09AuthorizationError(f"{name} must be unique")

        if not isinstance(ttl, timedelta) or ttl <= timedelta(0) or ttl > self._max_grant_ttl:
            raise E09AuthorizationError("grant TTL is outside authority policy")
        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E09AuthenticationError("authority clock must return a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        issued_at = current.isoformat()
        expires_at = (current + ttl).isoformat()
        if authorization_id is None:
            auth_id = "e09-authz-" + secrets.token_hex(16)
        elif isinstance(authorization_id, str) and authorization_id.strip():
            auth_id = authorization_id
        else:
            raise E09AuthorizationError("authorization_id must be a non-empty string")

        prior_events = self._store.replay_episode(episode_id)
        sequence = (prior_events[-1]["sequence_no"] if prior_events else 0) + 1
        event_metadata = _identity_metadata(principal)
        payload = {
            "authorization_id": auth_id,
            "issuer_id": principal.issuer_id,
            "scope": scope,
            "parent_state_ref": parent_state_ref,
            "branch_ids": sorted(branch_ids),
            "evidence_refs": list(evidence_refs),
            "issued_at": issued_at,
            "expires_at": expires_at,
            "signature_algorithm": "Ed25519",
            "signature_version": "E09-AUTHZ-SIG-V2",
            "audience": "e12a6-lifecycle",
            "authorization_sequence": sequence,
        }
        signing_event = {
            "episode_id": episode_id,
            "event_id": auth_id,
            "event_type": "branch_merge_authorization",
            "protocol_version": STRICT_PROTOCOL_VERSION,
            "payload_schema": "branch_merge_authorization@2",
            "actor_role": "authorizer",
            "causation_refs": list(evidence_refs),
            "integrity_metadata": event_metadata,
            "payload": payload,
        }
        from prototype.e09_e12a6_evidence_bridge import branch_merge_authorization_signing_bytes

        signature = self._signer.sign(
            principal.issuer_id, branch_merge_authorization_signing_bytes(signing_event)
        )
        if not isinstance(signature, str) or not signature.strip():
            raise E09AuthenticationError("configured issuer signer returned an invalid signature")
        payload["signature"] = signature
        return self._store.append_event(
            episode_id=episode_id,
            event_id=auth_id,
            event_type="branch_merge_authorization",
            idempotency_key=auth_id,
            payload=payload,
            actor_role="authorizer",
            causation_refs=evidence_refs,
            payload_schema="branch_merge_authorization@2",
            integrity_metadata=event_metadata,
            expected_sequence=sequence - 1,
            protocol_version=STRICT_PROTOCOL_VERSION,
        )


class E09VerifierService:
    """Verifier facade using server-owned time and a pinned issuer trust bundle."""

    def __init__(
        self,
        store: SQLiteEvidenceStore,
        *,
        signature_verifier: Callable[[str, str, bytes, str], bool],
        verifier_id: str,
        clock: E09Clock | None = None,
        receipt_signer: E09GrantSigner | None = None,
        receipt_ttl: timedelta = timedelta(minutes=1),
        domain_registry: E09DomainRegistry | None = None,
        candidate_store: Any | None = None,
    ) -> None:
        if not isinstance(store, SQLiteEvidenceStore):
            raise TypeError("store must be SQLiteEvidenceStore")
        if not callable(signature_verifier):
            raise TypeError("signature_verifier must be callable")
        if not isinstance(verifier_id, str) or not verifier_id.strip():
            raise ValueError("verifier_id must be a non-empty string")
        self._store = store
        self._signature_verifier = signature_verifier
        self.verifier_id = verifier_id
        if receipt_signer is not None and not callable(getattr(receipt_signer, "sign", None)):
            raise TypeError("receipt_signer must implement sign")
        if not isinstance(receipt_ttl, timedelta) or receipt_ttl <= timedelta(0):
            raise ValueError("receipt_ttl must be a positive timedelta")
        self._clock = clock or SystemUTCClock()
        self._receipt_signer = receipt_signer
        self._receipt_ttl = receipt_ttl
        if domain_registry is not None and not callable(getattr(domain_registry, "resolve", None)):
            raise TypeError("domain_registry must implement resolve")
        self._domain_registry = domain_registry
        if candidate_store is not None and not callable(getattr(candidate_store, "get_candidate", None)):
            raise TypeError("candidate_store must implement get_candidate")
        self._candidate_store = candidate_store

    def verify_branch_merge_authorization(self, **request: Any):
        """Verify with the service clock; caller-supplied now is rejected."""
        if "now" in request:
            raise E09AuthorizationError("verification time is controlled by the verifier service")
        if "world_family_by_evidence" in request:
            raise E09AuthorizationError("world-family overrides are forbidden; E09 derives domain from observations")
        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E09AuthenticationError("verifier clock must return a timezone-aware datetime")
        return resolve_branch_merge_authorization(
            self._store,
            signature_verifier=self._signature_verifier,
            verifier_id=self.verifier_id,
            now=current,
            domain_registry=self._domain_registry,
            **request,
        )

    def issue_yixiang_observation_receipt(
        self,
        *,
        episode_id: str,
        evidence_refs: tuple[str, ...] | list[str],
        scope: str,
        learner_track: str,
        candidate_record_id: str,
        candidate_record_digest: str,
    ) -> dict[str, Any]:
        """Issue a short-lived receipt binding E09 observations to one M2 snapshot.

        The caller supplies the candidate identity/digest, but never supplies
        domain metadata or observation metadata. Those values are resolved from
        the authoritative E09 event chain and trusted domain registry.
        """
        if self._receipt_signer is None:
            raise E09AuthorizationError("observation receipt signer is not configured")
        if self._domain_registry is None:
            raise E09AuthorizationError("trusted E09 domain registry is required")
        for name, value in (
            ("episode_id", episode_id), ("scope", scope),
            ("learner_track", learner_track), ("candidate_record_id", candidate_record_id),
            ("candidate_record_digest", candidate_record_digest),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{name} must be a non-empty string")
        if (len(candidate_record_digest) != 64
                or any(char not in "0123456789abcdef" for char in candidate_record_digest)):
            raise E09AuthorizationError("candidate_record_digest must be lowercase SHA-256")
        if self._candidate_store is None:
            raise E09AuthorizationError("authoritative M2 candidate store is required to issue observation receipts")
        try:
            candidate = self._candidate_store.get_candidate(candidate_record_id)
        except Exception as exc:
            raise E09AuthenticationError("authoritative M2 candidate lookup failed") from exc
        if candidate is None:
            raise E09AuthorizationError("candidate record does not exist in the authoritative M2 store")
        try:
            stored_record_id = candidate.envelope.record_id
            stored_scope = candidate.envelope.scope
            stored_digest = record_digest(candidate)
        except Exception as exc:
            raise E09AuthenticationError("authoritative M2 candidate record is malformed") from exc
        if (stored_record_id != candidate_record_id or stored_scope != scope
                or stored_digest != candidate_record_digest):
            raise E09AuthorizationError(
                "candidate ID, scope or digest does not match the authoritative M2 candidate"
            )
        if (not isinstance(evidence_refs, (tuple, list)) or not evidence_refs
                or any(not isinstance(ref, str) or not ref.strip() for ref in evidence_refs)
                or len(evidence_refs) != len(set(evidence_refs))):
            raise E09AuthorizationError("evidence_refs must be a non-empty unique reference list")

        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E09AuthenticationError("verifier clock must return a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        resolved = []
        domains = set()
        for ref in sorted(evidence_refs):
            try:
                item = resolve_e09_reveal(
                    self._store,
                    episode_id=episode_id,
                    evidence_ref=ref,
                    scope=scope,
                    learner_track=learner_track,
                    domain_registry=self._domain_registry,
                )
            except Exception as exc:
                raise E09AuthenticationError(
                    f"E09 observation reference {ref!r} failed authoritative verification"
                ) from exc
            if not item.domain_id or not item.domain_registry_id or not item.domain_registry_version:
                raise E09AuthorizationError("legacy or unbound E09 evidence cannot issue observation receipts")
            domains.add((
                item.domain_id, item.world_family,
                item.domain_registry_id, item.domain_registry_version,
            ))
            prefix = "opaque-e09-event-digest:"
            if not item.provenance.startswith(prefix):
                raise E09AuthenticationError("E09 evidence provenance digest is missing")
            event_digest = item.provenance[len(prefix):]
            if len(event_digest) != 64 or any(char not in "0123456789abcdef" for char in event_digest):
                raise E09AuthenticationError("E09 evidence provenance digest is malformed")
            resolved.append({
                "event_id": item.evidence_id,
                "event_digest": event_digest,
                "observation_id": item.observation_id,
                "episode_id": item.episode_id,
            })
        if len(domains) != 1:
            raise E09AuthorizationError("candidate observations must share one trusted domain binding")
        domain_id, world_family, registry_id, registry_version = next(iter(domains))
        from prototype.e09_observation_receipt import build_observation_receipt

        return build_observation_receipt(
            signer=self._receipt_signer,
            verifier_id=self.verifier_id,
            episode_id=episode_id,
            scope=scope,
            learner_track=learner_track,
            candidate_record_id=candidate_record_id,
            candidate_record_digest=candidate_record_digest,
            domain_id=domain_id,
            world_family=world_family,
            domain_registry_id=registry_id,
            domain_registry_version=registry_version,
            observations=resolved,
            issued_at=current,
            expires_at=current + self._receipt_ttl,
        )

    def issue_verification_receipt(self, **request: Any) -> dict[str, Any]:
        """Verify a grant and issue a signed receipt for all candidate evidence refs."""
        if self._receipt_signer is None:
            raise E09AuthorizationError("verifier receipt signer is not configured")
        if self._domain_registry is None:
            raise E09AuthorizationError("trusted E09 domain registry is required for verification receipts")
        forbidden = {"candidate_evidence_world_family_by_ref", "world_family_by_evidence"}
        if forbidden.intersection(request):
            raise E09AuthorizationError("caller-supplied world-family overrides are forbidden")
        receipt_only_fields = {"candidate_evidence_refs"}
        verification_request = {
            key: value for key, value in request.items() if key not in receipt_only_fields
        }
        permit = self.verify_branch_merge_authorization(**verification_request)
        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E09AuthenticationError("verifier clock must return a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        episode_id = request["episode_id"]
        authorization_ref = request["authorization_ref"]
        events = self._store.replay_episode(episode_id)
        matches = [event for event in events if event.get("event_id") == authorization_ref]
        if len(matches) != 1:
            raise E09AuthenticationError("verified authorization event disappeared from E09 replay")
        grant_payload = matches[0]["payload"]
        grant_expiry = datetime.fromisoformat(grant_payload["expires_at"].replace("Z", "+00:00"))
        expires_at = min(grant_expiry, current + self._receipt_ttl)
        if expires_at <= current:
            raise E09AuthorizationError("grant expires before a verifier receipt can be issued")

        candidate_refs = request.get("candidate_evidence_refs", permit.evidence_refs)
        if (not isinstance(candidate_refs, (tuple, list)) or not candidate_refs
                or any(not isinstance(ref, str) or not ref.strip() for ref in candidate_refs)
                or len(candidate_refs) != len(set(candidate_refs))):
            raise E09AuthorizationError("candidate_evidence_refs must be a non-empty unique reference list")
        all_evidence_refs = tuple(sorted(candidate_refs))
        if not set(permit.evidence_refs).issubset(set(all_evidence_refs)):
            raise E09AuthorizationError("candidate evidence refs must include all authorization evidence refs")
        evidence = []
        for ref in all_evidence_refs:
            item = resolve_e09_reveal(
                self._store,
                episode_id=episode_id,
                evidence_ref=ref,
                scope=request["scope"],
                learner_track=request["learner_track"],
                domain_registry=self._domain_registry,
            )
            evidence.append({
                "evidence_id": item.evidence_id,
                "episode_id": item.episode_id,
                "world_family": item.world_family,
                "split_role": item.split_role.value,
                "observation_id": item.observation_id,
                "outcome": item.outcome,
                "model_version": item.model_version,
                "measurement_cost": item.measurement_cost,
                "prediction_commit_step": item.prediction_commit_step,
                "label_visibility_step": item.label_visibility_step,
                "provenance": item.provenance,
                "domain_id": item.domain_id,
                "domain_registry_id": item.domain_registry_id,
                "domain_registry_version": item.domain_registry_version,
            })

        receipt = {
            "schema_version": "e09_verification_receipt@2",
            "receipt_id": secrets.token_hex(16),
            "nonce": secrets.token_urlsafe(32),
            "audience": "e12a6-lifecycle-writer",
            "verifier_id": self.verifier_id,
            "episode_id": episode_id,
            "authorization_ref": authorization_ref,
            "scope": request["scope"],
            "parent_state_ref": request["parent_state_ref"],
            "branch_ids": list(permit.branch_ids),
            "authorization_evidence_refs": list(permit.evidence_refs),
            "evidence_refs": list(all_evidence_refs),
            "issuer_id": permit.issuer_id,
            "authorization_event_digest": permit.event_digest,
            "issued_at": current.isoformat(),
            "expires_at": expires_at.isoformat(),
            "evidence": evidence,
            "signature_algorithm": "Ed25519",
            "signature": "",
        }
        from prototype.e09_verification_receipt import verification_receipt_signing_bytes

        signature = self._receipt_signer.sign(
            self.verifier_id, verification_receipt_signing_bytes(receipt)
        )
        if not isinstance(signature, str) or not signature.strip():
            raise E09AuthenticationError("verifier receipt signer returned an invalid signature")
        receipt["signature"] = signature
        return receipt


    def issue_native_prediction_receipt(
        self,
        *,
        episode_id: str,
        prediction_event_id: str,
        candidate_id: str,
        candidate_version: int,
        candidate_canonical_expression: str,
        scope: str,
        learner_track: str,
    ) -> dict[str, Any]:
        """Verify one native prediction/reveal chain and sign its E12-A6 bundle.

        Unlike issue_verification_receipt(), this operation does not consume a
        branch-merge grant and cannot mint a branch-merge authorization. All
        event identity, split, input, model, and evaluator lineage is derived
        from the immutable E09 event chain.
        """
        if self._receipt_signer is None:
            raise E09AuthorizationError("native prediction receipt signer is not configured")
        if self._domain_registry is None:
            raise E09AuthorizationError("trusted E09 domain registry is required for native receipts")
        for name, value in (
            ("episode_id", episode_id), ("prediction_event_id", prediction_event_id),
            ("candidate_id", candidate_id), ("scope", scope), ("learner_track", learner_track),
        ):
            if not isinstance(value, str) or not value.strip():
                raise E09AuthorizationError(f"{name} must be a non-empty string")
        if (isinstance(candidate_version, bool) or not isinstance(candidate_version, int)
                or candidate_version < 1):
            raise E09AuthorizationError("candidate_version must be a positive integer")
        if not isinstance(candidate_canonical_expression, str) or not candidate_canonical_expression:
            raise E09AuthorizationError("candidate canonical expression must be non-empty text")

        try:
            definition = json.loads(candidate_canonical_expression)
        except (TypeError, ValueError) as exc:
            raise E09AuthorizationError("native candidate expression is invalid JSON") from exc
        if canonical_json(definition) != candidate_canonical_expression:
            raise E09AuthorizationError("native candidate expression must be canonical JSON")
        if (not isinstance(definition, dict)
                or definition.get("schema") != "cpg-ei-native-prediction@1"
                or definition.get("semantic_status") != "HYPOTHESIS_ONLY"
                or definition.get("scope") != scope
                or not isinstance(definition.get("track_id"), str)
                or not definition.get("track_id").strip()):
            raise E09AuthorizationError("candidate is not a scoped HYPOTHESIS_ONLY native prediction")

        source_refs = definition.get("source_evidence_refs")
        reveal_ids = definition.get("reveal_event_ids")
        if (not isinstance(source_refs, list) or not source_refs
                or any(not isinstance(item, str) or not item.strip() for item in source_refs)
                or len(source_refs) != len(set(source_refs))):
            raise E09AuthorizationError("native candidate source evidence refs must be unique and non-empty")
        if (not isinstance(reveal_ids, list) or len(reveal_ids) != 1
                or any(not isinstance(item, str) or not item.strip() for item in reveal_ids)):
            raise E09AuthorizationError("native prediction must bind exactly one evaluator reveal")
        input_digest = definition.get("input_digest")
        interop_digest = definition.get("interop_commit_digest")
        for name, value in (("input_digest", input_digest), ("interop_commit_digest", interop_digest)):
            if (not isinstance(value, str) or len(value) != 64
                    or any(char not in "0123456789abcdef" for char in value)):
                raise E09AuthorizationError(f"native candidate {name} must be lowercase SHA-256")

        try:
            events = self._store.replay_episode(episode_id)
        except Exception as exc:
            raise E09AuthenticationError("native E09 event replay failed") from exc
        predictions = [event for event in events if event.get("event_id") == prediction_event_id]
        if len(predictions) != 1:
            raise E09AuthorizationError("prediction_event_id must identify exactly one E09 event")
        prediction = predictions[0]
        prediction_schema = prediction.get("payload_schema")
        if (prediction.get("event_type") != "prediction_commit"
                or prediction.get("actor_role") != "learner"
                or prediction.get("protocol_version") != DOMAIN_BOUND_PROTOCOL_VERSION
                or prediction_schema not in {"prediction_commit@4", "prediction_commit@5"}):
            raise E09AuthorizationError("native receipt requires a closed v0.4 learner prediction commit")
        prediction_payload = prediction.get("payload")
        if not isinstance(prediction_payload, dict):
            raise E09AuthorizationError("native prediction commit payload is malformed")
        expected_event_digest = digest_payload({
            "event_type": prediction.get("event_type"),
            "protocol_version": prediction.get("protocol_version"),
            "payload_schema": prediction.get("payload_schema"),
            "payload": prediction_payload,
            "actor_role": prediction.get("actor_role"),
            "causation_refs": prediction.get("causation_refs"),
            "integrity_metadata": prediction.get("integrity_metadata"),
        })
        if expected_event_digest != prediction.get("payload_digest"):
            raise E09AuthenticationError("native prediction commit envelope digest verification failed")
        if prediction_schema == "prediction_commit@5":
            committed_input_digest = prediction_payload.get("input_digest")
            observations = [
                event for event in events
                if event.get("event_type") == "observation"
                and event.get("payload", {}).get("observation_id") == prediction_payload.get("observation_id")
            ]
            if (
                len(observations) != 1
                or not isinstance(committed_input_digest, str)
                or len(committed_input_digest) != 64
                or any(char not in "0123456789abcdef" for char in committed_input_digest)
                or committed_input_digest != observations[0].get("payload", {}).get("payload_ref")
            ):
                raise E09AuthorizationError("native @5 receipt must bind the exact immutable observation input")
        if (prediction_payload.get("scope") != scope
                or prediction_payload.get("learner_track") != learner_track
                or prediction_payload.get("interop_commit_digest") != interop_digest):
            raise E09AuthorizationError("native candidate does not match committed prediction scope/track/digest")
        prediction_id = prediction_payload.get("prediction_id")
        expected_candidate_identity = (
            prediction_id.removeprefix("cpg-ei-native-")
            if isinstance(prediction_id, str) and prediction_id.startswith("cpg-ei-native-")
            else None
        )
        if (prediction_event_id != f"{episode_id}:prediction:{prediction_id}"
                or expected_candidate_identity is None
                or candidate_id != f"cpg-ei-native-prediction:{expected_candidate_identity}"
                or candidate_version != 1):
            raise E09AuthorizationError("native candidate identity/version is not derived from the committed prediction")

        observation_id = prediction_payload.get("observation_id")
        observations = [
            event for event in events
            if event.get("event_type") == "observation"
            and event.get("payload", {}).get("observation_id") == observation_id
        ]
        if len(observations) != 1:
            raise E09AuthorizationError("native prediction must bind exactly one observation")
        observation = observations[0]
        observation_payload = observation.get("payload")
        if (not isinstance(observation_payload, dict)
                or observation_payload.get("scope") != scope
                or observation_payload.get("learner_track") != learner_track
                or observation_payload.get("payload_ref") != input_digest
                or observation.get("event_id") not in prediction.get("causation_refs", [])):
            raise E09AuthorizationError("native candidate input digest is not bound to its observation")
        try:
            self._store.get_payload(input_digest)
        except Exception as exc:
            raise E09AuthenticationError("native observation payload vault verification failed") from exc

        reveal_event_id = reveal_ids[0]
        reveals = [event for event in events if event.get("event_id") == reveal_event_id]
        if len(reveals) != 1:
            raise E09AuthorizationError("native candidate must identify exactly one persisted reveal")
        reveal = reveals[0]
        reveal_payload = reveal.get("payload")
        if (reveal.get("event_type") != "evidence_reveal"
                or reveal.get("actor_role") != "evaluator"
                or not isinstance(reveal_payload, dict)
                or prediction_event_id not in reveal.get("causation_refs", [])):
            raise E09AuthorizationError("native reveal must be evaluator-authored and causally bound to prediction")
        feedback = reveal_payload.get("target_or_feedback")
        if (not isinstance(feedback, dict)
                or feedback.get("source_evidence_refs") != source_refs):
            raise E09AuthorizationError("native reveal source evidence lineage differs from candidate")
        measurement_costs = feedback.get("measurement_cost_by_evidence_ref", {})
        if (not isinstance(measurement_costs, dict)
                or set(measurement_costs) - set(source_refs)):
            raise E09AuthorizationError("native reveal measurement costs reference unknown source evidence")
        for value in measurement_costs.values():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or value < 0):
                raise E09AuthorizationError("native reveal measurement costs must be finite and non-negative")
        total_measurement_cost = math.fsum(float(value) for value in measurement_costs.values())
        if not math.isfinite(total_measurement_cost):
            raise E09AuthorizationError("native reveal total measurement cost must be finite")
        if (reveal_payload.get("prediction_id") != prediction_payload.get("prediction_id")
                or reveal_payload.get("scope") != scope
                or reveal_payload.get("learner_track") != learner_track
                or reveal_payload.get("split") != prediction_payload.get("split")
                or reveal_payload.get("commit_digest") != interop_digest
                or reveal_payload.get("event_digest") != prediction.get("payload_digest")):
            raise E09AuthorizationError("native evaluator reveal does not bind exact prediction commit")

        try:
            redacted = resolve_e09_reveal(
                self._store,
                episode_id=episode_id,
                evidence_ref=reveal_event_id,
                scope=scope,
                learner_track=learner_track,
                measurement_cost=total_measurement_cost,
                domain_registry=self._domain_registry,
            )
        except Exception as exc:
            raise E09AuthorizationError("native evaluator reveal failed E09 evidence verification") from exc
        if (redacted.model_version != prediction_payload.get("model_version")
                or redacted.split_role.value != {
                    "SUPPORT": "train", "GATE_DEV": "gate_dev",
                    "GATE_FINAL": "gate_final", "LOCKED_TEST": "locked_test",
                }.get(prediction_payload.get("split"))):
            raise E09AuthorizationError("native redacted evidence differs from prediction model/split")

        identity = prediction.get("integrity_metadata", {}).get("authenticated_workload", {})
        issuer_id = identity.get("issuer_id") if isinstance(identity, dict) else None
        if not isinstance(issuer_id, str) or not issuer_id.strip():
            raise E09AuthenticationError("native prediction commit has no authenticated issuer identity")
        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E09AuthenticationError("native verifier clock must return a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        expires_at = current + self._receipt_ttl
        candidate_digest = hashlib.sha256(candidate_canonical_expression.encode("utf-8")).hexdigest()
        # A receipt is an authorization for one immutable prediction bundle.
        # Reissuing the exact same binding must reuse its consumption identity:
        # the Writer may have committed successfully while the response/ACK was
        # lost. Different event, reveal, candidate, scope, or model bindings
        # produce a different ID and nonce.
        receipt_binding = {
            "schema_version": "e09_native_prediction_receipt@1",
            "verifier_id": self.verifier_id,
            "audience": "e12a6-native-prediction-writer",
            "episode_id": episode_id,
            "scope": scope,
            "learner_track": learner_track,
            "split": prediction_payload["split"],
            "prediction_event_id": prediction_event_id,
            "prediction_event_digest": prediction["payload_digest"],
            "reveal_event_id": reveal_event_id,
            "reveal_event_digest": reveal["payload_digest"],
            "interop_commit_digest": interop_digest,
            "source_evidence_refs": sorted(source_refs),
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
            "candidate_digest": candidate_digest,
            "input_digest": input_digest,
            "model_version": prediction_payload["model_version"],
            "issuer_id": issuer_id,
        }
        receipt_binding_digest = hashlib.sha256(
            canonical_json(receipt_binding).encode("utf-8")
        ).hexdigest()
        receipt_id = "e09-native-" + receipt_binding_digest[:32]
        nonce = "e09-native-nonce-" + receipt_binding_digest
        receipt = {
            "schema_version": "e09_native_prediction_receipt@1",
            "receipt_id": receipt_id,
            "nonce": nonce,
            "audience": "e12a6-native-prediction-writer",
            "verifier_id": self.verifier_id,
            "episode_id": episode_id,
            "scope": scope,
            "learner_track": learner_track,
            "split": prediction_payload["split"],
            "prediction_event_id": prediction_event_id,
            "prediction_event_digest": prediction["payload_digest"],
            "interop_commit_digest": interop_digest,
            "reveal_events": [{
                "event_id": reveal_event_id,
                "payload_digest": reveal["payload_digest"],
            }],
            "source_evidence_refs": sorted(source_refs),
            "candidate_id": candidate_id,
            "candidate_version": candidate_version,
            "candidate_digest": candidate_digest,
            "input_digest": input_digest,
            "model_version": prediction_payload["model_version"],
            "issuer_id": issuer_id,
            "issued_at": current.isoformat(),
            "expires_at": expires_at.isoformat(),
            "evidence": [{
                "evidence_id": redacted.evidence_id,
                "episode_id": redacted.episode_id,
                "world_family": redacted.world_family,
                "split_role": redacted.split_role.value,
                "observation_id": redacted.observation_id,
                "outcome": redacted.outcome,
                "model_version": redacted.model_version,
                "measurement_cost": redacted.measurement_cost,
                "prediction_commit_step": redacted.prediction_commit_step,
                "label_visibility_step": redacted.label_visibility_step,
                "provenance": redacted.provenance,
                "domain_id": redacted.domain_id,
                "domain_registry_id": redacted.domain_registry_id,
                "domain_registry_version": redacted.domain_registry_version,
            }],
            "signature_algorithm": "Ed25519",
            "signature": "",
        }
        from prototype.e09_native_prediction_receipt import native_prediction_receipt_signing_bytes

        signature = self._receipt_signer.sign(
            self.verifier_id, native_prediction_receipt_signing_bytes(receipt),
        )
        if not isinstance(signature, str) or not signature.strip():
            raise E09AuthenticationError("native prediction receipt signer returned an invalid signature")
        receipt["signature"] = signature
        return receipt
