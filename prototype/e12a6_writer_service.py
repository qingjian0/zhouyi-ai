"""Authenticated sole-writer facade for receipt-authorized E12-A6 CSG-GCR merges."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Protocol

from prototype.csg_branch_delta import BranchSnapshot, _issue_verified_branch_merge_authorization
from prototype.csg_gcr_e12a6_adapter import CSGGCRLifecycleProjection, adapt_typed_candidate
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.e09_authority_services import E09Clock, SystemUTCClock
from prototype.e09_verification_receipt import (
    VerifiedE09VerificationReceipt,
    verify_e09_verification_receipt,
)
from prototype.e09_native_prediction_receipt import (
    VerifiedNativePredictionReceipt,
    verify_native_prediction_receipt,
)
from prototype.e12a6_lifecycle_contract import Candidate, Evidence, SplitRole
from prototype.shared_evidence_protocol import canonical_json
from prototype.e12a6_zpcm_persistence import LifecycleBundleReceipt, PersistentLifecycleLedger
from prototype.typed_csg_gcr import TypedCandidateCoordinator, TypedCandidateProposal


class E12A6WriterError(PermissionError):
    """An E12-A6 writer request is unauthenticated or violates the write policy."""


class E12A6AuthenticationError(E12A6WriterError):
    """The configured E12-A6 workload authenticator rejected the caller."""


class E12A6AuthorizationError(E12A6WriterError):
    """The authenticated workload lacks the required E12-A6 permission."""


@dataclass(frozen=True)
class E12A6AuthenticatedWorkload:
    workload_id: str
    roles: frozenset[str]
    scopes: frozenset[str]
    identity_provider: str
    authentication_method: str
    credential_fingerprint: str

    def __post_init__(self) -> None:
        for field in (
            "workload_id", "identity_provider", "authentication_method",
            "credential_fingerprint",
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")
        fingerprint = self.credential_fingerprint
        if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
            raise ValueError("credential_fingerprint must be lowercase SHA-256")
        for field in ("roles", "scopes"):
            values = getattr(self, field)
            if not isinstance(values, (set, frozenset, tuple, list)):
                raise TypeError(f"{field} must be a collection of strings")
            if not values or any(not isinstance(item, str) or not item.strip() for item in values):
                raise ValueError(f"{field} must contain non-empty strings")
            if len(values) != len(set(values)):
                raise ValueError(f"{field} must not contain duplicates")
            object.__setattr__(self, field, frozenset(values))


class E12A6WorkloadAuthenticator(Protocol):
    """Authenticate an IPC credential and return server-derived workload claims."""

    def authenticate(self, credential: object) -> E12A6AuthenticatedWorkload:
        ...


@dataclass(frozen=True)
class E12A6WriterResult:
    projection: CSGGCRLifecycleProjection
    lifecycle_receipt: LifecycleBundleReceipt
    authorization_receipt_id: str
    submitter_workload_id: str
    proposal_ids: tuple[str, ...]


@dataclass(frozen=True)
class E12A6NativePredictionWriterResult:
    lifecycle_receipt: LifecycleBundleReceipt
    native_prediction_receipt_id: str
    submitter_workload_id: str
    candidate_id: str
    candidate_version: int


class E12A6WriterService:
    """Narrow writer API; it never opens E09 and never accepts a verified object from callers.

    The service verifies the signed JSON receipt, derives the internal E09 merge
    capability, runs typed CSG-GCR coordination itself, and atomically commits
    candidate/evidence/receipt consumption through PersistentLifecycleLedger.
    """

    def __init__(
        self,
        ledger: PersistentLifecycleLedger,
        *,
        authenticator: E12A6WorkloadAuthenticator,
        receipt_signature_verifier: Callable[[str, str, bytes, str], bool],
        trusted_verifier_id: str,
        clock: E09Clock | None = None,
        coordinator: TypedCandidateCoordinator | None = None,
        native_receipt_issuer: Any | None = None,
    ) -> None:
        if not isinstance(ledger, PersistentLifecycleLedger):
            raise TypeError("ledger must be PersistentLifecycleLedger")
        if not callable(getattr(authenticator, "authenticate", None)):
            raise TypeError("authenticator must implement authenticate")
        if not callable(receipt_signature_verifier):
            raise TypeError("receipt_signature_verifier must be callable")
        if not isinstance(trusted_verifier_id, str) or not trusted_verifier_id.strip():
            raise ValueError("trusted_verifier_id must be a non-empty string")
        self._ledger = ledger
        self._authenticator = authenticator
        self._receipt_signature_verifier = receipt_signature_verifier
        self._trusted_verifier_id = trusted_verifier_id
        self._clock = clock or SystemUTCClock()
        self._coordinator = coordinator or TypedCandidateCoordinator()
        if native_receipt_issuer is not None and not callable(
            getattr(native_receipt_issuer, "issue_native_prediction_receipt", None)
        ):
            raise TypeError("native_receipt_issuer must implement issue_native_prediction_receipt")
        self._native_receipt_issuer = native_receipt_issuer

    def _principal(self, credential: object, scope: str) -> E12A6AuthenticatedWorkload:
        try:
            principal = self._authenticator.authenticate(credential)
        except Exception as exc:
            raise E12A6AuthenticationError("E12-A6 workload authentication failed") from exc
        if not isinstance(principal, E12A6AuthenticatedWorkload):
            raise E12A6AuthenticationError("authenticator returned an invalid workload identity")
        if "candidate_submitter" not in principal.roles:
            raise E12A6AuthorizationError("workload lacks candidate_submitter role")
        if scope not in principal.scopes:
            raise E12A6AuthorizationError("workload is not authorized for the requested scope")
        return principal

    def submit_native_prediction_bundle(
        self,
        credential: object,
        *,
        candidate: Candidate,
        scope: str,
        episode_id: str | None = None,
        prediction_event_id: str | None = None,
        learner_track: str | None = None,
        evidence: tuple[Evidence, ...] | list[Evidence] | None = None,
        receipt: dict[str, Any] | None = None,
    ) -> E12A6NativePredictionWriterResult:
        """Verify a domain-separated E09 native receipt and atomically persist its bundle."""
        try:
            principal = self._authenticator.authenticate(credential)
        except Exception as exc:
            raise E12A6AuthenticationError("E12-A6 workload authentication failed") from exc
        if not isinstance(principal, E12A6AuthenticatedWorkload):
            raise E12A6AuthenticationError("authenticator returned an invalid workload identity")
        if "native_prediction_submitter" not in principal.roles:
            raise E12A6AuthorizationError("workload lacks native_prediction_submitter role")
        if not isinstance(scope, str) or not scope.strip() or scope != self._ledger.scope:
            raise E12A6AuthorizationError("native prediction scope does not match writer authority")
        if not isinstance(candidate, Candidate):
            raise E12A6AuthorizationError("native candidate DTO is invalid")
        if candidate.state.value != "observed":
            raise E12A6AuthorizationError("native prediction candidates must remain OBSERVED")
        evidence_rows = None
        if evidence is not None:
            if not isinstance(evidence, (tuple, list)) or not evidence or any(
                not isinstance(item, Evidence) for item in evidence
            ):
                raise E12A6AuthorizationError("native evidence DTOs must be a non-empty Evidence sequence")
            evidence_rows = tuple(sorted(evidence, key=lambda item: item.evidence_id))
        try:
            definition = __import__("json").loads(candidate.canonical_expression)
        except (TypeError, ValueError) as exc:
            raise E12A6AuthorizationError("native candidate expression is invalid JSON") from exc
        if canonical_json(definition) != candidate.canonical_expression or not isinstance(definition, dict):
            raise E12A6AuthorizationError("native candidate expression must be canonical JSON")
        split_by_role = {
            SplitRole.TRAIN: "SUPPORT",
            SplitRole.GATE_DEV: "GATE_DEV",
            SplitRole.GATE_FINAL: "GATE_FINAL",
            SplitRole.LOCKED_TEST: "LOCKED_TEST",
        }
        if evidence_rows is not None:
            first = evidence_rows[0]
            expected_episode_id = first.episode_id
            expected_model_version = first.model_version
            expected_split = split_by_role.get(first.split_role)
            if expected_split is None or any(
                item.episode_id != first.episode_id
                or item.model_version != first.model_version
                or item.split_role is not first.split_role
                for item in evidence_rows
            ):
                raise E12A6AuthorizationError("native evidence DTOs disagree on episode, model, or split")
        else:
            expected_episode_id = episode_id
            expected_model_version = None
            expected_split = None
            if not isinstance(expected_episode_id, str) or not expected_episode_id.strip():
                raise E12A6AuthorizationError("native writer requires an episode_id when evidence is receipt-derived")
        if receipt is None:
            if (self._native_receipt_issuer is None
                    or not isinstance(prediction_event_id, str) or not prediction_event_id.strip()
                    or not isinstance(learner_track, str) or not learner_track.strip()):
                raise E12A6AuthorizationError(
                    "writer-side E09 receipt issuance requires prediction_event_id and learner_track"
                )
            try:
                receipt = self._native_receipt_issuer.issue_native_prediction_receipt(
                    episode_id=expected_episode_id,
                    prediction_event_id=prediction_event_id,
                    candidate_id=candidate.candidate_id,
                    candidate_version=candidate.version,
                    candidate_canonical_expression=candidate.canonical_expression,
                    scope=scope,
                    learner_track=learner_track,
                )
            except Exception as exc:
                raise E12A6AuthorizationError("writer-side E09 native receipt request failed") from exc
        if not isinstance(receipt, dict):
            raise E12A6AuthorizationError("native E09 receipt must be an object")
        receipt_track = receipt.get("learner_track")
        if learner_track is None:
            learner_track = receipt_track
        if (not isinstance(learner_track, str) or not learner_track.strip()
                or receipt_track != learner_track):
            raise E12A6AuthorizationError("native receipt learner track differs from the writer request")
        source_refs = definition.get("source_evidence_refs")
        if (not isinstance(learner_track, str) or not learner_track.strip()
                or not isinstance(source_refs, list) or not source_refs):
            raise E12A6AuthorizationError("native receipt learner track or source lineage is missing")
        try:
            verified: VerifiedNativePredictionReceipt = verify_native_prediction_receipt(
                receipt,
                signature_verifier=self._receipt_signature_verifier,
                trusted_verifier_id=self._trusted_verifier_id,
                now=self._clock.now(),
                expected_episode_id=expected_episode_id,
                expected_scope=scope,
                expected_learner_track=learner_track,
                expected_split=expected_split or receipt.get("split"),

                expected_candidate_id=candidate.candidate_id,
                expected_candidate_version=candidate.version,
                candidate_canonical_expression=candidate.canonical_expression,
                expected_input_digest=definition.get("input_digest"),
                expected_model_version=expected_model_version or receipt.get("model_version"),
                expected_source_evidence_refs=source_refs,
            )
        except Exception as exc:
            raise E12A6AuthorizationError(f"native E09 receipt verification failed: {exc}") from exc
        if evidence_rows is not None and tuple(evidence_rows) != verified.evidence:
            raise E12A6AuthorizationError("native evidence DTOs differ from the signed E09 evidence projection")
        if (definition.get("scope") != scope
                or definition.get("semantic_status") != "HYPOTHESIS_ONLY"
                or definition.get("interop_commit_digest") != verified.interop_commit_digest
                or definition.get("track_id") != candidate.proposer_family):
            raise E12A6AuthorizationError("native candidate definition does not match the verified receipt")
        lifecycle_receipt = self._ledger.register_native_prediction_bundle(
            candidate, verified.evidence, receipt=verified,
        )
        return E12A6NativePredictionWriterResult(
            lifecycle_receipt=lifecycle_receipt,
            native_prediction_receipt_id=verified.receipt_id,
            submitter_workload_id=principal.workload_id,
            candidate_id=candidate.candidate_id,
            candidate_version=candidate.version,
        )

    def submit_authorized_merge_candidate(
        self,
        credential: object,
        *,
        proposals: Iterable[TypedCandidateProposal],
        base_state: Mapping[str, object],
        branch_snapshots: Iterable[BranchSnapshot],
        receipt: dict[str, Any],
        scope: str,
        grammar_version: str,
        selected_proposal_ids: tuple[str, ...] | list[str] | None = None,
        constraints: GlobalConstraints = GlobalConstraints(),
    ) -> E12A6WriterResult:
        """Verify receipt, recompute the merge and atomically persist one selected candidate."""
        if not isinstance(scope, str) or not scope.strip():
            raise E12A6AuthorizationError("scope must be a non-empty string")
        principal = self._principal(credential, scope)
        if self._ledger.scope != scope:
            raise E12A6AuthorizationError("writer ledger scope does not match request scope")
        rows = tuple(proposals)
        snapshots = tuple(branch_snapshots)
        if not rows or any(not isinstance(row, TypedCandidateProposal) for row in rows):
            raise E12A6AuthorizationError("proposals must contain TypedCandidateProposal values")
        parent_refs = {row.proposal.parent_state_ref for row in rows}
        branch_ids = tuple(sorted({row.proposal.branch_id for row in rows}))
        if len(parent_refs) != 1 or len(branch_ids) < 2:
            raise E12A6AuthorizationError("authorized writer endpoint requires one parent and at least two branches")
        parent_state_ref = next(iter(parent_refs))
        if not isinstance(receipt, dict):
            raise E12A6AuthorizationError("signed verifier receipt must be an object")
        raw_evidence_refs = receipt.get("evidence_refs")
        raw_authorization_refs = receipt.get("authorization_evidence_refs")
        if not isinstance(raw_evidence_refs, list) or not isinstance(raw_authorization_refs, list):
            raise E12A6AuthorizationError("receipt evidence bindings are missing")

        current = self._clock.now()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise E12A6AuthenticationError("writer clock must return a timezone-aware datetime")
        current = current.astimezone(timezone.utc)
        verified: VerifiedE09VerificationReceipt = verify_e09_verification_receipt(
            receipt,
            signature_verifier=self._receipt_signature_verifier,
            trusted_verifier_id=self._trusted_verifier_id,
            now=current,
            expected_scope=scope,
            expected_parent_state_ref=parent_state_ref,
            expected_branch_ids=branch_ids,
            expected_evidence_refs=tuple(raw_evidence_refs),
            expected_authorization_evidence_refs=tuple(raw_authorization_refs),
        )
        capability = _issue_verified_branch_merge_authorization(
            verified.authorization_ref,
            verified.parent_state_ref,
            verified.branch_ids,
            verified.authorization_evidence_refs,
            verified.issuer_id,
            verified.authorization_event_digest,
            verified.verifier_id,
            domain_provenance_verified=True,
        )
        report = self._coordinator.coordinate(
            rows,
            constraints,
            base_state=base_state,
            branch_snapshots=snapshots,
            branch_merge_authorization=capability,
        )
        if selected_proposal_ids is None:
            if len(report.candidates) != 1:
                raise E12A6AuthorizationError(
                    "candidate selection is ambiguous; provide selected_proposal_ids"
                )
            coordinated = report.candidates[0]
        else:
            if (not isinstance(selected_proposal_ids, (tuple, list)) or not selected_proposal_ids
                    or any(not isinstance(item, str) or not item.strip() for item in selected_proposal_ids)
                    or len(selected_proposal_ids) != len(set(selected_proposal_ids))):
                raise E12A6AuthorizationError("selected_proposal_ids must be a non-empty unique sequence")
            wanted = set(selected_proposal_ids)
            matches = [
                item for item in report.candidates
                if set(item.coordinated.proposal_ids) == wanted
            ]
            if len(matches) != 1:
                available = [tuple(sorted(item.coordinated.proposal_ids)) for item in report.candidates]
                raise E12A6AuthorizationError(
                    f"selected proposal set is not one unique feasible coordinator result; "
                    f"status={report.status}; available={available}"
                )
            coordinated = matches[0]

        if coordinated.branch_merge is None:
            raise E12A6AuthorizationError("selected candidate has no validated branch merge")
        if (coordinated.branch_merge_authorization_ref != verified.authorization_ref
                or set(coordinated.branch_merge_authorization_evidence_refs)
                != set(verified.authorization_evidence_refs)
                or set(coordinated.coordinated.branch_ids) != set(verified.branch_ids)
                or coordinated.coordinated.parent_state_ref != verified.parent_state_ref):
            raise E12A6AuthorizationError("signed receipt does not bind the recomputed branch merge")
        projection = adapt_typed_candidate(
            coordinated, scope=scope, grammar_version=grammar_version,
        )
        if set(projection.native_candidate.evidence_ids) != set(verified.evidence_refs):
            raise E12A6AuthorizationError("signed receipt evidence set does not cover the projected candidate")

        lifecycle_receipt = self._ledger.register_candidate_bundle(
            projection.native_candidate,
            verified.evidence,
            authorization_receipt=verified,
            consumed_at=current,
            writer_identity={
                "workload_id": principal.workload_id,
                "identity_provider": principal.identity_provider,
                "authentication_method": principal.authentication_method,
                "credential_fingerprint": principal.credential_fingerprint,
            },
        )
        return E12A6WriterResult(
            projection=projection,
            lifecycle_receipt=lifecycle_receipt,
            authorization_receipt_id=verified.receipt_id,
            submitter_workload_id=principal.workload_id,
            proposal_ids=tuple(sorted(coordinated.coordinated.proposal_ids)),
        )
