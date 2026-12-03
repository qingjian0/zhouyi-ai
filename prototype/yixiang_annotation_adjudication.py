"""AI-review workflow for auditable classical-text benchmark adjudication.

Content annotation is performed by AI systems. Source/witness verification and
source-rights authorization remain separate evidence and authorization gates.
AI identity metadata is auditable but is not a cryptographic proof of model
identity, independent execution, source authenticity, or legal permission.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
import hashlib
import json
from typing import Mapping, Tuple

from prototype.yixiang_benchmark import validate_case


class ReviewStatus(str, Enum):
    SOURCE_UNVERIFIED = "source_unverified"
    INSUFFICIENT_REVIEWS = "insufficient_reviews"
    REVIEWER_CONFLICT = "reviewer_conflict"
    READY_FOR_ADJUDICATION = "ready_for_adjudication"
    ADJUDICATED = "adjudicated"


DECISIONS = {"accept", "reject", "conditional", "abstain"}
CAUSAL = {
    "symbolic", "normative", "co_occurrence", "correlational",
    "mechanistic_hypothesis", "intervention_supported", "unknown",
}
SOURCE_STATUSES = {
    "verified_primary", "critical_edition", "unverified_transcription",
    "secondary_quotation", "research_hypothesis",
}
SPLITS = {"train", "dev", "test", "holdout"}
RELATIONS = {
    "morphological", "structural", "functional", "process_mechanism",
    "temporal", "situated", "symbolic_normative",
    "empirical_correlation", "causal_analogy",
}

ANNOTATION_RESULT_FIELDS = (
    "decision", "claim", "text_layer", "shared_basis", "non_shared_basis",
    "scope_conditions", "required_invariants", "known_counterexamples",
    "causal_status", "evidence_refs", "rationale",
)
ADJUDICATION_RESULT_FIELDS = (
    "decision", "rationale", "evidence_refs", "claim", "text_layer",
    "relation_families", "shared_basis", "non_shared_basis",
    "scope_conditions", "required_invariants", "known_counterexamples",
    "causal_status", "ordered_relation_ids", "order_evidence_refs",
    "annotation_schema_version",
)


def _canonical_sha256(value) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def m19_packet_sha256(packet) -> str:
    """Digest the complete typed M19 packet, including both AI reviews and adjudication."""
    if not isinstance(packet, ReviewPacket):
        raise ValueError("packet must be ReviewPacket")
    material = asdict(packet)
    # Preserve the legacy packet digest when the optional raw adjudication
    # digest is absent; new outputs bind it explicitly.
    if not packet.adjudication_input_sha256:
        material.pop("adjudication_input_sha256", None)
    return _canonical_sha256(material)


def m19_review_input_sha256(packet) -> str:
    """Digest the exact immutable review packet input, excluding AI outputs."""
    source = packet.source
    return _canonical_sha256({
        "case_id": packet.case_id,
        "claim_kind": packet.claim_kind,
        "independence_group": packet.independence_group,
        "source": {
            "source_status": source.source_status,
            "work_id": source.work_id,
            "edition_id": source.edition_id,
            "witness_id": source.witness_id,
            "locator": source.locator,
            "transcription": source.transcription,
            "verification_refs": list(source.verification_refs),
            "verified_by": list(source.verified_by),
            "verification_note": source.verification_note,
        },
    })


def m19_adjudication_input_sha256(packet) -> str:
    """Bind adjudication to the raw primary outputs, when separately recorded."""
    if packet.adjudication_input_sha256:
        _sha256(packet.adjudication_input_sha256, "adjudication_input_sha256")
        return packet.adjudication_input_sha256
    return _canonical_sha256({
        "review_input_sha256": m19_review_input_sha256(packet),
        "primary_review_output_sha256s": [
            annotation.output_sha256 for annotation in packet.annotations
        ],
    })


def annotation_result_sha256(value) -> str:
    """Digest the structured AI annotation result, excluding model metadata."""
    material = {
        field: getattr(value, field) if not isinstance(value, Mapping) else value[field]
        for field in ANNOTATION_RESULT_FIELDS
    }
    return _canonical_sha256(material)


def adjudication_result_sha256(value) -> str:
    """Digest the structured AI adjudication result, excluding model metadata."""
    material = {
        field: getattr(value, field) if not isinstance(value, Mapping) else value[field]
        for field in ADJUDICATION_RESULT_FIELDS
    }
    return _canonical_sha256(material)


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty")


def _tuple(values, field, *, allow_empty=True):
    if not isinstance(values, tuple):
        raise ValueError(f"{field} must be a tuple")
    for value in values:
        _text(value, field)
    if len(values) != len(set(values)):
        raise ValueError(f"{field} must contain unique values")
    if not allow_empty and not values:
        raise ValueError(f"{field} must not be empty")


def _sha256(value, field):
    _text(value, field)
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{field} must be lowercase SHA-256 hex")


def _validate_ai_identity(
    *,
    identity_type,
    model_provider,
    model_id,
    model_version,
    invocation_id,
    prompt_sha256,
    input_sha256,
    output_sha256,
    reviewed_at,
    prior_reviews_visible,
    expected_prior_reviews_visible,
    expected_output_sha256,
    role,
):
    if identity_type != "ai_system":
        raise ValueError(f"{role} must be recorded as an AI system, not a human reviewer")
    for field, value in (
        ("model_provider", model_provider),
        ("model_id", model_id),
        ("model_version", model_version),
        ("invocation_id", invocation_id),
    ):
        _text(value, f"{role}.{field}")
    for field, value in (
        ("prompt_sha256", prompt_sha256),
        ("input_sha256", input_sha256),
        ("output_sha256", output_sha256),
    ):
        _sha256(value, f"{role}.{field}")
    if output_sha256 != expected_output_sha256:
        raise ValueError(f"{role}.output_sha256 does not match its structured result")
    if not isinstance(prior_reviews_visible, bool):
        raise ValueError(f"{role}.prior_reviews_visible must be boolean")
    if prior_reviews_visible is not expected_prior_reviews_visible:
        raise ValueError(f"{role} has an invalid review-visibility mode")
    _text(reviewed_at, f"{role}.reviewed_at")
    try:
        timestamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{role}.reviewed_at must be ISO-8601") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"{role}.reviewed_at must include a timezone")


@dataclass(frozen=True)
class SourceVerification:
    source_status: str
    work_id: str
    edition_id: str
    witness_id: str
    locator: str
    transcription: str
    verification_refs: Tuple[str, ...]
    verified_by: Tuple[str, ...]
    verification_note: str


@dataclass(frozen=True)
class IndependentAnnotation:
    reviewer_id: str
    decision: str
    claim: str
    text_layer: str
    shared_basis: Tuple[str, ...]
    non_shared_basis: Tuple[str, ...]
    scope_conditions: Tuple[str, ...]
    required_invariants: Tuple[str, ...]
    known_counterexamples: Tuple[str, ...]
    causal_status: str
    evidence_refs: Tuple[str, ...]
    rationale: str
    reviewer_type: str
    model_provider: str
    model_id: str
    model_version: str
    invocation_id: str
    prompt_sha256: str
    input_sha256: str
    output_sha256: str
    reviewed_at: str
    prior_reviews_visible: bool = False


@dataclass(frozen=True)
class FinalAdjudication:
    decision: str
    adjudicator_id: str
    rationale: str
    evidence_refs: Tuple[str, ...]
    claim: str
    text_layer: str
    relation_families: Tuple[str, ...]
    shared_basis: Tuple[str, ...]
    non_shared_basis: Tuple[str, ...]
    scope_conditions: Tuple[str, ...]
    required_invariants: Tuple[str, ...]
    known_counterexamples: Tuple[str, ...]
    causal_status: str
    adjudicator_type: str
    model_provider: str
    model_id: str
    model_version: str
    invocation_id: str
    prompt_sha256: str
    input_sha256: str
    output_sha256: str
    reviewed_at: str
    prior_reviews_visible: bool = True
    ordered_relation_ids: Tuple[str, ...] = ()
    order_evidence_refs: Tuple[str, ...] = ()
    annotation_schema_version: int = 1


@dataclass(frozen=True)
class ReviewPacket:
    case_id: str
    claim_kind: str
    independence_group: str
    source: SourceVerification
    annotations: Tuple[IndependentAnnotation, ...]
    adjudication: FinalAdjudication | None = None
    # Digest of the exact raw primary-review payload supplied to the adjudicator.
    # The packet may carry normalized annotation objects while retaining this
    # separate binding to the raw blind-review journal.
    adjudication_input_sha256: str = ""


@dataclass(frozen=True)
class ReviewAssessment:
    case_id: str
    status: ReviewStatus
    reviewer_ids: Tuple[str, ...]
    disagreement_fields: Tuple[str, ...]
    blockers: Tuple[str, ...]
    gold_eligible: bool = False


def _validate_source(source):
    if not isinstance(source.source_status, str) or source.source_status not in SOURCE_STATUSES:
        raise ValueError("unknown source_status")
    for field in (
        "work_id", "edition_id", "witness_id", "locator",
        "transcription", "verification_note",
    ):
        _text(getattr(source, field), field)
    _tuple(source.verification_refs, "verification_refs")
    _tuple(source.verified_by, "verified_by")
    if source.source_status in {"verified_primary", "critical_edition"}:
        if not source.verification_refs or not source.verified_by:
            raise ValueError("verified source requires verification_refs and verified_by")


def _validate_annotation(annotation):
    _text(annotation.reviewer_id, "reviewer_id")
    if not isinstance(annotation.decision, str) or annotation.decision not in DECISIONS:
        raise ValueError("unknown annotation decision")
    for field in ("claim", "text_layer", "rationale"):
        value = getattr(annotation, field)
        if annotation.decision == "abstain" and field in {"claim", "text_layer"}:
            if not isinstance(value, str):
                raise ValueError(f"{field} must be a string for abstain")
        else:
            _text(value, field)
    if annotation.decision == "abstain" and len(annotation.rationale.strip()) < 20:
        raise ValueError("AI reviewer abstain rationale must explain unresolved uncertainty")
    for field in (
        "shared_basis", "non_shared_basis", "scope_conditions",
        "required_invariants", "known_counterexamples", "evidence_refs",
    ):
        _tuple(getattr(annotation, field), field)
    if not isinstance(annotation.causal_status, str) or annotation.causal_status not in CAUSAL:
        raise ValueError("unknown causal_status")
    if annotation.decision == "accept" and not annotation.shared_basis:
        raise ValueError("accept requires explicit shared_basis")
    if annotation.decision == "conditional" and not annotation.scope_conditions:
        raise ValueError("conditional requires explicit scope_conditions")
    _validate_ai_identity(
        identity_type=annotation.reviewer_type,
        model_provider=annotation.model_provider,
        model_id=annotation.model_id,
        model_version=annotation.model_version,
        invocation_id=annotation.invocation_id,
        prompt_sha256=annotation.prompt_sha256,
        input_sha256=annotation.input_sha256,
        output_sha256=annotation.output_sha256,
        reviewed_at=annotation.reviewed_at,
        prior_reviews_visible=annotation.prior_reviews_visible,
        expected_prior_reviews_visible=False,
        expected_output_sha256=annotation_result_sha256(annotation),
        role="AI reviewer",
    )


def _validate_adjudication(adjudication, reviewers, reviewer_invocations):
    if adjudication is None:
        return
    if not isinstance(adjudication.decision, str) or adjudication.decision not in DECISIONS:
        raise ValueError("unknown final adjudication decision")
    _text(adjudication.adjudicator_id, "adjudicator_id")
    _text(adjudication.rationale, "adjudication rationale")
    if adjudication.decision == "abstain":
        if not isinstance(adjudication.claim, str) or not isinstance(adjudication.text_layer, str):
            raise ValueError("abstain claim and text_layer must be strings")
    else:
        _text(adjudication.claim, "adjudicated claim")
        _text(adjudication.text_layer, "adjudicated text_layer")
    _tuple(adjudication.evidence_refs, "adjudication evidence_refs", allow_empty=False)
    for field in (
        "relation_families", "shared_basis", "non_shared_basis",
        "scope_conditions", "required_invariants", "known_counterexamples",
    ):
        _tuple(
            getattr(adjudication, field), field,
            allow_empty=(field != "relation_families"),
        )
    if not set(adjudication.relation_families) <= RELATIONS:
        raise ValueError("unknown adjudicated relation family")
    if not isinstance(adjudication.causal_status, str) or adjudication.causal_status not in CAUSAL:
        raise ValueError("unknown adjudicated causal_status")
    if adjudication.decision == "accept" and not adjudication.shared_basis:
        raise ValueError("final accept requires shared_basis")
    if adjudication.decision == "conditional" and not adjudication.scope_conditions:
        raise ValueError("final conditional requires scope_conditions")
    if adjudication.decision == "abstain" and len(adjudication.rationale.strip()) < 20:
        raise ValueError("final abstain rationale must explain unresolved uncertainty")
    _tuple(adjudication.ordered_relation_ids, "ordered_relation_ids")
    _tuple(adjudication.order_evidence_refs, "order_evidence_refs")
    if (
        isinstance(adjudication.annotation_schema_version, bool)
        or adjudication.annotation_schema_version not in (1, 2)
    ):
        raise ValueError("unsupported M19 adjudication annotation schema version")
    has_order = bool(adjudication.ordered_relation_ids or adjudication.order_evidence_refs)
    if adjudication.annotation_schema_version == 1 and has_order:
        raise ValueError("M19 schema-v1 adjudications cannot carry composition order")
    if adjudication.annotation_schema_version == 2:
        if len(adjudication.ordered_relation_ids) < 2 or not adjudication.order_evidence_refs:
            raise ValueError(
                "M19 schema-v2 composition order requires at least two relation IDs and order evidence refs"
            )
        if not set(adjudication.order_evidence_refs) <= set(adjudication.evidence_refs):
            raise ValueError(
                "composition order evidence refs must be included in final adjudication evidence_refs"
            )
    if adjudication.adjudicator_id in reviewers:
        raise ValueError("AI adjudicator must be distinct from AI reviewers")
    _validate_ai_identity(
        identity_type=adjudication.adjudicator_type,
        model_provider=adjudication.model_provider,
        model_id=adjudication.model_id,
        model_version=adjudication.model_version,
        invocation_id=adjudication.invocation_id,
        prompt_sha256=adjudication.prompt_sha256,
        input_sha256=adjudication.input_sha256,
        output_sha256=adjudication.output_sha256,
        reviewed_at=adjudication.reviewed_at,
        prior_reviews_visible=adjudication.prior_reviews_visible,
        expected_prior_reviews_visible=True,
        expected_output_sha256=adjudication_result_sha256(adjudication),
        role="AI adjudicator",
    )
    if adjudication.invocation_id in reviewer_invocations:
        raise ValueError("AI adjudicator must use a separate invocation from the AI reviewers")


def _disagreements(annotations):
    fields = (
        "decision", "claim", "text_layer", "shared_basis", "non_shared_basis",
        "scope_conditions", "required_invariants", "known_counterexamples",
        "causal_status",
    )
    return tuple(
        field for field in fields
        if len({getattr(annotation, field) for annotation in annotations}) > 1
    )


def assess_review_packet(packet: ReviewPacket) -> ReviewAssessment:
    if not isinstance(packet, ReviewPacket):
        raise ValueError("packet must be ReviewPacket")
    for field in ("case_id", "claim_kind", "independence_group"):
        _text(getattr(packet, field), field)
    _validate_source(packet.source)
    if not isinstance(packet.annotations, tuple):
        raise ValueError("annotations must be tuple")
    for annotation in packet.annotations:
        _validate_annotation(annotation)
    reviewer_ids = tuple(annotation.reviewer_id for annotation in packet.annotations)
    reviewer_invocations = tuple(annotation.invocation_id for annotation in packet.annotations)
    if len(reviewer_ids) != len(set(reviewer_ids)):
        raise ValueError("AI reviewer IDs must be unique")
    if len(reviewer_invocations) != len(set(reviewer_invocations)):
        raise ValueError("independent AI reviewers must use distinct invocations")
    _validate_adjudication(
        packet.adjudication, set(reviewer_ids), set(reviewer_invocations),
    )
    expected_review_input = m19_review_input_sha256(packet)
    if any(annotation.input_sha256 != expected_review_input for annotation in packet.annotations):
        raise ValueError("M19 AI reviewer input digest does not bind the exact source review packet")
    if (packet.adjudication is not None
            and packet.adjudication.input_sha256 != m19_adjudication_input_sha256(packet)):
        raise ValueError("M19 AI adjudicator input digest does not bind the source and both AI review outputs")
    blockers = []
    if packet.source.source_status not in {"verified_primary", "critical_edition"}:
        blockers.append("source_not_verified")
    if len(reviewer_ids) < 2:
        blockers.append("fewer_than_two_independent_ai_reviewers")
    if len(reviewer_ids) > 2:
        raise ValueError("native M19 Gold packets require exactly two independent AI reviewers")
    if packet.source.verified_by and set(packet.source.verified_by) & set(reviewer_ids):
        blockers.append("source_verifier_overlaps_ai_reviewer")
    if packet.source.source_status not in {"verified_primary", "critical_edition"}:
        status = ReviewStatus.SOURCE_UNVERIFIED
    elif len(reviewer_ids) < 2:
        status = ReviewStatus.INSUFFICIENT_REVIEWS
    elif packet.adjudication is None:
        status = (
            ReviewStatus.REVIEWER_CONFLICT
            if _disagreements(packet.annotations)
            else ReviewStatus.READY_FOR_ADJUDICATION
        )
    else:
        status = ReviewStatus.ADJUDICATED
    disagreements = _disagreements(packet.annotations)
    if packet.adjudication is not None and status == ReviewStatus.ADJUDICATED:
        if not packet.adjudication.rationale.strip():
            blockers.append("missing_ai_adjudication_rationale")
    return ReviewAssessment(
        packet.case_id, status, reviewer_ids, disagreements,
        tuple(blockers), status == ReviewStatus.ADJUDICATED and not blockers,
    )


def _annotation_provenance(annotation: IndependentAnnotation) -> dict:
    result = {
        field: (
            list(getattr(annotation, field))
            if isinstance(getattr(annotation, field), tuple)
            else getattr(annotation, field)
        )
        for field in ANNOTATION_RESULT_FIELDS
    }
    return {
        "reviewer_id": annotation.reviewer_id,
        "provider": annotation.model_provider,
        "model_id": annotation.model_id,
        "model_version": annotation.model_version,
        "invocation_id": annotation.invocation_id,
        "prompt_sha256": annotation.prompt_sha256,
        "input_sha256": annotation.input_sha256,
        "output_sha256": annotation.output_sha256,
        "reviewed_at": annotation.reviewed_at,
        "prior_reviews_visible": annotation.prior_reviews_visible,
        "result": result,
    }


def _adjudication_provenance(adjudication: FinalAdjudication) -> dict:
    result = {
        field: (
            list(getattr(adjudication, field))
            if isinstance(getattr(adjudication, field), tuple)
            else getattr(adjudication, field)
        )
        for field in ADJUDICATION_RESULT_FIELDS
    }
    return {
        "reviewer_id": adjudication.adjudicator_id,
        "provider": adjudication.model_provider,
        "model_id": adjudication.model_id,
        "model_version": adjudication.model_version,
        "invocation_id": adjudication.invocation_id,
        "prompt_sha256": adjudication.prompt_sha256,
        "input_sha256": adjudication.input_sha256,
        "output_sha256": adjudication.output_sha256,
        "reviewed_at": adjudication.reviewed_at,
        "prior_reviews_visible": adjudication.prior_reviews_visible,
        "result": result,
    }


def to_benchmark_case(packet: ReviewPacket, *, split_group: str) -> dict:
    """Export only AI-adjudicated, source-verified packets to M8."""
    assessment = assess_review_packet(packet)
    if not assessment.gold_eligible:
        raise ValueError(
            f"packet is not gold eligible: {assessment.status.value}; blockers={assessment.blockers}"
        )
    if not isinstance(split_group, str) or split_group not in SPLITS:
        raise ValueError("split_group must be train/dev/test/holdout; exploratory is not gold")
    final = packet.adjudication
    case = {
        "claim_kind": packet.claim_kind,
        "case_id": packet.case_id,
        "source_lineage": [
            packet.source.work_id, packet.source.edition_id, packet.source.witness_id,
        ],
        "source_status": packet.source.source_status,
        "target_claim": final.claim,
        "relation_families": list(final.relation_families),
        "shared_basis": list(final.shared_basis),
        "non_shared_basis": list(final.non_shared_basis),
        "scope_conditions": list(final.scope_conditions),
        "required_invariants": list(final.required_invariants),
        "known_counterexamples": list(final.known_counterexamples),
        "causal_status": final.causal_status,
        "evidence_refs": sorted(
            set(packet.source.verification_refs)
            | set(final.evidence_refs)
            | {reference for annotation in packet.annotations for reference in annotation.evidence_refs}
        ),
        "independence_group": packet.independence_group,
        "gold_decision": final.decision,
        "gold_rationale": final.rationale,
        "label_status": "adjudicated",
        "reviewers": sorted(assessment.reviewer_ids),
        "ai_review_provenance": {
            "schema_version": 1,
            "reviewers": [
                _annotation_provenance(annotation)
                for annotation in packet.annotations
            ],
            "adjudicator": _adjudication_provenance(final),
        },
        "split_group": split_group,
    }
    validate_case(case)
    return case
