"""Domain-separated signed receipts for native CPG-EI prediction bundles.

This schema is intentionally independent from the branch-merge receipt. It
binds one immutable prediction commit, its evaluator reveal(s), the canonical
native candidate, input/model identity, scope/split, and redacted E12-A6
evidence DTOs. It does not grant a branch-merge capability.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import math
from typing import Any, Callable

from prototype.e12a6_lifecycle_contract import Evidence, SplitRole
from prototype.shared_evidence_protocol import canonical_json


NATIVE_RECEIPT_SCHEMA = "e09_native_prediction_receipt@1"
NATIVE_RECEIPT_AUDIENCE = "e12a6-native-prediction-writer"
NATIVE_RECEIPT_DOMAIN = "zhouyi:e09:native-prediction-receipt:v1"
NATIVE_RECEIPT_FIELDS = {
    "schema_version", "receipt_id", "nonce", "audience", "verifier_id",
    "episode_id", "scope", "learner_track", "split",
    "prediction_event_id", "prediction_event_digest", "interop_commit_digest",
    "reveal_events", "source_evidence_refs", "candidate_id", "candidate_version",
    "candidate_digest", "input_digest", "model_version", "issuer_id",
    "issued_at", "expires_at", "evidence", "signature_algorithm", "signature",
}
NATIVE_EVIDENCE_FIELDS = {
    "evidence_id", "episode_id", "world_family", "split_role", "observation_id",
    "outcome", "model_version", "measurement_cost", "prediction_commit_step",
    "label_visibility_step", "provenance", "domain_id",
    "domain_registry_id", "domain_registry_version",
}
_SPLIT_TO_ROLE = {
    "SUPPORT": SplitRole.TRAIN,
    "GATE_DEV": SplitRole.GATE_DEV,
    "GATE_FINAL": SplitRole.GATE_FINAL,
    "LOCKED_TEST": SplitRole.LOCKED_TEST,
}


class NativePredictionReceiptError(ValueError):
    """A native prediction receipt is malformed, invalid, stale, or unbound."""


@dataclass(frozen=True)
class VerifiedNativePredictionReceipt:
    """Typed capability produced only after signature and binding verification."""

    receipt_id: str
    nonce: str
    episode_id: str
    scope: str
    learner_track: str
    split: str
    prediction_event_id: str
    prediction_event_digest: str
    interop_commit_digest: str
    reveal_events: tuple[tuple[str, str], ...]
    source_evidence_refs: tuple[str, ...]
    candidate_id: str
    candidate_version: int
    candidate_digest: str
    input_digest: str
    model_version: str
    issuer_id: str
    verifier_id: str
    issued_at: datetime
    expires_at: datetime
    evidence: tuple[Evidence, ...]


def native_prediction_receipt_signing_bytes(receipt: dict[str, Any]) -> bytes:
    """Canonical bytes with a receipt-specific cryptographic domain separator."""
    if not isinstance(receipt, dict) or set(receipt) != NATIVE_RECEIPT_FIELDS:
        raise NativePredictionReceiptError("native receipt must use the exact closed v1 schema")
    unsigned = {key: value for key, value in receipt.items() if key != "signature"}
    return canonical_json({
        "domain": NATIVE_RECEIPT_DOMAIN,
        "receipt": unsigned,
    }).encode("utf-8")


def _digest(value: Any, field: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise NativePredictionReceiptError(f"{field} must be lowercase SHA-256")
    return value


def _timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise NativePredictionReceiptError(f"{field} must be an ISO timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise NativePredictionReceiptError(f"{field} is invalid") from exc
    if parsed.tzinfo is None:
        raise NativePredictionReceiptError(f"{field} must include a timezone")
    return parsed


def verify_native_prediction_receipt(
    receipt: dict[str, Any],
    *,
    signature_verifier: Callable[[str, str, bytes, str], bool],
    trusted_verifier_id: str,
    now: datetime,
    expected_episode_id: str,
    expected_scope: str,
    expected_learner_track: str,
    expected_split: str,
    expected_candidate_id: str,
    expected_candidate_version: int,
    candidate_canonical_expression: str,
    expected_input_digest: str,
    expected_model_version: str,
    expected_source_evidence_refs: tuple[str, ...] | list[str],
) -> VerifiedNativePredictionReceipt:
    """Verify a signed native receipt against the exact writer candidate DTO."""
    if not isinstance(receipt, dict) or set(receipt) != NATIVE_RECEIPT_FIELDS:
        raise NativePredictionReceiptError("native receipt has missing or unknown fields")
    if receipt.get("schema_version") != NATIVE_RECEIPT_SCHEMA:
        raise NativePredictionReceiptError("unsupported native receipt schema")
    if receipt.get("audience") != NATIVE_RECEIPT_AUDIENCE:
        raise NativePredictionReceiptError("native receipt audience is not the native E12-A6 writer")
    if receipt.get("verifier_id") != trusted_verifier_id:
        raise NativePredictionReceiptError("native receipt verifier identity is not trusted")
    if receipt.get("signature_algorithm") != "Ed25519":
        raise NativePredictionReceiptError("native receipt requires Ed25519")
    if not callable(signature_verifier):
        raise TypeError("signature_verifier must be callable")
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise NativePredictionReceiptError("writer time must be timezone-aware")

    for field, expected in (
        ("episode_id", expected_episode_id),
        ("scope", expected_scope),
        ("learner_track", expected_learner_track),
        ("split", expected_split),
        ("candidate_id", expected_candidate_id),
        ("model_version", expected_model_version),
    ):
        value = receipt.get(field)
        if not isinstance(value, str) or not value.strip() or value != expected:
            raise NativePredictionReceiptError(f"native receipt {field} does not match writer input")
    if (isinstance(expected_candidate_version, bool)
            or not isinstance(expected_candidate_version, int)
            or expected_candidate_version < 1
            or type(receipt.get("candidate_version")) is not int
            or receipt.get("candidate_version") != expected_candidate_version):
        raise NativePredictionReceiptError("native receipt candidate version does not match writer input")
    if not isinstance(receipt.get("receipt_id"), str) or not receipt["receipt_id"].strip():
        raise NativePredictionReceiptError("receipt_id must be non-empty")
    if not isinstance(receipt.get("nonce"), str) or not receipt["nonce"].strip():
        raise NativePredictionReceiptError("nonce must be non-empty")
    if not isinstance(receipt.get("issuer_id"), str) or not receipt["issuer_id"].strip():
        raise NativePredictionReceiptError("issuer_id must be non-empty")
    if not isinstance(receipt.get("signature"), str) or not receipt["signature"].strip():
        raise NativePredictionReceiptError("signature must be non-empty")

    if not isinstance(candidate_canonical_expression, str) or not candidate_canonical_expression:
        raise NativePredictionReceiptError("candidate canonical expression must be non-empty text")
    candidate_digest = _digest(
        hashlib.sha256(candidate_canonical_expression.encode("utf-8")).hexdigest(),
        "candidate_digest",
    )
    if receipt.get("candidate_digest") != candidate_digest:
        raise NativePredictionReceiptError("receipt does not bind the exact canonical candidate")
    input_digest = _digest(expected_input_digest, "expected_input_digest")
    if receipt.get("input_digest") != input_digest:
        raise NativePredictionReceiptError("receipt input digest does not match native candidate")
    prediction_event_id = receipt.get("prediction_event_id")
    if not isinstance(prediction_event_id, str) or not prediction_event_id.strip():
        raise NativePredictionReceiptError("prediction_event_id must be non-empty")
    _digest(receipt.get("prediction_event_digest"), "prediction_event_digest")
    interop_commit_digest = _digest(receipt.get("interop_commit_digest"), "interop_commit_digest")

    try:
        definition = __import__("json").loads(candidate_canonical_expression)
    except (TypeError, ValueError) as exc:
        raise NativePredictionReceiptError("candidate expression must be canonical JSON") from exc
    if canonical_json(definition) != candidate_canonical_expression:
        raise NativePredictionReceiptError("candidate expression is not canonical JSON")
    if (not isinstance(definition, dict)
            or definition.get("schema") != "cpg-ei-native-prediction@1"
            or definition.get("semantic_status") != "HYPOTHESIS_ONLY"
            or definition.get("scope") != expected_scope
            or definition.get("input_digest") != input_digest
            or definition.get("interop_commit_digest") != interop_commit_digest):
        raise NativePredictionReceiptError("candidate semantics or scope are not native-prediction safe")

    issued_at = _timestamp(receipt.get("issued_at"), "issued_at")
    expires_at = _timestamp(receipt.get("expires_at"), "expires_at")
    current = now
    if current < issued_at or current >= expires_at or expires_at <= issued_at:
        raise NativePredictionReceiptError("native receipt is not currently valid")

    raw_reveals = receipt.get("reveal_events")
    if not isinstance(raw_reveals, list) or not raw_reveals:
        raise NativePredictionReceiptError("reveal_events must be a non-empty list")
    reveal_events: list[tuple[str, str]] = []
    for item in raw_reveals:
        if not isinstance(item, dict) or set(item) != {"event_id", "payload_digest"}:
            raise NativePredictionReceiptError("reveal event binding has an invalid schema")
        event_id = item.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise NativePredictionReceiptError("reveal event ID must be non-empty")
        reveal_events.append((event_id, _digest(item.get("payload_digest"), "reveal payload_digest")))
    reveal_ids = [item[0] for item in reveal_events]
    if len(reveal_ids) != len(set(reveal_ids)):
        raise NativePredictionReceiptError("reveal event IDs must be unique")
    reveal_events = sorted(reveal_events)

    raw_sources = receipt.get("source_evidence_refs")
    if (not isinstance(raw_sources, list) or not raw_sources
            or any(not isinstance(item, str) or not item.strip() for item in raw_sources)
            or len(raw_sources) != len(set(raw_sources))):
        raise NativePredictionReceiptError("source evidence refs must be unique non-empty strings")
    source_refs = tuple(sorted(raw_sources))
    expected_sources = tuple(sorted(expected_source_evidence_refs))
    if source_refs != expected_sources:
        raise NativePredictionReceiptError("receipt source evidence set differs from native candidate")
    if (definition.get("source_evidence_refs") != list(source_refs)
            or definition.get("reveal_event_ids") != sorted(reveal_ids)):
        raise NativePredictionReceiptError("candidate source/reveal lineage differs from signed receipt")

    raw_evidence = receipt.get("evidence")
    if not isinstance(raw_evidence, list) or len(raw_evidence) != len(reveal_events):
        raise NativePredictionReceiptError("receipt must contain one redacted evidence DTO per reveal")
    digest_by_id = dict(reveal_events)
    evidence: list[Evidence] = []
    seen: set[str] = set()
    expected_role = _SPLIT_TO_ROLE.get(expected_split)
    if expected_role is None:
        raise NativePredictionReceiptError("unsupported native evidence split")
    for item in raw_evidence:
        if not isinstance(item, dict) or set(item) != NATIVE_EVIDENCE_FIELDS:
            raise NativePredictionReceiptError("redacted evidence DTO has missing or unknown fields")
        evidence_id = item.get("evidence_id")
        if (not isinstance(evidence_id, str) or evidence_id not in digest_by_id
                or evidence_id in seen or item.get("episode_id") != expected_episode_id):
            raise NativePredictionReceiptError("evidence DTO identity does not match reveal bindings")
        seen.add(evidence_id)
        if item.get("split_role") != expected_role.value:
            raise NativePredictionReceiptError("evidence split role differs from signed prediction split")
        if item.get("model_version") != expected_model_version:
            raise NativePredictionReceiptError("evidence model version differs from prediction commit")
        if item.get("outcome") != f"opaque-e09-evidence-ref:{evidence_id}":
            raise NativePredictionReceiptError("evidence outcome is not redacted")
        if item.get("provenance") != f"opaque-e09-event-digest:{digest_by_id[evidence_id]}":
            raise NativePredictionReceiptError("evidence provenance does not bind exact reveal digest")
        try:
            dto = dict(item)
            dto["split_role"] = expected_role
            parsed = Evidence(**dto)
        except (KeyError, TypeError, ValueError) as exc:
            raise NativePredictionReceiptError("evidence DTO violates E12-A6 contract") from exc
        if (isinstance(parsed.measurement_cost, bool)
                or not math.isfinite(float(parsed.measurement_cost))
                or parsed.measurement_cost < 0):
            raise NativePredictionReceiptError("evidence measurement cost is invalid")
        if any(not getattr(parsed, field) for field in (
            "domain_id", "domain_registry_id", "domain_registry_version",
        )):
            raise NativePredictionReceiptError("evidence lacks trusted domain registry provenance")
        evidence.append(parsed)
    if seen != set(digest_by_id):
        raise NativePredictionReceiptError("redacted evidence set is incomplete")

    signed_bytes = native_prediction_receipt_signing_bytes(receipt)
    try:
        valid = signature_verifier(
            trusted_verifier_id, "Ed25519", signed_bytes, receipt["signature"],
        )
    except Exception as exc:
        raise NativePredictionReceiptError("native receipt signature verifier failed") from exc
    if valid is not True:
        raise NativePredictionReceiptError("native receipt signature is invalid")

    return VerifiedNativePredictionReceipt(
        receipt_id=receipt["receipt_id"],
        nonce=receipt["nonce"],
        episode_id=expected_episode_id,
        scope=expected_scope,
        learner_track=expected_learner_track,
        split=expected_split,
        prediction_event_id=prediction_event_id,
        prediction_event_digest=receipt["prediction_event_digest"],
        interop_commit_digest=receipt["interop_commit_digest"],
        reveal_events=tuple(reveal_events),
        source_evidence_refs=source_refs,
        candidate_id=expected_candidate_id,
        candidate_version=expected_candidate_version,
        candidate_digest=candidate_digest,
        input_digest=input_digest,
        model_version=expected_model_version,
        issuer_id=receipt["issuer_id"],
        verifier_id=trusted_verifier_id,
        issued_at=issued_at,
        expires_at=expires_at,
        evidence=tuple(sorted(evidence, key=lambda value: value.evidence_id)),
    )
