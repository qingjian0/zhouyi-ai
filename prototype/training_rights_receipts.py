"""Fail-closed source-specific rights receipts for native language training.

Receipts are human-reviewed provenance records, not cryptographic identity
proofs. They bind a training permission decision to an exact immutable M1
document version and the M2 source lineage that will be consumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlparse


class TrainingRightsError(ValueError):
    """Raised when an M1 text object lacks explicit training-use clearance."""


@dataclass(frozen=True)
class TrainingRightsReceipt:
    schema_version: int
    receipt_id: str
    document_id: str
    source_version: str
    source_lineage: tuple[str, str, str]
    object_kind: str
    object_id: str
    textual_layer: str
    license_id: str
    decision: str
    allowed_uses: tuple[str, ...]
    rights_basis: str
    evidence_uris: tuple[str, ...]
    reviewer_ids: tuple[str, ...]
    adjudicator_id: str
    reviewed_at: str
    expires_at: str | None = None
    revoked_at: str | None = None
    noncommercial_only: bool = False

    def __post_init__(self) -> None:
        for name in (
            "receipt_id", "document_id", "object_id", "textual_layer",
            "license_id", "rights_basis", "adjudicator_id",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TrainingRightsError(f"{name} must be non-empty")
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise TrainingRightsError("unsupported rights receipt schema_version")
        if not isinstance(self.noncommercial_only, bool):
            raise TrainingRightsError("noncommercial_only must be a boolean")
        if not re.fullmatch(r"manifest-sha256:[0-9a-f]{64}", self.source_version):
            raise TrainingRightsError("source_version must be an exact M1 manifest digest")
        if (not isinstance(self.source_lineage, tuple) or len(self.source_lineage) != 3
                or any(not isinstance(item, str) or not item.strip()
                       for item in self.source_lineage)):
            raise TrainingRightsError("source_lineage must bind work, edition, and witness")
        if self.object_kind not in {
            "project_transcription", "licensed_dataset_text",
            "public_domain_text", "database_text",
        }:
            raise TrainingRightsError("scans/facsimiles are not eligible model text objects")
        if self.decision != "approved":
            raise TrainingRightsError("rights decision is not approved")
        if "native_language_model_training" not in self.allowed_uses:
            raise TrainingRightsError("receipt does not explicitly permit native language model training")
        normalized_license = self.license_id.upper().replace(" ", "-")
        if self.noncommercial_only or "NONCOMMERCIAL" in normalized_license or "-NC-" in normalized_license:
            raise TrainingRightsError("non-commercial-only rights are not eligible for unrestricted training")
        if self.revoked_at is not None:
            raise TrainingRightsError("rights receipt has been revoked")
        if (not isinstance(self.allowed_uses, tuple) or
                any(not isinstance(item, str) or not item.strip() for item in self.allowed_uses)):
            raise TrainingRightsError("allowed_uses must be a tuple of non-empty strings")
        if len(set(self.allowed_uses)) != len(self.allowed_uses):
            raise TrainingRightsError("allowed_uses contains duplicates")
        if (not isinstance(self.reviewer_ids, tuple) or len(set(self.reviewer_ids)) < 2
                or any(not isinstance(item, str) or not item.strip() for item in self.reviewer_ids)):
            raise TrainingRightsError("rights review requires at least two distinct reviewers")
        if self.adjudicator_id in self.reviewer_ids:
            raise TrainingRightsError("rights adjudicator must be independent of the two reviewers")
        if not isinstance(self.evidence_uris, tuple) or not self.evidence_uris:
            raise TrainingRightsError("rights evidence URIs are required")
        for uri in self.evidence_uris:
            parsed = urlparse(uri)
            if parsed.scheme not in {"https", "http"} or not parsed.netloc:
                raise TrainingRightsError("rights evidence must use an absolute HTTP(S) URI")
        reviewed = self._validate_time(self.reviewed_at, "reviewed_at")
        if reviewed > datetime.now(timezone.utc):
            raise TrainingRightsError("reviewed_at cannot be in the future")
        if self.expires_at is not None:
            expiry = self._validate_time(self.expires_at, "expires_at")
            if expiry <= datetime.now(timezone.utc):
                raise TrainingRightsError("rights receipt has expired")

    @staticmethod
    def _validate_time(value: str, field: str) -> datetime:
        if not isinstance(value, str) or not value.strip():
            raise TrainingRightsError(f"{field} must be an ISO-8601 timestamp")
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise TrainingRightsError(f"{field} must be an ISO-8601 timestamp") from exc
        if parsed.tzinfo is None:
            raise TrainingRightsError(f"{field} must include an explicit timezone")
        return parsed.astimezone(timezone.utc)


def _receipt_from_json(payload: dict) -> TrainingRightsReceipt:
    if not isinstance(payload, dict):
        raise TrainingRightsError("rights receipt JSON must be an object")
    try:
        value = dict(payload)
        for field in ("source_lineage", "allowed_uses", "evidence_uris", "reviewer_ids"):
            value[field] = tuple(value[field])
        return TrainingRightsReceipt(**value)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, TrainingRightsError):
            raise
        raise TrainingRightsError(f"invalid rights receipt: {exc}") from exc


def load_training_rights_receipts(path: str | Path) -> dict[str, TrainingRightsReceipt]:
    source = Path(path)
    if not source.is_file():
        raise TrainingRightsError(f"rights receipt JSONL does not exist: {source}")
    receipts: dict[str, TrainingRightsReceipt] = {}
    receipt_ids: set[str] = set()
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            receipt = _receipt_from_json(json.loads(line))
        except (json.JSONDecodeError, TrainingRightsError) as exc:
            raise TrainingRightsError(f"invalid rights receipt at {source}:{line_number}: {exc}") from exc
        if receipt.document_id in receipts:
            raise TrainingRightsError(f"duplicate rights receipt for M1 document {receipt.document_id}")
        if receipt.receipt_id in receipt_ids:
            raise TrainingRightsError(f"duplicate rights receipt ID: {receipt.receipt_id}")
        receipts[receipt.document_id] = receipt
        receipt_ids.add(receipt.receipt_id)
    if not receipts:
        raise TrainingRightsError("rights receipt JSONL is empty")
    return receipts


def verify_training_rights_receipts(
    path: str | Path,
    *,
    required_documents: Mapping[str, tuple[str, tuple[str, str, str]]],
) -> tuple[TrainingRightsReceipt, ...]:
    """Require one approved receipt for each exact M1 document/version/lineage."""
    if not required_documents:
        raise TrainingRightsError("no M1 documents were supplied for rights verification")
    receipts = load_training_rights_receipts(path)
    required_ids = set(required_documents)
    supplied_ids = set(receipts)
    if supplied_ids != required_ids:
        raise TrainingRightsError(
            f"rights receipt coverage mismatch: missing={sorted(required_ids-supplied_ids)}, "
            f"extra={sorted(supplied_ids-required_ids)}"
        )
    verified = []
    for document_id in sorted(required_ids):
        expected_version, expected_lineage = required_documents[document_id]
        receipt = receipts[document_id]
        if receipt.document_id != document_id:
            raise TrainingRightsError("rights receipt document ID mismatch")
        if receipt.source_version != expected_version:
            raise TrainingRightsError(f"rights receipt M1 manifest mismatch: {document_id}")
        if receipt.source_lineage != expected_lineage:
            raise TrainingRightsError(f"rights receipt source lineage mismatch: {document_id}")
        verified.append(receipt)
    return tuple(verified)
