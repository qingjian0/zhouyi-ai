"""Fail-closed source-specific rights receipts for native language training.

Receipts are AI-reviewed internal project-use authorizations under owner delegation,
not grants of third-party rights or cryptographic identity proofs. They bind a
training-use decision to an exact immutable M1 document version and M2 lineage.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping
from urllib.parse import urlparse


class TrainingRightsError(ValueError):
    """Raised when an M1 text object lacks explicit training-use clearance."""


@dataclass(frozen=True)
class RightsAuthorizedSpan:
    """Exact M1 byte range covered by a source-specific rights receipt."""

    byte_start: int
    byte_end: int
    span_sha256: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.byte_start, bool) or not isinstance(self.byte_start, int)
            or isinstance(self.byte_end, bool) or not isinstance(self.byte_end, int)
            or self.byte_start < 0 or self.byte_end <= self.byte_start
        ):
            raise TrainingRightsError("authorized span requires a non-empty half-open byte range")
        if not isinstance(self.span_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.span_sha256):
            raise TrainingRightsError("authorized span SHA-256 must be lowercase hex")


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
    adjudicator_id: str | None
    reviewed_at: str
    expires_at: str | None = None
    revoked_at: str | None = None
    noncommercial_only: bool = False
    review_tier: str = "G2"
    # None means document-wide scope for legacy receipts; a tuple is fail-closed
    # byte-range scope and must be checked against every requested training span.
    authorized_spans: tuple[RightsAuthorizedSpan, ...] | None = None

    def __post_init__(self) -> None:
        for name in (
            "receipt_id", "document_id", "object_id", "textual_layer",
            "license_id", "rights_basis",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise TrainingRightsError(f"{name} must be non-empty")
        if isinstance(self.schema_version, bool) or self.schema_version not in {1, 2}:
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
        if (not isinstance(self.allowed_uses, tuple) or not self.allowed_uses
                or any(not isinstance(item, str) or not item.strip() for item in self.allowed_uses)):
            raise TrainingRightsError("allowed_uses must be a non-empty tuple of non-empty strings")
        if len(set(self.allowed_uses)) != len(self.allowed_uses):
            raise TrainingRightsError("allowed_uses contains duplicates")
        normalized_license = self.license_id.upper().replace(" ", "-")
        if self.noncommercial_only or "NONCOMMERCIAL" in normalized_license or "-NC-" in normalized_license:
            raise TrainingRightsError("non-commercial-only rights are not eligible for unrestricted training")
        if self.revoked_at is not None:
            raise TrainingRightsError("rights receipt has been revoked")
        if self.review_tier not in {"G1", "G2", "G3"}:
            raise TrainingRightsError("review_tier must be G1, G2, or G3")
        if (not isinstance(self.reviewer_ids, tuple)
                or any(not isinstance(item, str) or not item.strip() for item in self.reviewer_ids)
                or len(set(self.reviewer_ids)) != len(self.reviewer_ids)):
            raise TrainingRightsError("reviewer_ids must contain distinct non-empty AI identities")
        if any(not item.startswith("ai:") for item in self.reviewer_ids):
            raise TrainingRightsError("rights reviewer identities must use the ai: prefix")
        if self.review_tier == "G1":
            if len(self.reviewer_ids) != 1:
                raise TrainingRightsError("G1 rights review requires exactly one AI reviewer")
            if self.adjudicator_id is not None:
                raise TrainingRightsError("G1 rights review must not claim an adjudicator")
        else:
            if len(self.reviewer_ids) != 2:
                raise TrainingRightsError(f"{self.review_tier} rights review requires two distinct AI reviewers")
            if (not isinstance(self.adjudicator_id, str) or not self.adjudicator_id.strip()
                    or not self.adjudicator_id.startswith("ai:")):
                raise TrainingRightsError("G2/G3 rights review requires a separate AI adjudicator")
            if self.adjudicator_id in self.reviewer_ids:
                raise TrainingRightsError("rights adjudicator must be independent of the two AI reviewers")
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
        if self.schema_version == 1 and self.authorized_spans is not None:
            raise TrainingRightsError("schema_version 1 receipts cannot carry authorized_spans")
        if self.schema_version == 2 and self.authorized_spans is None:
            raise TrainingRightsError("schema_version 2 receipts require authorized_spans")
        if self.authorized_spans is not None:
            if not isinstance(self.authorized_spans, tuple) or not self.authorized_spans:
                raise TrainingRightsError("authorized_spans must be a non-empty tuple or null")
            if any(not isinstance(item, RightsAuthorizedSpan) for item in self.authorized_spans):
                raise TrainingRightsError("authorized_spans must contain RightsAuthorizedSpan values")
            ranges = [(item.byte_start, item.byte_end, item.span_sha256) for item in self.authorized_spans]
            if len(ranges) != len(set(ranges)):
                raise TrainingRightsError("authorized_spans contains duplicate ranges")
            ordered = sorted(self.authorized_spans, key=lambda item: (item.byte_start, item.byte_end))
            if any(left.byte_end > right.byte_start for left, right in zip(ordered, ordered[1:])):
                raise TrainingRightsError("authorized_spans must not overlap")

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
        if value.get("authorized_spans") is not None:
            value["authorized_spans"] = tuple(
                RightsAuthorizedSpan(**item) for item in value["authorized_spans"]
            )
        return TrainingRightsReceipt(**value)
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, TrainingRightsError):
            raise
        raise TrainingRightsError(f"invalid rights receipt: {exc}") from exc


def _parse_training_rights_receipts(raw: bytes, source: str) -> dict[str, TrainingRightsReceipt]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TrainingRightsError(f"rights receipt JSONL must be UTF-8: {source}") from exc
    receipts: dict[str, TrainingRightsReceipt] = {}
    receipt_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), 1):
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


def load_training_rights_receipts(path: str | Path) -> dict[str, TrainingRightsReceipt]:
    source = Path(path)
    if not source.is_file():
        raise TrainingRightsError(f"rights receipt JSONL does not exist: {source}")
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise TrainingRightsError(f"rights receipt JSONL cannot be read: {source}") from exc
    return _parse_training_rights_receipts(raw, str(source))




def _verify_training_rights_receipts_snapshot(
    path: str | Path,
    *,
    required_documents: Mapping[str, tuple[str, tuple[str, str, str]]],
    required_use: str,
    required_spans: Mapping[str, tuple[RightsAuthorizedSpan, ...]] | None = None,
) -> tuple[tuple[TrainingRightsReceipt, ...], str]:
    """Verify one immutable receipt-file snapshot and return its exact digest."""
    if not isinstance(required_use, str) or not required_use.strip():
        raise TrainingRightsError("required_use must be a non-empty permission name")
    if not required_documents:
        raise TrainingRightsError("no M1 documents were supplied for rights verification")
    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise TrainingRightsError(f"rights receipt JSONL cannot be read: {source}") from exc
    receipts = _parse_training_rights_receipts(raw, str(source))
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
        if required_use not in receipt.allowed_uses:
            raise TrainingRightsError(
                f"rights receipt does not explicitly permit {required_use}: {document_id}"
            )
        if receipt.authorized_spans is not None:
            requested = (required_spans or {}).get(document_id, ())
            if not requested:
                raise TrainingRightsError(
                    f"byte-range rights receipt requires explicit requested spans: {document_id}"
                )
            for requested_span in requested:
                if not isinstance(requested_span, RightsAuthorizedSpan):
                    raise TrainingRightsError("requested rights spans must use RightsAuthorizedSpan")
                if not any(
                    allowed.byte_start <= requested_span.byte_start
                    and allowed.byte_end >= requested_span.byte_end
                    for allowed in receipt.authorized_spans
                ):
                    raise TrainingRightsError(
                        f"rights receipt does not cover requested M1 byte range "
                        f"{requested_span.byte_start}:{requested_span.byte_end}: {document_id}"
                    )
        verified.append(receipt)
    return tuple(verified), hashlib.sha256(raw).hexdigest()


def verify_training_rights_receipts(
    path: str | Path,
    *,
    required_documents: Mapping[str, tuple[str, tuple[str, str, str]]],
    required_use: str = "native_language_model_training",
    required_spans: Mapping[str, tuple[RightsAuthorizedSpan, ...]] | None = None,
) -> tuple[TrainingRightsReceipt, ...]:
    """Require exact purpose, source identity, and requested byte-range coverage."""
    verified, _ = _verify_training_rights_receipts_snapshot(
        path, required_documents=required_documents, required_use=required_use,
        required_spans=required_spans,
    )
    return verified



def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_training_rights_for_admission_file(
    *,
    admission_path: str | Path,
    rights_receipts_path: str | Path,
    split: str,
    required_use: str = "native_language_model_training",
) -> dict:
    """Verify exact source rights and purpose for every M1 document referenced by M2 Gold spans.

    This reads only M2 admission metadata. It does not resolve any M1 text and
    must run before the M19/M1/M2 preflight that opens source bytes.
    """
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    # Import lazily to avoid a module cycle with the native admission layer.
    from prototype.classiang_native_admission import _m2_record_from_json

    admission_file = Path(admission_path)
    try:
        admission_raw = admission_file.read_bytes()
    except OSError as exc:
        raise TrainingRightsError(f"{split} admission file cannot be read: {admission_file}") from exc
    admission_digest = hashlib.sha256(admission_raw).hexdigest()
    try:
        admission_text = admission_raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TrainingRightsError(f"{split} admission file must be UTF-8: {admission_file}") from exc

    required_documents: dict[str, tuple[str, tuple[str, str, str]]] = {}
    required_spans: dict[str, list[RightsAuthorizedSpan]] = {}
    seen_examples: set[str] = set()
    for number, line in enumerate(admission_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            bundle = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingRightsError(
                f"invalid {split} admission JSON at line {number}: {exc}"
            ) from exc
        if not isinstance(bundle, dict) or not isinstance(bundle.get("example_id"), str):
            raise TrainingRightsError(f"invalid {split} admission bundle at line {number}")
        example_id = bundle["example_id"]
        if not example_id.strip() or example_id in seen_examples:
            raise TrainingRightsError(f"empty or duplicate {split} admission example {example_id!r}")
        seen_examples.add(example_id)
        if not isinstance(bundle.get("m2"), dict):
            raise TrainingRightsError(f"missing M2 record for {example_id}")
        try:
            record = _m2_record_from_json(bundle["m2"])
        except (TypeError, ValueError, KeyError) as exc:
            raise TrainingRightsError(f"invalid M2 record for {example_id}: {exc}") from exc
        if record.split.value != split or not record.gold_evidence_spans:
            raise TrainingRightsError(f"M2 split or Gold spans are invalid for {example_id}")
        lineage = tuple(record.source_lineage_ids)
        if len(lineage) != 3:
            raise TrainingRightsError(
                f"M2 source lineage must bind work/edition/witness: {example_id}"
            )
        # EvidenceRefs bind the immutable M1 chunks used for verification.
        # Training rights are narrower: a range-scoped receipt must cover every
        # exact GoldUnitEvidenceSpan that enters the training dataset.
        record_references = tuple(record.evidence_refs)
        if not record_references:
            raise TrainingRightsError(f"M2 record has no source EvidenceRefs for {example_id}")
        span_references = {span.evidence_ref for span in record.gold_evidence_spans}
        if not span_references <= set(record_references):
            raise TrainingRightsError(
                f"M2 Gold spans reference EvidenceRefs absent from the record: {example_id}"
            )
        for gold_span in record.gold_evidence_spans:
            required_spans.setdefault(gold_span.evidence_ref.document_id, []).append(
                RightsAuthorizedSpan(
                    byte_start=gold_span.byte_start,
                    byte_end=gold_span.byte_end,
                    span_sha256=gold_span.span_sha256,
                )
            )
        for reference in record_references:
            expected = (reference.source_version, lineage)
            previous = required_documents.setdefault(reference.document_id, expected)
            if previous != expected:
                raise TrainingRightsError(
                    f"conflicting source identity for M1 document {reference.document_id}"
                )
    if not seen_examples or not required_documents:
        raise TrainingRightsError(f"{split} admission contains no M2 Gold text spans")
    receipts, rights_digest = _verify_training_rights_receipts_snapshot(
        rights_receipts_path, required_documents=required_documents,
        required_use=required_use,
        required_spans={key: tuple(value) for key, value in required_spans.items()},
    )
    if _sha256_file(admission_file) != admission_digest:
        raise TrainingRightsError(
            f"{split} admission file changed during source-rights verification"
        )
    return {
        "split": split,
        "required_use": required_use,
        "receipt_ids": [receipt.receipt_id for receipt in receipts],
        "rights_file_sha256": rights_digest,
        "admission_file_sha256": admission_digest,
        "m1_document_count": len(required_documents),
    }


def run_training_rights_preflight(
    *,
    train_admission_path: str | Path,
    validation_admission_path: str | Path,
    test_admission_path: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    required_use: str = "native_language_model_training",
) -> dict:
    """Run purpose-specific rights checks in an isolated process before M1 text preflight."""
    command = [
        sys.executable, "-m", "prototype.training_rights_receipts", "preflight-rights",
        "--train-admission", str(train_admission_path),
        "--validation-admission", str(validation_admission_path),
        "--test-admission", str(test_admission_path),
        "--train-rights-receipts", str(train_rights_receipts_path),
        "--validation-rights-receipts", str(validation_rights_receipts_path),
        "--test-rights-receipts", str(test_rights_receipts_path),
        "--required-use", required_use,
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise TrainingRightsError("source-rights preflight rejected a split: " + detail)
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("source-rights preflight returned invalid JSON") from exc
    expected_splits = {"train", "validation", "test"}
    if (report.get("schema_version") != 1
            or report.get("required_use") != required_use
            or set(report.get("splits", {})) != expected_splits
            or set(report.get("rights_file_sha256", {})) != expected_splits
            or set(report.get("admission_file_sha256", {})) != expected_splits
            or any(
                report["splits"][split].get("required_use") != required_use
                or not report["splits"][split].get("receipt_ids")
                for split in expected_splits
            )):
        raise TrainingRightsError(
            "source-rights preflight did not attest all three immutable splits for the requested purpose"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    preflight = sub.add_parser("preflight-rights")
    for name in (
        "train-admission", "validation-admission", "test-admission",
        "train-rights-receipts", "validation-rights-receipts", "test-rights-receipts",
    ):
        preflight.add_argument("--" + name, required=True)
    preflight.add_argument("--required-use", required=False,
                           choices=("native_language_model_training", "native_structural_model_training"),
                           default="native_language_model_training")
    args = parser.parse_args(argv)
    splits = {
        "train": verify_training_rights_for_admission_file(
            admission_path=args.train_admission,
            rights_receipts_path=args.train_rights_receipts, split="train",
            required_use=args.required_use,
        ),
        "validation": verify_training_rights_for_admission_file(
            admission_path=args.validation_admission,
            rights_receipts_path=args.validation_rights_receipts, split="validation",
            required_use=args.required_use,
        ),
        "test": verify_training_rights_for_admission_file(
            admission_path=args.test_admission,
            rights_receipts_path=args.test_rights_receipts, split="test",
            required_use=args.required_use,
        ),
    }
    report = {
        "format": "zhouyi-ai.native-gold-rights-preflight",
        "schema_version": 1,
        "required_use": args.required_use,
        "splits": splits,
        "rights_file_sha256": {
            split: summary["rights_file_sha256"] for split, summary in splits.items()
        },
        "admission_file_sha256": {
            split: summary["admission_file_sha256"] for split, summary in splits.items()
        },
        "claim_boundary": (
            "Rights receipts are AI-reviewed source-specific project-use authorizations, "
            "not cryptographic proof of reviewer identity."
        ),
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
