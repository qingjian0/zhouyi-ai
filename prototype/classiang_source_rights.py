"""Source-object rights receipts for non-M1/M2 Classiang Gold inputs.

These receipts are AI-reviewed internal project-use authorizations under owner delegation. They bind a source identity,
immutable source-object digest, textual layer and edition/witness lineage to
an explicit training purpose; they do not cryptographically prove reviewer
identity or the truth of a license interpretation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from typing import Any

TEXT_SPAN_TRAINING = "classiang_text_span_training"
NATIVE_GRAPH_TRAINING = "classiang_native_graph_training"
NATIVE_GRAPH_CANDIDATE_EXPORT = "classiang_native_graph_candidate_export"
_ALLOWED_TEXTUAL_LAYERS = {
    "received-base-text-only", "diplomatic-transcription",
    "critical-edition-text", "normalized-text",
}

_RECEIPT_KEYS = {
    "schema_version", "receipt_id", "source_id", "source_family_id",
    "source_uri", "source_object_path", "source_object_id", "source_content_sha256",
    "textual_layer", "edition_or_witness_id", "license_id", "decision",
    "split_scope", "allowed_uses", "rights_basis", "evidence_uris", "reviewer_ids",
    "adjudicator_id", "reviewed_at", "expires_at", "revoked_at",
    "noncommercial_only",
}
_SOURCE_KEYS = {
    "source_id", "source_family_id", "source_uri", "source_object_path",
    "source_object_id", "source_content_sha256", "textual_layer", "license_id",
    "edition_or_witness_id",
}


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be non-empty text")
    return value.strip()


def _digest(value: Any, where: str) -> str:
    value = _text(value, where)
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{where} must be a lowercase SHA-256 digest")
    return value


def _timestamp(value: Any, where: str, *, nullable: bool = False):
    if value is None and nullable:
        return None
    raw = _text(value, where)
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{where} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{where} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _http_uri(value: Any, where: str) -> str:
    uri = _text(value, where)
    parsed = urlparse(uri)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{where} must be an HTTP(S) URI")
    return uri


def validate_source_receipts(
    *,
    sources: list[dict[str, Any]],
    receipts_path: str | Path,
    expected_sha256: str,
    required_use: str,
    base_dir: str | Path,
    required_scopes: dict[str, str] | None = None,
    review_tier_by_source: dict[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate exact source coverage and return the parsed immutable snapshot."""
    if required_use not in {TEXT_SPAN_TRAINING, NATIVE_GRAPH_TRAINING, NATIVE_GRAPH_CANDIDATE_EXPORT}:
        raise ValueError("unsupported source-rights training purpose")
    receipt_file = Path(receipts_path).resolve()
    raw = receipt_file.read_bytes()
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != _digest(expected_sha256, "rights_receipts.sha256"):
        raise ValueError("source rights receipt file SHA-256 mismatch")
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("rights validation clock must be timezone-aware")
    current = current.astimezone(timezone.utc)

    source_map: dict[str, dict[str, Any]] = {}
    source_paths: list[Path] = []
    immutable_object_owners: dict[str, str] = {}
    for index, source in enumerate(sources):
        if not isinstance(source, dict) or set(source) != _SOURCE_KEYS:
            raise ValueError(f"sources[{index}] must contain exactly the source-object identity fields")
        source_id = _text(source["source_id"], f"sources[{index}].source_id")
        if source_id in source_map:
            raise ValueError(f"duplicate source_id: {source_id}")
        source_map[source_id] = source
        immutable_object_id = _text(
            source["source_object_id"], f"source {source_id}.source_object_id",
        )
        owner = immutable_object_owners.setdefault(immutable_object_id, source_id)
        if owner != source_id:
            raise ValueError(
                f"one immutable source object is aliased by multiple source IDs: {owner}, {source_id}"
            )
        for key in _SOURCE_KEYS - {"source_content_sha256"}:
            _text(source[key], f"source {source_id}.{key}")
        source_path_raw = _text(source["source_object_path"], f"source {source_id}.source_object_path")
        source_relative = Path(source_path_raw)
        if source_relative.is_absolute() or ".." in source_relative.parts:
            raise ValueError(f"source {source_id} object path must be a safe relative path")
        source_path = (Path(base_dir).resolve() / source_relative).resolve()
        if Path(base_dir).resolve() not in source_path.parents:
            raise ValueError(f"source {source_id} object path escapes the manifest directory")
        if any(source_path == previous or (
            source_path.exists() and previous.exists() and source_path.samefile(previous)
        ) for previous in source_paths):
            raise ValueError("each source_id must bind a distinct transcription object file")
        source_paths.append(source_path)
        source_bytes = source_path.read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != _digest(
            source["source_content_sha256"], f"source {source_id}.source_content_sha256",
        ):
            raise ValueError(f"source {source_id} object content digest mismatch")
        try:
            source_text = source_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"source {source_id} object must be UTF-8 transcription text") from exc
        if not source_text.strip() or "\x00" in source_text:
            raise ValueError(f"source {source_id} object must contain non-empty UTF-8 text")
        _http_uri(source["source_uri"], f"source {source_id}.source_uri")
        if source["textual_layer"] not in _ALLOWED_TEXTUAL_LAYERS:
            raise ValueError(f"source {source_id} is not an eligible transcription text layer")
        if "NC" in str(source["license_id"]).upper() or "NONCOMMERCIAL" in str(source["license_id"]).upper():
            raise ValueError(f"source {source_id} has a non-commercial-only license scope")

    if required_scopes is not None:
        if set(required_scopes) != set(source_map):
            raise ValueError("source split-scope coverage must exactly match declared source IDs")
        if any(scope not in {"train", "dev", "locked_test", "graph_input"} for scope in required_scopes.values()):
            raise ValueError("source split scopes must be train, dev, locked_test, or graph_input")

    receipt_map: dict[str, dict[str, Any]] = {}
    receipt_ids: set[str] = set()
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("source rights receipts must be UTF-8 JSONL") from exc
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"blank source rights receipt line {line_number}")
        try:
            receipt = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid source rights receipt JSON at line {line_number}") from exc
        if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
            raise ValueError(f"source rights receipt line {line_number} has an invalid schema")
        if receipt["schema_version"] != 1 or isinstance(receipt["schema_version"], bool):
            raise ValueError(f"unsupported source rights receipt schema at line {line_number}")
        receipt_id = _text(receipt["receipt_id"], f"receipt line {line_number}.receipt_id")
        source_id = _text(receipt["source_id"], f"receipt line {line_number}.source_id")
        if receipt_id in receipt_ids:
            raise ValueError(f"duplicate source rights receipt_id: {receipt_id}")
        if source_id in receipt_map:
            raise ValueError(f"duplicate source rights receipt for {source_id}")
        if source_id not in source_map:
            raise ValueError(f"extra source rights receipt for unknown source {source_id}")
        source = source_map[source_id]
        for key in _SOURCE_KEYS:
            expected = source[key]
            actual = receipt[key]
            if key == "source_content_sha256":
                expected = _digest(expected, f"source {source_id}.{key}")
                actual = _digest(actual, f"receipt {receipt_id}.{key}")
            else:
                expected = _text(expected, f"source {source_id}.{key}")
                actual = _text(actual, f"receipt {receipt_id}.{key}")
            if actual != expected:
                raise ValueError(f"source rights receipt {receipt_id} does not match {source_id}.{key}")

        if receipt["decision"] != "approved":
            raise ValueError(f"source rights receipt {receipt_id} is not approved")
        split_scope = _text(receipt["split_scope"], f"receipt {receipt_id}.split_scope")
        if split_scope not in {"train", "dev", "locked_test", "graph_input"}:
            raise ValueError(f"source rights receipt {receipt_id} has an unsupported split_scope")
        if required_scopes is not None and split_scope != required_scopes[source_id]:
            raise ValueError(
                f"source rights receipt {receipt_id} is scoped to {split_scope}, "
                f"not required split {required_scopes[source_id]}"
            )
        uses = receipt["allowed_uses"]
        if (not isinstance(uses, list) or not uses
                or any(not isinstance(item, str) or not item.strip() for item in uses)
                or len(uses) != len(set(uses))):
            raise ValueError(f"source rights receipt {receipt_id} has invalid allowed_uses")
        if required_use not in uses:
            raise ValueError(f"source {source_id} is not authorized for {required_use}")
        _text(receipt["rights_basis"], f"receipt {receipt_id}.rights_basis")
        evidence = receipt["evidence_uris"]
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"source rights receipt {receipt_id} requires evidence_uris")
        for index, uri in enumerate(evidence):
            _http_uri(uri, f"receipt {receipt_id}.evidence_uris[{index}]")
        review_tier = (review_tier_by_source or {}).get(source_id, "G3")
        if review_tier not in {"G1", "G2", "G3"}:
            raise ValueError(f"source {source_id} has an unsupported Gold review tier")
        reviewers = receipt["reviewer_ids"]
        if (not isinstance(reviewers, list)
                or any(not isinstance(item, str) or not item.strip() for item in reviewers)
                or len(set(reviewers)) != len(reviewers)):
            raise ValueError(f"source rights receipt {receipt_id} has invalid reviewer_ids")
        if any(not item.startswith("ai:") for item in reviewers):
            raise ValueError(f"source rights receipt {receipt_id} reviewer identities must use the ai: prefix")
        if review_tier == "G1":
            if len(reviewers) != 1:
                raise ValueError(f"source rights receipt {receipt_id} G1 requires one reviewer")
            if receipt["adjudicator_id"] is not None:
                raise ValueError(f"source rights receipt {receipt_id} G1 must not claim an adjudicator")
        else:
            if len(reviewers) != 2:
                raise ValueError(f"source rights receipt {receipt_id} {review_tier} requires two distinct reviewers")
            adjudicator = _text(receipt["adjudicator_id"], f"receipt {receipt_id}.adjudicator_id")
            if not adjudicator.startswith("ai:"):
                raise ValueError(f"source rights receipt {receipt_id} adjudicator identity must use the ai: prefix")
            if adjudicator in reviewers:
                raise ValueError(f"source rights receipt {receipt_id} requires an independent adjudicator")
        reviewed_at = _timestamp(receipt["reviewed_at"], f"receipt {receipt_id}.reviewed_at")
        expires_at = _timestamp(receipt["expires_at"], f"receipt {receipt_id}.expires_at", nullable=True)
        revoked_at = _timestamp(receipt["revoked_at"], f"receipt {receipt_id}.revoked_at", nullable=True)
        if reviewed_at > current:
            raise ValueError(f"source rights receipt {receipt_id} has a future review timestamp")
        if expires_at is not None and current >= expires_at:
            raise ValueError(f"source rights receipt {receipt_id} has expired")
        if revoked_at is not None and revoked_at <= current:
            raise ValueError(f"source rights receipt {receipt_id} has been revoked")
        if not isinstance(receipt["noncommercial_only"], bool):
            raise ValueError(f"source rights receipt {receipt_id}.noncommercial_only must be boolean")
        if receipt["noncommercial_only"]:
            raise ValueError(f"source rights receipt {receipt_id} is non-commercial-only")
        receipt_ids.add(receipt_id)
        receipt_map[source_id] = receipt

    if set(receipt_map) != set(source_map):
        missing = sorted(set(source_map) - set(receipt_map))
        raise ValueError(f"missing source rights receipts: {', '.join(missing)}")
    return {
        "required_use": required_use,
        "rights_file_sha256": actual_sha256,
        "receipt_ids": sorted(receipt_ids),
        "source_ids": sorted(source_map),
        "receipts_by_source": receipt_map,
        "review_tier_by_source": dict(review_tier_by_source or {}),
    }
