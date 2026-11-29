"""Source-object rights receipts for non-M1/M2 Gold and graph training paths.

This contract is intentionally separate from training_rights_receipts.py:
the latter is keyed to immutable M1 documents and M2 work/edition/witness
lineage. This module covers manifest-v2 text sources and standalone
SymbolGraph/label inputs. Human receipts are auditable attestations, not
cryptographic proof of reviewer identity or legal advice.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence
from urllib.parse import urlparse


TEXT_PURPOSE = "classiang_text_span_training"
GRAPH_PURPOSE = "classiang_native_graph_label_training"
_SPLITS = {"train", "dev", "locked_test"}
_RECEIPT_SCOPE = _SPLITS | {"graph_input"}
_RECEIPT_FIELDS = {
    "schema_version", "receipt_id", "source_id", "source_family_id",
    "source_object_id", "source_version", "textual_layer",
    "edition_witness_id", "license_id", "decision", "allowed_uses",
    "split_scope", "rights_basis", "evidence_uris", "reviewer_ids",
    "adjudicator_id", "reviewed_at", "expires_at", "revoked_at",
    "noncommercial_only",
}
_TEXT_SOURCE_FIELDS = {
    "source_id", "source_family_id", "source_uri", "source_object_id",
    "source_version", "textual_layer", "edition_witness_id", "license_id",
}
_GRAPH_EVIDENCE_REQUIRED = {
    "evidence_id", "source_id", "source_family", "locator", "license_id",
    "reviewed", "source_object_id", "source_version", "textual_layer",
    "edition_witness_id",
}
_GRAPH_EVIDENCE_ALLOWED = _GRAPH_EVIDENCE_REQUIRED | {"source_object_id", "source_version", "textual_layer", "edition_witness_id"}


class SourceRightsError(ValueError):
    """Raised when a source-specific receipt cannot authorize an input."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: Any, where: str, *, prefix: str = "") -> str:
    if not isinstance(value, str) or not re.fullmatch(
        re.escape(prefix) + r"[0-9a-f]{64}", value
    ):
        raise SourceRightsError(f"{where} must be {prefix}followed by a lowercase SHA-256 digest")
    return value


def _nonempty(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SourceRightsError(f"{where} must be non-empty text")
    return value.strip()


def _https_uri(value: Any, where: str) -> str:
    text = _nonempty(value, where)
    parsed = urlparse(text)
    if parsed.scheme not in {"https", "http"} or not parsed.netloc:
        raise SourceRightsError(f"{where} must be an absolute HTTP(S) URI")
    return text


def _timestamp(value: Any, where: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise SourceRightsError(f"{where} must be an ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SourceRightsError(f"{where} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise SourceRightsError(f"{where} must include an explicit timezone")
    return parsed.astimezone(timezone.utc)


def _safe_child(root: Path, relative: Any, where: str) -> tuple[str, Path]:
    raw = _nonempty(relative, where)
    candidate = Path(raw)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise SourceRightsError(f"{where} must be a safe relative path")
    resolved = (root / candidate).resolve()
    if root not in resolved.parents:
        raise SourceRightsError(f"{where} escapes its manifest directory")
    if not resolved.is_file():
        raise SourceRightsError(f"{where} does not identify a readable file")
    return raw, resolved


def _parse_jsonl(raw: bytes, source: str, *, allow_empty: bool = False) -> list[dict[str, Any]]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SourceRightsError(f"rights receipts must be UTF-8 JSONL: {source}") from exc
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    receipt_ids: set[str] = set()
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SourceRightsError(
                f"invalid rights receipt JSON at {source}:{line_number}"
            ) from exc
        if not isinstance(row, dict) or set(row) != _RECEIPT_FIELDS:
            raise SourceRightsError(
                f"rights receipt at {source}:{line_number} must contain exactly "
                f"{', '.join(sorted(_RECEIPT_FIELDS))}"
            )
        if isinstance(row["schema_version"], bool) or row["schema_version"] != 1:
            raise SourceRightsError("unsupported source-rights receipt schema_version")
        receipt_id = _nonempty(row["receipt_id"], "receipt_id")
        source_id = _nonempty(row["source_id"], "source_id")
        scope = _nonempty(row["split_scope"], "split_scope")
        if scope not in _RECEIPT_SCOPE:
            raise SourceRightsError(f"unsupported split_scope: {scope}")
        key = (source_id, scope)
        if key in seen:
            raise SourceRightsError(f"duplicate receipt coverage for {source_id}/{scope}")
        if receipt_id in receipt_ids:
            raise SourceRightsError(f"duplicate rights receipt ID: {receipt_id}")
        seen.add(key)
        receipt_ids.add(receipt_id)

        for field in (
            "source_family_id", "source_object_id", "textual_layer",
            "edition_witness_id", "license_id", "rights_basis",
            "adjudicator_id",
        ):
            _nonempty(row[field], field)
        _sha256_text(row["source_version"], "source_version", prefix="sha256:")
        if row["decision"] != "approved":
            raise SourceRightsError(f"source rights are not approved: {source_id}/{scope}")
        uses = row["allowed_uses"]
        if (not isinstance(uses, list) or not uses
                or any(not isinstance(item, str) or not item.strip() for item in uses)
                or len(set(uses)) != len(uses)):
            raise SourceRightsError("allowed_uses must be a non-empty unique string list")
        uris = row["evidence_uris"]
        if not isinstance(uris, list) or not uris:
            raise SourceRightsError("rights evidence_uris must be a non-empty list")
        for uri in uris:
            _https_uri(uri, "rights evidence URI")
        reviewers = row["reviewer_ids"]
        if (not isinstance(reviewers, list)
                or any(not isinstance(item, str) or not item.strip() for item in reviewers)
                or len(set(reviewers)) < 2):
            raise SourceRightsError("rights review requires at least two distinct reviewers")
        if row["adjudicator_id"] in reviewers:
            raise SourceRightsError("rights adjudicator must be independent of both reviewers")
        if not isinstance(row["noncommercial_only"], bool):
            raise SourceRightsError("noncommercial_only must be boolean")
        normalized_license = row["license_id"].upper().replace(" ", "-")
        if (row["noncommercial_only"] or "-NC-" in normalized_license
                or normalized_license.endswith("-NC") or "NONCOMMERCIAL" in normalized_license):
            raise SourceRightsError("non-commercial-only sources cannot enter this training path")
        reviewed_at = _timestamp(row["reviewed_at"], "reviewed_at")
        now = datetime.now(timezone.utc)
        if reviewed_at > now:
            raise SourceRightsError("reviewed_at cannot be in the future")
        if row["expires_at"] is not None:
            if _timestamp(row["expires_at"], "expires_at") <= now:
                raise SourceRightsError("source-rights receipt has expired")
        if row["revoked_at"] is not None:
            _timestamp(row["revoked_at"], "revoked_at")
            raise SourceRightsError("source-rights receipt has been revoked")
        rows.append(row)
    if not rows and not allow_empty:
        raise SourceRightsError("source-rights receipt JSONL is empty")
    return rows


def _verify_receipt_identity(
    receipt: dict[str, Any], source: dict[str, str], *,
    scope: str, purpose: str,
) -> None:
    expected = {
        "source_id": source["source_id"],
        "source_family_id": source["source_family_id"],
        "source_object_id": source["source_object_id"],
        "source_version": source["source_version"],
        "textual_layer": source["textual_layer"],
        "edition_witness_id": source["edition_witness_id"],
        "license_id": source["license_id"],
    }
    for field, value in expected.items():
        if receipt[field] != value:
            raise SourceRightsError(
                f"rights receipt {receipt['receipt_id']} does not match {field} "
                f"for source {source['source_id']}"
            )
    if receipt["split_scope"] != scope:
        raise SourceRightsError("rights receipt split scope mismatch")
    if receipt["allowed_uses"] != [purpose]:
        raise SourceRightsError(
            f"rights receipt {receipt['receipt_id']} must authorize only {purpose}"
        )


def verify_manifest_source_rights(
    manifest_path: str | Path, *,
    expected_manifest_sha256: str | None = None,
    expected_rights_receipts_sha256: str | None = None,
    required_split: str | None = None,
) -> dict[str, Any]:
    """Verify source/object rights from manifest metadata before reading dataset text."""
    if required_split is not None and required_split not in _SPLITS:
        raise SourceRightsError("required_split must be train, dev, or locked_test")
    manifest_file = Path(manifest_path).resolve()
    try:
        manifest_raw = manifest_file.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourceRightsError("manifest must be readable UTF-8 JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 2:
        raise SourceRightsError("source-rights preflight requires manifest schema_version 2")
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    if expected_manifest_sha256 and manifest_digest != expected_manifest_sha256:
        raise SourceRightsError("manifest changed after source-rights preflight")

    rights_descriptor = manifest.get("rights_receipts")
    if (not isinstance(rights_descriptor, dict)
            or set(rights_descriptor) != {"path", "sha256"}):
        raise SourceRightsError("manifest must reference a source-specific rights_receipts file")
    rights_relative, rights_file = _safe_child(
        manifest_file.parent, rights_descriptor["path"], "rights_receipts.path"
    )
    expected_rights_digest = _sha256_text(
        rights_descriptor["sha256"], "rights_receipts.sha256"
    )
    if expected_rights_receipts_sha256 and expected_rights_digest != expected_rights_receipts_sha256:
        raise SourceRightsError("manifest rights-receipt digest differs from the sealed snapshot")
    try:
        rights_raw = rights_file.read_bytes()
    except OSError as exc:
        raise SourceRightsError("rights receipt file cannot be read") from exc
    rights_digest = hashlib.sha256(rights_raw).hexdigest()
    if rights_digest != expected_rights_digest:
        raise SourceRightsError("rights receipt file SHA-256 mismatch")
    receipts = _parse_jsonl(rights_raw, str(rights_file))

    sources_raw = manifest.get("sources")
    groups_raw = manifest.get("groups")
    if not isinstance(sources_raw, list) or not sources_raw:
        raise SourceRightsError("manifest sources must be a non-empty list")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise SourceRightsError("manifest groups must be a non-empty list")

    sources: dict[str, dict[str, str]] = {}
    source_object_owners: dict[tuple[str, str, str, str], str] = {}
    for index, row in enumerate(sources_raw):
        if not isinstance(row, dict) or set(row) != _TEXT_SOURCE_FIELDS:
            raise SourceRightsError(
                f"sources[{index}] must contain exact source-object identity metadata; "
                "legacy license booleans are not accepted"
            )
        source_id = _nonempty(row["source_id"], f"sources[{index}].source_id")
        if source_id in sources:
            raise SourceRightsError(f"duplicate source_id: {source_id}")
        _https_uri(row["source_uri"], f"sources[{index}].source_uri")
        normalized = {
            field: _nonempty(row[field], f"sources[{index}].{field}")
            for field in _TEXT_SOURCE_FIELDS
        }
        _sha256_text(normalized["source_version"], f"sources[{index}].source_version", prefix="sha256:")
        immutable_identity = (
            normalized["source_object_id"], normalized["source_version"],
            normalized["textual_layer"], normalized["edition_witness_id"],
        )
        owner = source_object_owners.setdefault(immutable_identity, source_id)
        if owner != source_id:
            raise SourceRightsError(
                f"one immutable source object is aliased by multiple source IDs: {owner}, {source_id}"
            )
        sources[source_id] = normalized

    required: set[tuple[str, str]] = set()
    group_ids: set[str] = set()
    for index, row in enumerate(groups_raw):
        if not isinstance(row, dict):
            raise SourceRightsError(f"groups[{index}] must be an object")
        group_id = _nonempty(row.get("group_id"), f"groups[{index}].group_id")
        source_id = _nonempty(row.get("source_id"), f"groups[{index}].source_id")
        split = _nonempty(row.get("split"), f"groups[{index}].split")
        if group_id in group_ids:
            raise SourceRightsError(f"duplicate group_id: {group_id}")
        group_ids.add(group_id)
        if source_id not in sources:
            raise SourceRightsError(f"group {group_id} references unknown source_id")
        if split not in _SPLITS:
            raise SourceRightsError(f"group {group_id} has invalid split")
        required.add((source_id, split))

    supplied = {(row["source_id"], row["split_scope"]) for row in receipts}
    if supplied != required:
        missing = sorted(required - supplied)
        extra = sorted(supplied - required)
        raise SourceRightsError(
            f"source-rights coverage mismatch: missing={missing}, extra={extra}"
        )
    for receipt in receipts:
        source_id = receipt["source_id"]
        _verify_receipt_identity(
            receipt, sources[source_id], scope=receipt["split_scope"],
            purpose=TEXT_PURPOSE,
        )

    if (sha256_file(manifest_file) != manifest_digest
            or sha256_file(rights_file) != rights_digest):
        raise SourceRightsError("manifest or rights receipts changed during preflight")
    scoped_receipts = [
        row for row in receipts
        if required_split is None or row["split_scope"] == required_split
    ]
    return {
        "format": "zhouyi-ai.source-rights-preflight",
        "schema_version": 1,
        "input_profile": "manifest_v2_text_gold",
        "required_use": TEXT_PURPOSE,
        "required_split": required_split,
        "manifest_sha256": manifest_digest,
        "rights_receipts_path": rights_relative,
        "rights_receipts_sha256": rights_digest,
        "source_split_count": len(required),
        "receipt_ids": [row["receipt_id"] for row in scoped_receipts],
        "claim_boundary": (
            "Source-specific rights receipts are human-reviewed attestations, "
            "not cryptographic proof of reviewer identity or independent legal verification."
        ),
    }


def verify_graph_source_rights(
    graph_paths: Sequence[str | Path], labels_paths: Sequence[str | Path], *,
    rights_receipts_path: str | Path,
) -> dict[str, Any]:
    """Verify all source objects read by standalone graph/label training inputs."""
    if not graph_paths or len(graph_paths) != len(labels_paths):
        raise SourceRightsError("graph and label inputs must be non-empty matched lists")
    graph_inputs: list[dict[str, str]] = []
    source_objects: dict[str, dict[str, str]] = {}
    immutable_object_owners: dict[tuple[str, str, str, str], str] = {}

    for index, (graph_path, labels_path) in enumerate(zip(graph_paths, labels_paths)):
        graph_file = Path(graph_path).resolve()
        labels_file = Path(labels_path).resolve()
        try:
            graph_raw = graph_file.read_bytes()
            graph = json.loads(graph_raw.decode("utf-8"))
            labels_raw = labels_file.read_bytes()
            labels_text = labels_raw.decode("utf-8")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceRightsError(f"graph/label input {index} must be readable UTF-8") from exc
        if (not isinstance(graph, dict) or graph.get("schema_version") != 1
                or graph.get("input_profile") != "source_rights_admitted"):
            raise SourceRightsError(
                f"graph input {index} must declare input_profile=source_rights_admitted"
            )
        evidence_rows = graph.get("evidence")
        if not isinstance(evidence_rows, list) or not evidence_rows:
            raise SourceRightsError(f"graph input {index} must contain evidence")
        evidence_ids: set[str] = set()
        for number, row in enumerate(evidence_rows):
            if not isinstance(row, dict) or not _GRAPH_EVIDENCE_REQUIRED <= set(row):
                raise SourceRightsError(
                    f"graph evidence {index}:{number} lacks source-object identity metadata"
                )
            if set(row) - _GRAPH_EVIDENCE_ALLOWED:
                raise SourceRightsError(f"graph evidence {index}:{number} has unsupported fields")
            evidence_id = _nonempty(row["evidence_id"], "evidence_id")
            if evidence_id in evidence_ids:
                raise SourceRightsError(f"duplicate evidence_id in graph: {evidence_id}")
            evidence_ids.add(evidence_id)
            if row["reviewed"] is not True:
                raise SourceRightsError("unreviewed graph evidence cannot enter source-derived training")
            source_id = _nonempty(row["source_id"], "source_id")
            identity = {
                "source_id": source_id,
                "source_family_id": _nonempty(row["source_family"], "source_family"),
                "source_object_id": _nonempty(row["source_object_id"], "source_object_id"),
                "source_version": _nonempty(row["source_version"], "source_version"),
                "textual_layer": _nonempty(row["textual_layer"], "textual_layer"),
                "edition_witness_id": _nonempty(row["edition_witness_id"], "edition_witness_id"),
                "license_id": _nonempty(row["license_id"], "license_id"),
            }
            _sha256_text(identity["source_version"], "source_version", prefix="sha256:")
            immutable_identity = (
                identity["source_object_id"], identity["source_version"],
                identity["textual_layer"], identity["edition_witness_id"],
            )
            owner = immutable_object_owners.setdefault(immutable_identity, source_id)
            if owner != source_id:
                raise SourceRightsError(
                    f"one immutable graph source object is aliased by multiple source IDs: {owner}, {source_id}"
                )
            previous = source_objects.setdefault(source_id, identity)
            if previous != identity:
                raise SourceRightsError(f"graph source_id {source_id} maps to conflicting source objects")
        for line_number, line in enumerate(labels_text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                label = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SourceRightsError(f"invalid label JSON at {labels_file}:{line_number}") from exc
            if not isinstance(label, dict) or not isinstance(label.get("evidence_ids"), list):
                raise SourceRightsError(f"label at {labels_file}:{line_number} lacks evidence_ids")
            referenced = label["evidence_ids"]
            if (not referenced or any(not isinstance(item, str) or not item for item in referenced)
                    or len(set(referenced)) != len(referenced)):
                raise SourceRightsError(f"label at {labels_file}:{line_number} has invalid evidence_ids")
            if not set(referenced) <= evidence_ids:
                raise SourceRightsError(f"label at {labels_file}:{line_number} references evidence absent from graph")
        graph_inputs.append({
            "graph_path": str(graph_file),
            "graph_sha256": hashlib.sha256(graph_raw).hexdigest(),
            "labels_path": str(labels_file),
            "labels_sha256": hashlib.sha256(labels_raw).hexdigest(),
        })

    rights_file = Path(rights_receipts_path).resolve()
    try:
        rights_raw = rights_file.read_bytes()
    except OSError as exc:
        raise SourceRightsError("graph source-rights receipt file cannot be read") from exc
    receipts = _parse_jsonl(rights_raw, str(rights_file), allow_empty=True)
    required_sources = set(source_objects)
    supplied_sources = {
        row["source_id"] for row in receipts if row["split_scope"] == "graph_input"
    }
    if any(row["split_scope"] != "graph_input" for row in receipts):
        raise SourceRightsError("graph receipt file may contain only graph_input scope")
    if supplied_sources != required_sources:
        raise SourceRightsError(
            f"graph rights coverage mismatch: missing={sorted(required_sources-supplied_sources)}, "
            f"extra={sorted(supplied_sources-required_sources)}"
        )
    for receipt in receipts:
        _verify_receipt_identity(
            receipt, source_objects[receipt["source_id"]],
            scope="graph_input", purpose=GRAPH_PURPOSE,
        )

    for item in graph_inputs:
        if (sha256_file(item["graph_path"]) != item["graph_sha256"]
                or sha256_file(item["labels_path"]) != item["labels_sha256"]):
            raise SourceRightsError("graph or label input changed during source-rights preflight")
    rights_digest = hashlib.sha256(rights_raw).hexdigest()
    if sha256_file(rights_file) != rights_digest:
        raise SourceRightsError("graph rights receipts changed during preflight")
    return {
        "format": "zhouyi-ai.source-rights-preflight",
        "schema_version": 1,
        "input_profile": "source_rights_admitted_graph",
        "required_use": GRAPH_PURPOSE,
        "graph_inputs": graph_inputs,
        "rights_receipts_path": str(rights_file),
        "rights_receipts_sha256": rights_digest,
        "source_count": len(required_sources),
        "receipt_ids": [row["receipt_id"] for row in receipts],
        "claim_boundary": (
            "Graph source-rights receipts bind every evidence source loaded by the CLI. "
            "They are human-reviewed attestations, not cryptographic proof of reviewer identity."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("preflight-manifest")
    manifest.add_argument("--manifest", required=True)
    graph = sub.add_parser("preflight-graph")
    graph.add_argument("--graph", action="append", required=True)
    graph.add_argument("--labels", action="append", required=True)
    graph.add_argument("--rights-receipts", required=True)
    args = parser.parse_args(argv)
    if args.command == "preflight-manifest":
        report = verify_manifest_source_rights(args.manifest)
    else:
        report = verify_graph_source_rights(
            args.graph, args.labels, rights_receipts_path=args.rights_receipts,
        )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
