"""Auditable Gold admission for source-grounded Classiang corpora.

The v3 manifest stores train, dev and locked-test records in separate files and binds every example to exact UTF-8 byte offsets in a rights-reviewed source transcription object.
The validator is intended to run as a short-lived gate process; a trainer must
load only train/dev files and delegate locked-test evaluation to another
process after checkpoint sealing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from prototype.classiang_learning import load_records
from prototype.classiang_source_rights import (
    NATIVE_GRAPH_CANDIDATE_EXPORT, TEXT_SPAN_TRAINING, validate_source_receipts,
)

_SPLITS = ("train", "dev", "locked_test")
_TOP_KEYS = {"schema_version", "datasets", "split_policy", "sources", "groups", "rights_receipts"}
_TIERED_TOP_KEYS = _TOP_KEYS | {"tier_policy"}
_GROUP_KEYS_V3 = {"group_id", "source_id", "split", "annotation_status"}
_GROUP_KEYS_V4 = _GROUP_KEYS_V3 | {
    "admission_tier", "reviewer_ids", "adjudicator_id",
    "context_reviewed", "witness_verified",
}
_TIER_RANK = {"G1": 1, "G2": 2, "G3": 3}
_AI_ATTESTATION_KEYS = {
    "role", "reviewer_id", "provider", "model_id", "model_version",
    "invocation_id", "prompt_sha256", "input_sha256", "output_sha256",
    "reviewed_at", "prior_reviews_visible", "result",
}
_AI_RESULT_KEYS = {
    "decision", "claim", "text_layer", "shared_basis", "non_shared_basis",
    "scope_conditions", "required_invariants", "known_counterexamples",
    "causal_status", "evidence_refs", "rationale",
}
_AI_ADJUDICATION_RESULT_KEYS = _AI_RESULT_KEYS | {
    "relation_families", "ordered_relation_ids", "order_evidence_refs",
    "annotation_schema_version",
}
_AI_DECISIONS = {"accept", "reject", "conditional", "abstain"}
_AI_CAUSAL = {
    "symbolic", "normative", "co_occurrence", "correlational",
    "mechanistic_hypothesis", "intervention_supported", "unknown",
}


def _object(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must contain exactly: {', '.join(sorted(keys))}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be non-empty text")
    return value.strip()


def _sha256(value: Any, where: str) -> str:
    value = _text(value, where)
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{where} must be a lowercase SHA-256 digest")
    return value


def _same_file(left: Path, right: Path) -> bool:
    """Return whether two existing paths resolve to the same physical file."""
    try:
        return left.samefile(right)
    except OSError:
        return False


def _safe_dataset_path(manifest_dir: Path, value: Any, where: str) -> tuple[str, Path]:
    relative = _text(value, f"{where}.path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{where}.path must be a safe relative path")
    resolved = (manifest_dir / candidate).resolve()
    if manifest_dir not in resolved.parents:
        raise ValueError(f"{where}.path escapes the manifest directory")
    return relative, resolved


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_ai_result(result: Any, where: str, *, adjudicator: bool = False) -> None:
    keys = _AI_ADJUDICATION_RESULT_KEYS if adjudicator else _AI_RESULT_KEYS
    row = _object(result, keys, where)
    for key in ("claim", "text_layer", "rationale"):
        _text(row[key], f"{where}.{key}")
    if not isinstance(row["decision"], str) or row["decision"] not in _AI_DECISIONS:
        raise ValueError(f"{where}.decision is unsupported")
    if not isinstance(row["causal_status"], str) or row["causal_status"] not in _AI_CAUSAL:
        raise ValueError(f"{where}.causal_status is unsupported")
    for key in (
        "shared_basis", "non_shared_basis", "scope_conditions",
        "required_invariants", "known_counterexamples", "evidence_refs",
    ):
        values = row[key]
        if (not isinstance(values, list)
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(values) != len(set(values))):
            raise ValueError(f"{where}.{key} must be a list of unique non-empty strings")
    if adjudicator:
        relation_families = row["relation_families"]
        if (not isinstance(relation_families, list) or not relation_families
                or any(value not in {
                    "morphological", "structural", "functional", "process_mechanism",
                    "temporal", "situated", "symbolic_normative",
                    "empirical_correlation", "causal_analogy",
                } for value in relation_families)
                or len(relation_families) != len(set(relation_families))):
            raise ValueError(f"{where}.relation_families contains an unsupported value")
        for key in ("ordered_relation_ids", "order_evidence_refs"):
            values = row[key]
            if (not isinstance(values, list)
                    or any(not isinstance(value, str) or not value.strip() for value in values)
                    or len(values) != len(set(values))):
                raise ValueError(f"{where}.{key} must be a list of unique non-empty strings")
        schema_version = row["annotation_schema_version"]
        if isinstance(schema_version, bool) or schema_version not in (1, 2):
            raise ValueError(f"{where}.annotation_schema_version is unsupported")
        has_order = bool(row["ordered_relation_ids"] or row["order_evidence_refs"])
        if schema_version == 1 and has_order:
            raise ValueError(f"{where} schema v1 cannot include composition order")
        if schema_version == 2:
            if len(row["ordered_relation_ids"]) < 2 or not row["order_evidence_refs"]:
                raise ValueError(f"{where} schema v2 requires order IDs and evidence")
            if not set(row["order_evidence_refs"]) <= set(row["evidence_refs"]):
                raise ValueError(f"{where} order evidence must be in evidence_refs")
    if row["decision"] == "accept" and not row["shared_basis"]:
        raise ValueError(f"{where}.accept requires shared_basis")
    if row["decision"] == "conditional" and not row["scope_conditions"]:
        raise ValueError(f"{where}.conditional requires scope_conditions")
    if row["decision"] == "abstain" and len(row["rationale"].strip()) < 20:
        raise ValueError(f"{where}.abstain requires an uncertainty rationale")


def _validate_ai_review_attestations(
    group: dict[str, Any], *, where: str, tier: str,
) -> list[dict[str, Any]]:
    attestations = group["ai_review_attestations"]
    if not isinstance(attestations, list) or not attestations:
        raise ValueError(f"{where}.ai_review_attestations must be a non-empty list")
    reviewers = [row for row in attestations if isinstance(row, dict) and row.get("role") == "independent_reviewer"]
    adjudicators = [row for row in attestations if isinstance(row, dict) and row.get("role") == "adjudicator"]
    expected_reviewers = 1 if tier == "G1" else 2
    expected_adjudicators = 0 if tier == "G1" else 1
    if len(reviewers) != expected_reviewers or len(adjudicators) != expected_adjudicators:
        raise ValueError(
            f"{where} {tier} requires {expected_reviewers} independent AI reviewer(s) "
            f"and {expected_adjudicators} AI adjudicator(s)"
        )
    if len(attestations) != len(reviewers) + len(adjudicators):
        raise ValueError(f"{where}.ai_review_attestations contains an unknown role")
    reviewer_ids = []
    invocation_ids = []
    validated = []
    for index, raw_row in enumerate(attestations):
        item_where = f"{where}.ai_review_attestations[{index}]"
        row = _object(raw_row, _AI_ATTESTATION_KEYS, item_where)
        role = row["role"]
        if role not in {"independent_reviewer", "adjudicator"}:
            raise ValueError(f"{item_where}.role is unsupported")
        for key in ("reviewer_id", "provider", "model_id", "model_version", "invocation_id"):
            _text(row[key], f"{item_where}.{key}")
        if row["reviewer_id"] in reviewer_ids:
            raise ValueError(f"{where} AI reviewer/adjudicator IDs must be distinct")
        reviewer_ids.append(row["reviewer_id"])
        if row["invocation_id"] in invocation_ids:
            raise ValueError(f"{where} AI reviews and adjudication require distinct invocations")
        invocation_ids.append(row["invocation_id"])
        for key in ("prompt_sha256", "input_sha256", "output_sha256"):
            _sha256(row[key], f"{item_where}.{key}")
        if not isinstance(row["prior_reviews_visible"], bool):
            raise ValueError(f"{item_where}.prior_reviews_visible must be boolean")
        expected_visibility = role == "adjudicator"
        if row["prior_reviews_visible"] is not expected_visibility:
            raise ValueError(
                f"{item_where} has invalid review visibility; primary AI reviews must be blind "
                "and adjudication must see the completed review outputs"
            )
        reviewed_at = _text(row["reviewed_at"], f"{item_where}.reviewed_at")
        try:
            stamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{item_where}.reviewed_at must be ISO-8601") from exc
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError(f"{item_where}.reviewed_at must include a timezone")
        _validate_ai_result(row["result"], f"{item_where}.result", adjudicator=(role == "adjudicator"))
        if _canonical_sha256(row["result"]) != row["output_sha256"]:
            raise ValueError(f"{item_where}.output_sha256 does not match its structured result")
        validated.append(row)
    return validated


def validate_manifest(
    manifest_path: str | Path, *, required_use: str = TEXT_SPAN_TRAINING,
) -> dict[str, Any]:
    """Validate three physically separate split files and their provenance."""
    manifest_file = Path(manifest_path).resolve()
    try:
        manifest_raw = manifest_file.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be readable UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in {3, 4, 5}:
        raise ValueError("unsupported manifest schema_version; expected 3, 4 or 5")
    _object(manifest, _TOP_KEYS if schema_version == 3 else _TIERED_TOP_KEYS, "manifest")
    if schema_version in {4, 5} and manifest["tier_policy"] != "classiang-gold-tiers-v1":
        raise ValueError(f"schema v{schema_version} requires tier_policy classiang-gold-tiers-v1")
    if manifest["split_policy"] != "source_family_disjoint_v2":
        raise ValueError("split_policy must be source_family_disjoint_v2")

    datasets_raw = _object(manifest["datasets"], set(_SPLITS), "datasets")
    datasets: dict[str, tuple[str, Path, str]] = {}
    payloads: dict[str, dict[str, Any]] = {}
    resolved_paths: set[Path] = set()
    file_identities: list[Path] = []
    for split in _SPLITS:
        item = _object(datasets_raw[split], {"path", "sha256"}, f"datasets.{split}")
        relative, path = _safe_dataset_path(
            manifest_file.parent, item["path"], f"datasets.{split}"
        )
        if path in resolved_paths or any(_same_file(path, other) for other in file_identities):
            raise ValueError("train, dev and locked_test must use separate dataset files")
        resolved_paths.add(path)
        file_identities.append(path)
        expected = _sha256(item["sha256"], f"datasets.{split}.sha256")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"datasets.{split}.path cannot be read") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"datasets.{split} SHA-256 mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"datasets.{split} must be UTF-8 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
            raise ValueError(f"datasets.{split} must use the Classiang text examples schema")
        # The validator process checks every split, including locked_test. The
        # learner process invokes this CLI as a subprocess and receives only
        # this metadata report; it never loads the locked-test records.
        payloads[split] = payload
        datasets[split] = (relative, path, actual)

    sources_raw = manifest["sources"]
    groups_raw = manifest["groups"]
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError("sources must be a non-empty list")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise ValueError("groups must be a non-empty list")

    sources: dict[str, dict[str, str]] = {}
    source_keys = {
        "source_id", "source_family_id", "source_uri", "license_id",
        "source_object_path", "source_object_id", "source_content_sha256", "textual_layer",
        "edition_or_witness_id",
    }
    for index, item in enumerate(sources_raw):
        row = _object(item, source_keys, f"sources[{index}]")
        source_id = _text(row["source_id"], f"sources[{index}].source_id")
        if source_id in sources:
            raise ValueError(f"duplicate source_id: {source_id}")
        sources[source_id] = {
            "source_id": source_id,
            "source_family_id": _text(row["source_family_id"], f"sources[{index}].source_family_id"),
            "source_uri": _text(row["source_uri"], f"sources[{index}].source_uri"),
            "source_object_path": _text(row["source_object_path"], f"sources[{index}].source_object_path"),
            "license_id": _text(row["license_id"], f"sources[{index}].license_id"),
            "source_object_id": _text(row["source_object_id"], f"sources[{index}].source_object_id"),
            "source_content_sha256": _sha256(row["source_content_sha256"], f"sources[{index}].source_content_sha256"),
            "textual_layer": _text(row["textual_layer"], f"sources[{index}].textual_layer"),
            "edition_or_witness_id": _text(row["edition_or_witness_id"], f"sources[{index}].edition_or_witness_id"),
        }

    rights_descriptor = _object(
        manifest["rights_receipts"], {"path", "sha256"}, "rights_receipts",
    )
    rights_relative, rights_path = _safe_dataset_path(
        manifest_file.parent, rights_descriptor["path"], "rights_receipts",
    )
    rights_digest = _sha256(rights_descriptor["sha256"], "rights_receipts.sha256")
    if rights_path == manifest_file or _same_file(rights_path, manifest_file):
        raise ValueError("rights receipts must be separate from the manifest")
    if rights_path in resolved_paths or any(_same_file(rights_path, item) for item in file_identities):
        raise ValueError("rights receipts must be stored separately from train/dev/locked_test datasets")
    for source in sources.values():
        source_relative = Path(source["source_object_path"])
        source_path = (manifest_file.parent / source_relative).resolve()
        if (source_path == manifest_file or _same_file(source_path, manifest_file)
                or source_path in resolved_paths or _same_file(source_path, rights_path)
                or any(_same_file(source_path, item) for item in file_identities)):
            raise ValueError("source transcription objects must be separate from rights receipts and split datasets")
    source_scopes: dict[str, str] = {}
    review_tier_by_source: dict[str, str] = {}
    for index, item in enumerate(groups_raw):
        if not isinstance(item, dict):
            raise ValueError(f"groups[{index}] must be an object")
        source_id = _text(item.get("source_id"), f"groups[{index}].source_id")
        split = _text(item.get("split"), f"groups[{index}].split")
        if split not in _SPLITS:
            raise ValueError(f"groups[{index}].split is unsupported")
        previous = source_scopes.setdefault(source_id, split)
        if previous != split:
            raise ValueError(f"source {source_id} cannot move between split scopes")
        if schema_version in {4, 5}:
            tier = _text(item.get("admission_tier"), f"groups[{index}].admission_tier")
            if tier not in _TIER_RANK:
                raise ValueError(f"groups[{index}].admission_tier must be G1, G2 or G3")
            previous_tier = review_tier_by_source.get(source_id)
            if previous_tier is None or _TIER_RANK[tier] > _TIER_RANK[previous_tier]:
                review_tier_by_source[source_id] = tier
        else:
            review_tier_by_source[source_id] = "G2"
    if set(source_scopes) != set(sources):
        raise ValueError("group references unknown source_id or source split-scope coverage does not match manifest sources")
    rights_report = validate_source_receipts(
        sources=list(sources.values()),
        receipts_path=rights_path,
        expected_sha256=rights_digest,
        required_use=required_use,
        base_dir=manifest_file.parent,
        required_scopes=source_scopes,
        review_tier_by_source=review_tier_by_source,
    )

    source_bytes_by_id: dict[str, bytes] = {}
    for source_id, source in sources.items():
        source_path = (manifest_file.parent / source["source_object_path"]).resolve()
        source_bytes = source_path.read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != source["source_content_sha256"]:
            raise ValueError(f"source {source_id} object changed after rights verification")
        try:
            source_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"source {source_id} object is not UTF-8 transcription text") from exc
        source_bytes_by_id[source_id] = source_bytes

    groups: dict[str, dict[str, Any]] = {}
    group_keys = (
        _GROUP_KEYS_V3 if schema_version == 3
        else (_GROUP_KEYS_V4 if schema_version == 4 else (
            _GROUP_KEYS_V3 | {
                "admission_tier", "context_reviewed", "witness_verified",
                "ai_review_attestations",
            }
        ))
    )
    family_splits: dict[str, set[str]] = defaultdict(set)
    for index, item in enumerate(groups_raw):
        row = _object(item, group_keys, f"groups[{index}]")
        group_id = _text(row["group_id"], f"groups[{index}].group_id")
        source_id = _text(row["source_id"], f"groups[{index}].source_id")
        split = _text(row["split"], f"groups[{index}].split")
        status = _text(row["annotation_status"], f"groups[{index}].annotation_status")
        if group_id in groups:
            raise ValueError(f"duplicate group_id: {group_id}")
        if source_id not in sources:
            raise ValueError(f"group {group_id} references unknown source_id {source_id}")
        if split not in _SPLITS:
            raise ValueError(f"group {group_id} has unsupported split {split}")
        if schema_version in {3, 4} and status != "human_reviewed":
            raise ValueError(f"group {group_id} is not human_reviewed")
        if schema_version == 5 and status != "ai_reviewed":
            raise ValueError(f"group {group_id} is not ai_reviewed")
        tier = "legacy_v3_strict"
        ai_attestations = None
        if schema_version in {4, 5}:
            tier = _text(row["admission_tier"], f"group {group_id}.admission_tier")
            if tier not in _TIER_RANK:
                raise ValueError(f"group {group_id}.admission_tier must be G1, G2 or G3")
            context_reviewed = row["context_reviewed"]
            witness_verified = row["witness_verified"]
            if not isinstance(context_reviewed, bool) or not isinstance(witness_verified, bool):
                raise ValueError(f"group {group_id} review flags must be boolean")
            if schema_version == 4:
                reviewer_ids = row["reviewer_ids"]
                adjudicator_id = row["adjudicator_id"]
                if (not isinstance(reviewer_ids, list) or not reviewer_ids
                        or any(not isinstance(value, str) or not value.strip() for value in reviewer_ids)
                        or len(set(reviewer_ids)) != len(reviewer_ids)):
                    raise ValueError(f"group {group_id} requires distinct reviewer_ids")
                if tier == "G1":
                    if len(reviewer_ids) != 1 or adjudicator_id is not None:
                        raise ValueError(f"group {group_id} G1 requires one reviewer and no adjudicator")
                else:
                    if len(reviewer_ids) != 2:
                        raise ValueError(f"group {group_id} {tier} requires two distinct reviewers")
                    adjudicator = _text(adjudicator_id, f"group {group_id}.adjudicator_id")
                    if adjudicator in reviewer_ids:
                        raise ValueError(f"group {group_id} requires an independent adjudicator")
            else:
                ai_attestations = _validate_ai_review_attestations(
                    row, where=f"group {group_id}", tier=tier,
                )
            if tier in {"G2", "G3"} and not context_reviewed:
                raise ValueError(f"group {group_id} {tier} requires full-context review")
            if tier == "G3" and not witness_verified:
                raise ValueError(f"group {group_id} G3 requires source-witness verification")
        family = sources[source_id]["source_family_id"]
        family_splits[family].add(split)
        groups[group_id] = {
            "source_id": source_id, "split": split, "source_family_id": family,
            "admission_tier": tier, "ai_review_attestations": ai_attestations,
        }

    leaked = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"source-family leakage across splits: {', '.join(leaked)}")
    present_splits = {row["split"] for row in groups.values()}
    if present_splits != set(_SPLITS):
        raise ValueError("manifest must contain train, dev and locked_test groups")

    observed_groups: dict[str, set[str]] = {split: set() for split in _SPLITS}
    group_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_sources: set[str] = set()
    record_counts: Counter[str] = Counter()
    for split in _SPLITS:
        payload = payloads[split]
        for index, item in enumerate(payload["examples"]):
            where = f"datasets.{split}.examples[{index}]"
            if not isinstance(item, dict) or "group_id" not in item:
                raise ValueError(f"{where} must declare group_id explicitly")
            group_id = _text(item["group_id"], f"{where}.group_id")
            source_id = _text(item.get("source_id"), f"{where}.source_id")
            text_value = item.get("text")
            if not isinstance(text_value, str) or not text_value.strip():
                raise ValueError(f"{where}.text must be non-empty text")
            start_byte, end_byte = item.get("source_start_byte"), item.get("source_end_byte")
            if (isinstance(start_byte, bool) or not isinstance(start_byte, int)
                    or isinstance(end_byte, bool) or not isinstance(end_byte, int)
                    or start_byte < 0 or end_byte <= start_byte
                    or end_byte > len(source_bytes_by_id.get(source_id, b""))):
                raise ValueError(f"{where} must declare a valid UTF-8 source byte span")
            try:
                source_span_text = source_bytes_by_id[source_id][start_byte:end_byte].decode("utf-8")
            except (KeyError, UnicodeDecodeError) as exc:
                raise ValueError(f"{where} source byte span is not a valid UTF-8 source slice") from exc
            if source_span_text != text_value:
                raise ValueError(f"{where}.text does not match its exact source-object byte span")
            if group_id not in groups:
                raise ValueError(f"example references unmanifested group_id {group_id}")
            if groups[group_id]["split"] != split:
                raise ValueError(f"group {group_id} is assigned to {groups[group_id]['split']}, not {split}")
            if groups[group_id]["source_id"] != source_id:
                raise ValueError(f"group {group_id} mixes source identities")
            observed_groups[split].add(group_id)
            group_examples[group_id].append(item)
            observed_sources.add(source_id)
            record_counts[split] += 1

    expected_groups = {
        split: {group_id for group_id, row in groups.items() if row["split"] == split}
        for split in _SPLITS
    }
    for split in _SPLITS:
        if observed_groups[split] != expected_groups[split]:
            raise ValueError(f"datasets.{split} group coverage does not match the manifest")
        if not record_counts[split]:
            raise ValueError(f"datasets.{split} contains no records")
    if observed_sources != set(sources):
        raise ValueError("manifest contains sources absent from the split datasets")

    if schema_version == 5:
        for group_id, group in groups.items():
            source = sources[group["source_id"]]
            review_input = {
                "group_id": group_id,
                "source_id": group["source_id"],
                "split": group["split"],
                "source_content_sha256": source["source_content_sha256"],
                "examples": group_examples[group_id],
            }
            expected_input_sha256 = _canonical_sha256(review_input)
            attestations = group["ai_review_attestations"] or []
            primary_output_digests = [
                row["output_sha256"] for row in attestations
                if row["role"] == "independent_reviewer"
            ]
            for attestation in attestations:
                if (attestation["role"] == "independent_reviewer"
                        and attestation["input_sha256"] != expected_input_sha256):
                    raise ValueError(
                        f"group {group_id} AI reviewer input digest does not bind the exact "
                        "source and group examples"
                    )
            adjudication_input_sha256 = _canonical_sha256({
                "review_input_sha256": expected_input_sha256,
                "primary_review_output_sha256s": primary_output_digests,
            })
            for attestation in attestations:
                if (attestation["role"] == "adjudicator"
                        and attestation["input_sha256"] != adjudication_input_sha256):
                    raise ValueError(
                        f"group {group_id} AI adjudicator input digest does not bind the source "
                        "and primary AI review outputs"
                    )

    # Text records are parsed by this short-lived admission process only after
    # all source objects have purpose-specific, current rights receipts.
    for split in _SPLITS:
        _, path, expected = datasets[split]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"datasets.{split} changed after rights preflight")
        records = load_records(path)
        if not records:
            raise ValueError(f"datasets.{split} must contain at least one record")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"datasets.{split} changed while it was being validated")
    validate_source_receipts(
        sources=list(sources.values()),
        receipts_path=rights_path,
        expected_sha256=rights_digest,
        required_use=required_use,
        base_dir=manifest_file.parent,
        required_scopes=source_scopes,
        review_tier_by_source=review_tier_by_source,
    )
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("manifest changed during source-rights admission")

    group_counts = Counter(row["split"] for row in groups.values())
    tier_counts = Counter(row["admission_tier"] for row in groups.values())
    locked_test_tiers = [
        row["admission_tier"] for row in groups.values()
        if row["split"] == "locked_test"
    ]
    benchmark_eligible = bool(locked_test_tiers) and all(
        tier == "G3" for tier in locked_test_tiers
    )
    training_tiers = [
        row["admission_tier"] for row in groups.values()
        if row["split"] == "train"
    ]
    minimum_training_tier = (
        min(training_tiers, key=lambda tier: _TIER_RANK.get(tier, 0))
        if schema_version in {4, 5} and training_tiers else "legacy_v3_strict"
    )
    return {
        "format": "zhouyi-ai.classiang-dataset-admission-report",
        "schema_version": schema_version,
        "tier_policy": "classiang-gold-tiers-v1" if schema_version in {4, 5} else "legacy_v3_strict",
        "content_review_mode": "ai" if schema_version == 5 else "human_legacy",
        "groups_by_tier": dict(sorted(tier_counts.items())),
        "minimum_training_tier": minimum_training_tier,
        "locked_test_evaluation_grade": "benchmark" if benchmark_eligible else "exploratory_only",
        "benchmark_eligible": benchmark_eligible,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "datasets": {
            split: {"path": datasets[split][0], "sha256": datasets[split][2]}
            for split in _SPLITS
        },
        "source_count": len(sources),
        "rights_required_use": required_use,
        "rights_receipts": {
            "path": rights_relative,
            "sha256": rights_report["rights_file_sha256"],
            "receipt_ids": rights_report["receipt_ids"],
        },
        "source_family_count": len(family_splits),
        "group_count": len(groups),
        "groups_by_split": {split: group_counts[split] for split in _SPLITS},
        "records_by_split": {split: record_counts[split] for split in _SPLITS},
        "source_family_disjoint": True,
        "split_files_disjoint": True,
        "all_sources_rights_receipts_verified": True,
        
        "all_groups_human_reviewed": schema_version in {3, 4},
        "all_groups_ai_reviewed": schema_version == 5,
        "locked_test_role": "separate file; validator-only before training; evaluator-only after checkpoint sealing",
        "claim_boundary": (
            "AI-reviewed schema v5 retains the G1/G2/G3 content-review cardinality: "
            "G1 has one blind AI review; G2/G3 have two blind AI reviews plus a separate "
            "AI adjudication that sees both outputs. G2/G3 require full-context review; "
            "G3 adds source-witness verification for benchmark-grade locked-test claims. "
            "Legacy v3/v4 manifests retain their historical human-review semantics. "
            "Every tier retains exact source-object digests, byte-span matching, "
            "source-specific purpose authorization and split isolation. AI invocation "
            "metadata and result digests are audit links, not cryptographic proof of "
            "model identity, source authenticity, legal ownership or license permission. "
            "Rights receipts remain under the separate existing human authorization process."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="UTF-8 JSON v3/v4 legacy or v5 AI-reviewed provenance/split manifest")
    parser.add_argument("--required-use", choices=(TEXT_SPAN_TRAINING, NATIVE_GRAPH_CANDIDATE_EXPORT), default=TEXT_SPAN_TRAINING)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    report = validate_manifest(args.manifest, required_use=args.required_use)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
