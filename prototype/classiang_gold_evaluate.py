"""Evaluate a sealed Classiang checkpoint on a separate locked-test dataset.

This process is invoked only after the trainer has saved the checkpoint and
computed its SHA-256. It never updates model parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prototype.classiang_learning import TrainableTextEncoder, evaluate, load_records
from prototype.classiang_dataset_manifest import validate_manifest
from prototype.classiang_source_rights import TEXT_SPAN_TRAINING, validate_source_receipts


def evaluate_locked_test(
    *, dataset_path: str | Path, checkpoint_path: str | Path,
    manifest_path: str | Path, rights_receipts_path: str | Path,
    expected_manifest_sha256: str, expected_rights_receipts_sha256: str,
    expected_dataset_sha256: str, expected_checkpoint_sha256: str,
    threshold: float = 0.55,
) -> dict:
    dataset_file = Path(dataset_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    manifest_file = Path(manifest_path).resolve()
    rights_file = Path(rights_receipts_path).resolve()

    manifest_raw = manifest_file.read_bytes()
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    if manifest_digest != expected_manifest_sha256:
        raise ValueError("manifest changed after source-rights admission")
    manifest = json.loads(manifest_raw.decode("utf-8"))
    schema_version = manifest.get("schema_version")
    if schema_version not in {3, 4, 5}:
        raise ValueError("locked-test evaluation requires a source-rights-admitted manifest v3/v4/v5")
    if schema_version in {4, 5} and manifest.get("tier_policy") != "classiang-gold-tiers-v1":
        raise ValueError("locked-test evaluation requires tier_policy classiang-gold-tiers-v1")
    if schema_version == 5:
        validated_admission = validate_manifest(
            manifest_file, required_use=TEXT_SPAN_TRAINING,
        )
        if validated_admission.get("manifest_sha256") != manifest_digest:
            raise ValueError("AI-reviewed manifest changed during schema-v5 validation")
    descriptor = manifest.get("rights_receipts")
    if not isinstance(descriptor, dict) or descriptor.get("sha256") != expected_rights_receipts_sha256:
        raise ValueError("manifest does not bind the expected source rights receipt digest")
    rights_relative = Path(descriptor.get("path", ""))
    if rights_relative.is_absolute() or ".." in rights_relative.parts:
        raise ValueError("manifest rights receipt path is unsafe")
    expected_rights_path = (manifest_file.parent / rights_relative).resolve()
    if manifest_file.parent not in expected_rights_path.parents or expected_rights_path != rights_file:
        raise ValueError("locked-test evaluator received a different or unsafe rights receipt file")
    source_scopes = {}
    review_tier_by_source = {}
    groups = manifest.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("locked-test manifest requires source split groups")
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"manifest group {index} must be an object")
        source_id = group.get("source_id")
        split = group.get("split")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"manifest group {index} lacks source_id")
        if split not in {"train", "dev", "locked_test"}:
            raise ValueError(f"manifest group {index} has an invalid split scope")
        expected_group_keys = (
            {"group_id", "source_id", "split", "annotation_status"}
            if schema_version == 3 else (
                {
                    "group_id", "source_id", "split", "annotation_status",
                    "admission_tier", "reviewer_ids", "adjudicator_id",
                    "context_reviewed", "witness_verified",
                } if schema_version == 4 else {
                    "group_id", "source_id", "split", "annotation_status",
                    "admission_tier", "context_reviewed", "witness_verified",
                    "ai_review_attestations",
                }
            )
        )
        if set(group) != expected_group_keys:
            raise ValueError(f"manifest group {index} has an invalid schema")
        expected_status = "ai_reviewed" if schema_version == 5 else "human_reviewed"
        if group["annotation_status"] != expected_status:
            raise ValueError(f"manifest group {index} is not {expected_status}")
        if schema_version == 4:
            tier = group["admission_tier"]
            if tier not in {"G1", "G2", "G3"}:
                raise ValueError(f"manifest group {index} has an invalid admission tier")
            if not isinstance(group["context_reviewed"], bool) or not isinstance(group["witness_verified"], bool):
                raise ValueError(f"manifest group {index} review flags must be boolean")
            if schema_version == 4:
                reviewer_ids = group["reviewer_ids"]
                adjudicator_id = group["adjudicator_id"]
                if (not isinstance(reviewer_ids, list) or not reviewer_ids
                        or any(not isinstance(value, str) or not value.strip() for value in reviewer_ids)
                        or len(set(reviewer_ids)) != len(reviewer_ids)):
                    raise ValueError(f"manifest group {index} requires distinct reviewer_ids")
                if tier == "G1":
                    if len(reviewer_ids) != 1 or adjudicator_id is not None:
                        raise ValueError(f"manifest group {index} G1 requires one reviewer and no adjudicator")
                else:
                    if len(reviewer_ids) != 2 or not isinstance(adjudicator_id, str) or not adjudicator_id.strip():
                        raise ValueError(f"manifest group {index} {tier} requires two reviewers and an adjudicator")
                    if adjudicator_id in reviewer_ids:
                        raise ValueError(f"manifest group {index} requires an independent adjudicator")
            if tier in {"G2", "G3"} and not group["context_reviewed"]:
                raise ValueError(f"manifest group {index} {tier} requires full-context review")
            if tier == "G3" and not group["witness_verified"]:
                raise ValueError(f"manifest group {index} G3 requires source-witness verification")
        previous = source_scopes.setdefault(source_id, split)
        if previous != split:
            raise ValueError(f"source {source_id} cannot move between split scopes")
        if schema_version in {4, 5}:
            tier = group.get("admission_tier")
            if tier not in {"G1", "G2", "G3"}:
                raise ValueError(f"manifest group {index} has an invalid admission tier")
            rank = {"G1": 1, "G2": 2, "G3": 3}
            existing = review_tier_by_source.get(source_id)
            if existing is None or rank[tier] > rank[existing]:
                review_tier_by_source[source_id] = tier
        else:
            review_tier_by_source[source_id] = "G2"
    declared_source_ids = {
        row.get("source_id") for row in manifest.get("sources", [])
        if isinstance(row, dict)
    }
    if set(source_scopes) != declared_source_ids:
        raise ValueError("locked-test source split-scope coverage does not match manifest sources")
    rights_report = validate_source_receipts(
        sources=manifest.get("sources", []),
        receipts_path=rights_file,
        expected_sha256=expected_rights_receipts_sha256,
        required_use=TEXT_SPAN_TRAINING,
        base_dir=manifest_file.parent,
        required_scopes=source_scopes,
        review_tier_by_source=review_tier_by_source,
    )

    locked_item = manifest.get("datasets", {}).get("locked_test", {})
    locked_relative = Path(locked_item.get("path", ""))
    if locked_relative.is_absolute() or ".." in locked_relative.parts:
        raise ValueError("manifest locked-test path is unsafe")
    expected_locked_path = (manifest_file.parent / locked_relative).resolve()
    if (manifest_file.parent not in expected_locked_path.parents
            or expected_locked_path != dataset_file
            or locked_item.get("sha256") != expected_dataset_sha256):
        raise ValueError("locked-test evaluator dataset does not match the sealed manifest entry")
    dataset_raw = dataset_file.read_bytes()
    dataset_digest = hashlib.sha256(dataset_raw).hexdigest()
    checkpoint_digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    if dataset_digest != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed after manifest admission")
    if checkpoint_digest != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed after training seal")
    payload = json.loads(dataset_raw.decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
        raise ValueError("locked-test dataset has an invalid examples payload")
    source_rows = {
        row["source_id"]: row for row in manifest.get("sources", [])
        if isinstance(row, dict) and isinstance(row.get("source_id"), str)
    }
    observed_sources: set[str] = set()
    source_bytes_by_id: dict[str, bytes] = {}
    for index, row in enumerate(payload["examples"]):
        if not isinstance(row, dict):
            raise ValueError(f"locked-test example {index} must be an object")
        source_id = row.get("source_id")
        if not isinstance(source_id, str) or source_id not in rights_report["source_ids"]:
            raise ValueError(f"locked-test example {index} references a source without rights")
        source = source_rows.get(source_id)
        if source is None:
            raise ValueError(f"locked-test example {index} references an unknown source object")
        source_relative = Path(source["source_object_path"])
        if source_relative.is_absolute() or ".." in source_relative.parts:
            raise ValueError(f"locked-test source {source_id} object path is unsafe")
        source_path = (manifest_file.parent / source_relative).resolve()
        if manifest_file.parent not in source_path.parents:
            raise ValueError(f"locked-test source {source_id} object path escapes the manifest directory")
        if source_id not in source_bytes_by_id:
            source_bytes_by_id[source_id] = source_path.read_bytes()
            if hashlib.sha256(source_bytes_by_id[source_id]).hexdigest() != source["source_content_sha256"]:
                raise ValueError(f"locked-test source {source_id} object digest changed")
        source_bytes = source_bytes_by_id[source_id]
        start_byte, end_byte = row.get("source_start_byte"), row.get("source_end_byte")
        text_value = row.get("text")
        if (isinstance(start_byte, bool) or not isinstance(start_byte, int)
                or isinstance(end_byte, bool) or not isinstance(end_byte, int)
                or start_byte < 0 or end_byte <= start_byte or end_byte > len(source_bytes)
                or not isinstance(text_value, str)):
            raise ValueError(f"locked-test example {index} has an invalid source byte span")
        try:
            exact_source_text = source_bytes[start_byte:end_byte].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"locked-test example {index} source byte span is not UTF-8 aligned") from exc
        if exact_source_text != text_value:
            raise ValueError(f"locked-test example {index} text does not match its source object")
        observed_sources.add(source_id)
    if not observed_sources:
        raise ValueError("locked-test dataset contains no source-backed examples")
    records = load_records(dataset_file)
    if hashlib.sha256(dataset_file.read_bytes()).hexdigest() != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed while it was being loaded")
    if hashlib.sha256(checkpoint_file.read_bytes()).hexdigest() != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed while it was being loaded")
    if not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError("locked_test contains no reviewed labels for evaluation")
    model = TrainableTextEncoder.load(checkpoint_file)
    metrics = evaluate(model, records, threshold=threshold)
    if hashlib.sha256(dataset_file.read_bytes()).hexdigest() != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed during evaluation")
    if hashlib.sha256(checkpoint_file.read_bytes()).hexdigest() != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed during locked-test evaluation")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise ValueError("manifest changed during locked-test evaluation")
    validate_source_receipts(
        sources=manifest.get("sources", []),
        receipts_path=rights_file,
        expected_sha256=expected_rights_receipts_sha256,
        required_use=TEXT_SPAN_TRAINING,
        base_dir=manifest_file.parent,
        required_scopes=source_scopes,
        review_tier_by_source=review_tier_by_source,
    )
    if metrics["evaluated_records"] == 0:
        raise ValueError("locked_test has no evaluable reviewed records")
    return {
        "format": "zhouyi-ai.classiang-locked-test-report",
        "schema_version": 1,
        "split": "locked_test",
        "dataset_sha256": dataset_digest,
        "checkpoint_sha256": checkpoint_digest,
        "manifest_sha256": manifest_digest,
        "rights_required_use": TEXT_SPAN_TRAINING,
        "tier_policy": manifest.get("tier_policy", "legacy_v3_strict"),
        "content_review_mode": "ai" if schema_version == 5 else "human_legacy",
        "locked_test_evaluation_grade": (
            "benchmark"
            if schema_version in {4, 5} and all(
                group.get("admission_tier") == "G3"
                for group in groups if group.get("split") == "locked_test"
            ) and any(group.get("split") == "locked_test" for group in groups)
            else "exploratory_only"
        ),
        "rights_receipts_sha256": rights_report["rights_file_sha256"],
        "rights_receipt_ids": rights_report["receipt_ids"],
        "checkpoint_sealed_before_test_load": True,
        "model_parameters_updated": False,
        "metrics": metrics,
        "claim_boundary": (
            "Read-only locked evaluation of a fixed checkpoint; metrics are valid "
            "only for this admitted dataset and do not prove open-domain generalization."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--rights-receipts", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-rights-receipts-sha256", required=True)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_locked_test(
        dataset_path=args.dataset, checkpoint_path=args.checkpoint,
        manifest_path=args.manifest, rights_receipts_path=args.rights_receipts,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_rights_receipts_sha256=args.expected_rights_receipts_sha256,
        expected_dataset_sha256=args.expected_dataset_sha256,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        threshold=args.threshold,
    )
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
