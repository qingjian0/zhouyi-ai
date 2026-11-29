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
from prototype.classiang_dataset_manifest import verify_locked_test_rights


def evaluate_locked_test(
    *, dataset_path: str | Path, manifest_path: str | Path,
    checkpoint_path: str | Path, expected_manifest_sha256: str,
    expected_dataset_sha256: str, expected_checkpoint_sha256: str,
    expected_rights_receipt_sha256: str | None = None,
    threshold: float = 0.55,
) -> dict:
    dataset_file = Path(dataset_path).resolve()
    manifest_file = Path(manifest_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    checkpoint_digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    if checkpoint_digest != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed after training seal")
    rights_report = verify_locked_test_rights(
        manifest_path=manifest_file,
        locked_test_path=dataset_file,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_dataset_sha256=expected_dataset_sha256,
        expected_rights_receipt_sha256=expected_rights_receipt_sha256,
    )
    records = load_records(dataset_file)
    if hashlib.sha256(dataset_file.read_bytes()).hexdigest() != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed while it was being loaded")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise ValueError("manifest changed while locked-test records were being loaded")
    if rights_report["rights_receipt_sha256"] is not None:
        relative = Path(rights_report["rights_receipts_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("locked-test rights receipt path is not safe")
        rights_path = (manifest_file.parent / relative).resolve()
        if manifest_file.parent not in rights_path.parents:
            raise ValueError("locked-test rights receipt path escapes the manifest directory")
        if hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_report["rights_receipt_sha256"]:
            raise ValueError("rights receipt file changed while locked-test records were being loaded")
    if hashlib.sha256(checkpoint_file.read_bytes()).hexdigest() != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed while it was being loaded")
    if not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError("locked_test contains no reviewed labels for evaluation")
    model = TrainableTextEncoder.load(checkpoint_file)
    metrics = evaluate(model, records, threshold=threshold)
    if metrics["evaluated_records"] == 0:
        raise ValueError("locked_test has no evaluable reviewed records")
    return {
        "format": "zhouyi-ai.classiang-locked-test-report",
        "schema_version": 1,
        "split": "locked_test",
        "dataset_sha256": expected_dataset_sha256,
        "manifest_sha256": rights_report["manifest_sha256"],
        "corpus_class": rights_report["corpus_class"],
        "training_tier": (
            "gold" if rights_report["corpus_class"] == "historical_gold"
            else "synthetic_smoke"
        ),
        "rights_required_use": rights_report["required_use"],
        "rights_receipt_sha256": rights_report["rights_receipt_sha256"],
        "rights_receipt_ids": rights_report["rights_receipt_ids"],
        "source_text_sha256": rights_report["source_text_sha256"],
        "checkpoint_sha256": checkpoint_digest,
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
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-rights-receipt-sha256")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_locked_test(
        dataset_path=args.dataset, manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_dataset_sha256=args.expected_dataset_sha256,
        expected_checkpoint_sha256=args.expected_checkpoint_sha256,
        expected_rights_receipt_sha256=args.expected_rights_receipt_sha256,
        threshold=args.threshold,
    )
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
