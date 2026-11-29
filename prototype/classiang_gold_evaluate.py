"""Evaluate a sealed checkpoint after source-rights preflight in a separate process."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from prototype.classiang_learning import TrainableTextEncoder, evaluate, load_records
from prototype.source_rights_receipts import verify_manifest_source_rights

def evaluate_locked_test(*, dataset_path: str | Path, checkpoint_path: str | Path, expected_dataset_sha256: str, expected_checkpoint_sha256: str, manifest_path: str | Path, expected_manifest_sha256: str, rights_receipts_path: str | Path, expected_rights_receipts_sha256: str, threshold: float = 0.55) -> dict:
    # The isolated evaluator checks rights before opening locked-test text.
    rights_before = verify_manifest_source_rights(manifest_path, expected_manifest_sha256=expected_manifest_sha256, expected_rights_receipts_sha256=expected_rights_receipts_sha256, required_split="locked_test")
    expected_rights_path = (Path(manifest_path).resolve().parent / rights_before["rights_receipts_path"]).resolve()
    if Path(rights_receipts_path).resolve() != expected_rights_path:
        raise ValueError("locked-test evaluator rights receipt path differs from manifest")
    dataset_file = Path(dataset_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    dataset_digest = hashlib.sha256(dataset_file.read_bytes()).hexdigest()
    checkpoint_digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()
    if dataset_digest != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed after manifest admission")
    if checkpoint_digest != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed after training seal")
    records = load_records(dataset_file)
    if hashlib.sha256(dataset_file.read_bytes()).hexdigest() != expected_dataset_sha256:
        raise ValueError("locked-test dataset changed while it was being loaded")
    if hashlib.sha256(checkpoint_file.read_bytes()).hexdigest() != expected_checkpoint_sha256:
        raise ValueError("checkpoint changed while it was being loaded")
    rights_after = verify_manifest_source_rights(manifest_path, expected_manifest_sha256=expected_manifest_sha256, expected_rights_receipts_sha256=expected_rights_receipts_sha256, required_split="locked_test")
    if rights_after["receipt_ids"] != rights_before["receipt_ids"]:
        raise ValueError("locked-test rights receipts changed during evaluation")
    if not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError("locked_test contains no reviewed labels for evaluation")
    model = TrainableTextEncoder.load(checkpoint_file)
    metrics = evaluate(model, records, threshold=threshold)
    if metrics["evaluated_records"] == 0:
        raise ValueError("locked_test has no evaluable reviewed records")
    return {
        "format": "zhouyi-ai.classiang-locked-test-report", "schema_version": 2,
        "split": "locked_test", "dataset_sha256": dataset_digest, "checkpoint_sha256": checkpoint_digest,
        "manifest_sha256": expected_manifest_sha256, "rights_receipts_sha256": expected_rights_receipts_sha256,
        "rights_receipt_ids": rights_before["receipt_ids"], "checkpoint_sealed_before_test_load": True,
        "source_rights_checked_before_test_load": True, "model_parameters_updated": False,
        "metrics": metrics,
        "claim_boundary": "Read-only locked evaluation of a fixed checkpoint with source-specific rights receipts rechecked before and after reading test data; metrics do not prove open-domain generalization.",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--expected-dataset-sha256", required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--rights-receipts", required=True)
    parser.add_argument("--expected-rights-receipts-sha256", required=True)
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    report = evaluate_locked_test(dataset_path=args.dataset, checkpoint_path=args.checkpoint, expected_dataset_sha256=args.expected_dataset_sha256, expected_checkpoint_sha256=args.expected_checkpoint_sha256, manifest_path=args.manifest, expected_manifest_sha256=args.expected_manifest_sha256, rights_receipts_path=args.rights_receipts, expected_rights_receipts_sha256=args.expected_rights_receipts_sha256, threshold=args.threshold)
    target = Path(args.report)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
