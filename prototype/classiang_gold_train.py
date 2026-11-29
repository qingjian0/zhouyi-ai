"""Gold-only Classiang training with source-specific rights and locked evaluation."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from prototype.classiang_learning import TrainableTextEncoder, evaluate, load_records

def _run_admission_gate(manifest_path: Path) -> dict[str, Any]:
    completed = subprocess.run([sys.executable, "-m", "prototype.classiang_dataset_manifest", str(manifest_path), "--json"], check=False, capture_output=True, text=True)
    if completed.returncode:
        raise ValueError("Gold admission gate rejected the manifest: " + (completed.stderr.strip() or completed.stdout.strip()))
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gold admission gate returned invalid JSON") from exc
    if report.get("schema_version") != 2 or not report.get("split_files_disjoint"):
        raise ValueError("Gold training requires an admitted v2 manifest with separate split files")
    return report

def _run_source_rights_preflight(manifest_path: Path, *, expected_manifest_sha256: str, expected_rights_sha256: str) -> dict[str, Any]:
    completed = subprocess.run([sys.executable, "-m", "prototype.source_rights_receipts", "preflight-manifest", "--manifest", str(manifest_path)], check=False, capture_output=True, text=True)
    if completed.returncode:
        raise ValueError("source-rights preflight rejected Gold training: " + (completed.stderr.strip() or completed.stdout.strip()))
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("source-rights preflight returned invalid JSON") from exc
    if (report.get("schema_version") != 1 or report.get("required_use") != "classiang_text_span_training"
            or report.get("manifest_sha256") != expected_manifest_sha256
            or report.get("rights_receipts_sha256") != expected_rights_sha256):
        raise ValueError("source-rights preflight did not match the admitted immutable snapshot")
    return report

def _split_path(manifest_file: Path, report: dict, split: str) -> Path:
    item = report["datasets"].get(split)
    if not isinstance(item, dict) or set(item) != {"path", "sha256"}:
        raise ValueError(f"admission report is missing {split} dataset metadata")
    relative = Path(item["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"admitted {split} path is not a safe relative path")
    path = (manifest_file.parent / relative).resolve()
    if manifest_file.parent not in path.parents:
        raise ValueError(f"admitted {split} path escapes the manifest directory")
    return path

def _load_verified_split(manifest_file: Path, admission: dict, split: str):
    path = _split_path(manifest_file, admission, split)
    expected = admission["datasets"][split]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{split} dataset changed after manifest admission")
    records = load_records(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{split} dataset changed while it was being loaded")
    if not records or not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError(f"{split} contains no reviewed records")
    return path, records

def train_gold_from_manifest(manifest_path: str | Path, *, checkpoint_path: str | Path, report_path: str | Path, seed: int = 17, threshold: float = 0.55) -> dict[str, Any]:
    """Train on train/dev; the separate evaluator rights-checks locked-test before reading it."""
    manifest_file = Path(manifest_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    report_file = Path(report_path).resolve()
    if checkpoint_file == report_file:
        raise ValueError("checkpoint and report paths must differ")
    admission = _run_admission_gate(manifest_file)
    manifest_digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    if manifest_digest != admission["manifest_sha256"]:
        raise ValueError("manifest changed after admission")
    rights_descriptor = admission.get("rights_receipts")
    if not isinstance(rights_descriptor, dict) or set(rights_descriptor) != {"path", "sha256"}:
        raise ValueError("admission report lacks source-specific rights receipts")
    relative_rights = Path(rights_descriptor["path"])
    if relative_rights.is_absolute() or ".." in relative_rights.parts:
        raise ValueError("admitted rights receipt path is unsafe")
    rights_file = (manifest_file.parent / relative_rights).resolve()
    if manifest_file.parent not in rights_file.parents:
        raise ValueError("admitted rights receipt path escapes manifest directory")

    rights_before = _run_source_rights_preflight(manifest_file, expected_manifest_sha256=manifest_digest, expected_rights_sha256=rights_descriptor["sha256"])
    train_path, train_records = _load_verified_split(manifest_file, admission, "train")
    dev_path, dev_records = _load_verified_split(manifest_file, admission, "dev")
    locked_path = _split_path(manifest_file, admission, "locked_test")
    locked_digest = admission["datasets"]["locked_test"]["sha256"]
    if locked_path in {train_path, dev_path}:
        raise ValueError("locked_test must remain physically separate from train/dev")
    rights_after_load = _run_source_rights_preflight(manifest_file, expected_manifest_sha256=manifest_digest, expected_rights_sha256=rights_descriptor["sha256"])
    if rights_after_load["receipt_ids"] != rights_before["receipt_ids"]:
        raise ValueError("source-rights receipt set changed during train/dev loading")

    model = TrainableTextEncoder().fit(train_records, seed=seed)
    dev_metrics = evaluate(model, dev_records, threshold=threshold)
    if dev_metrics["evaluated_records"] == 0:
        raise ValueError("dev split contains no evaluable reviewed records")
    rights_before_seal = _run_source_rights_preflight(manifest_file, expected_manifest_sha256=manifest_digest, expected_rights_sha256=rights_descriptor["sha256"])
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    model.save(checkpoint_file)
    checkpoint_digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="classiang-locked-eval-") as temp_dir:
        evaluation_path = Path(temp_dir) / "locked-test-report.json"
        completed = subprocess.run([
            sys.executable, "-m", "prototype.classiang_gold_evaluate",
            "--dataset", str(locked_path), "--checkpoint", str(checkpoint_file),
            "--expected-dataset-sha256", locked_digest, "--expected-checkpoint-sha256", checkpoint_digest,
            "--manifest", str(manifest_file), "--expected-manifest-sha256", manifest_digest,
            "--rights-receipts", str(rights_file), "--expected-rights-receipts-sha256", rights_descriptor["sha256"],
            "--threshold", str(threshold), "--report", str(evaluation_path),
        ], check=False, capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError("isolated locked-test evaluation failed: " + (completed.stderr.strip() or completed.stdout.strip()))
        locked_report = json.loads(evaluation_path.read_text(encoding="utf-8"))

    report = {
        "format": "zhouyi-ai.classiang-gold-training-report", "schema_version": 2,
        "training_tier": "source_rights_admitted_text_gold",
        "manifest_sha256": manifest_digest, "rights_receipts_sha256": rights_descriptor["sha256"],
        "rights_receipt_ids": rights_before_seal["receipt_ids"],
        "admission": {key: admission[key] for key in ("source_count", "source_family_count", "group_count", "groups_by_split", "records_by_split", "source_family_disjoint", "split_files_disjoint")},
        "dataset_sha256": {split: admission["datasets"][split]["sha256"] for split in ("train", "dev", "locked_test")},
        "trainer_loaded_splits": ["train", "dev"], "train_dataset_path": str(train_path), "dev_dataset_path": str(dev_path),
        "seed": seed, "train_records": len(train_records), "dev_records": len(dev_records),
        "training_records_used": model.training_records, "dev_metrics": dev_metrics,
        "checkpoint_path": str(checkpoint_file), "checkpoint_sha256": checkpoint_digest,
        "locked_test_evaluator": locked_report,
        "claim_boundary": "This run passed source-specific purpose-specific human rights attestations and the v2 data admission contract. Attestations do not prove reviewer identity or independently settle legal interpretation. This is a supervised text-span learner, not a general-purpose foundation model.",
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="source-rights-admitted Classiang Gold manifest v2")
    parser.add_argument("--checkpoint", default="artifacts/classiang-gold-text.json")
    parser.add_argument("--report", default="artifacts/classiang-gold-training-report.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    report = train_gold_from_manifest(args.manifest, checkpoint_path=args.checkpoint, report_path=args.report, seed=args.seed, threshold=args.threshold)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
