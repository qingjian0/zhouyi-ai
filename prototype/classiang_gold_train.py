"""Gold-only Classiang training with process-isolated admission and locked evaluation."""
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
    completed = subprocess.run(
        [
            sys.executable, "-m", "prototype.classiang_dataset_manifest",
            str(manifest_path), "--json",
        ],
        check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ValueError(f"Gold admission gate rejected the manifest: {detail}")
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gold admission gate returned invalid JSON") from exc
    if report.get("schema_version") not in {3, 4, 5} or not report.get("split_files_disjoint"):
        raise ValueError("Gold training requires a source-rights-admitted legacy v3/v4 or AI-reviewed v5 manifest with separate split files")
    if report.get("rights_required_use") != "classiang_text_span_training":
        raise ValueError("Gold admission did not attest the text-span training purpose")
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


def _rights_receipts_path(manifest_file: Path, admission: dict) -> Path:
    item = admission.get("rights_receipts")
    if not isinstance(item, dict) or set(item) != {"path", "sha256", "receipt_ids"}:
        raise ValueError("admission report is missing source rights receipt metadata")
    relative = Path(item["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("admitted rights receipt path is not a safe relative path")
    path = (manifest_file.parent / relative).resolve()
    if manifest_file.parent not in path.parents:
        raise ValueError("admitted rights receipt path escapes the manifest directory")
    return path


def _verify_rights_snapshot(manifest_file: Path, admission: dict) -> Path:
    path = _rights_receipts_path(manifest_file, admission)
    if hashlib.sha256(path.read_bytes()).hexdigest() != admission["rights_receipts"]["sha256"]:
        raise ValueError("source rights receipts changed after admission")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != admission["manifest_sha256"]:
        raise ValueError("manifest changed after source-rights admission")
    return path


def _load_verified_split(manifest_file: Path, admission: dict, split: str):
    path = _split_path(manifest_file, admission, split)
    expected = admission["datasets"][split]["sha256"]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{split} dataset changed after manifest admission")
    records = load_records(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{split} dataset changed while it was being loaded")
    if not records or not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError(f"{split} contains no reviewed records")
    return path, records


def train_gold_from_manifest(
    manifest_path: str | Path, *, checkpoint_path: str | Path,
    report_path: str | Path, seed: int = 17, threshold: float = 0.55,
) -> dict[str, Any]:
    """Train on train, validate on dev, then delegate locked-test to another process."""
    manifest_file = Path(manifest_path).resolve()
    checkpoint_file = Path(checkpoint_path).resolve()
    report_file = Path(report_path).resolve()
    if checkpoint_file == report_file:
        raise ValueError("checkpoint and report paths must differ")

    admission = _run_admission_gate(manifest_file)
    manifest_digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    if manifest_digest != admission["manifest_sha256"]:
        raise ValueError("manifest changed after admission")
    rights_path = _verify_rights_snapshot(manifest_file, admission)

    # The learner process loads only train and dev. It does not open the
    # locked_test file; the separate evaluator process receives that path later.
    train_path, train_records = _load_verified_split(manifest_file, admission, "train")
    dev_path, dev_records = _load_verified_split(manifest_file, admission, "dev")
    _verify_rights_snapshot(manifest_file, admission)
    rechecked_admission = _run_admission_gate(manifest_file)
    if rechecked_admission != admission:
        raise ValueError("source rights, transcription objects or split datasets changed after trainer loading")
    locked_path = _split_path(manifest_file, admission, "locked_test")
    locked_digest = admission["datasets"]["locked_test"]["sha256"]
    if locked_path in {train_path, dev_path}:
        raise ValueError("locked_test must remain physically separate from train/dev")

    model = TrainableTextEncoder().fit(train_records, seed=seed)
    dev_metrics = evaluate(model, dev_records, threshold=threshold)
    if dev_metrics["evaluated_records"] == 0:
        raise ValueError("dev split contains no evaluable reviewed records")

    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    model.save(checkpoint_file)
    # Seal the exact checkpoint envelope bytes consumed by the isolated evaluator.
    checkpoint_digest = hashlib.sha256(checkpoint_file.read_bytes()).hexdigest()

    # This subprocess loads the sealed checkpoint and locked-test file only
    # after training has completed and the checkpoint digest is fixed.
    with tempfile.TemporaryDirectory(prefix="classiang-locked-eval-") as temp_dir:
        evaluation_path = Path(temp_dir) / "locked-test-report.json"
        completed = subprocess.run(
            [
                sys.executable, "-m", "prototype.classiang_gold_evaluate",
                "--dataset", str(locked_path),
                "--checkpoint", str(checkpoint_file),
                "--manifest", str(manifest_file),
                "--rights-receipts", str(rights_path),
                "--expected-manifest-sha256", manifest_digest,
                "--expected-rights-receipts-sha256", admission["rights_receipts"]["sha256"],
                "--expected-dataset-sha256", locked_digest,
                "--expected-checkpoint-sha256", checkpoint_digest,
                "--threshold", str(threshold),
                "--report", str(evaluation_path),
            ],
            check=False, capture_output=True, text=True,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"isolated locked-test evaluation failed: {detail}")
        locked_report = json.loads(evaluation_path.read_text(encoding="utf-8"))

    report = {
        "format": "zhouyi-ai.classiang-gold-training-report",
        "schema_version": 1,
        "content_review_mode": admission.get("content_review_mode", "human_legacy"),
        "training_tier": (
            "gold" if admission["schema_version"] == 3
            else admission["minimum_training_tier"]
        ),
        "tier_policy": admission["tier_policy"],
        "groups_by_tier": admission["groups_by_tier"],
        "locked_test_evaluation_grade": admission["locked_test_evaluation_grade"],
        "benchmark_eligible": admission["benchmark_eligible"],
        "manifest_sha256": manifest_digest,
        "rights_required_use": admission["rights_required_use"],
        "rights_receipts_sha256": admission["rights_receipts"]["sha256"],
        "rights_receipt_ids": admission["rights_receipts"]["receipt_ids"],
        "admission": {
            "source_count": admission["source_count"],
            "source_family_count": admission["source_family_count"],
            "group_count": admission["group_count"],
            "groups_by_split": admission["groups_by_split"],
            "records_by_split": admission["records_by_split"],
            "source_family_disjoint": admission["source_family_disjoint"],
            "split_files_disjoint": admission["split_files_disjoint"],
        },
        "dataset_sha256": {
            split: admission["datasets"][split]["sha256"]
            for split in ("train", "dev", "locked_test")
        },
        "trainer_loaded_splits": ["train", "dev"],
        "train_dataset_path": str(train_path),
        "dev_dataset_path": str(dev_path),
        "seed": seed,
        "train_records": len(train_records),
        "dev_records": len(dev_records),
        "training_records_used": model.training_records,
        "dev_metrics": dev_metrics,
        "checkpoint_path": str(checkpoint_file),
        "checkpoint_sha256": checkpoint_digest,
        "locked_test_evaluator": locked_report,
        "claim_boundary": (
            "Gold admission validates declared provenance and AI/historical review attestations, "
            "not the independent truth of claims or license interpretation. The trainer "
            "loads train/dev only; a separate read-only evaluator loads locked_test after "
            "the checkpoint is saved and hash-sealed. This is a supervised span learner, "
            "not a general-purpose foundation model."
        ),
    }
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="source-rights-admitted Classiang Gold manifest v3/v4 legacy or AI-reviewed v5")
    parser.add_argument("--checkpoint", default="artifacts/classiang-gold-text.json")
    parser.add_argument("--report", default="artifacts/classiang-gold-training-report.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    report = train_gold_from_manifest(
        args.manifest, checkpoint_path=args.checkpoint,
        report_path=args.report, seed=args.seed, threshold=args.threshold,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
