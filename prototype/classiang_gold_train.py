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
    if (report.get("schema_version") != 3
            or not report.get("split_files_disjoint")
            or report.get("corpus_class") not in {"historical_gold", "synthetic_fixture"}):
        raise ValueError(
            "Gold training rejects manifest-v2; migrate to manifest-v3 with source-object provenance"
        )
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
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{split} dataset changed after manifest admission")
    records = load_records(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{split} dataset changed while it was being loaded")
    if not records or not any(row.annotations or row.negative_annotations for row in records):
        raise ValueError(f"{split} contains no reviewed records")
    return path, records




def _rights_receipt_path(manifest_file: Path, admission: dict) -> Path | None:
    relative_value = admission.get("rights_receipts_path")
    if relative_value is None:
        return None
    relative = Path(relative_value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("admitted rights receipt path is not a safe relative path")
    path = (manifest_file.parent / relative).resolve()
    if manifest_file.parent not in path.parents:
        raise ValueError("admitted rights receipt path escapes the manifest directory")
    return path

def train_gold_from_manifest(
    manifest_path: str | Path, *, checkpoint_path: str | Path,
    report_path: str | Path, seed: int = 17, threshold: float = 0.55,
    allow_synthetic_fixture: bool = False,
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
    corpus_class = admission["corpus_class"]
    if corpus_class == "synthetic_fixture" and not allow_synthetic_fixture:
        raise ValueError(
            "synthetic_fixture training requires explicit allow_synthetic_fixture; it is not historical Gold"
        )
    rights_path = _rights_receipt_path(manifest_file, admission)
    rights_digest = admission["rights_receipt_sha256"]
    if corpus_class == "historical_gold":
        if rights_path is None or not rights_digest or not admission.get("rights_receipt_ids"):
            raise ValueError("historical Gold training requires exact source-specific rights receipts")
        if hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_digest:
            raise ValueError("rights receipt file changed after manifest admission")
    elif rights_path is not None or rights_digest is not None:
        raise ValueError("synthetic_fixture cannot carry historical Gold rights receipts")

    # The learner process loads only train and dev. It does not open the
    # locked_test file; the separate evaluator process receives that path later.
    train_path, train_records = _load_verified_split(manifest_file, admission, "train")
    dev_path, dev_records = _load_verified_split(manifest_file, admission, "dev")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != manifest_digest:
        raise ValueError("manifest changed while train/dev records were being loaded")
    if rights_path is not None and hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_digest:
        raise ValueError("rights receipts changed while train/dev records were being loaded")
    locked_path = _split_path(manifest_file, admission, "locked_test")
    locked_digest = admission["datasets"]["locked_test"]["sha256"]
    if locked_path in {train_path, dev_path}:
        raise ValueError("locked_test must remain physically separate from train/dev")

    model = TrainableTextEncoder().fit(train_records, seed=seed)
    dev_metrics = evaluate(model, dev_records, threshold=threshold)
    if dev_metrics["evaluated_records"] == 0:
        raise ValueError("dev split contains no evaluable reviewed records")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != manifest_digest:
        raise ValueError("manifest changed during Gold training")
    if rights_path is not None and hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_digest:
        raise ValueError("rights receipts changed during Gold training")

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
                "--manifest", str(manifest_file),
                "--checkpoint", str(checkpoint_file),
                "--expected-manifest-sha256", manifest_digest,
                "--expected-dataset-sha256", locked_digest,
                "--expected-checkpoint-sha256", checkpoint_digest,
                *(["--expected-rights-receipt-sha256", rights_digest] if rights_digest else []),
                "--threshold", str(threshold),
                "--report", str(evaluation_path),
            ],
            check=False, capture_output=True, text=True,
        )
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"isolated locked-test evaluation failed: {detail}")
        locked_report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    expected_tier = "gold" if corpus_class == "historical_gold" else "synthetic_smoke"
    if (locked_report.get("training_tier") != expected_tier
            or locked_report.get("manifest_sha256") != manifest_digest
            or locked_report.get("rights_receipt_sha256") != rights_digest
            or locked_report.get("rights_required_use") != admission["rights_required_use"]
            or locked_report.get("rights_receipt_ids") != admission["rights_receipt_ids"]):
        raise RuntimeError("locked evaluator did not attest the exact manifest-v3 rights snapshot")

    report = {
        "format": "zhouyi-ai.classiang-gold-training-report",
        "schema_version": 2,
        "training_tier": expected_tier,
        "corpus_class": corpus_class,
        "manifest_sha256": manifest_digest,
        "rights_required_use": admission["rights_required_use"],
        "rights_receipt_sha256": rights_digest,
        "rights_receipt_ids": admission["rights_receipt_ids"],
        "source_text_sha256": admission["source_text_sha256"],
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
            "Gold admission validates declared provenance and human-review metadata, "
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
    parser.add_argument("manifest", help="admitted Classiang manifest-v3; v2 is audit-only")
    parser.add_argument(
        "--allow-synthetic-fixture", action="store_true",
        help="run a clearly-labelled synthetic smoke fixture; never reports historical Gold",
    )
    parser.add_argument("--checkpoint", default="artifacts/classiang-gold-text.json")
    parser.add_argument("--report", default="artifacts/classiang-gold-training-report.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    report = train_gold_from_manifest(
        args.manifest, checkpoint_path=args.checkpoint,
        report_path=args.report, seed=args.seed, threshold=args.threshold,
        allow_synthetic_fixture=args.allow_synthetic_fixture,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
