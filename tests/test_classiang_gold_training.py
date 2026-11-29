import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_gold_evaluate import evaluate_locked_test
from prototype.classiang_gold_train import train_gold_from_manifest


def _record(index: int, source_id: str, group_id: str) -> dict:
    text = f"machine {index} transfers water through pipe"
    positive_start = text.index("transfers water")
    negative_start = text.index("pipe")
    return {
        "observation_id": f"obs-{index}",
        "subject_id": f"subject-{index}",
        "domain": "mechanical",
        "source_id": source_id,
        "group_id": group_id,
        "text": text,
        "annotations": [{
            "start_char": positive_start,
            "end_char": positive_start + len("transfers water"),
            "dimension": "function",
            "value": "transfers-water",
            "purposes": ["recognition"],
        }],
        "negative_annotations": [{
            "start_char": negative_start,
            "end_char": negative_start + len("pipe"),
        }],
    }


def _rights_receipt(source: dict, split: str, suffix: str = "") -> dict:
    return {
        "schema_version": 1,
        "receipt_id": f"receipt-{source['source_id']}-{split}{suffix}",
        "source_id": source["source_id"],
        "source_family_id": source["source_family_id"],
        "source_object_id": source["source_object_id"],
        "source_version": source["source_version"],
        "textual_layer": source["textual_layer"],
        "edition_witness_id": source["edition_witness_id"],
        "license_id": source["license_id"],
        "decision": "approved",
        "allowed_uses": ["classiang_text_span_training"],
        "split_scope": split,
        "rights_basis": "Test-only source-specific permission fixture",
        "evidence_uris": [f"https://example.test/rights/{source['source_id']}"],
        "reviewer_ids": ["reviewer-a", "reviewer-b"],
        "adjudicator_id": "independent-adjudicator",
        "reviewed_at": "2026-11-29T09:00:00Z",
        "expires_at": None,
        "revoked_at": None,
        "noncommercial_only": False,
    }


def _fixture(root: Path) -> Path:
    split_rows = {
        "train": [
            _record(0, "source-train", "train-group-a"),
            _record(1, "source-train", "train-group-b"),
        ],
        "dev": [_record(2, "source-dev", "dev-group")],
        "locked_test": [_record(3, "source-test", "test-group")],
    }
    datasets = {}
    for split, rows in split_rows.items():
        raw = json.dumps(
            {"schema_version": 1, "examples": rows},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")
        filename = f"{split}.json"
        (root / filename).write_bytes(raw)
        datasets[split] = {
            "path": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    sources = []
    for source_id, family_id, split, uri in (
        ("source-train", "family-train", "train", "https://example.test/train"),
        ("source-dev", "family-dev", "dev", "https://example.test/dev"),
        ("source-test", "family-test", "locked_test", "https://example.test/test"),
    ):
        sources.append({
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": uri,
            "source_object_id": f"object-{source_id}",
            "source_version": "sha256:" + hashlib.sha256(f"immutable-{source_id}".encode()).hexdigest(),
            "textual_layer": "received-base-text",
            "edition_witness_id": f"witness-{source_id}",
            "license_id": "CC-BY-4.0",
        })
    rights_rows = [
        _rights_receipt(source, split)
        for source, split in zip(sources, ("train", "dev", "locked_test"))
    ]
    rights_raw = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rights_rows).encode("utf-8")
    (root / "rights.jsonl").write_bytes(rights_raw)
    manifest = {
        "schema_version": 2,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": sources,
        "rights_receipts": {"path": "rights.jsonl", "sha256": hashlib.sha256(rights_raw).hexdigest()},
        "groups": [
            {
                "group_id": "train-group-a", "source_id": "source-train",
                "split": "train", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "train-group-b", "source_id": "source-train",
                "split": "train", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "dev-group", "source_id": "source-dev",
                "split": "dev", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "test-group", "source_id": "source-test",
                "split": "locked_test", "annotation_status": "human_reviewed",
            },
        ],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


class ClassiangGoldTrainingTests(unittest.TestCase):
    def test_trainer_uses_train_dev_then_separate_sealed_locked_test_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            checkpoint = root / "model.json"
            report_path = root / "report.json"
            report = train_gold_from_manifest(
                manifest, checkpoint_path=checkpoint, report_path=report_path,
            )
            self.assertTrue(checkpoint.exists())
            self.assertTrue(report_path.exists())
            self.assertEqual(report["training_tier"], "source_rights_admitted_text_gold")
            self.assertEqual(report["trainer_loaded_splits"], ["train", "dev"])
            self.assertEqual(report["train_records"], 2)
            self.assertEqual(report["dev_records"], 1)
            self.assertEqual(report["locked_test_evaluator"]["split"], "locked_test")
            self.assertTrue(
                report["locked_test_evaluator"]["checkpoint_sealed_before_test_load"]
            )
            self.assertFalse(report["locked_test_evaluator"]["model_parameters_updated"])
            self.assertEqual(
                report["locked_test_evaluator"]["checkpoint_sha256"],
                report["checkpoint_sha256"],
            )
            self.assertEqual(
                report["checkpoint_sha256"],
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                report["locked_test_evaluator"]["metrics"]["evaluated_records"], 1,
            )

    def test_invalid_manifest_blocks_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["sources"][2]["source_family_id"] = "family-train"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            checkpoint = root / "should-not-exist.json"
            with self.assertRaisesRegex(ValueError, "admission gate rejected"):
                train_gold_from_manifest(
                    manifest_path, checkpoint_path=checkpoint,
                    report_path=root / "report.json",
                )
            self.assertFalse(checkpoint.exists())

    def test_gold_training_report_is_bound_to_source_specific_rights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            self.assertEqual(report["training_tier"], "source_rights_admitted_text_gold")
            self.assertEqual(report["rights_receipts_sha256"], hashlib.sha256((root / "rights.jsonl").read_bytes()).hexdigest())
            self.assertEqual(len(report["rights_receipt_ids"]), 3)
            self.assertTrue(report["locked_test_evaluator"]["source_rights_checked_before_test_load"])

    def test_locked_evaluator_rejects_changed_or_unsealed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            test_path = root / "locked_test.json"
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                evaluate_locked_test(
                    dataset_path=test_path,
                    checkpoint_path=root / "model.json",
                    expected_dataset_sha256=report["dataset_sha256"]["locked_test"],
                    expected_checkpoint_sha256="0" * 64,
                    manifest_path=manifest,
                    expected_manifest_sha256=report["manifest_sha256"],
                    rights_receipts_path=root / "rights.jsonl",
                    expected_rights_receipts_sha256=report["rights_receipts_sha256"],
                )


if __name__ == "__main__":
    unittest.main()
