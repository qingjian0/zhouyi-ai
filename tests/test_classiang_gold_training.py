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
    manifest = {
        "schema_version": 2,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": [
            {
                "source_id": "source-train",
                "source_family_id": "family-train",
                "source_uri": "https://example.test/train",
                "license_id": "CC-BY-4.0",
                "license_verified": True,
                "training_use_allowed": True,
            },
            {
                "source_id": "source-dev",
                "source_family_id": "family-dev",
                "source_uri": "https://example.test/dev",
                "license_id": "CC-BY-4.0",
                "license_verified": True,
                "training_use_allowed": True,
            },
            {
                "source_id": "source-test",
                "source_family_id": "family-test",
                "source_uri": "https://example.test/test",
                "license_id": "CC-BY-4.0",
                "license_verified": True,
                "training_use_allowed": True,
            },
        ],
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
            self.assertEqual(report["training_tier"], "gold")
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
                )


if __name__ == "__main__":
    unittest.main()
