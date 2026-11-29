import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_gold_evaluate import evaluate_locked_test
from prototype.classiang_gold_train import train_gold_from_manifest
from prototype.classiang_dataset_manifest import validate_manifest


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


def _source_text_sha256(rows) -> str:
    canonical = [
        {"observation_id": row["observation_id"], "text": row["text"]}
        for row in rows
    ]
    raw = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _fixture(root: Path, *, historical_gold: bool = False) -> Path:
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
    all_rows = [row for split in ("train", "dev", "locked_test") for row in split_rows[split]]
    source_ids = sorted({row["source_id"] for row in all_rows})
    sources = []
    for source_id in source_ids:
        rows = [row for row in all_rows if row["source_id"] == source_id]
        if historical_gold:
            sources.append({
                "source_id": source_id,
                "source_family_id": f"family-{source_id}",
                "source_uri": f"https://example.test/{source_id}",
                "text_object_id": f"project-transcription-{source_id}",
                "textual_layer": "received-base-text-only",
                "work_id": f"work-{source_id}",
                "edition_id": f"edition-{source_id}",
                "witness_id": f"witness-{source_id}",
                "object_kind": "project_transcription",
                "license_id": "CC0-1.0",
                "rights_basis": "Test-only source-specific rights fixture; no real Gold source is asserted",
                "source_text_sha256": _source_text_sha256(rows),
            })
        else:
            sources.append({
                "source_id": source_id,
                "source_family_id": f"family-{source_id}",
                "source_uri": f"synthetic://fixture/{source_id}",
                "text_object_id": f"synthetic-text-{source_id}",
                "textual_layer": "synthetic-generated-text",
                "work_id": f"synthetic-work-{source_id}",
                "edition_id": f"synthetic-edition-{source_id}",
                "witness_id": f"synthetic-witness-{source_id}",
                "object_kind": "synthetic_fixture",
                "license_id": "SYNTHETIC-NOT-APPLICABLE",
                "rights_basis": "Synthetic engineering fixture only",
                "source_text_sha256": _source_text_sha256(rows),
            })
    manifest = {
        "schema_version": 3,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v3",
        "corpus_class": "historical_gold" if historical_gold else "synthetic_fixture",
        "rights_receipts": None,
        "sources": sources,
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
    if historical_gold:
        receipts = []
        for index, source in enumerate(sources, 1):
            receipts.append({
                "schema_version": 1,
                "receipt_id": f"manifest-test-rights-{index}",
                "source_id": source["source_id"],
                "source_uri": source["source_uri"],
                "source_text_sha256": source["source_text_sha256"],
                "source_lineage": [
                    source["work_id"], source["edition_id"], source["witness_id"],
                ],
                "object_kind": source["object_kind"],
                "text_object_id": source["text_object_id"],
                "textual_layer": source["textual_layer"],
                "license_id": source["license_id"],
                "decision": "approved",
                "allowed_uses": ["classiang_text_span_training"],
                "rights_basis": source["rights_basis"],
                "evidence_uris": [source["source_uri"], f"https://example.test/rights/{source['source_id']}"],
                "reviewer_ids": ["fixture-reviewer-a", "fixture-reviewer-b"],
                "adjudicator_id": "fixture-adjudicator-c",
                "reviewed_at": "2026-11-29T00:00:00Z",
                "expires_at": None,
                "revoked_at": None,
                "noncommercial_only": False,
            })
        rights_raw = "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in receipts
        ).encode("utf-8")
        (root / "rights.jsonl").write_bytes(rights_raw)
        manifest["rights_receipts"] = {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(rights_raw).hexdigest(),
        }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return path


def _legacy_v2_fixture(root: Path) -> Path:
    manifest_path = _fixture(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    manifest["split_policy"] = "source_family_disjoint_v2"
    manifest.pop("corpus_class")
    manifest.pop("rights_receipts")
    manifest["sources"] = [
        {
            "source_id": source["source_id"],
            "source_family_id": source["source_family_id"],
            "source_uri": source["source_uri"],
            "license_id": "CC-BY-4.0",
            "license_verified": True,
            "training_use_allowed": True,
        }
        for source in manifest["sources"]
    ]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path

class ClassiangGoldTrainingTests(unittest.TestCase):
    def test_trainer_uses_train_dev_then_separate_sealed_locked_test_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            checkpoint = root / "model.json"
            report_path = root / "report.json"
            report = train_gold_from_manifest(
                manifest, checkpoint_path=checkpoint, report_path=report_path,
                allow_synthetic_fixture=True,
            )
            self.assertTrue(checkpoint.exists())
            self.assertTrue(report_path.exists())
            self.assertEqual(report["training_tier"], "synthetic_smoke")
            self.assertEqual(report["corpus_class"], "synthetic_fixture")
            self.assertIsNone(report["rights_receipt_sha256"])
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
                    allow_synthetic_fixture=True,
                )
            self.assertFalse(checkpoint.exists())

    def test_locked_evaluator_rejects_changed_or_unsealed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json", allow_synthetic_fixture=True,
            )
            test_path = root / "locked_test.json"
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                evaluate_locked_test(
                    dataset_path=test_path,
                    manifest_path=manifest,
                    checkpoint_path=root / "model.json",
                    expected_manifest_sha256=report["manifest_sha256"],
                    expected_dataset_sha256=report["dataset_sha256"]["locked_test"],
                    expected_checkpoint_sha256="0" * 64,
                    expected_rights_receipt_sha256=None,
                )

    def test_manifest_v2_boolean_declarations_no_longer_authorize_gold_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _legacy_v2_fixture(root)
            checkpoint = root / "must-not-exist.json"
            with self.assertRaisesRegex(ValueError, "manifest-v2"):
                train_gold_from_manifest(
                    manifest, checkpoint_path=checkpoint, report_path=root / "report.json",
                    allow_synthetic_fixture=True,
                )
            self.assertFalse(checkpoint.exists())

    def test_synthetic_fixture_requires_explicit_smoke_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            checkpoint = root / "must-not-exist.json"
            with self.assertRaisesRegex(ValueError, "explicit allow_synthetic_fixture"):
                train_gold_from_manifest(
                    manifest, checkpoint_path=checkpoint, report_path=root / "report.json",
                )
            self.assertFalse(checkpoint.exists())

    def test_manifest_v3_historical_gold_requires_source_specific_purpose_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root, historical_gold=True)
            admission = validate_manifest(manifest)
            self.assertEqual(admission["schema_version"], 3)
            self.assertEqual(admission["corpus_class"], "historical_gold")
            self.assertEqual(admission["rights_required_use"], "classiang_text_span_training")
            self.assertEqual(len(admission["rights_receipt_ids"]), 3)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            self.assertEqual(report["training_tier"], "gold")
            self.assertEqual(
                report["locked_test_evaluator"]["rights_required_use"],
                "classiang_text_span_training",
            )
            self.assertEqual(
                report["locked_test_evaluator"]["rights_receipt_sha256"],
                report["rights_receipt_sha256"],
            )

    def test_historical_gold_missing_or_wrong_purpose_receipt_fails_before_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _fixture(root, historical_gold=True)
            rights_path = root / "rights.jsonl"
            rows = [json.loads(line) for line in rights_path.read_text(encoding="utf-8").splitlines()]
            rows.pop()
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")
            rights_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                train_gold_from_manifest(
                    manifest_path, checkpoint_path=root / "model.json",
                    report_path=root / "report.json",
                )
            self.assertFalse((root / "model.json").exists())


if __name__ == "__main__":
    unittest.main()
