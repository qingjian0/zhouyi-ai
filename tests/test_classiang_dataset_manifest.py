import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_dataset_manifest import validate_manifest


def _record(index: int, source_id: str, group_id: str) -> dict:
    text = f"engine {index} transfers water through pipe"
    start = text.index("transfers water")
    negative_start = text.index("pipe")
    return {
        "observation_id": f"obs-{index}",
        "subject_id": f"subject-{index}",
        "domain": "mechanical",
        "source_id": source_id,
        "group_id": group_id,
        "text": text,
        "annotations": [{
            "start_char": start,
            "end_char": start + len("transfers water"),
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


def _write_fixture(
    root: Path, *, leak_family: bool = False, reviewed: bool = True,
) -> Path:
    split_names = ("train", "dev", "locked_test")
    sources = []
    groups = []
    rights_receipts = []
    datasets = {}
    for index, split in enumerate(split_names):
        source_id = f"source-{index}"
        group_id = f"group-{index}"
        family_id = (
            "shared-family" if leak_family and index in (0, 1)
            else f"family-{index}"
        )
        payload = {"schema_version": 1, "examples": [
            _record(index, source_id, group_id),
        ]}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        filename = f"{split}.json"
        (root / filename).write_bytes(raw)
        datasets[split] = {
            "path": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        source = {
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": f"https://example.test/source/{index}",
            "source_object_id": f"object-{index}",
            "source_version": "sha256:" + hashlib.sha256(f"immutable-source-{index}".encode()).hexdigest(),
            "textual_layer": "received-base-text",
            "edition_witness_id": f"witness-{index}",
            "license_id": "CC-BY-4.0",
        }
        sources.append(source)
        rights_receipts.append(_rights_receipt(source, split))
        groups.append({
            "group_id": group_id,
            "source_id": source_id,
            "split": split,
            "annotation_status": (
                "pending" if not reviewed and split == "locked_test"
                else "human_reviewed"
            ),
        })
    rights_raw = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rights_receipts).encode("utf-8")
    (root / "rights.jsonl").write_bytes(rights_raw)
    manifest = {
        "schema_version": 2,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": sources,
        "rights_receipts": {"path": "rights.jsonl", "sha256": hashlib.sha256(rights_raw).hexdigest()},
        "groups": groups,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


class ClassiangDatasetManifestTests(unittest.TestCase):
    def test_valid_manifest_reports_physically_disjoint_reviewed_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_write_fixture(Path(directory)))
        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["records_by_split"], {
            "train": 1, "dev": 1, "locked_test": 1,
        })
        self.assertEqual(report["groups_by_split"], {
            "train": 1, "dev": 1, "locked_test": 1,
        })
        self.assertTrue(report["source_family_disjoint"])
        self.assertTrue(report["split_files_disjoint"])
        self.assertTrue(report["all_groups_human_reviewed"])
        self.assertEqual(set(report["datasets"]), {"train", "dev", "locked_test"})

    def test_rejects_source_family_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "source-family leakage"):
                validate_manifest(_write_fixture(Path(directory), leak_family=True))

    def test_rejects_unreviewed_locked_test_group(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not human_reviewed"):
                validate_manifest(_write_fixture(Path(directory), reviewed=False))

    def test_rejects_locked_test_dataset_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = _write_fixture(Path(directory))
            locked_path = Path(directory) / "locked_test.json"
            locked_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "locked_test SHA-256 mismatch"):
                validate_manifest(manifest_path)

    def test_rejects_implicit_group_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            train_path = root / "train.json"
            payload = json.loads(train_path.read_text(encoding="utf-8"))
            payload["examples"][0].pop("group_id")
            raw = json.dumps(payload, sort_keys=True).encode("utf-8")
            train_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["train"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "group_id explicitly"):
                validate_manifest(manifest_path)

    def test_rejects_unknown_source_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["groups"][0]["source_id"] = "missing-source"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown source_id"):
                validate_manifest(manifest_path)

    def test_rejects_group_placed_in_the_wrong_split_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            train_payload = json.loads((root / "train.json").read_text(encoding="utf-8"))
            row = train_payload["examples"][0]
            dev_payload = {"schema_version": 1, "examples": [row]}
            raw = json.dumps(dev_payload, sort_keys=True).encode("utf-8")
            (root / "dev.json").write_bytes(raw)
            manifest["datasets"]["dev"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "assigned to train, not dev"):
                validate_manifest(manifest_path)

    def test_rejects_shared_file_for_multiple_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["dev"] = dict(manifest["datasets"]["train"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "separate dataset files"):
                validate_manifest(manifest_path)

    def test_rejects_legacy_boolean_rights_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("rights_receipts")
            manifest["sources"][0]["license_verified"] = True
            manifest["sources"][0]["training_use_allowed"] = True
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source-rights preflight"):
                validate_manifest(manifest_path)

    def test_rejects_wrong_purpose_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rights_path = root / "rights.jsonl"
            rows = [json.loads(line) for line in rights_path.read_text().splitlines()]
            rows[0]["allowed_uses"] = ["another_model_training"]
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            rights_path.write_bytes(raw)
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must authorize only"):
                validate_manifest(manifest_path)

    def test_rejects_multi_purpose_text_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rights_path = root / "rights.jsonl"
            rows = [json.loads(line) for line in rights_path.read_text().splitlines()]
            rows[0]["allowed_uses"].append("classiang_native_graph_label_training")
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            rights_path.write_bytes(raw)
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must authorize only"):
                validate_manifest(manifest_path)

    def test_rejects_missing_source_split_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rights_path = root / "rights.jsonl"
            rows = rights_path.read_text().splitlines()
            rights_path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
            raw = rights_path.read_bytes()
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                validate_manifest(manifest_path)

    def test_rejects_multiple_source_ids_for_the_same_immutable_object(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["sources"][1]["source_object_id"] = manifest["sources"][0]["source_object_id"]
            manifest["sources"][1]["source_version"] = manifest["sources"][0]["source_version"]
            manifest["sources"][1]["textual_layer"] = manifest["sources"][0]["textual_layer"]
            manifest["sources"][1]["edition_witness_id"] = manifest["sources"][0]["edition_witness_id"]
            receipt_rows = [json.loads(line) for line in (root / "rights.jsonl").read_text().splitlines()]
            for row in receipt_rows:
                if row["source_id"] == manifest["sources"][1]["source_id"]:
                    row["source_object_id"] = manifest["sources"][1]["source_object_id"]
                    row["source_version"] = manifest["sources"][1]["source_version"]
                    row["textual_layer"] = manifest["sources"][1]["textual_layer"]
                    row["edition_witness_id"] = manifest["sources"][1]["edition_witness_id"]
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in receipt_rows).encode()
            (root / "rights.jsonl").write_bytes(raw)
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "aliased by multiple source IDs"):
                validate_manifest(manifest_path)

    def test_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["locked_test"]["path"] = "../locked.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe relative path"):
                validate_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
