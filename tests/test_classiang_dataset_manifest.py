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


def _write_fixture(
    root: Path, *, leak_family: bool = False, reviewed: bool = True,
) -> Path:
    split_names = ("train", "dev", "locked_test")
    sources = []
    groups = []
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
        sources.append({
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": f"https://example.test/source/{index}",
            "license_id": "CC-BY-4.0",
            "license_verified": True,
            "training_use_allowed": True,
        })
        groups.append({
            "group_id": group_id,
            "source_id": source_id,
            "split": split,
            "annotation_status": (
                "pending" if not reviewed and split == "locked_test"
                else "human_reviewed"
            ),
        })
    manifest = {
        "schema_version": 2,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": sources,
        "groups": groups,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


def _v3_fixture(root: Path, *, historical_gold: bool = False, tamper: str | None = None) -> Path:
    path = _write_fixture(root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    all_rows = []
    for split in ("train", "dev", "locked_test"):
        payload = json.loads((root / manifest["datasets"][split]["path"]).read_text(encoding="utf-8"))
        all_rows.extend(payload["examples"])
    sources = []
    for old in manifest["sources"]:
        source_id = old["source_id"]
        rows = [row for row in all_rows if row["source_id"] == source_id]
        canonical = [
            {"observation_id": row["observation_id"], "text": row["text"]}
            for row in rows
        ]
        text_digest = hashlib.sha256(json.dumps(
            canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        sources.append({
            "source_id": source_id,
            "source_family_id": old["source_family_id"],
            "source_uri": (
                f"https://example.test/{source_id}" if historical_gold
                else f"synthetic://fixture/{source_id}"
            ),
            "text_object_id": f"text-object-{source_id}",
            "textual_layer": "received-base-text-only" if historical_gold else "synthetic-generated-text",
            "work_id": f"work-{source_id}",
            "edition_id": f"edition-{source_id}",
            "witness_id": f"witness-{source_id}",
            "object_kind": "project_transcription" if historical_gold else "synthetic_fixture",
            "license_id": "CC0-1.0" if historical_gold else "SYNTHETIC-NOT-APPLICABLE",
            "rights_basis": "test-only attestation; not a real Gold claim" if historical_gold else "synthetic engineering fixture only",
            "source_text_sha256": text_digest,
        })
    manifest["schema_version"] = 3
    manifest["split_policy"] = "source_family_disjoint_v3"
    manifest["corpus_class"] = "historical_gold" if historical_gold else "synthetic_fixture"
    manifest["rights_receipts"] = None
    manifest["sources"] = sources
    if historical_gold:
        receipts = []
        for index, source in enumerate(sources, 1):
            receipts.append({
                "schema_version": 1,
                "receipt_id": f"manifest-v3-test-rights-{index}",
                "source_id": source["source_id"],
                "source_uri": source["source_uri"],
                "source_text_sha256": source["source_text_sha256"],
                "source_lineage": [source["work_id"], source["edition_id"], source["witness_id"]],
                "object_kind": source["object_kind"],
                "text_object_id": source["text_object_id"],
                "textual_layer": source["textual_layer"],
                "license_id": source["license_id"],
                "decision": "approved",
                "allowed_uses": ["classiang_text_span_training"],
                "rights_basis": source["rights_basis"],
                "evidence_uris": [source["source_uri"], f"https://example.test/rights/{source['source_id']}"],
                "reviewer_ids": ["reviewer-a", "reviewer-b"],
                "adjudicator_id": "adjudicator-c",
                "reviewed_at": "2026-11-29T00:00:00Z",
                "expires_at": None,
                "revoked_at": None,
                "noncommercial_only": False,
            })
        if tamper == "wrong-purpose":
            receipts[0]["allowed_uses"] = ["native_language_model_training"]
        elif tamper == "wrong-object":
            receipts[0]["text_object_id"] = "another-text-object"
        elif tamper == "wrong-layer":
            receipts[0]["textual_layer"] = "commentary"
        elif tamper == "wrong-version":
            receipts[0]["source_text_sha256"] = "0" * 64
        elif tamper == "missing":
            receipts.pop()
        elif tamper == "extra":
            receipts.append(dict(receipts[0], source_id="unmanifested-source", receipt_id="extra-rights"))
        raw = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in receipts
        ).encode("utf-8")
        (root / "rights.jsonl").write_bytes(raw)
        manifest["rights_receipts"] = {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    elif tamper == "synthetic-with-rights":
        manifest["rights_receipts"] = {"path": "rights.jsonl", "sha256": "0" * 64}
    path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True), encoding="utf-8")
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

    def test_manifest_v3_synthetic_fixture_is_not_historical_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_v3_fixture(Path(directory)))
        self.assertEqual(report["schema_version"], 3)
        self.assertEqual(report["corpus_class"], "synthetic_fixture")
        self.assertIsNone(report["rights_required_use"])
        self.assertIsNone(report["rights_receipt_sha256"])
        self.assertEqual(len(report["source_text_sha256"]), 3)

    def test_manifest_v3_historical_gold_requires_exact_source_rights_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_v3_fixture(Path(directory), historical_gold=True))
        self.assertEqual(report["corpus_class"], "historical_gold")
        self.assertEqual(report["rights_required_use"], "classiang_text_span_training")
        self.assertEqual(len(report["rights_receipt_ids"]), 3)
        self.assertEqual(len(report["rights_receipt_sha256"]), 64)

    def test_manifest_v3_rejects_missing_extra_and_wrong_purpose_receipts(self):
        for tamper, message in (
            ("missing", "coverage mismatch"),
            ("extra", "coverage mismatch"),
            ("wrong-purpose", "does not explicitly permit classiang_text_span_training"),
        ):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, message):
                    validate_manifest(_v3_fixture(
                        Path(directory), historical_gold=True, tamper=tamper,
                    ))

    def test_manifest_v3_rejects_wrong_object_layer_and_content_version(self):
        for tamper, message in (
            ("wrong-object", "text_object_id mismatch"),
            ("wrong-layer", "textual_layer mismatch"),
            ("wrong-version", "source_text_sha256 mismatch"),
        ):
            with self.subTest(tamper=tamper), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, message):
                    validate_manifest(_v3_fixture(
                        Path(directory), historical_gold=True, tamper=tamper,
                    ))

    def test_manifest_v3_rejects_synthetic_source_with_historical_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "must set rights_receipts to null"):
                validate_manifest(_v3_fixture(
                    Path(directory), tamper="synthetic-with-rights",
                ))

    def test_manifest_v3_rejects_source_text_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _v3_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["sources"][0]["source_text_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source text object SHA-256 mismatch"):
                validate_manifest(manifest_path)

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
