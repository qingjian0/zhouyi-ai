import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native_graph_rights import validate_graph_rights_manifest
from prototype.classiang_source_rights import NATIVE_GRAPH_TRAINING


def _fixture(root: Path, *, evidence_ids=None, allowed_uses=None):
    source_bytes = b"native graph source transcription"
    source_path = root / "source.txt"
    source_path.write_bytes(source_bytes)
    graph = {
        "schema_version": 1,
        "evidence": [{
            "evidence_id": "evidence-a",
            "source_id": "source-a",
            "source_family": "family-a",
            "locator": "chapter-1/paragraph-1",
            "license_id": "CC0-1.0",
            "reviewed": True,
        }],
    }
    graph_raw = json.dumps(graph, sort_keys=True).encode()
    (root / "graph.json").write_bytes(graph_raw)
    labels_raw = (json.dumps({
        "example_id": "example-a",
        "source_family": "family-a",
        "evidence_ids": ["evidence-a"],
    }) + "\n").encode()
    (root / "labels.jsonl").write_bytes(labels_raw)
    source = {
        "source_id": "source-a",
        "source_family_id": "family-a",
        "source_uri": "https://example.test/source-a",
        "source_object_path": "source.txt",
        "source_object_id": "transcription-a",
        "source_content_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "textual_layer": "diplomatic-transcription",
        "edition_or_witness_id": "witness-a",
        "license_id": "CC0-1.0",
    }
    receipt = {
        "schema_version": 1,
        "receipt_id": "receipt-a",
        **source,
        "decision": "approved",
        "allowed_uses": allowed_uses or [NATIVE_GRAPH_TRAINING],
        "rights_basis": "Test-only explicit native graph permission",
        "evidence_uris": ["https://example.test/rights/source-a"],
        "reviewer_ids": ["reviewer-a", "reviewer-b"],
        "adjudicator_id": "adjudicator-c",
        "reviewed_at": "2026-11-28T00:00:00Z",
        "expires_at": None,
        "revoked_at": None,
        "noncommercial_only": False,
    }
    rights_raw = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    (root / "rights.jsonl").write_bytes(rights_raw)
    source_row = {**source, "evidence_ids": evidence_ids or ["evidence-a"]}
    manifest = {
        "schema_version": 1,
        "profile": "source_rights_admitted_graph",
        "required_use": NATIVE_GRAPH_TRAINING,
        "graph_sha256": hashlib.sha256(graph_raw).hexdigest(),
        "labels_sha256": hashlib.sha256(labels_raw).hexdigest(),
        "validation_graph_sha256": None,
        "validation_labels_sha256": None,
        "sources": [source_row],
        "rights_receipts": {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(rights_raw).hexdigest(),
        },
    }
    manifest_path = root / "graph-rights.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class ClassiangNativeGraphRightsTests(unittest.TestCase):
    def test_accepts_exact_graph_evidence_and_purpose_bound_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = validate_graph_rights_manifest(
                rights_manifest_path=manifest,
                graph_path=root / "graph.json",
                labels_path=root / "labels.jsonl",
            )
        self.assertEqual(report["required_use"], NATIVE_GRAPH_TRAINING)
        self.assertEqual(report["evidence_count"], 1)
        self.assertEqual(report["source_count"], 1)

    def test_rejects_rights_receipt_for_different_training_purpose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root, allowed_uses=["classiang_text_span_training"])
            with self.assertRaisesRegex(ValueError, "not authorized"):
                validate_graph_rights_manifest(
                    rights_manifest_path=manifest,
                    graph_path=root / "graph.json",
                    labels_path=root / "labels.jsonl",
                )

    def test_rejects_missing_evidence_id_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root, evidence_ids=["some-other-evidence"])
            with self.assertRaisesRegex(ValueError, "exact graph evidence IDs"):
                validate_graph_rights_manifest(
                    rights_manifest_path=manifest,
                    graph_path=root / "graph.json",
                    labels_path=root / "labels.jsonl",
                )

    def test_rejects_graph_byte_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            (root / "graph.json").write_text('{"schema_version": 1, "evidence": []}')
            with self.assertRaisesRegex(ValueError, "bytes do not match"):
                validate_graph_rights_manifest(
                    rights_manifest_path=manifest,
                    graph_path=root / "graph.json",
                    labels_path=root / "labels.jsonl",
                )


if __name__ == "__main__":
    unittest.main()
