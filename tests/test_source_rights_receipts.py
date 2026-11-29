from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.source_rights_receipts import (
    GRAPH_PURPOSE,
    SourceRightsError,
    verify_graph_source_rights,
)


def _source() -> dict:
    return {
        "source_id": "source-book-a",
        "source_family_id": "family-book-a",
        "source_object_id": "transcription-book-a",
        "source_version": "sha256:" + hashlib.sha256(b"immutable witness text").hexdigest(),
        "textual_layer": "received-base-text",
        "edition_witness_id": "witness-edition-a",
        "license_id": "CC-BY-4.0",
    }


def _receipt(source: dict, *, purpose: str = GRAPH_PURPOSE) -> dict:
    return {
        "schema_version": 1,
        "receipt_id": "receipt-graph-a",
        **source,
        "decision": "approved",
        "allowed_uses": [purpose],
        "split_scope": "graph_input",
        "rights_basis": "Source-object permission reviewed for graph/label training",
        "evidence_uris": ["https://example.test/rights/source-book-a"],
        "reviewer_ids": ["reviewer-a", "reviewer-b"],
        "adjudicator_id": "independent-adjudicator",
        "reviewed_at": "2026-11-29T09:00:00Z",
        "expires_at": None,
        "revoked_at": None,
        "noncommercial_only": False,
    }


class GraphSourceRightsTests(unittest.TestCase):
    def _write_inputs(self, root: Path, *, include_metadata: bool = True):
        source = _source()
        evidence = {
            "evidence_id": "evidence-1",
            "source_id": source["source_id"],
            "source_family": source["source_family_id"],
            "locator": "juan-1/page-3",
            "license_id": source["license_id"],
            "reviewed": True,
        }
        if include_metadata:
            evidence.update({
                "source_object_id": source["source_object_id"],
                "source_version": source["source_version"],
                "textual_layer": source["textual_layer"],
                "edition_witness_id": source["edition_witness_id"],
            })
        graph_path = root / "graph.json"
        graph_path.write_text(json.dumps({
            "schema_version": 1,
            "input_profile": "source_rights_admitted",
            "evidence": [evidence],
            "symbols": [],
            "relations": [],
        }), encoding="utf-8")
        labels_path = root / "labels.jsonl"
        labels_path.write_text(json.dumps({
            "example_id": "example-1",
            "group_id": "group-1",
            "source_family": source["source_family_id"],
            "evidence_ids": ["evidence-1"],
            "label": "positive",
        }) + "\n", encoding="utf-8")
        rights_path = root / "rights.jsonl"
        rights_path.write_text(
            json.dumps(_receipt(source), ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return graph_path, labels_path, rights_path, source

    def test_accepts_exact_source_specific_graph_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory))
            report = verify_graph_source_rights(
                [graph], [labels], rights_receipts_path=rights,
            )
            self.assertEqual(report["required_use"], GRAPH_PURPOSE)
            self.assertEqual(report["source_count"], 1)
            self.assertEqual(report["receipt_ids"], ["receipt-graph-a"])
            self.assertEqual(len(report["graph_inputs"][0]["graph_sha256"]), 64)

    def test_rejects_graph_without_edition_and_object_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory), include_metadata=False)
            with self.assertRaisesRegex(SourceRightsError, "lacks source-object identity"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_receipt_for_the_wrong_model_purpose(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, source = self._write_inputs(Path(directory))
            rights.write_text(json.dumps(_receipt(source, purpose="classiang_text_span_training")) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "must authorize only"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_multi_purpose_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, source = self._write_inputs(Path(directory))
            row = _receipt(source)
            row["allowed_uses"] = [GRAPH_PURPOSE, "classiang_text_span_training"]
            rights.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "must authorize only"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_receipt_bound_to_a_different_source_object_version(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, source = self._write_inputs(Path(directory))
            bad = _receipt(source)
            bad["source_version"] = "sha256:" + ("0" * 64)
            rights.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "does not match source_version"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_uncovered_or_extra_graph_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph, labels, rights, _ = self._write_inputs(root)
            rights.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "rights coverage mismatch"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_one_immutable_graph_object_aliased_by_multiple_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph, labels, rights, source = self._write_inputs(root)
            payload = json.loads(graph.read_text(encoding="utf-8"))
            second = dict(payload["evidence"][0])
            second.update({
                "evidence_id": "evidence-2",
                "source_id": "source-book-b",
                "source_family": "family-book-b",
            })
            payload["evidence"].append(second)
            graph.write_text(json.dumps(payload), encoding="utf-8")
            label = json.loads(labels.read_text(encoding="utf-8"))
            label["evidence_ids"].append("evidence-2")
            labels.write_text(json.dumps(label) + "\n", encoding="utf-8")
            second_source = {
                **source,
                "source_id": "source-book-b",
                "source_family_id": "family-book-b",
            }
            first_receipt = _receipt(source)
            second_receipt = _receipt(second_source)
            second_receipt["receipt_id"] = "receipt-graph-b"
            rights.write_text(
                json.dumps(first_receipt) + "\n" + json.dumps(second_receipt) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SourceRightsError, "aliased by multiple source IDs"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_expired_rights_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory))
            row = json.loads(rights.read_text(encoding="utf-8"))
            row["expires_at"] = "2026-11-28T00:00:00Z"
            rights.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "has expired"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_revoked_rights_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory))
            row = json.loads(rights.read_text(encoding="utf-8"))
            row["revoked_at"] = "2026-11-28T00:00:00Z"
            rights.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "has been revoked"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_noncommercial_only_rights(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory))
            row = json.loads(rights.read_text(encoding="utf-8"))
            row["noncommercial_only"] = True
            rights.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "non-commercial-only"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)

    def test_rejects_label_evidence_not_present_in_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            graph, labels, rights, _ = self._write_inputs(Path(directory))
            labels.write_text(json.dumps({
                "example_id": "example-1",
                "evidence_ids": ["missing-evidence"],
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SourceRightsError, "evidence absent from graph"):
                verify_graph_source_rights([graph], [labels], rights_receipts_path=rights)


if __name__ == "__main__":
    unittest.main()
