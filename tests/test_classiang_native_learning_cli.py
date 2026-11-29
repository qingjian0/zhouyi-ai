from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from tests.test_classiang_native_learning import training_fixture


class NativeLearningCliRightsTests(unittest.TestCase):
    def _write_source_graph(self, root: Path):
        graph, labels = training_fixture()
        source_versions = {
            f"source-{index}": "sha256:" + hashlib.sha256(
                f"immutable-fixture-source-{index}".encode()
            ).hexdigest()
            for index in range(4)
        }
        evidence = []
        source_rows = {}
        for item in graph.evidence:
            source_id = item.source_id
            index = int(source_id.split("-")[-1])
            family_id = item.source_family
            source = {
                "source_id": source_id,
                "source_family_id": family_id,
                "source_object_id": f"object-{source_id}",
                "source_version": source_versions[source_id],
                "textual_layer": "received-base-text",
                "edition_witness_id": f"witness-{source_id}",
                "license_id": item.license_id,
            }
            source_rows[source_id] = source
            evidence.append({
                **asdict(item),
                "source_object_id": source["source_object_id"],
                "source_version": source["source_version"],
                "textual_layer": source["textual_layer"],
                "edition_witness_id": source["edition_witness_id"],
            })
        graph_path = root / "graph.json"
        graph_path.write_text(json.dumps({
            "schema_version": 1,
            "input_profile": "source_rights_admitted",
            "evidence": evidence,
            "symbols": [asdict(item) for item in graph.symbols],
            "relations": [asdict(item) for item in graph.relations],
        }), encoding="utf-8")
        labels_path = root / "labels.jsonl"
        labels_path.write_text(
            "".join(json.dumps(asdict(item)) + "\n" for item in labels),
            encoding="utf-8",
        )
        rights_path = root / "rights.jsonl"
        rights_rows = []
        for source_id, source in sorted(source_rows.items()):
            rights_rows.append({
                "schema_version": 1,
                "receipt_id": f"receipt-{source_id}-graph",
                **source,
                "decision": "approved",
                "allowed_uses": ["classiang_native_graph_label_training"],
                "split_scope": "graph_input",
                "rights_basis": "Test fixture permission for structural graph training",
                "evidence_uris": [f"https://example.test/rights/{source_id}"],
                "reviewer_ids": ["reviewer-a", "reviewer-b"],
                "adjudicator_id": "independent-adjudicator",
                "reviewed_at": "2026-11-29T00:00:00Z",
                "expires_at": None,
                "revoked_at": None,
                "noncommercial_only": False,
            })
        rights_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rights_rows),
            encoding="utf-8",
        )
        return graph_path, labels_path, rights_path

    def test_source_rights_admitted_cli_runs_training_and_seals_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph, labels, rights = self._write_source_graph(root)
            checkpoint = root / "model.json"
            report_path = root / "report.json"
            completed = subprocess.run([
                sys.executable, "-m", "prototype.classiang_native_learning",
                str(graph), str(labels),
                "--input-profile", "source_rights_admitted",
                "--rights-receipts", str(rights),
                "--checkpoint", str(checkpoint),
                "--report", str(report_path),
                "--model", "role-binding",
                "--dimension", "8",
                "--epochs", "5",
                "--seed", "11",
            ], check=False, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(report_path.is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["input_profile"], "source_rights_admitted")
            self.assertEqual(report["training_tier"], "source_rights_checked_graph_research")
            self.assertEqual(report["source_rights_preflight"]["source_count"], 4)
            self.assertEqual(len(report["source_rights_preflight"]["receipt_ids"]), 4)

    def test_synthetic_cli_rejects_graph_without_explicit_synthetic_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph, labels = training_fixture()
            graph_path = root / "graph.json"
            graph_path.write_text(json.dumps({
                "schema_version": 1,
                "evidence": [asdict(item) for item in graph.evidence],
                "symbols": [asdict(item) for item in graph.symbols],
                "relations": [asdict(item) for item in graph.relations],
            }), encoding="utf-8")
            labels_path = root / "labels.jsonl"
            labels_path.write_text(
                "".join(json.dumps(asdict(item)) + "\n" for item in labels),
                encoding="utf-8",
            )
            completed = subprocess.run([
                sys.executable, "-m", "prototype.classiang_native_learning",
                str(graph_path), str(labels_path),
                "--input-profile", "synthetic_research",
                "--checkpoint", str(root / "model.json"),
                "--report", str(root / "report.json"),
            ], check=False, capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("requires graph input_profile=synthetic_research", completed.stderr)
            self.assertFalse((root / "model.json").exists())


if __name__ == "__main__":
    unittest.main()
