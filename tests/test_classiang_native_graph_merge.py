import hashlib
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_graph_merge import merge_train_validation_graphs
from prototype.classiang_native_learning import graph_from_json
from prototype.classiang_native_graph_artifact import build_graph_artifact_metadata


def _graph(prefix: str, family: str, *, shared_evidence_id: str | None = None) -> SymbolGraph:
    evidence_id = shared_evidence_id or f"evidence:{prefix}"
    evidence = EvidenceRef(
        evidence_id=evidence_id,
        source_id=f"source:{prefix}",
        source_family=family,
        locator=f"book:{prefix}#p1",
        license_id="public_domain",
        reviewed=True,
    )
    subject = Symbol(
        symbol_id=f"subject:{prefix}",
        domain="natural",
        symbol_type="subject",
        attributes=(),
        evidence_ids=(evidence_id,),
    )
    feature = Symbol(
        symbol_id=f"feature:{prefix}",
        domain="natural",
        symbol_type="feature",
        attributes=(("dimension", "function"), ("value", f"moves-{prefix}")),
        evidence_ids=(evidence_id,),
    )
    relation = Relation(
        relation_id=f"relation:{prefix}",
        relation_type="has_observed_feature",
        roles=(("subject", subject.symbol_id), ("feature", feature.symbol_id)),
        evidence_ids=(evidence_id,),
    )
    graph = SymbolGraph(
        evidence=(evidence,),
        symbols=(subject, feature),
        relations=(relation,),
    )
    graph.validate()
    return graph


def _write_graph(path: Path, graph: SymbolGraph, *, role: str | None = None,
                 manifest_sha256: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected_role = role or path.stem
    manifest_digest = manifest_sha256 or hashlib.sha256(b"fixture-manifest").hexdigest()
    source_splits = {
        "train": {"train": hashlib.sha256(b"train-source-data").hexdigest()},
        "dev": {"dev": hashlib.sha256(b"dev-source-data").hexdigest()},
        "locked_test": {"locked_test": hashlib.sha256(b"locked-test-source-data").hexdigest()},
    }
    payload = {
        "schema_version": 1,
        "artifact_metadata": build_graph_artifact_metadata(
            role=selected_role,
            graph_only=(selected_role == "locked_test"),
            manifest_sha256=manifest_digest,
            source_dataset_sha256=source_splits[selected_role],
        ),
        "evidence": [asdict(row) for row in graph.evidence],
        "symbols": [asdict(row) for row in graph.symbols],
        "relations": [asdict(row) for row in graph.relations],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


class NativeTrainValidationGraphMergeTests(unittest.TestCase):
    def test_merges_only_train_and_validation_and_preserves_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.json"
            dev_path = root / "dev.json"
            output = root / "train-validation.json"
            report_path = root / "merge-report.json"
            _write_graph(train_path, _graph("train", "family-train"))
            _write_graph(dev_path, _graph("dev", "family-dev"))

            report = merge_train_validation_graphs(
                train_path, dev_path, graph_out=output, report_out=report_path,
            )
            merged = graph_from_json(output)
            self.assertEqual(len(merged.evidence), 2)
            self.assertEqual(len(merged.symbols), 4)
            self.assertEqual(len(merged.relations), 2)
            self.assertEqual(
                {row.source_family for row in merged.evidence},
                {"family-train", "family-dev"},
            )
            self.assertTrue(report["source_families_disjoint"])
            self.assertTrue(report["source_ids_disjoint"])
            self.assertFalse(report["locked_test_input_accepted"])
            self.assertEqual(report["artifact_metadata"]["role"], "train_validation")
            self.assertFalse(report["artifact_metadata"]["graph_only"])
            self.assertEqual(set(report["artifact_metadata"]["source_dataset_sha256"]), {"train", "dev"})
            self.assertEqual(
                report["merged_graph_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )
            self.assertTrue(report_path.exists())
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_report["merged_graph_sha256"], report["merged_graph_sha256"])

    def test_rejects_overlapping_source_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            dev = root / "dev.json"
            _write_graph(train, _graph("train", "shared-family"))
            _write_graph(dev, _graph("dev", "shared-family"))
            with self.assertRaisesRegex(ValueError, "source_families"):
                merge_train_validation_graphs(
                    train, dev, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )

    def test_rejects_duplicate_evidence_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            dev = root / "dev.json"
            _write_graph(train, _graph("train", "family-train"))
            _write_graph(dev, _graph("dev", "family-dev", shared_evidence_id="evidence:train"))
            with self.assertRaisesRegex(ValueError, "evidence_ids"):
                merge_train_validation_graphs(
                    train, dev, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )

    def test_rejects_same_or_hardlinked_input_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            _write_graph(train, _graph("train", "family-train"))
            with self.assertRaisesRegex(ValueError, "separate physical files"):
                merge_train_validation_graphs(
                    train, train, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )
            hardlink = root / "validation-hardlink.json"
            os.link(train, hardlink)
            with self.assertRaisesRegex(ValueError, "separate physical files"):
                merge_train_validation_graphs(
                    train, hardlink, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )

    def test_cli_merges_train_and_dev_without_a_test_input_argument(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            dev = root / "dev.json"
            output = root / "merged.json"
            report = root / "report.json"
            _write_graph(train, _graph("train", "family-train"))
            _write_graph(dev, _graph("dev", "family-dev"))
            completed = subprocess.run(
                [
                    sys.executable, "-m", "prototype.classiang_native_graph_merge",
                    str(train), str(dev),
                    "--graph-out", str(output),
                    "--report-out", str(report),
                ],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["evidence"]), 2)
            self.assertTrue(json.loads(report.read_text(encoding="utf-8"))["source_families_disjoint"])

    def test_rejects_locked_test_graph_when_supplied_as_train_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            locked = root / "train.json"
            dev = root / "dev.json"
            _write_graph(locked, _graph("locked", "family-locked"), role="locked_test")
            _write_graph(dev, _graph("dev", "family-dev"))
            with self.assertRaisesRegex(ValueError, "role must be train"):
                merge_train_validation_graphs(
                    locked, dev, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )

    def test_rejects_train_dev_graphs_from_different_manifests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            dev = root / "dev.json"
            _write_graph(train, _graph("train", "family-train"))
            _write_graph(
                dev, _graph("dev", "family-dev"),
                manifest_sha256=hashlib.sha256(b"different-manifest").hexdigest(),
            )
            with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                merge_train_validation_graphs(
                    train, dev, graph_out=root / "out.json",
                    report_out=root / "report.json",
                )

    def test_rejects_output_aliasing_an_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train = root / "train.json"
            dev = root / "dev.json"
            _write_graph(train, _graph("train", "family-train"))
            _write_graph(dev, _graph("dev", "family-dev"))
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                merge_train_validation_graphs(
                    train, dev, graph_out=train, report_out=root / "report.json",
                )


if __name__ == "__main__":
    unittest.main()
