import hashlib
import json
from dataclasses import asdict, replace
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prototype.classiang_native_dataset import build_training_corpus
from prototype.classiang_native_train import run_native_training
from prototype.classiang_native_learning import (
    NativeRoleBindingModel, graph_from_json, labels_from_jsonl, train_and_evaluate_role_model,
)


def _dataset_record(name, source_id):
    text = "moves water; supports bridge; stops water"
    spans = ("moves water", "supports bridge", "stops water")
    offsets = []
    for phrase in spans:
        start = text.index(phrase)
        offsets.append((start, start + len(phrase)))
    return {
        "observation_id": name,
        "subject_id": f"subject:{name}",
        "domain": "mechanics",
        "source_id": source_id,
        "group_id": f"group:{name}",
        "text": text,
        "annotations": [
            {
                "start_char": offsets[0][0], "end_char": offsets[0][1],
                "dimension": "function", "value": "moves-water",
                "purposes": ["recognition"],
            },
            {
                "start_char": offsets[1][0], "end_char": offsets[1][1],
                "dimension": "relation", "value": "supports-bridge",
                "purposes": ["recognition"],
            },
        ],
        "negative_annotations": [
            {"start_char": offsets[2][0], "end_char": offsets[2][1]},
        ],
    }


def _write_manifest(root):
    split_rows = (
        ("train-a1", "source-a", "family-a", "train"),
        ("train-a2", "source-a", "family-a", "train"),
        ("train-b1", "source-b", "family-b", "train"),
        ("train-b2", "source-b", "family-b", "train"),
        ("dev-c1", "source-c", "family-c", "dev"),
        ("dev-c2", "source-c", "family-c", "dev"),
        ("test-d", "source-d", "family-d", "locked_test"),
    )
    rows_by_split = {"train": [], "dev": [], "locked_test": []}
    sources_by_id = {}
    groups = []
    for name, source_id, family_id, split in split_rows:
        rows_by_split[split].append(_dataset_record(name, source_id))
        sources_by_id[source_id] = {
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": f"https://example.test/{source_id}",
            "license_id": "CC0-1.0",
        }
        groups.append({
            "group_id": f"group:{name}",
            "source_id": source_id,
            "split": split,
            "annotation_status": "human_reviewed",
        })

    rows_by_source = {}
    for rows in rows_by_split.values():
        for row in rows:
            rows_by_source.setdefault(row["source_id"], []).append(row)
    source_objects = {}
    for source_id, rows in rows_by_source.items():
        pieces = []
        offset = 0
        for index, row in enumerate(rows):
            if index:
                pieces.append(b"\n")
                offset += 1
            text_bytes = row["text"].encode("utf-8")
            row["source_start_byte"] = offset
            row["source_end_byte"] = offset + len(text_bytes)
            pieces.append(text_bytes)
            offset += len(text_bytes)
        source_objects[source_id] = b"".join(pieces)

    datasets = {}
    for split, examples in rows_by_split.items():
        dataset = {"schema_version": 1, "examples": examples}
        raw = json.dumps(dataset, ensure_ascii=False, sort_keys=True).encode("utf-8")
        filename = f"{split}.json"
        (root / filename).write_bytes(raw)
        datasets[split] = {
            "path": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    receipts = []
    for source_id, source in sources_by_id.items():
        object_path = f"source-objects/{source_id}.txt"
        object_bytes = source_objects[source_id]
        object_file = root / object_path
        object_file.parent.mkdir(parents=True, exist_ok=True)
        object_file.write_bytes(object_bytes)
        source.update({
            "source_object_path": object_path,
            "source_object_id": f"transcription-{source_id}",
            "source_content_sha256": hashlib.sha256(object_bytes).hexdigest(),
            "textual_layer": "received-base-text-only",
            "edition_or_witness_id": f"edition-{source_id}",
        })
        receipts.append({
            "schema_version": 1,
            "receipt_id": f"rights-{source_id}",
            **source,
            "decision": "approved",
            "split_scope": next(group["split"] for group in groups if group["source_id"] == source_id),
            "allowed_uses": ["classiang_text_span_training", "classiang_native_graph_candidate_export"],
            "rights_basis": "Test-only explicit source-object permission",
            "evidence_uris": [f"https://example.test/rights/{source_id}"],
            "reviewer_ids": ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"],
            "adjudicator_id": "ai:provider:model:adjudicator-c",
            "reviewed_at": "2026-11-28T00:00:00Z",
            "expires_at": None,
            "revoked_at": None,
            "noncommercial_only": False,
        })
    rights_raw = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
        for item in receipts
    ).encode("utf-8")
    (root / "rights.jsonl").write_bytes(rights_raw)
    manifest = {
        "schema_version": 3,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": list(sources_by_id.values()),
        "rights_receipts": {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(rights_raw).hexdigest(),
        },
        "groups": groups,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


class NativeDatasetBuilderTests(unittest.TestCase):
    def test_candidate_export_requires_its_own_rights_purpose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_manifest(root)
            rights_path = root / "rights.jsonl"
            receipts = [
                json.loads(line)
                for line in rights_path.read_text(encoding="utf-8").splitlines()
            ]
            for receipt in receipts:
                receipt["allowed_uses"] = ["classiang_text_span_training"]
            raw = "".join(json.dumps(item, sort_keys=True) + "\n" for item in receipts).encode()
            rights_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not authorized for classiang_native_graph_candidate_export"):
                build_training_corpus(manifest_path)

    def test_exports_only_train_split_and_marks_pairs_as_unreviewed_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            locked_test_path = (root / "locked_test.json").resolve()
            original_open = Path.open

            def exporter_process_read_guard(path, mode="r", *args, **kwargs):
                if path.resolve() == locked_test_path and "r" in mode:
                    raise AssertionError("native split exporter must not open locked-test data")
                return original_open(path, mode, *args, **kwargs)

            # The subprocess admission gate may inspect locked_test; this
            # exporter process itself must never open its records.
            with patch.object(Path, "open", exporter_process_read_guard):
                graph, labels, report = build_training_corpus(manifest)
        self.assertEqual(report["records_used"], 4)
        self.assertEqual(report["exported_split"], "train")
        self.assertEqual(report["manifest_record_counts"], {
            "train": 4, "dev": 2, "locked_test": 1,
        })
        self.assertEqual(report["excluded_dev_records"], 2)
        self.assertEqual(report["excluded_locked_test_records"], 1)
        self.assertEqual(report["exporter_loaded_split_only"], "train")
        self.assertFalse(report["other_split_records_loaded_by_exporter"])
        self.assertFalse(report["locked_test_loaded_into_learner_artifact"])
        self.assertEqual({row.source_family for row in labels}, {"family-a", "family-b"})
        self.assertTrue(all(item.source_family in {"family-a", "family-b"} for item in graph.evidence))
        self.assertGreater(report["positive_examples"], 0)
        self.assertGreater(report["negative_examples"], 0)
        self.assertEqual(report["negative_sampling"], "cross_observation_same_source_family_unreviewed_candidate_only")
        self.assertFalse(report["training_eligible"])
        self.assertTrue(all(not row.reviewed for row in labels))
        self.assertTrue(all(row.label_basis == "weak_cooccurrence_proxy" for row in labels))
        relation_map = {row.relation_id: row for row in graph.relations}
        self.assertEqual({row.relation_type for row in graph.relations}, {"has_aspect"})
        for row in labels:
            subjects = {dict(relation_map[rid].roles)["subject"] for rid in row.relation_ids}
            self.assertEqual(len(subjects), 1 if row.label == 1 else 2)
        with self.assertRaisesRegex(ValueError, "independently adjudicated reviewed-pair"):
            train_and_evaluate_role_model(graph, labels, seed=7, dimension=8, epochs=30)

    def test_exports_dev_only_and_refuses_locked_test_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            _graph, labels, report = build_training_corpus(manifest, split="dev")
            self.assertEqual(report["exported_split"], "dev")
            self.assertEqual(report["records_used"], 2)
            self.assertEqual({row.source_family for row in labels}, {"family-c"})
            self.assertEqual(report["exporter_loaded_split_only"], "dev")
            with self.assertRaisesRegex(ValueError, "only train and dev"):
                build_training_corpus(manifest, split="locked_test")

    def test_locked_test_graph_only_export_never_creates_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            graph, labels, report = build_training_corpus(
                manifest, split="locked_test", graph_only=True,
            )
            self.assertEqual(labels, ())
            self.assertTrue(graph.evidence)
            self.assertTrue(graph.relations)
            self.assertEqual({row.source_family for row in graph.evidence}, {"family-d"})
            self.assertTrue(report["graph_only_locked_test"])
            self.assertFalse(report["labels_exported"])
            self.assertFalse(report["training_eligible"])
            self.assertEqual(report["exported_source_family_count"], 1)
            self.assertIsNone(report["label_basis"])
            self.assertIsNone(report["label_shortcut_control"])
            with self.assertRaisesRegex(ValueError, "locked_test requires graph_only=True"):
                build_training_corpus(manifest, split="locked_test")

            graph_out = root / "out" / "locked-test-graph.json"
            labels_out = root / "out" / "must-not-exist-labels.jsonl"
            report_out = root / "out" / "locked-test-graph-report.json"
            completed = subprocess.run(
                [
                    sys.executable, "-m", "prototype.classiang_native_dataset",
                    str(manifest), "--split", "locked_test", "--graph-only",
                    "--graph-out", str(graph_out),
                    "--labels-out", str(labels_out),
                    "--report-out", str(report_out),
                ],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertTrue(graph_out.exists())
            self.assertTrue(report_out.exists())
            self.assertFalse(labels_out.exists())
            cli_report = json.loads(report_out.read_text(encoding="utf-8"))
            self.assertTrue(cli_report["graph_only_locked_test"])
            self.assertFalse(cli_report["labels_exported"])
            graph_payload = json.loads(graph_out.read_text(encoding="utf-8"))
            self.assertEqual(graph_payload["artifact_metadata"]["role"], "locked_test")
            self.assertTrue(graph_payload["artifact_metadata"]["graph_only"])
            self.assertEqual(
                set(graph_payload["artifact_metadata"]["source_dataset_sha256"]),
                {"locked_test"},
            )

    def test_cli_exports_round_trip_compatible_training_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            graph_path = root / "out" / "graph.json"
            labels_path = root / "out" / "labels.jsonl"
            report_path = root / "out" / "report.json"
            subprocess.run(
                [
                    sys.executable, "-m", "prototype.classiang_native_dataset",
                    str(manifest), "--graph-out", str(graph_path),
                    "--labels-out", str(labels_path), "--report-out", str(report_path),
                ],
                check=True, capture_output=True, text=True,
            )
            graph = graph_from_json(graph_path)
            labels = labels_from_jsonl(labels_path)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            graph_digest = hashlib.sha256(graph_path.read_bytes()).hexdigest()
            labels_digest = hashlib.sha256(labels_path.read_bytes()).hexdigest()
        graph.validate()
        self.assertTrue(labels)
        self.assertEqual(report["graph_sha256"], graph_digest)
        self.assertEqual(report["labels_sha256"], labels_digest)
        self.assertEqual({row.source_family for row in labels}, {"family-a", "family-b"})

    def test_one_command_refuses_weak_pairs_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            checkpoint = root / "out" / "model.json"
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run(
                    [
                        sys.executable, "-m", "prototype.classiang_native_train",
                        str(manifest), "--graph-out", str(root / "out" / "graph.json"),
                        "--labels-out", str(root / "out" / "labels.jsonl"),
                        "--dataset-report", str(root / "out" / "dataset-report.json"),
                        "--validation-graph-out", str(root / "out" / "dev-graph.json"),
                        "--validation-labels-out", str(root / "out" / "dev-labels.jsonl"),
                        "--validation-dataset-report", str(root / "out" / "dev-dataset-report.json"),
                        "--checkpoint", str(checkpoint),
                        "--training-report", str(root / "out" / "training-report.json"),
                        "--epochs", "30", "--dimension", "8",
                    ],
                    check=True, capture_output=True, text=True,
                )
            summary = json.loads((root / "out" / "dataset-report.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["training_eligible"])
            self.assertFalse(checkpoint.exists())
            self.assertFalse((root / "out" / "training-report.json").exists())

    def test_one_command_rejects_pair_labels_without_m19_m1_m2_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            train_graph, train_candidates, _ = build_training_corpus(manifest, split="train")
            dev_graph, dev_candidates, _ = build_training_corpus(manifest, split="dev")
            train_gold = root / "train-gold.jsonl"
            dev_gold = root / "dev-gold.jsonl"

            # Synthetic reviewer metadata exists only to test pipeline wiring;
            # it is not a claim that generated fixture labels are real Gold data.
            def write_gold(path, candidates):
                rows = [
                    replace(
                        row, reviewed=True, label_basis="human_reviewed_pair",
                        reviewer_id="test-only-reviewer",
                        adjudication_id=f"test-only:{row.example_id}",
                        scope="synthetic-test-fixture",
                        conditions=("synthetic-test-only",),
                    )
                    for row in candidates
                ]
                path.write_text(
                    "".join(json.dumps(asdict(row), sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8",
                )

            write_gold(train_gold, train_candidates)
            write_gold(dev_gold, dev_candidates)
            checkpoint = root / "out" / "model.json"
            training_report = root / "out" / "training-report.json"
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                run_native_training(
                    manifest,
                    graph_out=root / "out" / "graph.json",
                    labels_out=root / "out" / "labels.jsonl",
                    dataset_report=root / "out" / "dataset-report.json",
                    validation_graph_out=root / "out" / "dev-graph.json",
                    validation_labels_out=root / "out" / "dev-labels.jsonl",
                    validation_dataset_report=root / "out" / "dev-dataset-report.json",
                    checkpoint=checkpoint,
                    training_report=training_report,
                    train_gold_labels=train_gold,
                    dev_gold_labels=dev_gold,
                    epochs=5,
                    dimension=8,
                )
            self.assertFalse(checkpoint.exists())
            self.assertFalse(training_report.exists())

    def test_invalid_gold_manifest_stops_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _write_manifest(root)
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["datasets"]["train"]["sha256"] = "0" * 64
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            checkpoint = root / "out" / "model.json"
            with self.assertRaises(subprocess.CalledProcessError):
                run_native_training(
                    manifest,
                    graph_out=root / "out" / "graph.json",
                    labels_out=root / "out" / "labels.jsonl",
                    dataset_report=root / "out" / "dataset-report.json",
                    validation_graph_out=root / "out" / "dev-graph.json",
                    validation_labels_out=root / "out" / "dev-labels.jsonl",
                    validation_dataset_report=root / "out" / "dev-dataset-report.json",
                    checkpoint=checkpoint,
                    training_report=root / "out" / "training-report.json",
                    epochs=10, dimension=8,
                )
            self.assertFalse(checkpoint.exists())
            self.assertFalse((root / "out" / "training-report.json").exists())

    def test_rejects_record_pair_budget_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = _write_manifest(Path(directory))
            with self.assertRaisesRegex(ValueError, "max_pairs_per_record"):
                build_training_corpus(manifest, max_pairs_per_record=1)


if __name__ == "__main__":
    unittest.main()
