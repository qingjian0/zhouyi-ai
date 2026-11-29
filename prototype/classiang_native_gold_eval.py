"""Process-isolated preflight and locked-test evaluation for the native Classiang model.

The training process receives only preflight metadata. This module opens all
partitions in a short-lived admission process, then opens locked-test labels in
a separate read-only evaluation process after checkpoint sealing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from prototype.classiang_native_operator_model import (
    MODEL_TYPE as RECURRENT_MODEL_TYPE,
    NativeRelationalCompositionModel,
    _summarize_test_predictions,
    build_examples_from_verified_admission,
    NativeCompositionQuery,
    _load_reviewed_task_annotations,
)
from prototype.classiang_native_parallel import (
    MODEL_TYPE as PARALLEL_MODEL_TYPE,
    ParallelSparseHyperedgeModel,
)
from prototype.classiang_native_foundation import (
    MODEL_TYPE as FOUNDATION_MODEL_TYPE,
    NativeClassiangFoundationModel,
)
from prototype.classiang_native_learning import graph_from_json, labels_from_jsonl
from prototype.classiang_native_admission import assert_native_gold_split_disjoint
from prototype.classiang_native_graph_artifact import read_graph_artifact_metadata
from prototype.training_rights_receipts import verify_training_rights_for_admission_file


def _load_native_model_checkpoint(path: str | Path):
    """Dispatch only to a known native checkpoint architecture."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    model_type = payload.get("model_type")
    if model_type == RECURRENT_MODEL_TYPE:
        return NativeRelationalCompositionModel.load(path)
    if model_type == PARALLEL_MODEL_TYPE:
        return ParallelSparseHyperedgeModel.load(path)
    if model_type == FOUNDATION_MODEL_TYPE:
        return NativeClassiangFoundationModel.load(path)
    raise ValueError(f"unsupported native Classiang checkpoint model_type: {model_type!r}")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_digest(path: str | Path, expected: str, name: str) -> None:
    if _sha256(path) != expected:
        raise ValueError(f"{name} changed after native Gold preflight/checkpoint sealing")


def _assert_train_test_graph_disjoint(train_validation_graph, locked_test_graph) -> None:
    """Reject shared graph entities and provenance across train/dev and locked test."""
    shared = {
        "evidence_ids": ({row.evidence_id for row in train_validation_graph.evidence}
                         & {row.evidence_id for row in locked_test_graph.evidence}),
        "symbol_ids": ({row.symbol_id for row in train_validation_graph.symbols}
                       & {row.symbol_id for row in locked_test_graph.symbols}),
        "relation_ids": ({row.relation_id for row in train_validation_graph.relations}
                         & {row.relation_id for row in locked_test_graph.relations}),
        "source_ids": ({row.source_id for row in train_validation_graph.evidence}
                       & {row.source_id for row in locked_test_graph.evidence}),
        "source_families": ({row.source_family for row in train_validation_graph.evidence}
                            & {row.source_family for row in locked_test_graph.evidence}),
    }
    overlap = {key: sorted(values) for key, values in shared.items() if values}
    if overlap:
        raise ValueError(
            "train/validation graph contains locked-test data or shared provenance: "
            f"{overlap}"
        )


def preflight_native_gold(
    *, graph_path: str | Path, test_graph_path: str | Path,
    train_labels_path: str | Path, validation_labels_path: str | Path,
    test_labels_path: str | Path,
    train_admission_path: str | Path, validation_admission_path: str | Path,
    test_admission_path: str | Path, m1_database: str | Path,
    train_rights_receipts_path: str | Path,
    validation_rights_receipts_path: str | Path,
    test_rights_receipts_path: str | Path,
    required_use: str = "native_structural_model_training",
    test_task_annotations_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify purpose-specific rights first, then all Gold partitions in a non-training process."""
    # Rights are checked from M2 lineage metadata before this process resolves
    # any M1 source bytes through the existing Gold admission path.
    rights_summaries = {
        "train": verify_training_rights_for_admission_file(
            admission_path=train_admission_path,
            rights_receipts_path=train_rights_receipts_path, split="train",
            required_use=required_use,
        ),
        "validation": verify_training_rights_for_admission_file(
            admission_path=validation_admission_path,
            rights_receipts_path=validation_rights_receipts_path, split="validation",
            required_use=required_use,
        ),
        "test": verify_training_rights_for_admission_file(
            admission_path=test_admission_path,
            rights_receipts_path=test_rights_receipts_path, split="test",
            required_use=required_use,
        ),
    }
    graph_file = Path(graph_path).resolve()
    test_graph_file = Path(test_graph_path).resolve()
    if graph_file == test_graph_file:
        raise ValueError("train/validation and locked-test graphs must be separate files")
    try:
        if graph_file.samefile(test_graph_file):
            raise ValueError("train/validation and locked-test graphs must not alias the same file")
    except OSError:
        pass

    train_graph_metadata = read_graph_artifact_metadata(
        graph_file, expected_role="train_validation", expected_graph_only=False,
    )
    test_graph_metadata = read_graph_artifact_metadata(
        test_graph_file, expected_role="locked_test", expected_graph_only=True,
        expected_manifest_sha256=train_graph_metadata["manifest_sha256"],
    )

    paths = {
        "graph": graph_file, "test_graph": test_graph_file,
        "train_labels": train_labels_path, "validation_labels": validation_labels_path,
        "test_labels": test_labels_path, "train_admission": train_admission_path,
        "validation_admission": validation_admission_path, "test_admission": test_admission_path,
        "train_rights_receipts": train_rights_receipts_path,
        "validation_rights_receipts": validation_rights_receipts_path,
        "test_rights_receipts": test_rights_receipts_path,
    }
    if test_task_annotations_path is not None:
        paths["test_task_annotations"] = Path(test_task_annotations_path)
    initial_hashes = {key: _sha256(path) for key, path in paths.items()}
    rights_receipt_hashes = {
        "train": rights_summaries["train"]["rights_file_sha256"],
        "validation": rights_summaries["validation"]["rights_file_sha256"],
        "test": rights_summaries["test"]["rights_file_sha256"],
    }
    for split, key in (
        ("train", "train_rights_receipts"),
        ("validation", "validation_rights_receipts"),
        ("test", "test_rights_receipts"),
    ):
        if initial_hashes[key] != rights_receipt_hashes[split]:
            raise ValueError(
                f"{split} rights receipt file changed between verification and native Gold preflight"
            )
    rights_admission_hashes = {
        "train": rights_summaries["train"]["admission_file_sha256"],
        "validation": rights_summaries["validation"]["admission_file_sha256"],
        "test": rights_summaries["test"]["admission_file_sha256"],
    }
    for split, key in (
        ("train", "train_admission"),
        ("validation", "validation_admission"),
        ("test", "test_admission"),
    ):
        if initial_hashes[key] != rights_admission_hashes[split]:
            raise ValueError(
                f"{split} admission changed between rights verification and native Gold preflight"
            )

    graph = graph_from_json(graph_file)
    test_graph = graph_from_json(test_graph_file)
    _assert_train_test_graph_disjoint(graph, test_graph)

    train_labels = labels_from_jsonl(train_labels_path)
    validation_labels = labels_from_jsonl(validation_labels_path)
    test_labels = labels_from_jsonl(test_labels_path)

    assert_native_gold_split_disjoint(
        train_admission_path, validation_admission_path, test_admission_path,
    )
    examples = {
        "train": build_examples_from_verified_admission(
            graph=graph, labels=train_labels, admission_path=train_admission_path,
            m1_database=m1_database, split="train",
        ),
        "validation": build_examples_from_verified_admission(
            graph=graph, labels=validation_labels, admission_path=validation_admission_path,
            m1_database=m1_database, split="validation",
        ),
        "test": build_examples_from_verified_admission(
            graph=test_graph, labels=test_labels, admission_path=test_admission_path,
            m1_database=m1_database, split="test",
        ),
    }
    if any(not rows for rows in examples.values()):
        raise ValueError("train, validation and test Gold partitions must all be non-empty")

    families = {
        split: {row.label.source_family for row in rows}
        for split, rows in examples.items()
    }
    groups = {
        split: {row.label.group_id for row in rows}
        for split, rows in examples.items()
    }
    splits = ("train", "validation", "test")
    for index, left in enumerate(splits):
        for right in splits[index + 1:]:
            if families[left] & families[right]:
                raise ValueError(f"native Gold source_family leakage across {left}/{right}")
            if groups[left] & groups[right]:
                raise ValueError(f"native Gold group_id leakage across {left}/{right}")

    paths = {
        "graph": graph_path,
        "test_graph": test_graph_path,
        "train_labels": train_labels_path,
        "validation_labels": validation_labels_path,
        "test_labels": test_labels_path,
        "train_admission": train_admission_path,
        "validation_admission": validation_admission_path,
        "test_admission": test_admission_path,
        "train_rights_receipts": train_rights_receipts_path,
        "validation_rights_receipts": validation_rights_receipts_path,
        "test_rights_receipts": test_rights_receipts_path,
    }
    if test_task_annotations_path is not None:
        paths["test_task_annotations"] = Path(test_task_annotations_path)
    final_hashes = {key: _sha256(path) for key, path in paths.items()}
    if initial_hashes != final_hashes:
        raise ValueError("native Gold artifacts changed while preflight was reading them")

    return {
        "format": "zhouyi-ai.native-classiang-gold-preflight",
        "schema_version": 1,
        "source_family_splits_disjoint": True,
        "group_splits_disjoint": True,
        "train_validation_test_graphs_disjoint": True,
        "manifest_sha256": train_graph_metadata["manifest_sha256"],
        "graph_artifact_roles": {
            "train_validation": train_graph_metadata["role"],
            "locked_test": test_graph_metadata["role"],
        },
        "example_count_by_split": {key: len(examples[key]) for key in splits},
        "source_family_count_by_split": {key: len(families[key]) for key in splits},
        "group_count_by_split": {key: len(groups[key]) for key in splits},
        "artifact_sha256": initial_hashes,
        "rights_required_use": required_use,
        "rights_receipt_sha256": rights_receipt_hashes,
        "rights_receipt_ids": {
            split: rights_summaries[split]["receipt_ids"]
            for split in ("train", "validation", "test")
        },
        "rights_admission_sha256": rights_admission_hashes,
        "locked_test_task_annotations_preflighted": test_task_annotations_path is not None,
        "locked_test_opened_by_process": "native_gold_preflight",
        "claim_boundary": (
            "Preflight validates M19/M1/M2 admission and split disjointness in a "
            "separate process. It returns metadata and digests only; it does not train."
        ),
    }


def evaluate_locked_test(
    *, test_graph_path: str | Path, test_labels_path: str | Path,
    test_admission_path: str | Path, m1_database: str | Path,
    checkpoint_path: str | Path, expected_test_graph_sha256: str,
    expected_test_labels_sha256: str, expected_test_admission_sha256: str,
    expected_checkpoint_sha256: str, expected_manifest_sha256: str,
    test_rights_receipts_path: str | Path,
    expected_test_rights_receipts_sha256: str,
    required_use: str = "native_structural_model_training",
    test_task_annotations_path: str | Path | None = None,
    expected_test_task_annotations_sha256: str | None = None,
) -> dict[str, Any]:
    """Read test labels only in this post-seal, read-only evaluator process."""
    sealed_inputs = [
        (test_graph_path, expected_test_graph_sha256, "test graph"),
        (test_labels_path, expected_test_labels_sha256, "test labels"),
        (test_admission_path, expected_test_admission_sha256, "test admission"),
        (checkpoint_path, expected_checkpoint_sha256, "checkpoint"),
        (test_rights_receipts_path, expected_test_rights_receipts_sha256, "test rights receipts"),
    ]
    if test_task_annotations_path is not None:
        sealed_inputs.append((
            test_task_annotations_path,
            expected_test_task_annotations_sha256,
            "locked-test task annotations",
        ))
    for path, expected, name in sealed_inputs:
        _require_digest(path, expected, name)

    rights_summary = verify_training_rights_for_admission_file(
        admission_path=test_admission_path,
        rights_receipts_path=test_rights_receipts_path, split="test",
        required_use=required_use,
    )
    if rights_summary["rights_file_sha256"] != expected_test_rights_receipts_sha256:
        raise ValueError("test rights receipt file changed after locked evaluation sealing")
    if rights_summary["admission_file_sha256"] != expected_test_admission_sha256:
        raise ValueError("test admission changed between rights verification and locked evaluation")

    test_graph_metadata = read_graph_artifact_metadata(
        test_graph_path, expected_role="locked_test", expected_graph_only=True,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    test_graph = graph_from_json(test_graph_path)
    test_labels = labels_from_jsonl(test_labels_path)
    test_examples = build_examples_from_verified_admission(
        graph=test_graph, labels=test_labels, admission_path=test_admission_path,
        m1_database=m1_database, split="test",
    )
    if not test_examples:
        raise ValueError("locked test Gold partition must be non-empty")
    _require_digest(
        test_rights_receipts_path, expected_test_rights_receipts_sha256,
        "test rights receipts after M1/M2 admission",
    )

    model = _load_native_model_checkpoint(checkpoint_path)
    task_evaluation: dict[str, Any] = {}
    if getattr(model, "task_heads", None):
        if test_task_annotations_path is None or not expected_test_task_annotations_sha256:
            raise ValueError("foundation locked evaluation requires separately sealed task annotations")
        _require_digest(
            test_task_annotations_path, expected_test_task_annotations_sha256,
            "locked-test task annotations",
        )
        task_targets = _load_reviewed_task_annotations(test_task_annotations_path)
        if set(task_targets) != set(model.task_heads):
            raise ValueError("locked-test task annotation heads do not match checkpoint task heads")
        by_id = {row.label.example_id: row for row in test_examples}
        task_evaluation = {}
        predictions_by_id = {
            row.label.example_id: model.predict_query(
                test_graph,
                NativeCompositionQuery(row.order.relation_ids, row.context),
            )["task_predictions"]
            for row in test_examples
        }
        for task, annotations in sorted(task_targets.items()):
            labels = model.task_heads[task]["labels"]
            confusion = {label: {predicted: 0 for predicted in labels} for label in labels}
            correct = 0
            classified = 0
            for example_id, annotation in annotations.items():
                if example_id not in by_id:
                    raise ValueError(f"locked-test task {task!r} references a non-test example")
                annotation.validate_for(
                    by_id[example_id], task=task, label_space=set(labels),
                )
                prediction = predictions_by_id[example_id][task]
                actual = annotation.label
                predicted = prediction["predicted_label"]
                confusion[actual][predicted] += 1
                if prediction["decision_status"] == "classified":
                    classified += 1
                    correct += int(prediction["decision"] == actual)
            if not annotations:
                raise ValueError(f"locked-test task {task!r} has no reviewed annotations")
            task_evaluation[task] = {
                "examples": len(annotations),
                "accuracy": sum(
                    predictions_by_id[example_id][task]["predicted_label"] == annotation.label
                    for example_id, annotation in annotations.items()
                ) / len(annotations),
                "decision_coverage": classified / len(annotations),
                "selective_accuracy": correct / classified if classified else None,
                "confusion_matrix": confusion,
            }
    elif test_task_annotations_path is not None:
        raise ValueError("task annotations supplied for a checkpoint without task heads")
    # Close the TOCTOU window between hashing and parsing/loading the artifacts.
    sealed_files = [
        (test_graph_path, expected_test_graph_sha256, "test graph"),
        (test_labels_path, expected_test_labels_sha256, "test labels"),
        (test_admission_path, expected_test_admission_sha256, "test admission"),
        (test_rights_receipts_path, expected_test_rights_receipts_sha256, "test rights receipts"),
        (checkpoint_path, expected_checkpoint_sha256, "checkpoint"),
    ]
    if test_task_annotations_path is not None:
        sealed_files.append((
            test_task_annotations_path, expected_test_task_annotations_sha256,
            "locked-test task annotations",
        ))
    for path, expected, name in sealed_files:
        _require_digest(path, expected, name)

    predictions = [model.predict(test_graph, row) for row in test_examples]
    return {
        "format": "zhouyi-ai.native-classiang-locked-test-report",
        "schema_version": 1,
        "evaluation_split": "M2_test",
        "test_examples": len(test_examples),
        "test_source_families": sorted({row.label.source_family for row in test_examples}),
        "test_group_count": len({row.label.group_id for row in test_examples}),
        "test_gold_classes": sorted({row.label.label for row in test_examples}),
        "test_graph_sha256": expected_test_graph_sha256,
        "graph_artifact_metadata": test_graph_metadata,
        "manifest_sha256": expected_manifest_sha256,
        "test_labels_sha256": expected_test_labels_sha256,
        "test_admission_sha256": expected_test_admission_sha256,
        "test_rights_required_use": required_use,
        "test_rights_receipts_sha256": expected_test_rights_receipts_sha256,
        "test_rights_receipt_ids": rights_summary["receipt_ids"],
        "checkpoint_sha256": expected_checkpoint_sha256,
        "checkpoint_sealed_before_test_load": True,
        "model_parameters_updated": False,
        "task_evaluation": task_evaluation,
        "test_task_annotations_sha256": expected_test_task_annotations_sha256,
        **_summarize_test_predictions(test_examples, predictions),
        "claim_boundary": (
            "Read-only test evaluation in a separate process after checkpoint sealing. "
            "The result is limited to the admitted source set and does not establish "
            "general-purpose natural-language or cross-domain capability."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "evaluate"))
    for name in (
        "graph", "test-graph", "train-labels", "validation-labels", "test-labels",
        "train-admission", "validation-admission", "test-admission",
        "train-rights-receipts", "validation-rights-receipts", "test-rights-receipts",
        "expected-test-rights-receipts-sha256",
        "m1-database", "checkpoint", "expected-test-graph-sha256",
        "expected-test-labels-sha256", "expected-test-admission-sha256",
        "expected-checkpoint-sha256", "expected-manifest-sha256",
        "test-task-annotations", "expected-test-task-annotations-sha256",
    ):
        parser.add_argument("--" + name, required=False)
    parser.add_argument(
        "--required-use", required=False,
        choices=("native_language_model_training", "native_structural_model_training"),
        default="native_structural_model_training",
    )
    args = parser.parse_args(argv)

    if args.phase == "preflight":
        required = (
            "graph", "test_graph", "train_labels", "validation_labels", "test_labels",
            "train_admission", "validation_admission", "test_admission",
            "train_rights_receipts", "validation_rights_receipts",
            "test_rights_receipts", "m1_database",
        )
        missing = [name for name in required if not getattr(args, name)]
        if missing:
            parser.error("preflight missing: " + ", ".join(missing))
        report = preflight_native_gold(
            graph_path=args.graph,
            test_graph_path=args.test_graph,
            train_labels_path=args.train_labels,
            validation_labels_path=args.validation_labels,
            test_labels_path=args.test_labels,
            train_admission_path=args.train_admission,
            validation_admission_path=args.validation_admission,
            test_admission_path=args.test_admission,
            m1_database=args.m1_database,
            train_rights_receipts_path=args.train_rights_receipts,
            validation_rights_receipts_path=args.validation_rights_receipts,
            test_rights_receipts_path=args.test_rights_receipts,
            required_use=args.required_use,
            test_task_annotations_path=args.test_task_annotations,
        )
    else:
        required = (
            "test_graph", "test_labels", "test_admission", "test_rights_receipts",
            "expected_test_rights_receipts_sha256", "m1_database", "checkpoint",
            "expected_test_graph_sha256", "expected_test_labels_sha256",
            "expected_test_admission_sha256", "expected_checkpoint_sha256",
            "expected_manifest_sha256",
        )
        missing = [name for name in required if not getattr(args, name)]
        if missing:
            parser.error("evaluate missing: " + ", ".join(missing))
        report = evaluate_locked_test(
            test_graph_path=args.test_graph,
            test_labels_path=args.test_labels,
            test_admission_path=args.test_admission,
            m1_database=args.m1_database,
            checkpoint_path=args.checkpoint,
            expected_test_graph_sha256=args.expected_test_graph_sha256,
            expected_test_labels_sha256=args.expected_test_labels_sha256,
            expected_test_admission_sha256=args.expected_test_admission_sha256,
            test_rights_receipts_path=args.test_rights_receipts,
            expected_test_rights_receipts_sha256=args.expected_test_rights_receipts_sha256,
            required_use=args.required_use,
            expected_checkpoint_sha256=args.expected_checkpoint_sha256,
            expected_manifest_sha256=args.expected_manifest_sha256,
            test_task_annotations_path=args.test_task_annotations,
            expected_test_task_annotations_sha256=args.expected_test_task_annotations_sha256,
        )

    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
