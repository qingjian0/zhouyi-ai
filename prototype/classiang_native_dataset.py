"""Build a reviewed, source-family-aware native training graph from Gold text data.

This is a data-preparation command, not the learner. It validates the Gold
manifest before exporting one requested train/dev learner split, or a
locked-test-only feature graph without any relation-pair labels. Locked-test
labels are never exported to learner artifacts.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from itertools import combinations
from pathlib import Path
import tempfile
import subprocess
import sys

from prototype.classiang_learning import load_records
from prototype.classiang_source_rights import NATIVE_GRAPH_CANDIDATE_EXPORT
from prototype.classiang_native_graph_artifact import build_graph_artifact_metadata
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_learning import CompositionLabel


def _stable_id(prefix: str, *parts: str) -> str:
    payload = "\\0".join(parts).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(payload).hexdigest()[:20]}"


def build_training_corpus(
    manifest_path: str | Path,
    *,
    split: str = "train",
    max_pairs_per_record: int = 256,
    graph_only: bool = False,
) -> tuple[SymbolGraph, tuple[CompositionLabel, ...], dict]:
    """Export co-observed positive pairs and cross-observation hard negatives.

    Both labels use the same has_aspect relation type. Positive pairs share
    one observed subject; negative pairs combine aspects from distinct records
    in the same source family. This removes the explicit negative-marker
    shortcut from the first-generation training objective.

    The locked-test-only graph_only mode emits evidence-bound graph features
    without creating any CompositionLabel or learner label artifact. It is
    intended to run as a separate evaluator/preflight process.
    """
    if not isinstance(graph_only, bool):
        raise ValueError("graph_only must be a boolean")
    if graph_only:
        if split != "locked_test":
            raise ValueError("graph-only export is reserved for the locked_test split")
    elif split not in {"train", "dev"}:
        raise ValueError("only train and dev splits may be exported to the learner; locked_test requires graph_only=True")
    if isinstance(max_pairs_per_record, bool) or not isinstance(max_pairs_per_record, int) or max_pairs_per_record < 1:
        raise ValueError("max_pairs_per_record must be a positive integer")
    manifest_file = Path(manifest_path).resolve()
    # Run complete v3 source-rights admission (including locked-test validation) in a
    # short-lived preflight process. This exporter receives only hashes and
    # aggregate counts; it never loads the other split files.
    completed = subprocess.run(
        [
            sys.executable, "-m", "prototype.classiang_dataset_manifest",
            str(manifest_file), "--required-use", NATIVE_GRAPH_CANDIDATE_EXPORT, "--json",
        ],
        check=False, capture_output=True, text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ValueError(f"Gold manifest preflight rejected the dataset: {detail}")
    try:
        admission = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gold manifest preflight returned invalid JSON") from exc
    if (admission.get("schema_version") != 3
            or admission.get("split_files_disjoint") is not True
            or admission.get("rights_required_use") != NATIVE_GRAPH_CANDIDATE_EXPORT):
        raise ValueError("native dataset export requires v3 source rights for native graph candidate export")
    manifest_digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    if manifest_digest != admission.get("manifest_sha256"):
        raise ValueError("Gold manifest changed after preflight")

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    dataset_item = admission["datasets"][split]
    dataset_path = (manifest_file.parent / dataset_item["path"]).resolve()
    if manifest_file.parent not in dataset_path.parents:
        raise ValueError("selected dataset path escapes manifest directory")
    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != dataset_item["sha256"]:
        raise ValueError(f"{split} dataset changed after manifest preflight")
    groups = {row["group_id"]: row for row in manifest["groups"]}
    sources = {row["source_id"]: row for row in manifest["sources"]}
    records = load_records(dataset_path)
    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != dataset_item["sha256"]:
        raise ValueError(f"{split} dataset changed while being loaded")
    rechecked = subprocess.run(
        [
            sys.executable, "-m", "prototype.classiang_dataset_manifest",
            str(manifest_file), "--required-use", NATIVE_GRAPH_CANDIDATE_EXPORT, "--json",
        ],
        check=False, capture_output=True, text=True,
    )
    if rechecked.returncode != 0:
        detail = rechecked.stderr.strip() or rechecked.stdout.strip()
        raise ValueError(f"native candidate-export rights recheck failed: {detail}")
    try:
        rechecked_admission = json.loads(rechecked.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("native candidate-export rights recheck returned invalid JSON") from exc
    if rechecked_admission != admission:
        raise ValueError("source rights, source objects or dataset snapshots changed during candidate export")
    for record in records:
        if record.group_id not in groups or groups[record.group_id]["split"] != split:
            raise ValueError(f"{split} dataset contains a record assigned to another split")
    split_records = tuple(records)

    evidence_by_id: dict[str, EvidenceRef] = {}
    symbols: list[Symbol] = []
    relations: list[Relation] = []
    labels: list[CompositionLabel] = []
    family_records: dict[str, list[dict]] = {}
    used_records = 0

    for record in split_records:
        if not record.annotations:
            continue
        source = sources[record.source_id]
        family = source["source_family_id"]
        subject_id = _stable_id("subject", record.observation_id)
        subject_evidence: list[str] = []
        positive_relations: list[str] = []

        for index, annotation in enumerate(record.annotations):
            evidence_id = (
                f"text:{record.observation_id}:{record.source_id}:"
                f"chars:{annotation.start_char}-{annotation.end_char}"
            )
            evidence_by_id[evidence_id] = EvidenceRef(
                evidence_id, record.source_id, family,
                f"observation:{record.observation_id}:chars:{annotation.start_char}-{annotation.end_char}",
                source["license_id"], True,
            )
            subject_evidence.append(evidence_id)
            aspect_id = _stable_id(
                "aspect", record.observation_id, str(index),
                annotation.dimension, annotation.value,
            )
            symbols.append(Symbol(
                aspect_id, record.domain, "annotated_aspect",
                (("dimension", annotation.dimension), ("value", annotation.value)),
                (evidence_id,), record.context,
            ))
            relation_id = _stable_id("relation", record.observation_id, "aspect", str(index))
            relations.append(Relation(
                relation_id, "has_aspect",
                (("subject", subject_id), ("aspect", aspect_id)),
                (evidence_id,),
                conditions=tuple(sorted(f"purpose:{item}" for item in annotation.purposes)),
                context=record.context,
            ))
            positive_relations.append(relation_id)

        symbols.append(Symbol(
            subject_id, record.domain, "observed_subject",
            (("subject_id", record.subject_id),),
            tuple(sorted(set(subject_evidence))), record.context,
        ))
        if not graph_only:
            record_positive_pairs = list(combinations(positive_relations, 2))
            for index, pair in enumerate(record_positive_pairs):
                relation_ids = tuple(sorted(pair))
                evidence_ids = tuple(sorted({
                    evidence_id
                    for relation in relations if relation.relation_id in relation_ids
                    for evidence_id in relation.evidence_ids
                }))
                labels.append(CompositionLabel(
                    example_id=_stable_id("example", record.observation_id, "positive", str(index)),
                    group_id=record.group_id, source_family=family,
                    relation_ids=relation_ids, evidence_ids=evidence_ids,
                    label=1, reviewed=False, label_basis="weak_cooccurrence_proxy",
                ))
            family_records.setdefault(family, []).append({
                "observation_id": record.observation_id,
                "group_id": record.group_id,
                "relation_ids": tuple(positive_relations),
            })
        used_records += 1

    negative_examples = 0
    for family, family_rows in (() if graph_only else sorted(family_records.items())):
        cross_record_pairs = [
            (left, right)
            for left_index, left_row in enumerate(family_rows)
            for right_row in family_rows[left_index + 1:]
            for left in left_row["relation_ids"]
            for right in right_row["relation_ids"]
        ]
        if len(cross_record_pairs) > max_pairs_per_record * max(1, len(family_rows)):
            raise ValueError(
                f"source family {family} exceeds max_pairs_per_record hard-negative budget"
            )
        for index, pair in enumerate(cross_record_pairs):
            relation_ids = tuple(sorted(pair))
            evidence_ids = tuple(sorted({
                evidence_id
                for relation in relations if relation.relation_id in relation_ids
                for evidence_id in relation.evidence_ids
            }))
            selected_relations = [
                relation for relation in relations if relation.relation_id in relation_ids
            ]
            subject_ids = {dict(relation.roles)["subject"] for relation in selected_relations}
            if len(subject_ids) != 2:
                raise ValueError("hard-negative pair must span two distinct observed subjects")
            group_ids = sorted({
                row["group_id"] for row in family_rows
                if set(row["relation_ids"]) & set(relation_ids)
            })
            labels.append(CompositionLabel(
                example_id=_stable_id("example", family, "cross-record-negative", str(index), *relation_ids),
                group_id="|".join(group_ids), source_family=family,
                relation_ids=relation_ids, evidence_ids=evidence_ids,
                label=0, reviewed=False, label_basis="weak_cooccurrence_proxy",
            ))
            negative_examples += 1

    graph = SymbolGraph(
        evidence=tuple(evidence_by_id[key] for key in sorted(evidence_by_id)),
        symbols=tuple(symbols),
        relations=tuple(relations),
    )
    graph.validate()
    final_gate = subprocess.run(
        [
            sys.executable, "-m", "prototype.classiang_dataset_manifest",
            str(manifest_file), "--required-use", NATIVE_GRAPH_CANDIDATE_EXPORT, "--json",
        ],
        check=False, capture_output=True, text=True,
    )
    if final_gate.returncode != 0:
        detail = final_gate.stderr.strip() or final_gate.stdout.strip()
        raise ValueError(f"native candidate-export final rights gate failed: {detail}")
    try:
        final_admission = json.loads(final_gate.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("native candidate-export final rights gate returned invalid JSON") from exc
    if final_admission != admission:
        raise ValueError("source rights, transcription objects or split snapshots changed during graph export")
    if graph_only:
        if not graph.relations or not graph.evidence:
            raise ValueError("locked_test graph-only split must contain reviewed evidence and relations")
        if labels:
            raise AssertionError("locked_test graph-only export must never create labels")
    elif not labels or not any(row.label == 1 for row in labels) or not any(row.label == 0 for row in labels):
        raise ValueError(
            f"{split} split must contain within-record positive pairs and "
            "cross-record negatives from the same source family"
        )
    family_count = (
        len({row.source_family for row in graph.evidence})
        if graph_only else len({row.source_family for row in labels})
    )
    report = {
        "schema_version": 1,
        "manifest_sha256": admission["manifest_sha256"],
        "rights_required_use": admission["rights_required_use"],
        "rights_receipts_sha256": admission["rights_receipts"]["sha256"],
        "rights_receipt_ids": admission["rights_receipts"]["receipt_ids"],
        "dataset_sha256": dataset_item["sha256"],
        "dataset_record_count": len(split_records),
        "manifest_record_counts": admission["records_by_split"],
        "exported_split": split,
        "exported_record_count": len(split_records),
        "records_used": used_records,
        "excluded_train_records": admission["records_by_split"]["train"] if split != "train" else 0,
        "excluded_dev_records": admission["records_by_split"]["dev"] if split != "dev" else 0,
        "excluded_locked_test_records": admission["records_by_split"]["locked_test"],
        "exporter_loaded_split_only": split,
        "other_split_records_loaded_by_exporter": False,
        "graph_only_locked_test": graph_only,
        "labels_exported": not graph_only,
        "exported_source_family_count": family_count,
        "positive_examples": sum(row.label == 1 for row in labels),
        "negative_examples": sum(row.label == 0 for row in labels),
        "negative_sampling": "disabled_for_graph_only" if graph_only else "cross_observation_same_source_family_unreviewed_candidate_only",
        "training_eligible": False,
        "label_basis": None if graph_only else "weak_cooccurrence_proxy",
        "label_shortcut_control": None if graph_only else {
            "positive_relation_types": ["has_aspect"],
            "negative_relation_types": ["has_aspect"],
            "explicit_negative_marker_used": False,
            "shared_subject_overlap_is_label_defining": True,
            "general_composition_supervision": False,
            "requires_independent_reviewed_relation_pair_labels": True,
        },
        "locked_test_loaded_into_learner_artifact": False,
        "limitations": [
            "the first objective is weak supervision for within-record co-observation versus cross-record pairing, not analogy or causal validity",
            "all exported pair labels are unreviewed candidate proposals, not Gold labels; they cannot enter a learner",
            "the negative pairs are not semantically adjudicated hard negatives; they encode a different-observation sampling rule",
            "shared-subject overlap is confounded with the label and can be learned as a shortcut",
            "general composition learning requires independently reviewed relation-pair compatibility labels",
            "dev and locked-test labels are excluded from training artifacts",
            "manifest validation checks declared provenance and permissions; it does not independently prove legal rights or semantic truth",
        ],
    }
    return graph, tuple(labels), report

def _write_json(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=target.parent, delete=False,
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    temporary.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--graph-out", default="artifacts/classiang-native-train-graph.json")
    parser.add_argument("--labels-out", default="artifacts/classiang-native-train-labels.jsonl")
    parser.add_argument("--report-out", default="artifacts/classiang-native-dataset-report.json")
    parser.add_argument("--max-pairs-per-record", type=int, default=256)
    parser.add_argument("--split", choices=("train", "dev", "locked_test"), default="train")
    parser.add_argument("--graph-only", action="store_true",
                        help="locked-test-only mode: export evidence-bound features without labels")
    args = parser.parse_args()
    if args.split == "locked_test" and not args.graph_only:
        parser.error("locked_test requires --graph-only; labels are never exported")
    if args.split != "locked_test" and args.graph_only:
        parser.error("--graph-only is reserved for locked_test")
    graph, labels, report = build_training_corpus(
        args.manifest, split=args.split,
        max_pairs_per_record=args.max_pairs_per_record,
        graph_only=args.graph_only,
    )
    graph_payload = {
        "schema_version": 1,
        "artifact_metadata": build_graph_artifact_metadata(
            role=args.split,
            graph_only=args.graph_only,
            manifest_sha256=report["manifest_sha256"],
            source_dataset_sha256={args.split: report["dataset_sha256"]},
        ),
        "evidence": [asdict(item) for item in graph.evidence],
        "symbols": [asdict(item) for item in graph.symbols],
        "relations": [asdict(item) for item in graph.relations],
    }
    _write_json(args.graph_out, graph_payload)
    if not args.graph_only:
        labels_path = Path(args.labels_out)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = "".join(json.dumps(asdict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in labels)
        labels_path.write_text(encoded, encoding="utf-8")
        report["labels_sha256"] = hashlib.sha256(labels_path.read_bytes()).hexdigest()
    report["graph_sha256"] = hashlib.sha256(Path(args.graph_out).read_bytes()).hexdigest()
    _write_json(args.report_out, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
