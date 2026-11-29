"""Merge train and validation native graphs without accepting locked-test inputs.

The command deliberately has exactly two graph inputs. A locked-test graph
cannot be supplied to this merger and must remain isolated for post-seal
evaluation.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_learning import graph_from_json
from prototype.classiang_native_graph_artifact import build_graph_artifact_metadata, read_graph_artifact_metadata


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_file(left: Path, right: Path) -> bool:
    try:
        return left.samefile(right)
    except OSError:
        return False


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False,
    ) as handle:
        handle.write(encoded)
        temporary = Path(handle.name)
    temporary.replace(path)


def merge_train_validation_graphs(
    train_graph_path: str | Path,
    validation_graph_path: str | Path,
    *,
    graph_out: str | Path,
    report_out: str | Path,
) -> dict:
    """Merge only train and validation graphs after strict disjointness checks."""
    train_path = Path(train_graph_path).resolve()
    validation_path = Path(validation_graph_path).resolve()
    output_path = Path(graph_out).resolve()
    report_path = Path(report_out).resolve()

    if train_path == validation_path or _same_file(train_path, validation_path):
        raise ValueError("train and validation graphs must be separate physical files")
    for output in (output_path, report_path):
        if output in (train_path, validation_path):
            raise ValueError("merge outputs must not overwrite either input graph")
        if _same_file(output, train_path) or _same_file(output, validation_path):
            raise ValueError("merge outputs must not alias either input graph")
    if output_path == report_path or _same_file(output_path, report_path):
        raise ValueError("merged graph and report must use different physical output files")

    train_metadata = read_graph_artifact_metadata(
        train_path, expected_role="train", expected_graph_only=False,
    )
    validation_metadata = read_graph_artifact_metadata(
        validation_path, expected_role="dev", expected_graph_only=False,
        expected_manifest_sha256=train_metadata["manifest_sha256"],
    )
    initial_hashes = {
        "train": _sha256(train_path),
        "validation": _sha256(validation_path),
    }
    train = graph_from_json(train_path)
    validation = graph_from_json(validation_path)
    loaded_hashes = {
        "train": _sha256(train_path),
        "validation": _sha256(validation_path),
    }
    if initial_hashes != loaded_hashes:
        raise ValueError("train/validation graph changed while being loaded")

    def ids(rows, attr: str) -> set[str]:
        return {getattr(row, attr) for row in rows}

    overlaps = {
        "evidence_ids": ids(train.evidence, "evidence_id") & ids(validation.evidence, "evidence_id"),
        "symbol_ids": ids(train.symbols, "symbol_id") & ids(validation.symbols, "symbol_id"),
        "relation_ids": ids(train.relations, "relation_id") & ids(validation.relations, "relation_id"),
        "source_ids": ids(train.evidence, "source_id") & ids(validation.evidence, "source_id"),
        "source_families": ids(train.evidence, "source_family") & ids(validation.evidence, "source_family"),
    }
    overlap = {name: sorted(values) for name, values in overlaps.items() if values}
    if overlap:
        raise ValueError(f"train/validation graph overlap is forbidden: {overlap}")

    merged = SymbolGraph(
        evidence=tuple(sorted(train.evidence + validation.evidence, key=lambda row: row.evidence_id)),
        symbols=tuple(sorted(train.symbols + validation.symbols, key=lambda row: row.symbol_id)),
        relations=tuple(sorted(train.relations + validation.relations, key=lambda row: row.relation_id)),
        schema_version=1,
    )
    merged.validate()
    if {
        "evidence": len(merged.evidence),
        "symbols": len(merged.symbols),
        "relations": len(merged.relations),
    } != {
        "evidence": len(train.evidence) + len(validation.evidence),
        "symbols": len(train.symbols) + len(validation.symbols),
        "relations": len(train.relations) + len(validation.relations),
    }:
        raise AssertionError("merged graph cardinality changed unexpectedly")

    # Recheck input hashes immediately before publication.
    final_hashes = {
        "train": _sha256(train_path),
        "validation": _sha256(validation_path),
    }
    if initial_hashes != final_hashes:
        raise ValueError("train/validation graph changed during merge")

    merged_source_digests = {
        "train": train_metadata["source_dataset_sha256"]["train"],
        "dev": validation_metadata["source_dataset_sha256"]["dev"],
    }
    graph_payload = {
        "schema_version": merged.schema_version,
        "artifact_metadata": build_graph_artifact_metadata(
            role="train_validation", graph_only=False,
            manifest_sha256=train_metadata["manifest_sha256"],
            source_dataset_sha256=merged_source_digests,
        ),
        "evidence": [asdict(row) for row in merged.evidence],
        "symbols": [asdict(row) for row in merged.symbols],
        "relations": [asdict(row) for row in merged.relations],
    }
    _write_json_atomic(output_path, graph_payload)
    merged_hash = _sha256(output_path)
    report = {
        "format": "zhouyi-ai.native-train-validation-graph-merge",
        "schema_version": 1,
        "graph_role": "train_plus_validation_only",
        "locked_test_input_accepted": False,
        "source_families_disjoint": True,
        "source_ids_disjoint": True,
        "entity_ids_disjoint": True,
        "artifact_metadata": graph_payload["artifact_metadata"],
        "input_sha256": initial_hashes,
        "merged_graph_sha256": merged_hash,
        "output_path": str(output_path),
        "counts": {
            "train": {
                "evidence": len(train.evidence),
                "symbols": len(train.symbols),
                "relations": len(train.relations),
            },
            "validation": {
                "evidence": len(validation.evidence),
                "symbols": len(validation.symbols),
                "relations": len(validation.relations),
            },
            "merged": {
                "evidence": len(merged.evidence),
                "symbols": len(merged.symbols),
                "relations": len(merged.relations),
            },
        },
        "claim_boundary": (
            "This artifact combines train and validation graph features only. "
            "It is not a Gold label file and contains no locked-test graph."
        ),
    }
    _write_json_atomic(report_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_graph", type=Path)
    parser.add_argument("validation_graph", type=Path)
    parser.add_argument("--graph-out", required=True, type=Path)
    parser.add_argument("--report-out", required=True, type=Path)
    args = parser.parse_args(argv)
    report = merge_train_validation_graphs(
        args.train_graph, args.validation_graph,
        graph_out=args.graph_out, report_out=args.report_out,
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
