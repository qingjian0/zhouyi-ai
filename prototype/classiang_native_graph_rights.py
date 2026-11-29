"""Fail-closed source-rights preflight for native graph + label CLI inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from prototype.classiang_source_rights import (
    NATIVE_GRAPH_TRAINING, validate_source_receipts,
)

_SOURCE_KEYS = {
    "source_id", "source_family_id", "source_uri", "source_object_path",
    "source_object_id", "source_content_sha256", "textual_layer",
    "edition_or_witness_id", "license_id",
}
_GRAPH_SOURCE_KEYS = _SOURCE_KEYS | {"evidence_ids"}


def _digest(value: Any, where: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(ch not in "0123456789abcdef" for ch in value)):
        raise ValueError(f"{where} must be a lowercase SHA-256 digest")
    return value


def _read_labels(raw: bytes, where: str) -> list[dict]:
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{where} must be UTF-8 JSONL") from exc
    result = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid {where} JSONL at line {number}") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{where} line {number} must be an object")
        result.append(item)
    if not result:
        raise ValueError(f"{where} must not be empty")
    return result


def _collect_graph_sources(graph_raw: bytes, where: str) -> dict[str, dict]:
    try:
        graph = json.loads(graph_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{where} must be UTF-8 graph JSON") from exc
    if not isinstance(graph, dict) or graph.get("schema_version") != 1:
        raise ValueError(f"{where} must use graph schema_version 1")
    evidence = graph.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError(f"{where} must contain evidence references")
    by_source: dict[str, dict] = {}
    seen_evidence: set[str] = set()
    for index, row in enumerate(evidence):
        if not isinstance(row, dict):
            raise ValueError(f"{where}.evidence[{index}] must be an object")
        evidence_id = row.get("evidence_id")
        source_id = row.get("source_id")
        family = row.get("source_family")
        license_id = row.get("license_id")
        if not all(isinstance(value, str) and value.strip()
                   for value in (evidence_id, source_id, family, license_id)):
            raise ValueError(f"{where}.evidence[{index}] lacks source identity/scope")
        if evidence_id in seen_evidence:
            raise ValueError(f"{where} contains duplicate evidence_id {evidence_id}")
        if row.get("reviewed") is not True:
            raise ValueError(f"{where} contains unreviewed evidence {evidence_id}")
        seen_evidence.add(evidence_id)
        entry = by_source.setdefault(source_id, {
            "source_family_id": family, "license_id": license_id, "evidence_ids": [],
        })
        if entry["source_family_id"] != family or entry["license_id"] != license_id:
            raise ValueError(f"{where} mixes family or license metadata for {source_id}")
        entry["evidence_ids"].append(evidence_id)
    return by_source


def validate_graph_rights_manifest(
    *,
    rights_manifest_path: str | Path,
    graph_path: str | Path,
    labels_path: str | Path,
    validation_graph_path: str | Path | None = None,
    validation_labels_path: str | Path | None = None,
) -> dict:
    """Validate source rights before the training CLI parses graph/label inputs."""
    manifest_file = Path(rights_manifest_path).resolve()
    manifest_raw = manifest_file.read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    expected_keys = {
        "schema_version", "profile", "required_use", "graph_sha256",
        "labels_sha256", "validation_graph_sha256", "validation_labels_sha256",
        "sources", "rights_receipts",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_keys:
        raise ValueError("native graph rights manifest has an invalid schema")
    if manifest["schema_version"] != 1 or manifest["profile"] != "source_rights_admitted_graph":
        raise ValueError("unsupported native graph rights manifest profile")
    if manifest["required_use"] != NATIVE_GRAPH_TRAINING:
        raise ValueError("native graph rights manifest has the wrong training purpose")
    graph_file = Path(graph_path).resolve()
    labels_file = Path(labels_path).resolve()
    graph_raw = graph_file.read_bytes()
    labels_raw = labels_file.read_bytes()
    graph_digest = hashlib.sha256(graph_raw).hexdigest()
    labels_digest = hashlib.sha256(labels_raw).hexdigest()
    if graph_digest != _digest(manifest["graph_sha256"], "graph_sha256"):
        raise ValueError("native graph bytes do not match the rights manifest")
    if labels_digest != _digest(manifest["labels_sha256"], "labels_sha256"):
        raise ValueError("native labels bytes do not match the rights manifest")

    has_validation = validation_graph_path is not None and validation_labels_path is not None
    if (validation_graph_path is None) != (validation_labels_path is None):
        raise ValueError("validation graph and labels must be supplied together")
    validation_graph_raw = validation_labels_raw = None
    validation_graph_digest = validation_labels_digest = None
    if has_validation:
        validation_graph_raw = Path(validation_graph_path).resolve().read_bytes()
        validation_labels_raw = Path(validation_labels_path).resolve().read_bytes()
        validation_graph_digest = hashlib.sha256(validation_graph_raw).hexdigest()
        validation_labels_digest = hashlib.sha256(validation_labels_raw).hexdigest()
        if validation_graph_digest != _digest(manifest["validation_graph_sha256"], "validation_graph_sha256"):
            raise ValueError("native validation graph bytes do not match the rights manifest")
        if validation_labels_digest != _digest(manifest["validation_labels_sha256"], "validation_labels_sha256"):
            raise ValueError("native validation labels bytes do not match the rights manifest")
    elif manifest["validation_graph_sha256"] is not None or manifest["validation_labels_sha256"] is not None:
        raise ValueError("rights manifest declares validation files that were not supplied")

    descriptor = manifest["rights_receipts"]
    if not isinstance(descriptor, dict) or set(descriptor) != {"path", "sha256"}:
        raise ValueError("native graph rights_receipts descriptor is invalid")
    relative = Path(descriptor["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("native graph rights receipt path is unsafe")
    rights_file = (manifest_file.parent / relative).resolve()
    if manifest_file.parent not in rights_file.parents:
        raise ValueError("native graph rights receipt path escapes its manifest directory")
    sources = manifest["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("native graph rights manifest requires source objects")
    if any(not isinstance(item, dict) or set(item) != _GRAPH_SOURCE_KEYS
           for item in sources):
        raise ValueError("native graph source rows must bind source identity and evidence_ids")
    source_rows = [{key: value for key, value in item.items() if key in _SOURCE_KEYS}
                   for item in sources]
    rights_report = validate_source_receipts(
        sources=source_rows,
        receipts_path=rights_file,
        expected_sha256=descriptor["sha256"],
        required_use=NATIVE_GRAPH_TRAINING,
        base_dir=manifest_file.parent,
        required_scopes={item["source_id"]: "graph_input" for item in source_rows},
    )
    input_paths = [manifest_file, rights_file, graph_file, labels_file]
    if validation_graph_path is not None:
        input_paths.extend([
            Path(validation_graph_path).resolve(),
            Path(validation_labels_path).resolve(),
        ])
    identities = []
    for path in input_paths:
        for previous in identities:
            if path == previous or path.exists() and previous.exists() and path.samefile(previous):
                raise ValueError("native graph rights, graph, labels and manifest files must be separate")
        identities.append(path)
    for source in source_rows:
        source_path = (manifest_file.parent / source["source_object_path"]).resolve()
        for input_path in input_paths:
            if source_path == input_path or source_path.exists() and input_path.exists() and source_path.samefile(input_path):
                raise ValueError("source transcription objects must be separate from graph admission inputs")

    observed_by_split: dict[str, dict[str, dict]] = {}
    for name, raw in (("train", graph_raw), ("validation", validation_graph_raw)):
        if raw is not None:
            observed_by_split[name] = _collect_graph_sources(raw, name)
    train_evidence = {
        evidence_id for item in observed_by_split["train"].values()
        for evidence_id in item["evidence_ids"]
    }
    validation_evidence = {
        evidence_id for item in observed_by_split.get("validation", {}).values()
        for evidence_id in item["evidence_ids"]
    }
    if train_evidence & validation_evidence:
        raise ValueError("evidence IDs must not cross train/validation graph splits")
    train_families = {
        item["source_family_id"] for item in observed_by_split["train"].values()
    }
    validation_families = {
        item["source_family_id"] for item in observed_by_split.get("validation", {}).values()
    }
    if train_families & validation_families:
        raise ValueError("source families must not cross train/validation graph splits")

    observed: dict[str, dict] = {}
    for split_sources in observed_by_split.values():
        for source_id, entry in split_sources.items():
            current = observed.setdefault(source_id, {
                "source_family_id": entry["source_family_id"],
                "license_id": entry["license_id"],
                "evidence_ids": [],
            })
            if (current["source_family_id"] != entry["source_family_id"]
                    or current["license_id"] != entry["license_id"]):
                raise ValueError(f"source {source_id} changes identity across graph splits")
            current["evidence_ids"].extend(entry["evidence_ids"])

    declared = {item["source_id"]: item for item in sources}
    if set(observed) != set(declared):
        raise ValueError("native graph source receipt coverage does not match graph evidence")
    for source_id, entry in observed.items():
        row = declared[source_id]
        evidence_ids = row["evidence_ids"]
        if (not isinstance(evidence_ids, list) or not evidence_ids
                or any(not isinstance(value, str) or not value.strip() for value in evidence_ids)
                or len(evidence_ids) != len(set(evidence_ids))):
            raise ValueError(f"source {source_id} has invalid evidence_ids in rights manifest")
        if set(evidence_ids) != set(entry["evidence_ids"]):
            raise ValueError(f"source {source_id} rights manifest does not cover exact graph evidence IDs")
        if row["source_family_id"] != entry["source_family_id"] or row["license_id"] != entry["license_id"]:
            raise ValueError(f"source {source_id} family/license does not match graph evidence")

    all_evidence = train_evidence | validation_evidence
    for where, raw, allowed_evidence in (
        ("train labels", labels_raw, train_evidence),
        ("validation labels", validation_labels_raw, validation_evidence),
    ):
        if raw is None:
            continue
        source_family_by_evidence = {
            evidence_id: entry["source_family_id"]
            for entry in observed_by_split[where.split()[0]].values()
            for evidence_id in entry["evidence_ids"]
        }
        for index, label in enumerate(_read_labels(raw, where)):
            ids = label.get("evidence_ids")
            family = label.get("source_family")
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(value, str) or not value for value in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError(f"{where}[{index}] has invalid evidence_ids")
            if not set(ids) <= allowed_evidence:
                raise ValueError(f"{where}[{index}] references evidence outside its admitted split")
            if not isinstance(family, str) or any(source_family_by_evidence[item] != family for item in ids):
                raise ValueError(f"{where}[{index}] source_family does not match its evidence")

    for path, expected in (
        (graph_file, graph_digest), (labels_file, labels_digest),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("native graph/label input changed during rights preflight")
    if validation_graph_path is not None:
        if hashlib.sha256(Path(validation_graph_path).read_bytes()).hexdigest() != validation_graph_digest:
            raise ValueError("native validation graph changed during rights preflight")
        if hashlib.sha256(Path(validation_labels_path).read_bytes()).hexdigest() != validation_labels_digest:
            raise ValueError("native validation labels changed during rights preflight")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("native graph rights manifest changed during preflight")
    final_rights_report = validate_source_receipts(
        sources=source_rows,
        receipts_path=rights_file,
        expected_sha256=descriptor["sha256"],
        required_use=NATIVE_GRAPH_TRAINING,
        base_dir=manifest_file.parent,
        required_scopes={item["source_id"]: "graph_input" for item in source_rows},
    )
    if final_rights_report["receipt_ids"] != rights_report["receipt_ids"]:
        raise ValueError("native graph rights receipt set changed during preflight")
    return {
        "profile": manifest["profile"],
        "required_use": NATIVE_GRAPH_TRAINING,
        "graph_sha256": graph_digest,
        "labels_sha256": labels_digest,
        "validation_graph_sha256": validation_graph_digest,
        "validation_labels_sha256": validation_labels_digest,
        "rights_receipts_sha256": rights_report["rights_file_sha256"],
        "rights_receipt_ids": rights_report["receipt_ids"],
        "source_count": len(observed),
        "evidence_count": len(all_evidence),
        "claim_boundary": "Source rights are human-reviewed attestations, not cryptographic proof of reviewer identity or legal title.",
    }


def validate_synthetic_fixture_inputs(
    *, graph_path: str | Path, labels_path: str | Path,
    validation_graph_path: str | Path | None = None,
    validation_labels_path: str | Path | None = None,
) -> dict:
    """Preflight explicit synthetic-only inputs in a process separate from training."""
    graph_file = Path(graph_path).resolve()
    labels_file = Path(labels_path).resolve()
    graph_raw, labels_raw = graph_file.read_bytes(), labels_file.read_bytes()
    graph_sources = _collect_graph_sources(graph_raw, "synthetic train graph")
    if any(not source_id.startswith("synthetic:") for source_id in graph_sources):
        raise ValueError("synthetic fixture graph contains a non-synthetic source_id")
    if any(not item["source_family_id"].startswith("synthetic:")
           for item in graph_sources.values()):
        raise ValueError("synthetic fixture graph contains a non-synthetic source_family")
    for index, label in enumerate(_read_labels(labels_raw, "synthetic train labels")):
        if not isinstance(label.get("source_family"), str) or not label["source_family"].startswith("synthetic:"):
            raise ValueError(f"synthetic train label {index} has a non-synthetic source_family")
    validation_graph_digest = validation_labels_digest = None
    if (validation_graph_path is None) != (validation_labels_path is None):
        raise ValueError("validation graph and labels must be supplied together")
    if validation_graph_path is not None:
        validation_graph_file = Path(validation_graph_path).resolve()
        validation_labels_file = Path(validation_labels_path).resolve()
        validation_graph_raw = validation_graph_file.read_bytes()
        validation_labels_raw = validation_labels_file.read_bytes()
        validation_sources = _collect_graph_sources(validation_graph_raw, "synthetic validation graph")
        if any(not source_id.startswith("synthetic:") for source_id in validation_sources):
            raise ValueError("synthetic validation graph contains a non-synthetic source_id")
        if any(not item["source_family_id"].startswith("synthetic:")
               for item in validation_sources.values()):
            raise ValueError("synthetic validation graph contains a non-synthetic source_family")
        for index, label in enumerate(_read_labels(validation_labels_raw, "synthetic validation labels")):
            if not isinstance(label.get("source_family"), str) or not label["source_family"].startswith("synthetic:"):
                raise ValueError(f"synthetic validation label {index} has a non-synthetic source_family")
        if set(graph_sources) & set(validation_sources):
            raise ValueError("synthetic source IDs must be disjoint across train/validation")
        train_families = {item["source_family_id"] for item in graph_sources.values()}
        validation_families = {item["source_family_id"] for item in validation_sources.values()}
        if train_families & validation_families:
            raise ValueError("synthetic source families must be disjoint across train/validation")
        validation_graph_digest = hashlib.sha256(validation_graph_raw).hexdigest()
        validation_labels_digest = hashlib.sha256(validation_labels_raw).hexdigest()
    return {
        "profile": "synthetic_fixture",
        "graph_sha256": hashlib.sha256(graph_raw).hexdigest(),
        "labels_sha256": hashlib.sha256(labels_raw).hexdigest(),
        "validation_graph_sha256": validation_graph_digest,
        "validation_labels_sha256": validation_labels_digest,
        "historical_gold_claim": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rights_manifest", nargs="?")
    parser.add_argument("--graph", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--validation-graph")
    parser.add_argument("--validation-labels")
    parser.add_argument("--synthetic-fixture", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.synthetic_fixture:
        if args.rights_manifest:
            parser.error("--synthetic-fixture forbids a rights manifest")
        report = validate_synthetic_fixture_inputs(
            graph_path=args.graph, labels_path=args.labels,
            validation_graph_path=args.validation_graph,
            validation_labels_path=args.validation_labels,
        )
    else:
        if not args.rights_manifest:
            parser.error("source-rights-admitted profile requires a rights manifest")
        report = validate_graph_rights_manifest(
            rights_manifest_path=args.rights_manifest,
            graph_path=args.graph, labels_path=args.labels,
            validation_graph_path=args.validation_graph,
            validation_labels_path=args.validation_labels,
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
