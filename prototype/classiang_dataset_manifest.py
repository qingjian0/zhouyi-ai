"""Auditable Gold admission for source-grounded Classiang corpora.

The v2 manifest stores train, dev and locked-test records in separate files.
The validator is intended to run as a short-lived gate process; a trainer must
load only train/dev files and delegate locked-test evaluation to another
process after checkpoint sealing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from prototype.training_rights_receipts import verify_manifest_text_training_rights_receipts

from prototype.classiang_learning import load_records

_SPLITS = ("train", "dev", "locked_test")
_TOP_KEYS = {"schema_version", "datasets", "split_policy", "sources", "groups"}


def _object(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{where} must contain exactly: {', '.join(sorted(keys))}")
    return value


def _text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be non-empty text")
    return value.strip()


def _sha256(value: Any, where: str) -> str:
    value = _text(value, where)
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"{where} must be a lowercase SHA-256 digest")
    return value


def _same_file(left: Path, right: Path) -> bool:
    """Return whether two existing paths resolve to the same physical file."""
    try:
        return left.samefile(right)
    except OSError:
        return False


def _safe_dataset_path(manifest_dir: Path, value: Any, where: str) -> tuple[str, Path]:
    relative = _text(value, f"{where}.path")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"{where}.path must be a safe relative path")
    resolved = (manifest_dir / candidate).resolve()
    if manifest_dir not in resolved.parents:
        raise ValueError(f"{where}.path escapes the manifest directory")
    return relative, resolved


def _validate_manifest_v2(manifest_path: str | Path) -> dict[str, Any]:
    """Validate three physically separate split files and their provenance."""
    manifest_file = Path(manifest_path).resolve()
    try:
        manifest_raw = manifest_file.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be readable UTF-8 JSON") from exc
    _object(manifest, _TOP_KEYS, "manifest")
    if manifest["schema_version"] != 2 or isinstance(manifest["schema_version"], bool):
        raise ValueError("unsupported manifest schema_version; expected 2")
    if manifest["split_policy"] != "source_family_disjoint_v2":
        raise ValueError("split_policy must be source_family_disjoint_v2")

    datasets_raw = _object(manifest["datasets"], set(_SPLITS), "datasets")
    datasets: dict[str, tuple[str, Path, str]] = {}
    payloads: dict[str, dict[str, Any]] = {}
    resolved_paths: set[Path] = set()
    file_identities: list[Path] = []
    for split in _SPLITS:
        item = _object(datasets_raw[split], {"path", "sha256"}, f"datasets.{split}")
        relative, path = _safe_dataset_path(
            manifest_file.parent, item["path"], f"datasets.{split}"
        )
        if path in resolved_paths or any(_same_file(path, other) for other in file_identities):
            raise ValueError("train, dev and locked_test must use separate dataset files")
        resolved_paths.add(path)
        file_identities.append(path)
        expected = _sha256(item["sha256"], f"datasets.{split}.sha256")
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"datasets.{split}.path cannot be read") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"datasets.{split} SHA-256 mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"datasets.{split} must be UTF-8 JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("examples"), list):
            raise ValueError(f"datasets.{split} must use the Classiang text examples schema")
        # The validator process checks every split, including locked_test. The
        # learner process invokes this CLI as a subprocess and receives only
        # this metadata report; it never loads the locked-test records.
        records = load_records(path)
        if not records:
            raise ValueError(f"datasets.{split} must contain at least one record")
        if hashlib.sha256(path.read_bytes()).hexdigest() != actual:
            raise ValueError(f"datasets.{split} changed while it was being validated")
        payloads[split] = payload
        datasets[split] = (relative, path, actual)

    sources_raw = manifest["sources"]
    groups_raw = manifest["groups"]
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError("sources must be a non-empty list")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise ValueError("groups must be a non-empty list")

    sources: dict[str, dict[str, str]] = {}
    source_keys = {
        "source_id", "source_family_id", "source_uri", "license_id",
        "license_verified", "training_use_allowed",
    }
    for index, item in enumerate(sources_raw):
        row = _object(item, source_keys, f"sources[{index}]")
        source_id = _text(row["source_id"], f"sources[{index}].source_id")
        if source_id in sources:
            raise ValueError(f"duplicate source_id: {source_id}")
        if row["license_verified"] is not True or row["training_use_allowed"] is not True:
            raise ValueError(f"source {source_id} is not verified and approved for training use")
        sources[source_id] = {
            "source_family_id": _text(row["source_family_id"], f"sources[{index}].source_family_id"),
            "source_uri": _text(row["source_uri"], f"sources[{index}].source_uri"),
            "license_id": _text(row["license_id"], f"sources[{index}].license_id"),
        }

    groups: dict[str, dict[str, str]] = {}
    group_keys = {"group_id", "source_id", "split", "annotation_status"}
    family_splits: dict[str, set[str]] = defaultdict(set)
    for index, item in enumerate(groups_raw):
        row = _object(item, group_keys, f"groups[{index}]")
        group_id = _text(row["group_id"], f"groups[{index}].group_id")
        source_id = _text(row["source_id"], f"groups[{index}].source_id")
        split = _text(row["split"], f"groups[{index}].split")
        status = _text(row["annotation_status"], f"groups[{index}].annotation_status")
        if group_id in groups:
            raise ValueError(f"duplicate group_id: {group_id}")
        if source_id not in sources:
            raise ValueError(f"group {group_id} references unknown source_id {source_id}")
        if split not in _SPLITS:
            raise ValueError(f"group {group_id} has unsupported split {split}")
        if status != "human_reviewed":
            raise ValueError(f"group {group_id} is not human_reviewed")
        family = sources[source_id]["source_family_id"]
        family_splits[family].add(split)
        groups[group_id] = {
            "source_id": source_id, "split": split, "source_family_id": family,
        }

    leaked = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"source-family leakage across splits: {', '.join(leaked)}")
    present_splits = {row["split"] for row in groups.values()}
    if present_splits != set(_SPLITS):
        raise ValueError("manifest must contain train, dev and locked_test groups")

    observed_groups: dict[str, set[str]] = {split: set() for split in _SPLITS}
    observed_sources: set[str] = set()
    record_counts: Counter[str] = Counter()
    for split in _SPLITS:
        payload = payloads[split]
        for index, item in enumerate(payload["examples"]):
            where = f"datasets.{split}.examples[{index}]"
            if not isinstance(item, dict) or "group_id" not in item:
                raise ValueError(f"{where} must declare group_id explicitly")
            group_id = _text(item["group_id"], f"{where}.group_id")
            source_id = _text(item.get("source_id"), f"{where}.source_id")
            if group_id not in groups:
                raise ValueError(f"example references unmanifested group_id {group_id}")
            if groups[group_id]["split"] != split:
                raise ValueError(f"group {group_id} is assigned to {groups[group_id]['split']}, not {split}")
            if groups[group_id]["source_id"] != source_id:
                raise ValueError(f"group {group_id} mixes source identities")
            observed_groups[split].add(group_id)
            observed_sources.add(source_id)
            record_counts[split] += 1

    expected_groups = {
        split: {group_id for group_id, row in groups.items() if row["split"] == split}
        for split in _SPLITS
    }
    for split in _SPLITS:
        if observed_groups[split] != expected_groups[split]:
            raise ValueError(f"datasets.{split} group coverage does not match the manifest")
        if not record_counts[split]:
            raise ValueError(f"datasets.{split} contains no records")
    if observed_sources != set(sources):
        raise ValueError("manifest contains sources absent from the split datasets")

    group_counts = Counter(row["split"] for row in groups.values())
    return {
        "format": "zhouyi-ai.classiang-dataset-admission-report",
        "schema_version": 2,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "datasets": {
            split: {"path": datasets[split][0], "sha256": datasets[split][2]}
            for split in _SPLITS
        },
        "source_count": len(sources),
        "source_family_count": len(family_splits),
        "group_count": len(groups),
        "groups_by_split": {split: group_counts[split] for split in _SPLITS},
        "records_by_split": {split: record_counts[split] for split in _SPLITS},
        "source_family_disjoint": True,
        "split_files_disjoint": True,
        "all_sources_license_verified": True,
        "all_sources_training_use_allowed": True,
        "all_groups_human_reviewed": True,
        "locked_test_role": "separate file; validator-only before training; evaluator-only after checkpoint sealing",
        "claim_boundary": "Admission checks validate declared provenance and split contracts; they do not independently prove source ownership, license interpretation, annotation quality, or semantic truth.",
    }



def _source_text_digest(rows: list[dict[str, Any]]) -> str:
    """Hash the canonical ordered UTF-8 text objects for one manifest source."""
    canonical = [
        {
            "observation_id": _text(row.get("observation_id"), "example.observation_id"),
            "text": _text(row.get("text"), "example.text"),
        }
        for row in rows
    ]
    raw = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_manifest_v3(manifest_path: str | Path) -> dict[str, Any]:
    """Validate source-specific rights before opening any split text payload."""
    manifest_file = Path(manifest_path).resolve()
    try:
        manifest_raw = manifest_file.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be readable UTF-8 JSON") from exc
    _object(
        manifest,
        {"schema_version", "datasets", "split_policy", "corpus_class",
         "rights_receipts", "sources", "groups"},
        "manifest",
    )
    if manifest["schema_version"] != 3 or isinstance(manifest["schema_version"], bool):
        raise ValueError("unsupported manifest schema_version; expected 3")
    if manifest["split_policy"] != "source_family_disjoint_v3":
        raise ValueError("split_policy must be source_family_disjoint_v3")
    corpus_class = _text(manifest["corpus_class"], "manifest.corpus_class")
    if corpus_class not in {"historical_gold", "synthetic_fixture"}:
        raise ValueError("corpus_class must be historical_gold or synthetic_fixture")

    # Resolve and bind all expected split paths/digests without opening text
    # payloads. Rights verification below operates only on manifest metadata.
    datasets_raw = _object(manifest["datasets"], set(_SPLITS), "datasets")
    datasets: dict[str, tuple[str, Path, str]] = {}
    resolved_paths: set[Path] = set()
    file_identities: list[Path] = []
    for split in _SPLITS:
        item = _object(datasets_raw[split], {"path", "sha256"}, f"datasets.{split}")
        relative, path = _safe_dataset_path(
            manifest_file.parent, item["path"], f"datasets.{split}",
        )
        if path in resolved_paths or any(_same_file(path, other) for other in file_identities):
            raise ValueError("train, dev and locked_test must use separate dataset files")
        resolved_paths.add(path)
        file_identities.append(path)
        expected = _sha256(item["sha256"], f"datasets.{split}.sha256")
        datasets[split] = (relative, path, expected)

    sources_raw = manifest["sources"]
    groups_raw = manifest["groups"]
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError("sources must be a non-empty list")
    if not isinstance(groups_raw, list) or not groups_raw:
        raise ValueError("groups must be a non-empty list")
    source_keys = {
        "source_id", "source_family_id", "source_uri",
        "text_object_id", "textual_layer",
        "work_id", "edition_id", "witness_id",
        "object_kind", "license_id", "rights_basis",
        "source_text_sha256",
    }
    sources: dict[str, dict[str, str]] = {}
    for index, item in enumerate(sources_raw):
        row = _object(item, source_keys, f"sources[{index}]")
        source_id = _text(row["source_id"], f"sources[{index}].source_id")
        if source_id in sources:
            raise ValueError(f"duplicate source_id: {source_id}")
        source = {
            key: _text(row[key], f"sources[{index}].{key}")
            for key in source_keys if key != "source_text_sha256"
        }
        source["source_text_sha256"] = _sha256(
            row["source_text_sha256"], f"sources[{index}].source_text_sha256",
        )
        if corpus_class == "historical_gold":
            if source["object_kind"] not in {
                "project_transcription", "licensed_dataset_text",
                "public_domain_text", "database_text",
            }:
                raise ValueError(
                    f"historical source {source_id} must identify a textual object, not a scan/facsimile"
                )
            parsed = urlparse(source["source_uri"])
            if parsed.scheme not in {"https", "http"} or not parsed.netloc:
                raise ValueError(
                    f"historical source {source_id} must have an absolute HTTP(S) source_uri"
                )
            for lineage_field in ("work_id", "edition_id", "witness_id"):
                _text(source[lineage_field], f"sources[{index}].{lineage_field}")
        else:
            if source["object_kind"] != "synthetic_fixture":
                raise ValueError(
                    "synthetic_fixture manifests must label every source as synthetic_fixture"
                )
            if not source["source_uri"].startswith("synthetic://"):
                raise ValueError(
                    "synthetic_fixture source_uri values must use the synthetic:// scheme"
                )
        sources[source_id] = source

    # The exact source objects, lineage and requested purpose are authorized
    # before this short-lived process opens any train/dev/locked-test text.
    rights_summary: dict[str, Any] = {
        "required_use": None,
        "receipt_ids": [],
        "rights_receipt_sha256": None,
        "source_text_sha256": {
            source_id: source["source_text_sha256"]
            for source_id, source in sources.items()
        },
    }
    rights_path: Path | None = None
    rights_relative: str | None = None
    if corpus_class == "historical_gold":
        rights_entry = _object(
            manifest["rights_receipts"], {"path", "sha256"}, "rights_receipts",
        )
        rights_relative, rights_path = _safe_dataset_path(
            manifest_file.parent, rights_entry["path"], "rights_receipts",
        )
        if any(_same_file(rights_path, item) for item in file_identities):
            raise ValueError("rights_receipts must be a separate file from every dataset split")
        expected_rights_sha = _sha256(
            rights_entry["sha256"], "rights_receipts.sha256",
        )
        required_sources = {
            source_id: {
                "source_uri": source["source_uri"],
                "source_text_sha256": source["source_text_sha256"],
                "source_lineage": (
                    source["work_id"], source["edition_id"], source["witness_id"],
                ),
                "text_object_id": source["text_object_id"],
                "object_kind": source["object_kind"],
                "textual_layer": source["textual_layer"],
                "license_id": source["license_id"],
                "rights_basis": source["rights_basis"],
            }
            for source_id, source in sources.items()
        }
        verified, rights_digest = verify_manifest_text_training_rights_receipts(
            rights_path, required_sources=required_sources,
        )
        if rights_digest != expected_rights_sha:
            raise ValueError("rights_receipts SHA-256 mismatch")
        rights_summary = {
            "required_use": "classiang_text_span_training",
            "receipt_ids": [item.receipt_id for item in verified],
            "rights_receipt_sha256": rights_digest,
            "source_text_sha256": rights_summary["source_text_sha256"],
        }
    elif manifest["rights_receipts"] is not None:
        raise ValueError("synthetic_fixture manifests must set rights_receipts to null")

    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("manifest changed during rights verification")
    if rights_path is not None and hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_summary["rights_receipt_sha256"]:
        raise ValueError("rights_receipts changed during rights verification")

    # Only after rights admission succeeds do we parse split examples and
    # load them through the canonical Classiang text record validator.
    payloads: dict[str, dict[str, Any]] = {}
    for split, (relative, path, expected) in datasets.items():
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"datasets.{split}.path cannot be read") from exc
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"datasets.{split} SHA-256 mismatch")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"datasets.{split} must be UTF-8 JSON") from exc
        if (not isinstance(payload, dict) or payload.get("schema_version") != 1
                or not isinstance(payload.get("examples"), list)):
            raise ValueError(
                f"datasets.{split} must use the Classiang text examples schema v1"
            )
        records = load_records(path)
        if not records:
            raise ValueError(f"datasets.{split} must contain at least one record")
        if hashlib.sha256(path.read_bytes()).hexdigest() != actual:
            raise ValueError(f"datasets.{split} changed while it was being validated")
        payloads[split] = payload
        datasets[split] = (relative, path, actual)

    groups: dict[str, dict[str, str]] = {}
    group_keys = {"group_id", "source_id", "split", "annotation_status"}
    family_splits: dict[str, set[str]] = defaultdict(set)
    for index, item in enumerate(groups_raw):
        row = _object(item, group_keys, f"groups[{index}]")
        group_id = _text(row["group_id"], f"groups[{index}].group_id")
        source_id = _text(row["source_id"], f"groups[{index}].source_id")
        split = _text(row["split"], f"groups[{index}].split")
        status = _text(row["annotation_status"], f"groups[{index}].annotation_status")
        if group_id in groups:
            raise ValueError(f"duplicate group_id: {group_id}")
        if source_id not in sources:
            raise ValueError(f"group {group_id} references unknown source_id {source_id}")
        if split not in _SPLITS:
            raise ValueError(f"group {group_id} has unsupported split {split}")
        if status != "human_reviewed":
            raise ValueError(f"group {group_id} is not human_reviewed")
        family = sources[source_id]["source_family_id"]
        family_splits[family].add(split)
        groups[group_id] = {
            "source_id": source_id, "split": split, "source_family_id": family,
        }

    leaked = sorted(family for family, splits in family_splits.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"source-family leakage across splits: {', '.join(leaked)}")
    if {row["split"] for row in groups.values()} != set(_SPLITS):
        raise ValueError("manifest must contain train, dev and locked_test groups")

    observed_groups: dict[str, set[str]] = {split: set() for split in _SPLITS}
    observed_sources: set[str] = set()
    source_text_rows: dict[str, list[dict[str, Any]]] = {
        source_id: [] for source_id in sources
    }
    record_counts: Counter[str] = Counter()
    for split in _SPLITS:
        payload = payloads[split]
        for index, item in enumerate(payload["examples"]):
            where = f"datasets.{split}.examples[{index}]"
            if not isinstance(item, dict) or "group_id" not in item:
                raise ValueError(f"{where} must declare group_id explicitly")
            group_id = _text(item["group_id"], f"{where}.group_id")
            source_id = _text(item.get("source_id"), f"{where}.source_id")
            if group_id not in groups:
                raise ValueError(f"example references unmanifested group_id {group_id}")
            if groups[group_id]["split"] != split:
                raise ValueError(
                    f"group {group_id} is assigned to {groups[group_id]['split']}, not {split}"
                )
            if groups[group_id]["source_id"] != source_id:
                raise ValueError(f"group {group_id} mixes source identities")
            if source_id not in source_text_rows:
                raise ValueError(f"{where} references unknown source_id {source_id}")
            _text(item.get("observation_id"), f"{where}.observation_id")
            _text(item.get("text"), f"{where}.text")
            source_text_rows[source_id].append(item)
            observed_groups[split].add(group_id)
            observed_sources.add(source_id)
            record_counts[split] += 1

    expected_groups = {
        split: {
            group_id for group_id, row in groups.items() if row["split"] == split
        }
        for split in _SPLITS
    }
    for split in _SPLITS:
        if observed_groups[split] != expected_groups[split]:
            raise ValueError(
                f"datasets.{split} group coverage does not match the manifest"
            )
        if not record_counts[split]:
            raise ValueError(f"datasets.{split} contains no records")
    if observed_sources != set(sources):
        raise ValueError("manifest contains sources absent from the split datasets")

    observed_source_digests = {
        source_id: _source_text_digest(rows)
        for source_id, rows in source_text_rows.items()
    }
    for source_id, source in sources.items():
        if observed_source_digests[source_id] != source["source_text_sha256"]:
            raise ValueError(f"source text object SHA-256 mismatch: {source_id}")

    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != hashlib.sha256(manifest_raw).hexdigest():
        raise ValueError("manifest changed while it was being validated")
    for split, (_, path, expected) in datasets.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"datasets.{split} changed before rights admission completed")
    if rights_path is not None and hashlib.sha256(rights_path.read_bytes()).hexdigest() != rights_summary["rights_receipt_sha256"]:
        raise ValueError("rights_receipts changed before rights admission completed")

    group_counts = Counter(row["split"] for row in groups.values())
    return {
        "format": "zhouyi-ai.classiang-dataset-admission-report",
        "schema_version": 3,
        "manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "corpus_class": corpus_class,
        "datasets": {
            split: {"path": datasets[split][0], "sha256": datasets[split][2]}
            for split in _SPLITS
        },
        "source_count": len(sources),
        "source_family_count": len(family_splits),
        "group_count": len(groups),
        "groups_by_split": {split: group_counts[split] for split in _SPLITS},
        "records_by_split": {split: record_counts[split] for split in _SPLITS},
        "source_family_disjoint": True,
        "split_files_disjoint": True,
        "rights_required_use": rights_summary["required_use"],
        "rights_receipts_path": rights_relative,
        "rights_receipt_sha256": rights_summary["rights_receipt_sha256"],
        "rights_receipt_ids": rights_summary["receipt_ids"],
        "source_text_sha256": observed_source_digests,
        "all_groups_human_reviewed": True,
        "locked_test_role": (
            "rights preflight from metadata first; validator then reads source objects; "
            "learner loads train/dev only; evaluator loads locked_test after checkpoint sealing"
        ),
        "claim_boundary": (
            "Historical Gold rights are source-object and purpose-specific human-reviewed attestations, "
            "not cryptographic proof of reviewer identity. Synthetic fixtures are reported as synthetic_smoke, "
            "never historical Gold. Admission does not prove annotation truth or semantic generalization."
        ),
    }


def verify_locked_test_rights(
    *,
    manifest_path: str | Path,
    locked_test_path: str | Path,
    expected_manifest_sha256: str,
    expected_dataset_sha256: str,
    expected_rights_receipt_sha256: str | None,
) -> dict[str, Any]:
    """Verify all source rights from manifest metadata before opening locked-test text."""
    manifest_file = Path(manifest_path).resolve()
    test_file = Path(locked_test_path).resolve()
    try:
        manifest_raw = manifest_file.read_bytes()
        manifest = json.loads(manifest_raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("locked evaluator manifest must be readable UTF-8 JSON") from exc
    manifest_digest = hashlib.sha256(manifest_raw).hexdigest()
    if manifest_digest != expected_manifest_sha256:
        raise ValueError("manifest changed after Gold admission")
    _object(
        manifest,
        {"schema_version", "datasets", "split_policy", "corpus_class",
         "rights_receipts", "sources", "groups"},
        "manifest",
    )
    if manifest["schema_version"] != 3 or manifest["split_policy"] != "source_family_disjoint_v3":
        raise ValueError("locked evaluator requires a manifest-v3 source contract")
    corpus_class = _text(manifest["corpus_class"], "manifest.corpus_class")
    if corpus_class not in {"historical_gold", "synthetic_fixture"}:
        raise ValueError("unsupported manifest-v3 corpus_class")

    # Resolve every split path and validate the locked-test binding, but do not
    # open the locked-test file until the source rights receipt has passed.
    datasets = _object(manifest["datasets"], set(_SPLITS), "datasets")
    split_paths: dict[str, Path] = {}
    split_digests: dict[str, str] = {}
    identities: list[Path] = []
    for split in _SPLITS:
        item = _object(datasets[split], {"path", "sha256"}, f"datasets.{split}")
        _, path = _safe_dataset_path(manifest_file.parent, item["path"], f"datasets.{split}")
        if any(_same_file(path, prior) for prior in identities):
            raise ValueError("train, dev and locked_test must use separate dataset files")
        identities.append(path)
        split_paths[split] = path
        split_digests[split] = _sha256(item["sha256"], f"datasets.{split}.sha256")
    if split_paths["locked_test"] != test_file:
        raise ValueError("locked evaluator path does not match the admitted locked_test dataset")
    if split_digests["locked_test"] != expected_dataset_sha256:
        raise ValueError("locked-test manifest digest differs from the sealed dataset digest")

    sources_raw = manifest["sources"]
    if not isinstance(sources_raw, list) or not sources_raw:
        raise ValueError("manifest sources must be a non-empty list")
    source_metadata: dict[str, dict[str, Any]] = {}
    source_keys = {
        "source_id", "source_family_id", "source_uri",
        "text_object_id", "textual_layer",
        "work_id", "edition_id", "witness_id",
        "object_kind", "license_id", "rights_basis", "source_text_sha256",
    }
    for index, item in enumerate(sources_raw):
        row = _object(item, source_keys, f"sources[{index}]")
        source_id = _text(row["source_id"], f"sources[{index}].source_id")
        if source_id in source_metadata:
            raise ValueError(f"duplicate source_id: {source_id}")
        source = {
            key: _text(row[key], f"sources[{index}].{key}")
            for key in source_keys if key != "source_text_sha256"
        }
        source["source_text_sha256"] = _sha256(
            row["source_text_sha256"], f"sources[{index}].source_text_sha256",
        )
        source_metadata[source_id] = source

    # Verify the full corpus rights set from source-object metadata, including
    # sources in train/dev, before the evaluator reads even one locked-test byte.
    receipt_ids: list[str] = []
    receipt_digest: str | None = None
    receipt_relative: str | None = None
    receipt_path: Path | None = None
    required_use: str | None = None
    if corpus_class == "historical_gold":
        receipt_entry = _object(
            manifest["rights_receipts"], {"path", "sha256"}, "rights_receipts",
        )
        receipt_relative, receipt_path = _safe_dataset_path(
            manifest_file.parent, receipt_entry["path"], "rights_receipts",
        )
        if any(_same_file(receipt_path, path) for path in split_paths.values()):
            raise ValueError("rights_receipts must be separate from every dataset split")
        declared_receipt_digest = _sha256(
            receipt_entry["sha256"], "rights_receipts.sha256",
        )
        if expected_rights_receipt_sha256 != declared_receipt_digest:
            raise ValueError("locked-test rights receipt seal differs from manifest")
        required_sources = {
            source_id: {
                "source_uri": source["source_uri"],
                "source_text_sha256": source["source_text_sha256"],
                "source_lineage": (
                    source["work_id"], source["edition_id"], source["witness_id"],
                ),
                "text_object_id": source["text_object_id"],
                "object_kind": source["object_kind"],
                "textual_layer": source["textual_layer"],
                "license_id": source["license_id"],
                "rights_basis": source["rights_basis"],
            }
            for source_id, source in source_metadata.items()
        }
        verified, receipt_digest = verify_manifest_text_training_rights_receipts(
            receipt_path, required_sources=required_sources,
        )
        if receipt_digest != declared_receipt_digest:
            raise ValueError("locked-test rights receipt file changed after manifest admission")
        receipt_ids = [item.receipt_id for item in verified]
        required_use = "classiang_text_span_training"
    else:
        if manifest["rights_receipts"] is not None or expected_rights_receipt_sha256 is not None:
            raise ValueError("synthetic_fixture must not claim historical rights receipts")
        if any(source["object_kind"] != "synthetic_fixture" for source in source_metadata.values()):
            raise ValueError("synthetic_fixture manifest contains a non-synthetic source")

    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise ValueError("manifest changed during locked rights verification")
    if receipt_path is not None and hashlib.sha256(receipt_path.read_bytes()).hexdigest() != receipt_digest:
        raise ValueError("rights receipt file changed during locked rights verification")

    # Rights passed. Only now may the isolated evaluator load its locked-test
    # text and check that those exact bytes correspond to the source objects
    # already covered by the full-corpus receipts.
    dataset_raw = test_file.read_bytes()
    dataset_digest = hashlib.sha256(dataset_raw).hexdigest()
    if dataset_digest != expected_dataset_sha256:
        raise ValueError("locked_test dataset changed after manifest admission")
    try:
        payload = json.loads(dataset_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("locked_test dataset must be readable UTF-8 JSON") from exc
    if (not isinstance(payload, dict) or payload.get("schema_version") != 1
            or not isinstance(payload.get("examples"), list)):
        raise ValueError("locked_test dataset must use the Classiang text examples schema v1")
    source_rows: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(payload["examples"]):
        where = f"datasets.locked_test.examples[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be an object")
        source_id = _text(item.get("source_id"), f"{where}.source_id")
        if source_id not in source_metadata:
            raise ValueError(f"{where} references unknown source_id {source_id}")
        _text(item.get("observation_id"), f"{where}.observation_id")
        _text(item.get("text"), f"{where}.text")
        source_rows.setdefault(source_id, []).append(item)
    if not source_rows:
        raise ValueError("locked_test contains no source text objects")
    observed_source_digests = {
        source_id: _source_text_digest(rows) for source_id, rows in source_rows.items()
    }
    for source_id, digest in observed_source_digests.items():
        if digest != source_metadata[source_id]["source_text_sha256"]:
            raise ValueError(f"locked_test source text digest mismatch: {source_id}")

    if hashlib.sha256(test_file.read_bytes()).hexdigest() != expected_dataset_sha256:
        raise ValueError("locked_test dataset changed while locked-test text was being read")
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != expected_manifest_sha256:
        raise ValueError("manifest changed while locked-test text was being read")
    if receipt_path is not None and hashlib.sha256(receipt_path.read_bytes()).hexdigest() != receipt_digest:
        raise ValueError("rights receipt file changed while locked-test text was being read")
    return {
        "corpus_class": corpus_class,
        "required_use": required_use,
        "manifest_sha256": manifest_digest,
        "dataset_sha256": dataset_digest,
        "rights_receipt_sha256": receipt_digest,
        "rights_receipts_path": receipt_relative,
        "rights_receipt_ids": receipt_ids,
        "source_text_sha256": observed_source_digests,
    }


def validate_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Dispatch v2 audit-only validation or the rights-gated manifest-v3 contract."""
    manifest_file = Path(manifest_path).resolve()
    try:
        header = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("manifest must be readable UTF-8 JSON") from exc
    version = header.get("schema_version") if isinstance(header, dict) else None
    if version == 2 and not isinstance(version, bool):
        return _validate_manifest_v2(manifest_file)
    if version == 3 and not isinstance(version, bool):
        return _validate_manifest_v3(manifest_file)
    raise ValueError("unsupported manifest schema_version; expected 2 (audit only) or 3 (rights-gated Gold)")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="UTF-8 JSON v2 provenance/split manifest")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    report = validate_manifest(args.manifest)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
