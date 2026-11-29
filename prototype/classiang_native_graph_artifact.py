"""Typed metadata for native Classiang graph artifacts.

Graph payloads declare their split role, graph-only policy and manifest lineage.
Consumers validate this metadata instead of guessing from file names or argument
positions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_ROLES = {
    "train": ({"train"}, False),
    "dev": ({"dev"}, False),
    "locked_test": ({"locked_test"}, True),
    "train_validation": ({"train", "dev"}, False),
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def build_graph_artifact_metadata(
    *, role: str, graph_only: bool, manifest_sha256: str,
    source_dataset_sha256: dict[str, str],
) -> dict[str, Any]:
    if role not in _ROLES:
        raise ValueError("unsupported native graph artifact role")
    expected_splits, expected_graph_only = _ROLES[role]
    if not isinstance(graph_only, bool) or graph_only is not expected_graph_only:
        raise ValueError(f"{role} graph_only must be {expected_graph_only}")
    if not isinstance(source_dataset_sha256, dict) or set(source_dataset_sha256) != expected_splits:
        raise ValueError(f"{role} source_dataset_sha256 must cover exactly {sorted(expected_splits)}")
    return {
        "schema_version": 1,
        "role": role,
        "graph_only": graph_only,
        "manifest_sha256": _digest(manifest_sha256, "manifest_sha256"),
        "source_dataset_sha256": {
            key: _digest(source_dataset_sha256[key], f"source_dataset_sha256.{key}")
            for key in sorted(expected_splits)
        },
    }


def validate_graph_artifact_payload(
    payload: Any, *, expected_role: str, expected_graph_only: bool,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    if expected_role not in _ROLES:
        raise ValueError("unsupported expected native graph artifact role")
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("native graph payload must use schema_version 1")
    for key in ("evidence", "symbols", "relations"):
        if not isinstance(payload.get(key), list):
            raise ValueError(f"native graph payload is missing {key}")
    metadata = payload.get("artifact_metadata")
    required = {"schema_version", "role", "graph_only", "manifest_sha256", "source_dataset_sha256"}
    if not isinstance(metadata, dict) or set(metadata) != required:
        raise ValueError("native graph artifact_metadata is required and must use the exact v1 contract")
    if metadata.get("schema_version") != 1:
        raise ValueError("unsupported native graph artifact metadata schema")
    if metadata.get("role") != expected_role:
        raise ValueError(f"native graph artifact role must be {expected_role}")
    expected_splits, role_graph_only = _ROLES[expected_role]
    if role_graph_only is not expected_graph_only or metadata.get("graph_only") is not expected_graph_only:
        raise ValueError(f"{expected_role} graph_only metadata must be {expected_graph_only}")
    manifest_digest = _digest(metadata.get("manifest_sha256"), "manifest_sha256")
    if expected_manifest_sha256 is not None and manifest_digest != expected_manifest_sha256:
        raise ValueError("native graph artifact manifest digest mismatch")
    source_digests = metadata.get("source_dataset_sha256")
    if not isinstance(source_digests, dict) or set(source_digests) != expected_splits:
        raise ValueError(f"{expected_role} graph must declare source dataset digests for exactly {sorted(expected_splits)}")
    return {
        "schema_version": 1,
        "role": expected_role,
        "graph_only": expected_graph_only,
        "manifest_sha256": manifest_digest,
        "source_dataset_sha256": {
            key: _digest(source_digests[key], f"source_dataset_sha256.{key}")
            for key in sorted(expected_splits)
        },
    }


def read_graph_artifact_metadata(
    path: str | Path, *, expected_role: str, expected_graph_only: bool,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("native graph artifact must be readable UTF-8 JSON") from exc
    return validate_graph_artifact_payload(
        payload, expected_role=expected_role, expected_graph_only=expected_graph_only,
        expected_manifest_sha256=expected_manifest_sha256,
    )
