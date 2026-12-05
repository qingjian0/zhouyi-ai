"""Build a source-locator index of classical text units from pinned local mirrors.

The output contains metadata and locators only. It does not copy source text,
normalize it, infer textual layers, or grant Gold/training admission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


TEXT_ARRAY_FIELDS = ("paragraphs", "content")
TEXT_SCALAR_FIELDS = ("text", "body", "original_text")


def git_blob_sha1(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha1(header + raw).hexdigest()


def json_pointer_escape(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def read_inventory(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected object")
        rows.append(row)
    return rows


def _record_rows(raw: bytes, source_format: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    text = raw.decode("utf-8", errors="strict")
    result: list[tuple[dict[str, Any], dict[str, Any]]] = []
    if source_format == "jsonl":
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_number}: expected object")
            result.append((value, {"type": "jsonl_line", "line": line_number}))
        return result
    if source_format != "json":
        raise ValueError(f"unsupported source format: {source_format}")
    root = json.loads(text)
    values = root if isinstance(root, list) else [root]
    for index, value in enumerate(values):
        if not isinstance(value, dict):
            raise ValueError(f"JSON record {index}: expected object")
        result.append((value, {"type": "json_pointer", "pointer": f"/{index}" if isinstance(root, list) else ""}))
    return result


def build_text_unit_inventory(
    inventory_rows: Iterable[dict[str, Any]],
    source_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in inventory_rows:
        grouped[str(row["work_id"])].append(row)

    units: list[dict[str, Any]] = []
    work_reports: list[dict[str, Any]] = []
    for work_id, rows in sorted(grouped.items()):
        first = rows[0]
        source = first["source"]
        repository = source["repository"]
        commit = source["commit"]
        relative_path = source["path"]
        expected_blob = source["blob_sha"]
        source_format = source["format"]
        for row in rows:
            other = row["source"]
            identity = (other["repository"], other["commit"], other["path"], other["blob_sha"], other["format"])
            expected_identity = (repository, commit, relative_path, expected_blob, source_format)
            if identity != expected_identity:
                raise ValueError(f"{work_id}: inconsistent pinned source identity in inventory")

        path = source_root / repository / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"{work_id}: source mirror missing: {path}")
        raw = path.read_bytes()
        actual_blob = git_blob_sha1(raw)
        if actual_blob != expected_blob:
            raise ValueError(f"{work_id}: Git blob SHA mismatch: expected {expected_blob}, got {actual_blob}")

        records = _record_rows(raw, source_format)
        if len(records) != len(rows):
            raise ValueError(f"{work_id}: source record count mismatch: {len(records)} != {len(rows)}")
        expected_units = sum(int(row.get("text_unit_count", 0)) for row in rows)
        work_units: list[dict[str, Any]] = []

        for record_ordinal, (obj, record_locator) in enumerate(records, 1):
            source_record_id = str(obj.get("id") or obj.get("record_id") or obj.get("title") or f"{work_id}-{record_ordinal}")
            structure = {
                "chapter": obj.get("chapter"),
                "section": obj.get("section"),
                "title": obj.get("title"),
            }
            fields: list[tuple[str, str, str]] = []
            if source_format == "jsonl":
                value = obj.get("text")
                if isinstance(value, str):
                    fields.append(("/text", value, "source_record_text"))
            else:
                for field_name in TEXT_ARRAY_FIELDS:
                    values = obj.get(field_name)
                    if isinstance(values, list):
                        unit_type = "paragraph" if field_name == "paragraphs" else "poem_stanza"
                        for index, value in enumerate(values):
                            if isinstance(value, str):
                                fields.append((f"/{field_name}/{index}", value, unit_type))
                if not fields:
                    for field_name in TEXT_SCALAR_FIELDS:
                        value = obj.get(field_name)
                        if isinstance(value, str):
                            fields.append((f"/{json_pointer_escape(field_name)}", value, "source_record_text"))

            for unit_index, (field_path, value, unit_type) in enumerate(fields, 1):
                if source_format == "jsonl":
                    unit_locator = {
                        "type": "jsonl_field",
                        "line": record_locator["line"],
                        "field_pointer": field_path,
                    }
                else:
                    pointer = record_locator["pointer"] + field_path
                    unit_locator = {"type": "json_pointer", "pointer": pointer}
                unit_number = len(work_units) + 1
                work_units.append({
                    "schema_version": "1.0.0",
                    "unit_id": f"{work_id}:unit:{unit_number:05d}",
                    "work_id": work_id,
                    "work_title": first["work_title"],
                    "source": {
                        "repository": repository,
                        "commit": commit,
                        "path": relative_path,
                        "blob_sha": expected_blob,
                        "record_locator": record_locator,
                        "unit_locator": unit_locator,
                    },
                    "source_record_id": source_record_id,
                    "record_ordinal": record_ordinal,
                    "unit_ordinal_within_record": unit_index,
                    "unit_count_in_record": len(fields),
                    "native_unit_type": unit_type,
                    "structure": structure,
                    "field_name": field_path.strip("/").split("/", 1)[0],
                    "codepoint_count": len(value),
                    "decoded_field_utf8_byte_length": len(value.encode("utf-8")),
                    "source_file_byte_offsets": None,
                    "text_layer": "unclassified",
                    "segmentation_status": (
                        "mixed_record_requires_explicit_marker_segmentation"
                        if work_id == "chunqiu" else "native_source_boundary_only"
                    ),
                    "catalog_status": first.get("catalog_status", "source_unverified"),
                    "admission": {"gold_status": "not_reviewed", "training_eligible": False},
                })

        if len(work_units) != expected_units:
            raise ValueError(f"{work_id}: text unit count mismatch: {len(work_units)} != {expected_units}")
        units.extend(work_units)
        work_reports.append({
            "work_id": work_id,
            "title": first["work_title"],
            "repository": repository,
            "commit": commit,
            "path": relative_path,
            "blob_sha": expected_blob,
            "catalog_status": first.get("catalog_status", "source_unverified"),
            "source_records": len(records),
            "text_units": len(work_units),
            "text_codepoints": sum(item["codepoint_count"] for item in work_units),
            "decoded_field_utf8_bytes": sum(item["decoded_field_utf8_byte_length"] for item in work_units),
        })

    summary = {
        "source_records": sum(item["source_records"] for item in work_reports),
        "text_units": len(units),
        "text_codepoints": sum(item["codepoint_count"] for item in units),
        "decoded_field_utf8_bytes": sum(item["decoded_field_utf8_byte_length"] for item in units),
        "gold_admitted": 0,
        "training_eligible": 0,
    }
    report = {
        "schema_version": "1.0.0",
        "report_id": "zhouyi-ai.classical-core16-text-unit-inventory-v1",
        "method": "Source locators and metadata only; source Git blob SHA-1 verified before parsing.",
        "summary": summary,
        "works": work_reports,
        "policy": {
            "source_text_copied": False,
            "source_text_modified": False,
            "text_layer_auto_assigned": False,
            "source_blob_offsets_claimed": False,
            "gold_admitted": False,
            "training_eligible": False,
        },
    }
    return units, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    args = parser.parse_args()
    units, report = build_text_unit_inventory(read_inventory(args.inventory), args.source_root)
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_jsonl.write_text(
        "".join(json.dumps(unit, ensure_ascii=False, separators=(",", ":")) + "\n" for unit in units),
        encoding="utf-8",
    )
    args.output_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
