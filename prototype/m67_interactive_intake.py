"""Non-Gold intake for a single interactive M67 model's preliminary draft.

This path deliberately does not impersonate the provider-backed, two-blind-reviewer
plus separate-adjudicator executor. It preserves a manually supplied draft and
binds it to the pinned task and scan digest without creating M1/M2 or Gold records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "m67-single-model-preliminary-intake-v1"
MODEL_ID = "GPT-6"
TASK_FIELDS = (
    "task_id", "digital_page_number", "layer_id", "layer_type",
    "page_image_sha256", "page_image_size_bytes", "page_image_local_file",
)
MODEL_RECORD = {
    "model_id": MODEL_ID,
    "execution_kind": "interactive_chat_session",
    "independence_claim": False,
    "provider_invocation_id": None,
}


class M67IntakeError(ValueError):
    pass


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def verify_scan_file(task: dict[str, Any], scan_dir: Path) -> None:
    """Verify the actual local page bytes against the pinned manifest before intake."""
    filename = task.get("page_image_local_file")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise M67IntakeError("manifest page image filename must be a safe basename")
    root = scan_dir.resolve()
    path = root / filename
    if path.resolve().parent != root:
        raise M67IntakeError("page image must remain inside the supplied scan directory")
    if not path.is_file():
        raise M67IntakeError(f"pinned page image is missing: {filename}")
    raw = path.read_bytes()
    if len(raw) != task.get("page_image_size_bytes"):
        raise M67IntakeError("local page image size differs from pinned manifest")
    if _sha256(raw) != task.get("page_image_sha256"):
        raise M67IntakeError("local page image SHA-256 differs from pinned manifest")


def _validate_unresolved(transcription: str, unresolved: Any) -> None:
    if not isinstance(unresolved, list):
        raise M67IntakeError("unresolved must be a list")
    for item in unresolved:
        if (
            not isinstance(item, dict)
            or set(item) != {"location", "candidates", "reason"}
            or not isinstance(item["location"], str)
            or not item["location"].strip()
            or not isinstance(item["candidates"], list)
            or any(not isinstance(x, str) or not x.strip() for x in item["candidates"])
            or not isinstance(item["reason"], str)
            or not item["reason"].strip()
        ):
            raise M67IntakeError("invalid unresolved glyph record")
    if transcription.count("□") != len(unresolved):
        raise M67IntakeError("each □ must map to exactly one unresolved glyph record")


def build_preliminary_record(
    *,
    task: dict[str, Any],
    transcription: str,
    unresolved: list[dict[str, Any]],
    notes: list[str] | None = None,
    session_disclosure: str,
) -> dict[str, Any]:
    if not isinstance(task, dict) or any(key not in task for key in TASK_FIELDS):
        raise M67IntakeError("task is missing pinned page/layer/witness fields")
    if task["layer_type"] not in {"received_base_text", "commentary"}:
        raise M67IntakeError("unsupported textual layer")
    if not isinstance(task["digital_page_number"], int) or task["digital_page_number"] < 1:
        raise M67IntakeError("digital_page_number must be a positive integer")
    if not isinstance(task["page_image_size_bytes"], int) or task["page_image_size_bytes"] <= 0:
        raise M67IntakeError("page image size must be a positive integer")
    digest = task["page_image_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise M67IntakeError("task image digest must be lowercase SHA-256")
    if not isinstance(transcription, str) or not transcription.strip():
        raise M67IntakeError("transcription must be non-empty UTF-8 text")
    _validate_unresolved(transcription, unresolved)
    if not isinstance(session_disclosure, str) or not session_disclosure.strip():
        raise M67IntakeError("session_disclosure is required")
    if notes is None:
        notes = []
    if not isinstance(notes, list) or any(not isinstance(x, str) for x in notes):
        raise M67IntakeError("notes must be a list of strings")

    payload = {
        "schema_version": SCHEMA_VERSION,
        "task": {key: task[key] for key in TASK_FIELDS},
        "model": dict(MODEL_RECORD),
        "session_disclosure": session_disclosure,
        "transcription_utf8": transcription,
        "transcription_sha256": _sha256(transcription.encode("utf-8")),
        "unresolved": unresolved,
        "notes": notes,
        "transcription_status": "single_model_preliminary",
        "source_status": "unverified_transcription",
        "transcription_rights_status": "not_yet_reviewed",
        "m1_ingested": False,
        "m2_spans_verified": False,
        "gold_admitted": False,
        "training_eligible": False,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    payload["record_sha256"] = _sha256(_canonical(payload))
    return payload


def validate_record(record: dict[str, Any], task_by_id: dict[str, dict[str, Any]]) -> None:
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise M67IntakeError("unsupported preliminary intake schema")
    record_task = record.get("task")
    if not isinstance(record_task, dict):
        raise M67IntakeError("record task must be an object")
    task_id = record_task.get("task_id")
    task = task_by_id.get(task_id)
    if task is None:
        raise M67IntakeError("unknown M67 task")
    if any(record_task.get(key) != task.get(key) for key in TASK_FIELDS):
        raise M67IntakeError("record task/witness differs from pinned manifest")

    text = record.get("transcription_utf8")
    if not isinstance(text, str) or not text.strip():
        raise M67IntakeError("transcription must be non-empty UTF-8 text")
    if record.get("transcription_sha256") != _sha256(text.encode("utf-8")):
        raise M67IntakeError("transcription digest mismatch")
    _validate_unresolved(text, record.get("unresolved"))
    if record.get("model") != MODEL_RECORD:
        raise M67IntakeError("interactive model identity/independence disclosure mismatch")
    if not isinstance(record.get("session_disclosure"), str) or not record["session_disclosure"].strip():
        raise M67IntakeError("session disclosure is required")
    if not isinstance(record.get("notes"), list) or any(not isinstance(x, str) for x in record["notes"]):
        raise M67IntakeError("notes must be a list of strings")
    fixed_statuses = {
        "transcription_status": "single_model_preliminary",
        "source_status": "unverified_transcription",
        "transcription_rights_status": "not_yet_reviewed",
        "m1_ingested": False,
        "m2_spans_verified": False,
        "gold_admitted": False,
        "training_eligible": False,
    }
    for field, expected in fixed_statuses.items():
        if record.get(field) != expected:
            raise M67IntakeError(f"preliminary intake cannot alter fixed field: {field}")
    if not isinstance(record.get("created_at"), str) or not record["created_at"]:
        raise M67IntakeError("created_at is required")

    unsigned = dict(record)
    claimed = unsigned.pop("record_sha256", None)
    if claimed != _sha256(_canonical(unsigned)):
        raise M67IntakeError("record digest mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scan-dir", type=Path, required=True, help="directory containing the exact pinned page-image files")
    parser.add_argument("--input", type=Path, required=True, help="JSON object with task_id, transcription_utf8, unresolved, notes, session_disclosure")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "m67-page-transcription-task-manifest-v1":
        raise M67IntakeError("unsupported pinned M67 task manifest")
    rows = manifest.get("tasks")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise M67IntakeError("manifest tasks must be a list of objects")
    task_by_id = {row.get("task_id"): row for row in rows}
    if None in task_by_id or len(task_by_id) != len(rows):
        raise M67IntakeError("missing or duplicate task IDs in manifest")
    draft = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(draft, dict):
        raise M67IntakeError("input must be a JSON object")
    task_id = draft.get("task_id")
    if task_id not in task_by_id:
        raise M67IntakeError("unknown task_id")
    task = task_by_id[task_id]
    verify_scan_file(task, args.scan_dir)
    record = build_preliminary_record(
        task=task,
        transcription=draft.get("transcription_utf8"),
        unresolved=draft.get("unresolved", []),
        notes=draft.get("notes", []),
        session_disclosure=draft.get("session_disclosure", ""),
    )
    validate_record(record, task_by_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
    print(json.dumps({"task_id": task_id, "status": record["transcription_status"],
                      "record_sha256": record["record_sha256"],
                      "gold_admitted": False, "training_eligible": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
