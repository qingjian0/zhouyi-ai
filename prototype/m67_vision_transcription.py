"""Blind, source-witness-backed AI transcription for bounded M67 page/layer tasks.

This produces an auditable transcription candidate only. It does not authenticate
the historical witness, clear rights, ingest M1 bytes, create M2 spans, or admit
Gold/training data.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from prototype.m19_ai_review_executor import ChatJSONProvider, M19QueueError, ProviderReply


SCHEMA_VERSION = "m67-vision-transcription-review-v1"
_IMAGE_MAGIC = b"\xff\xd8\xff"
_MAX_IMAGE_BYTES = 8 * 1024 * 1024


class M67TranscriptionError(ValueError):
    """A scan-backed transcription task or model response failed validation."""


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_m67_image_witness(task: dict[str, Any], *, image_root: str | Path) -> dict[str, Any]:
    """Load one image only from a designated root and verify every pinned byte property."""
    if not isinstance(task, dict):
        raise M67TranscriptionError("M67 task must be an object")
    filename = task.get("page_image_local_file")
    expected_digest = task.get("page_image_sha256")
    expected_size = task.get("page_image_size_bytes")
    page_number = task.get("digital_page_number")
    task_id = task.get("task_id")
    if not isinstance(filename, str) or not filename.strip() or Path(filename).is_absolute():
        raise M67TranscriptionError("task requires a relative page_image_local_file")
    if not isinstance(task_id, str) or not task_id.strip():
        raise M67TranscriptionError("task_id is required")
    if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
        raise M67TranscriptionError("digital_page_number must be a positive integer")
    if not isinstance(expected_digest, str) or len(expected_digest) != 64 or any(
        char not in "0123456789abcdef" for char in expected_digest
    ):
        raise M67TranscriptionError("page_image_sha256 must be lowercase hexadecimal")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 1:
        raise M67TranscriptionError("page_image_size_bytes must be a positive integer")

    root = Path(image_root).resolve()
    try:
        path = (root / filename).resolve(strict=True)
        path.relative_to(root)
    except (OSError, ValueError):
        raise M67TranscriptionError("page image is missing or escapes the pinned image root") from None
    if not path.is_file() or path.stat().st_size != expected_size:
        raise M67TranscriptionError("page image size does not match the pinned task manifest")
    if path.stat().st_size > _MAX_IMAGE_BYTES:
        raise M67TranscriptionError("page image exceeds the safe inline vision limit")
    image_bytes = path.read_bytes()
    if not image_bytes.startswith(_IMAGE_MAGIC):
        raise M67TranscriptionError("pinned M67 witness is not a JPEG image")
    actual_digest = _sha256(image_bytes)
    if actual_digest != expected_digest:
        raise M67TranscriptionError("page image SHA-256 does not match the pinned task manifest")
    data_url = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
    return {
        "witness_id": "m67-page-" + str(page_number),
        "sha256": actual_digest,
        "media_type": "image/jpeg",
        "data_url": data_url,
    }


def _task_metadata(task: dict[str, Any]) -> dict[str, Any]:
    required = ("task_id", "digital_page_number", "layer_id", "layer_type")
    if any(field not in task for field in required):
        raise M67TranscriptionError("task is missing a required page/layer identity field")
    if not isinstance(task["layer_id"], str) or not task["layer_id"].strip():
        raise M67TranscriptionError("layer_id must be non-empty")
    if task["layer_type"] not in {"received_base_text", "commentary"}:
        raise M67TranscriptionError("unsupported M67 textual layer")
    return {field: task[field] for field in required}


def _validate_transcription_result(result: Any, *, adjudication: bool = False) -> dict[str, Any]:
    fields = {"transcription", "unresolved", "disagreements", "notes"} if adjudication else {
        "transcription", "unresolved", "notes",
    }
    if not isinstance(result, dict) or set(result) != fields:
        raise M67TranscriptionError("vision model returned an invalid transcription result schema")
    transcription = result["transcription"]
    if not isinstance(transcription, str) or not transcription.strip():
        raise M67TranscriptionError("transcription must be a non-empty UTF-8 string")
    unresolved = result["unresolved"]
    if not isinstance(unresolved, list):
        raise M67TranscriptionError("unresolved must be a list")
    for item in unresolved:
        if (not isinstance(item, dict) or set(item) != {"location", "candidates", "reason"}
                or not isinstance(item["location"], str) or not item["location"].strip()
                or not isinstance(item["candidates"], list)
                or any(not isinstance(value, str) for value in item["candidates"])
                or not isinstance(item["reason"], str) or not item["reason"].strip()):
            raise M67TranscriptionError("unresolved glyph record has an invalid schema")
    if unresolved and "□" not in transcription:
        raise M67TranscriptionError("unresolved glyphs must remain visibly marked with □ in the text")
    if "□" in transcription and not unresolved:
        raise M67TranscriptionError("every □ placeholder must have an unresolved glyph record")
    notes = result["notes"]
    if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
        raise M67TranscriptionError("notes must be a list of strings")
    if adjudication:
        disagreements = result["disagreements"]
        if not isinstance(disagreements, list) or any(not isinstance(item, str) for item in disagreements):
            raise M67TranscriptionError("disagreements must be a list of strings")
    return result


def _reply_audit(reply: ProviderReply, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any]:
    for name, value in (
        ("provider", reply.provider), ("model_id", reply.model_id),
        ("invocation_id", reply.invocation_id), ("created_at", reply.created_at),
    ):
        if not isinstance(value, str) or not value.strip():
            raise M67TranscriptionError("provider response has invalid " + name)
    return {
        "provider": reply.provider,
        "model_id": reply.model_id,
        "invocation_id": reply.invocation_id,
        "created_at": reply.created_at,
        "prompt_sha256": _sha256(_canonical_json({"system_prompt": system_prompt, "user_payload": user_payload})),
        "input_sha256": _sha256(_canonical_json({
            "task": {key: value for key, value in user_payload.items() if key != "m19_vision_images"},
            "image_sha256": [item["sha256"] for item in user_payload.get("m19_vision_images", [])],
        })),
        "output_sha256": _sha256(_canonical_json(reply.result)),
    }


def execute_m67_vision_transcription(
    task: dict[str, Any],
    *,
    image_root: str | Path,
    reviewer_a: ChatJSONProvider,
    reviewer_b: ChatJSONProvider,
    adjudicator: ChatJSONProvider,
) -> dict[str, Any]:
    """Run two blind full-layer transcriptions and a separate image-grounded adjudication."""
    metadata = _task_metadata(task)
    witness = load_m67_image_witness(task, image_root=image_root)
    identity_a = (getattr(reviewer_a, "provider", None), getattr(reviewer_a, "model", None))
    identity_b = (getattr(reviewer_b, "provider", None), getattr(reviewer_b, "model", None))
    if not all(isinstance(item, str) and item.strip() for item in identity_a + identity_b):
        raise M67TranscriptionError("both reviewers must expose configured provider/model identities")
    if identity_a == identity_b:
        raise M67TranscriptionError("M67 requires two distinct blind reviewer provider/model identities")

    common_payload = {
        **metadata,
        "page_image_witness": {
            "witness_id": witness["witness_id"],
            "sha256": witness["sha256"],
            "media_type": witness["media_type"],
        },
        "transcription_policy": {
            "direction": "traditional Chinese vertical columns, right to left, top to bottom",
            "preserve_traditional_forms": True,
            "preserve_source_punctuation_and_lineation": True,
            "do_not_reconstruct_unreadable_characters": True,
            "mark_unreadable_characters_with": "□",
            "keep_received_text_and_commentary_separate": True,
            "no_modern_normalization": True,
        },
        "m19_vision_images": [witness],
    }
    layer_label = "received base text" if metadata["layer_type"] == "received_base_text" else "Wang Bi commentary"
    reviewer_prompt = (
        "You are an independent diplomatic transcriber. Transcribe only the requested "
        + layer_label + " from the supplied pinned scan image. Ignore all other text layers. "
        "Read traditional Chinese vertical columns from right to left and top to bottom. "
        "Preserve the visible traditional characters, punctuation, line order, and wording. "
        "Do not fill gaps from memory or canonical editions. For every illegible glyph, write □ "
        "at its position and add an unresolved record with location, candidate readings (possibly "
        "empty), and reason. Return exactly JSON keys transcription, unresolved, notes."
    )
    reviewer_a_payload = dict(common_payload)
    reviewer_b_payload = dict(common_payload)
    reply_a = reviewer_a.complete_json(system_prompt=reviewer_prompt, user_payload=reviewer_a_payload)
    reply_b = reviewer_b.complete_json(system_prompt=reviewer_prompt, user_payload=reviewer_b_payload)
    result_a = _validate_transcription_result(reply_a.result)
    result_b = _validate_transcription_result(reply_b.result)
    audit_a = _reply_audit(reply_a, reviewer_prompt, reviewer_a_payload)
    audit_b = _reply_audit(reply_b, reviewer_prompt, reviewer_b_payload)
    if (reply_a.provider, reply_a.invocation_id) == (reply_b.provider, reply_b.invocation_id):
        raise M67TranscriptionError("independent reviewers reused the same provider invocation identity")
    if (reply_a.provider, reply_a.model_id) == (reply_b.provider, reply_b.model_id):
        raise M67TranscriptionError("reviewer outputs do not have distinct provider/model identities")

    adjudication_prompt = (
        "You are the separate M67 transcription adjudicator. Compare both independent "
        "transcriptions character by character against the supplied pinned scan image, "
        "for the requested textual layer only. Preserve source characters and punctuation. "
        "Do not use remembered or normalized text to repair the scan. Resolve only glyphs "
        "visibly supported by the image; otherwise retain □ and record the unresolved location, "
        "candidate readings, and reason. List material differences between the two drafts. "
        "Return exactly JSON keys transcription, unresolved, disagreements, notes."
    )
    adjudication_payload = {
        **common_payload,
        "blind_transcriptions": {
            "reviewer_a": result_a,
            "reviewer_b": result_b,
        },
    }
    adjudication_reply = adjudicator.complete_json(
        system_prompt=adjudication_prompt,
        user_payload=adjudication_payload,
    )
    final_result = _validate_transcription_result(adjudication_reply.result, adjudication=True)
    audit_adjudicator = _reply_audit(adjudication_reply, adjudication_prompt, adjudication_payload)
    if any(
        (adjudication_reply.provider, adjudication_reply.invocation_id) == identity
        for identity in ((reply_a.provider, reply_a.invocation_id), (reply_b.provider, reply_b.invocation_id))
    ):
        raise M67TranscriptionError("adjudicator reused a primary reviewer invocation identity")

    transcription_bytes = final_result["transcription"].encode("utf-8")
    return {
        "schema_version": SCHEMA_VERSION,
        "task": metadata,
        "witness": {
            "witness_id": witness["witness_id"],
            "page_image_sha256": witness["sha256"],
            "page_image_size_bytes": task["page_image_size_bytes"],
            "page_image_local_file": task["page_image_local_file"],
        },
        "reviewer_a": {"audit": audit_a, "result": result_a},
        "reviewer_b": {"audit": audit_b, "result": result_b},
        "adjudicator": {"audit": audit_adjudicator, "result": final_result},
        "transcription_utf8": final_result["transcription"],
        "transcription_sha256": _sha256(transcription_bytes),
        "transcription_status": "ai_adjudicated_candidate",
        "source_status": "unverified_transcription",
        "transcription_rights_status": "not_yet_reviewed",
        "m1_ingested": False,
        "m2_spans_verified": False,
        "gold_admitted": False,
        "training_eligible": False,
        "completed_at": _utc_now(),
    }


__all__ = [
    "M67TranscriptionError",
    "SCHEMA_VERSION",
    "execute_m67_vision_transcription",
    "load_m67_image_witness",
]
