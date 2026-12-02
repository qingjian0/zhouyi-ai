"""Blind, source-witness-backed AI transcription for bounded M67 page/layer tasks.

This produces an auditable transcription candidate only. It does not authenticate
the historical witness, clear rights, ingest M1 bytes, create M2 spans, or admit
Gold/training data.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from prototype.m19_ai_review_executor import ChatJSONProvider, ProviderReply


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
    if len(image_bytes) != expected_size:
        raise M67TranscriptionError("page image size changed while reading the pinned witness")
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



class M67InvocationJournal:
    """Append-only, digest-bound provider checkpoints for resumable M67 tasks."""

    SCHEMA_VERSION = "m67-vision-invocation-checkpoint-v1"
    ROLES = {"reviewer_a", "reviewer_b", "adjudicator"}

    def __init__(self, *, path: str | Path, manifest_sha256: str,
                 task_rows: list[dict[str, Any]], resume: bool) -> None:
        if (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64
                or any(char not in "0123456789abcdef" for char in manifest_sha256)):
            raise M67TranscriptionError("manifest SHA-256 must be lowercase hexadecimal")
        if not isinstance(task_rows, list):
            raise M67TranscriptionError("journal task_rows must be a list")
        self.path = Path(path)
        self.manifest_sha256 = manifest_sha256
        self.task_digests: dict[str, str] = {}
        for task in task_rows:
            metadata = _task_metadata(task)
            task_id = metadata["task_id"]
            if not isinstance(task_id, str) or not task_id.strip() or task_id in self.task_digests:
                raise M67TranscriptionError("journal task IDs must be unique non-empty strings")
            self.task_digests[task_id] = _sha256(_canonical_json({
                "task": metadata,
                "page_image_local_file": task.get("page_image_local_file"),
                "page_image_sha256": task.get("page_image_sha256"),
                "page_image_size_bytes": task.get("page_image_size_bytes"),
            }))
        self.records: dict[tuple[str, str], dict[str, Any]] = {}
        if self.path.exists() and not resume:
            raise FileExistsError("M67 invocation journal already exists; pass --resume after source verification")
        if self.path.exists():
            self._load()

    @property
    def checkpoint_count(self) -> int:
        return len(self.records)

    def _load(self) -> None:
        fields = {
            "schema_version", "manifest_sha256", "task_id", "task_sha256",
            "witness_sha256", "role", "provider", "model_id",
            "configured_provider", "configured_model", "invocation_id",
            "created_at", "prompt_sha256", "input_sha256", "result",
            "record_sha256",
        }
        seen_invocations: set[tuple[str, str]] = set()
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise M67TranscriptionError(
                        "M67 invocation journal contains invalid JSON at line " + str(line_number)
                    ) from exc
                if not isinstance(record, dict) or set(record) != fields:
                    raise M67TranscriptionError("M67 invocation journal schema mismatch at line " + str(line_number))
                if record["schema_version"] != self.SCHEMA_VERSION:
                    raise M67TranscriptionError("M67 invocation journal version mismatch")
                task_id, role = record["task_id"], record["role"]
                if task_id not in self.task_digests or role not in self.ROLES:
                    raise M67TranscriptionError("M67 invocation journal references an unknown task or role")
                key = (task_id, role)
                if key in self.records:
                    raise M67TranscriptionError("M67 invocation journal has duplicate task/role checkpoints")
                if record["manifest_sha256"] != self.manifest_sha256:
                    raise M67TranscriptionError("M67 invocation journal belongs to a different manifest")
                if record["task_sha256"] != self.task_digests[task_id]:
                    raise M67TranscriptionError("M67 invocation journal belongs to a changed task/witness digest")
                for field in ("witness_sha256", "prompt_sha256", "input_sha256"):
                    value = record[field]
                    if (not isinstance(value, str) or len(value) != 64
                            or any(char not in "0123456789abcdef" for char in value)):
                        raise M67TranscriptionError("M67 invocation journal has invalid " + field)
                for field in ("provider", "model_id", "configured_provider",
                              "configured_model", "invocation_id", "created_at"):
                    if not isinstance(record[field], str) or not record[field].strip():
                        raise M67TranscriptionError("M67 invocation journal has invalid " + field)
                if not isinstance(record["result"], dict):
                    raise M67TranscriptionError("M67 invocation journal result must be an object")
                unsigned = dict(record)
                claimed_digest = unsigned.pop("record_sha256")
                if claimed_digest != _sha256(_canonical_json(unsigned)):
                    raise M67TranscriptionError("M67 invocation journal record digest mismatch at line " + str(line_number))
                identity = (record["provider"], record["invocation_id"])
                if identity in seen_invocations:
                    raise M67TranscriptionError("M67 invocation journal reuses a provider invocation ID")
                seen_invocations.add(identity)
                self.records[key] = record

    @staticmethod
    def _input_digest(user_payload: dict[str, Any]) -> str:
        return _sha256(_canonical_json({
            "task": {
                key: value for key, value in user_payload.items()
                if key != "m19_vision_images"
            },
            "image_sha256": [
                item["sha256"] for item in user_payload.get("m19_vision_images", [])
            ],
        }))

    def invoke(self, *, task: dict[str, Any], role: str,
               provider: ChatJSONProvider, system_prompt: str,
               user_payload: dict[str, Any], result_validator: Any) -> ProviderReply:
        if role not in self.ROLES:
            raise M67TranscriptionError("unsupported M67 invocation role")
        task_id = task.get("task_id")
        task_digest = self.task_digests.get(task_id)
        if task_digest is None:
            raise M67TranscriptionError("M67 invocation task is not in the pinned manifest")
        witness = user_payload.get("page_image_witness")
        witness_sha256 = witness.get("sha256") if isinstance(witness, dict) else None
        if (not isinstance(witness_sha256, str) or len(witness_sha256) != 64
                or any(char not in "0123456789abcdef" for char in witness_sha256)):
            raise M67TranscriptionError("M67 invocation requires a pinned page image digest")
        configured_provider = getattr(provider, "provider", None)
        configured_model = getattr(provider, "model", None)
        if (not isinstance(configured_provider, str) or not configured_provider.strip()
                or not isinstance(configured_model, str) or not configured_model.strip()):
            raise M67TranscriptionError("M67 providers must expose configured provider/model identities")
        prompt_sha256 = _sha256(_canonical_json({
            "system_prompt": system_prompt,
            "user_payload": user_payload,
        }))
        input_sha256 = self._input_digest(user_payload)
        key = (task_id, role)
        cached = self.records.get(key)
        if cached is not None:
            if (
                cached["manifest_sha256"] != self.manifest_sha256
                or cached["task_sha256"] != task_digest
                or cached["witness_sha256"] != witness_sha256
                or cached["prompt_sha256"] != prompt_sha256
                or cached["input_sha256"] != input_sha256
                or cached["configured_provider"] != configured_provider
                or cached["configured_model"] != configured_model
            ):
                raise M67TranscriptionError(
                    "cached M67 invocation does not match current task, witness, prompt, or provider"
                )
            reply = ProviderReply(
                provider=cached["provider"],
                model_id=cached["model_id"],
                invocation_id=cached["invocation_id"],
                created_at=cached["created_at"],
                result=cached["result"],
            )
            result_validator(reply.result)
            return reply

        reply = provider.complete_json(system_prompt=system_prompt, user_payload=user_payload)
        if not isinstance(reply, ProviderReply):
            raise M67TranscriptionError("M67 provider must return a ProviderReply")
        for field, value in (
            ("provider", reply.provider), ("model_id", reply.model_id),
            ("invocation_id", reply.invocation_id), ("created_at", reply.created_at),
        ):
            if not isinstance(value, str) or not value.strip():
                raise M67TranscriptionError("M67 provider response has invalid " + field)
        if not isinstance(reply.result, dict):
            raise M67TranscriptionError("M67 provider structured result must be an object")
        identity = (reply.provider, reply.invocation_id)
        if any((row["provider"], row["invocation_id"]) == identity for row in self.records.values()):
            raise M67TranscriptionError("M67 provider reused a previously journalled invocation ID")

        record = {
            "schema_version": self.SCHEMA_VERSION,
            "manifest_sha256": self.manifest_sha256,
            "task_id": task_id,
            "task_sha256": task_digest,
            "witness_sha256": witness_sha256,
            "role": role,
            "provider": reply.provider,
            "model_id": reply.model_id,
            "configured_provider": configured_provider,
            "configured_model": configured_model,
            "invocation_id": reply.invocation_id,
            "created_at": reply.created_at,
            "prompt_sha256": prompt_sha256,
            "input_sha256": input_sha256,
            "result": reply.result,
        }
        record["record_sha256"] = _sha256(_canonical_json(record))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.records[key] = record
        # Persist the provider response before task-specific validation. A malformed
        # transcription result may still have incurred a paid call; resume must
        # replay this durable response and fail closed without calling the provider again.
        result_validator(reply.result)
        return reply


def _invoke_m67(*, task: dict[str, Any], role: str,
                provider: ChatJSONProvider, system_prompt: str,
                user_payload: dict[str, Any], validator: Any,
                journal: M67InvocationJournal | None) -> ProviderReply:
    if journal is not None:
        return journal.invoke(
            task=task, role=role, provider=provider,
            system_prompt=system_prompt, user_payload=user_payload,
            result_validator=validator,
        )
    reply = provider.complete_json(system_prompt=system_prompt, user_payload=user_payload)
    if not isinstance(reply, ProviderReply):
        raise M67TranscriptionError("M67 provider must return a ProviderReply")
    for field, value in (
        ("provider", reply.provider), ("model_id", reply.model_id),
        ("invocation_id", reply.invocation_id), ("created_at", reply.created_at),
    ):
        if not isinstance(value, str) or not value.strip():
            raise M67TranscriptionError("M67 provider response has invalid " + field)
    if not isinstance(reply.result, dict):
        raise M67TranscriptionError("M67 provider structured result must be an object")
    validator(reply.result)
    return reply

def execute_m67_vision_transcription(
    task: dict[str, Any],
    *,
    image_root: str | Path,
    reviewer_a: ChatJSONProvider,
    reviewer_b: ChatJSONProvider,
    adjudicator: ChatJSONProvider,
    invocation_journal: M67InvocationJournal | None = None,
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
    reply_a = _invoke_m67(
        task=task, role="reviewer_a", provider=reviewer_a,
        system_prompt=reviewer_prompt, user_payload=reviewer_a_payload,
        validator=_validate_transcription_result, journal=invocation_journal,
    )
    reply_b = _invoke_m67(
        task=task, role="reviewer_b", provider=reviewer_b,
        system_prompt=reviewer_prompt, user_payload=reviewer_b_payload,
        validator=_validate_transcription_result, journal=invocation_journal,
    )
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
    adjudication_reply = _invoke_m67(
        task=task, role="adjudicator", provider=adjudicator,
        system_prompt=adjudication_prompt, user_payload=adjudication_payload,
        validator=lambda value: _validate_transcription_result(value, adjudication=True),
        journal=invocation_journal,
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
    "M67InvocationJournal",
    "M67TranscriptionError",
    "SCHEMA_VERSION",
    "execute_m67_vision_transcription",
    "load_m67_image_witness",
]

def _read_m67_output(path: Path, task_by_id: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise M67TranscriptionError("M67 output contains invalid JSON at line " + str(number)) from exc
            task_id = (row.get("task") or {}).get("task_id")
            expected_task = task_by_id.get(task_id)
            if expected_task is None or task_id in completed:
                raise M67TranscriptionError("M67 output contains an unknown or duplicate task")
            if _task_metadata(row.get("task", {})) != _task_metadata(expected_task):
                raise M67TranscriptionError("M67 output task/layer identity differs from the pinned manifest")
            witness = row.get("witness")
            if not isinstance(witness, dict) or (
                witness.get("page_image_sha256") != expected_task.get("page_image_sha256")
                or witness.get("page_image_size_bytes") != expected_task.get("page_image_size_bytes")
                or witness.get("page_image_local_file") != expected_task.get("page_image_local_file")
            ):
                raise M67TranscriptionError("M67 output witness does not match the pinned manifest")
            transcription = row.get("transcription_utf8")
            if not isinstance(transcription, str) or row.get("transcription_sha256") != _sha256(
                transcription.encode("utf-8")
            ):
                raise M67TranscriptionError("M67 output transcription digest mismatch")
            for field in ("reviewer_a", "reviewer_b", "adjudicator"):
                if not isinstance(row.get(field), dict) or not isinstance(row[field].get("audit"), dict):
                    raise M67TranscriptionError("M67 output is missing a model invocation audit")
            if (
                row.get("schema_version") != SCHEMA_VERSION
                or row.get("transcription_status") != "ai_adjudicated_candidate"
                or row.get("source_status") != "unverified_transcription"
                or row.get("transcription_rights_status") != "not_yet_reviewed"
                or row.get("m1_ingested") is not False
                or row.get("m2_spans_verified") is not False
                or row.get("gold_admitted") is not False
                or row.get("training_eligible") is not False
            ):
                raise M67TranscriptionError(
                    "M67 output improperly claims source verification, rights clearance, or downstream admission"
                )
            completed[task_id] = row
    return completed


def _validate_m67_output_journal_bindings(
    completed: dict[str, dict[str, Any]],
    journal: M67InvocationJournal,
) -> None:
    role_fields = {
        "reviewer_a": "reviewer_a",
        "reviewer_b": "reviewer_b",
        "adjudicator": "adjudicator",
    }
    for task_id, output in completed.items():
        for role, output_field in role_fields.items():
            checkpoint = journal.records.get((task_id, role))
            audit = output[output_field]["audit"]
            if checkpoint is None:
                raise M67TranscriptionError("completed M67 output has no matching invocation checkpoint")
            for field in ("provider", "model_id", "invocation_id", "prompt_sha256", "input_sha256"):
                if audit.get(field) != checkpoint.get(field):
                    raise M67TranscriptionError("completed M67 output does not match its invocation checkpoint")
            if (
                output[output_field].get("result") != checkpoint.get("result")
                or output[output_field]["audit"].get("output_sha256") != _sha256(
                    _canonical_json(checkpoint.get("result"))
                )
            ):
                raise M67TranscriptionError("completed M67 model output differs from its durable invocation checkpoint")
        adjudicator_result = output["adjudicator"].get("result")
        if (
            not isinstance(adjudicator_result, dict)
            or output.get("transcription_utf8") != adjudicator_result.get("transcription")
        ):
            raise M67TranscriptionError(
                "completed M67 candidate text differs from the adjudicator's checkpointed transcription"
            )


def main(argv: list[str] | None = None) -> int:
    from prototype.m19_ai_review_executor import OpenAICompatibleChatProvider

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--cost-authorized", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    if not args.cost_authorized:
        raise SystemExit("Explicit --cost-authorized is required; no provider calls were made")
    if isinstance(args.limit, bool) or not 1 <= args.limit <= 4:
        raise SystemExit("--limit must be between 1 and 4")
    if len(args.task_id) > args.limit or len(set(args.task_id)) != len(args.task_id):
        raise SystemExit("task IDs must be unique and within the requested limit")

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("schema_version") != "m67-page-transcription-task-manifest-v1":
        raise M67TranscriptionError("unsupported M67 task manifest schema")
    tasks = manifest.get("tasks")
    if not isinstance(tasks, list):
        raise M67TranscriptionError("M67 task manifest requires a tasks array")
    task_by_id = {row.get("task_id"): row for row in tasks if isinstance(row, dict)}
    if len(task_by_id) != len(tasks) or not set(args.task_id).issubset(task_by_id):
        raise M67TranscriptionError("requested M67 task ID is not unique or not present in the manifest")
    manifest_sha256 = _sha256(manifest_bytes)
    output_by_task = _read_m67_output(args.output, task_by_id)
    if (args.output.exists() or args.journal.exists()) and not args.resume:
        raise FileExistsError("M67 output or invocation journal exists; pass --resume to continue")
    reviewer_a = OpenAICompatibleChatProvider.from_environment("REVIEWER_A")
    reviewer_b = OpenAICompatibleChatProvider.from_environment("REVIEWER_B")
    adjudicator = OpenAICompatibleChatProvider.from_environment("ADJUDICATOR")
    if (reviewer_a.provider, reviewer_a.model) == (reviewer_b.provider, reviewer_b.model):
        raise M67TranscriptionError("Reviewer A and Reviewer B must have distinct provider/model identities")

    journal = M67InvocationJournal(
        path=args.journal,
        manifest_sha256=manifest_sha256,
        task_rows=tasks,
        resume=args.resume,
    )
    _validate_m67_output_journal_bindings(output_by_task, journal)
    selected = [task_by_id[task_id] for task_id in args.task_id if task_id not in output_by_task]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as output:
        for task in selected:
            result = execute_m67_vision_transcription(
                task,
                image_root=args.image_root,
                reviewer_a=reviewer_a,
                reviewer_b=reviewer_b,
                adjudicator=adjudicator,
                invocation_journal=journal,
            )
            output.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            output.flush()
            os.fsync(output.fileno())
            output_by_task[task["task_id"]] = result

    print(json.dumps({
        "manifest_sha256": manifest_sha256,
        "requested_tasks": len(args.task_id),
        "already_completed": len(args.task_id) - len(selected),
        "completed_this_run": len(selected),
        "invocation_checkpoints": journal.checkpoint_count,
        "remaining_selected_tasks": sum(task_id not in output_by_task for task_id in args.task_id),
        "gold_admitted": 0,
        "training_eligible": 0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
