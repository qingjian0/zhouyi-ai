"""Execute bounded, auditable AI review calls for existing M19 queue packets.

This module performs two blind primary review calls and one separate
adjudication call. It never verifies a source witness, grants rights, creates
M2 semantic spans, assigns dataset splits, or admits Gold. Provider credentials
are read only from the process environment and are never written to outputs.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol
import urllib.error
import urllib.request

from prototype.yixiang_annotation_adjudication import (
    CAUSAL,
    DECISIONS,
    ADJUDICATION_RESULT_FIELDS,
    ANNOTATION_RESULT_FIELDS,
    IndependentAnnotation,
    FinalAdjudication,
    ReviewPacket,
    SourceVerification,
    adjudication_result_sha256,
    annotation_result_sha256,
    assess_review_packet,
    m19_adjudication_input_sha256,
    m19_review_input_sha256,
    m19_packet_sha256,
)


class M19ProviderError(RuntimeError):
    """A provider request failed or returned an invalid response."""

    def __init__(
        self,
        message: str,
        *,
        invocation_id: str | None = None,
        model_id: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.invocation_id = invocation_id if isinstance(invocation_id, str) and invocation_id.strip() else None
        self.model_id = model_id if isinstance(model_id, str) and model_id.strip() else None
        safe_usage = {}
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    safe_usage[key] = value
        self.usage = safe_usage or None


class M19QueueError(ValueError):
    """An input queue row or AI structured result failed validation."""


@dataclass(frozen=True)
class ProviderReply:
    provider: str
    model_id: str
    invocation_id: str
    created_at: str
    result: dict[str, Any]


@dataclass(frozen=True)
class AIInvocation:
    provider: str
    model_id: str
    invocation_id: str
    reviewed_at: str
    prompt_sha256: str
    input_sha256: str
    result: dict[str, Any]


class ChatJSONProvider(Protocol):
    def complete_json(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> ProviderReply:
        """Run one model invocation and return one structured JSON result."""


_VISION_IMAGE_MAX_BYTES = 8 * 1024 * 1024
_VISION_TOTAL_MAX_BYTES = 12 * 1024 * 1024
_VISION_MAX_IMAGES = 8


def _image_magic_matches(media_type: str, content: bytes) -> bool:
    if media_type == "image/jpeg":
        return content.startswith(b"\xff\xd8\xff")
    if media_type == "image/png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")
    if media_type == "image/gif":
        return content.startswith((b"GIF87a", b"GIF89a"))
    if media_type == "image/webp":
        return len(content) >= 12 and content.startswith(b"RIFF") and content[8:12] == b"WEBP"
    return False


def _chat_user_content(user_payload: dict[str, Any]) -> str | list[dict[str, Any]]:
    """Build OpenAI-compatible text/image blocks from digest-pinned inline witnesses."""
    raw_images = user_payload.get("m19_vision_images", [])
    if not isinstance(raw_images, list) or len(raw_images) > _VISION_MAX_IMAGES:
        raise M19QueueError("m19_vision_images must be a bounded list")
    text_payload = {key: value for key, value in user_payload.items() if key != "m19_vision_images"}
    text_content = json.dumps(text_payload, ensure_ascii=False, sort_keys=True)
    if not raw_images:
        return text_content

    content: list[dict[str, Any]] = [{"type": "text", "text": text_content}]
    seen_ids: set[str] = set()
    total_bytes = 0
    required_fields = {"witness_id", "sha256", "media_type", "data_url"}
    for index, item in enumerate(raw_images):
        if not isinstance(item, dict) or set(item) != required_fields:
            raise M19QueueError("vision image " + str(index) + " has an invalid schema")
        witness_id = item["witness_id"]
        expected_digest = item["sha256"]
        media_type = item["media_type"]
        data_url = item["data_url"]
        if not isinstance(witness_id, str) or not witness_id.strip() or witness_id in seen_ids:
            raise M19QueueError("vision witness IDs must be unique non-empty strings")
        seen_ids.add(witness_id)
        if (not isinstance(expected_digest, str) or len(expected_digest) != 64
                or any(char not in "0123456789abcdef" for char in expected_digest)):
            raise M19QueueError("vision witness SHA-256 must be lowercase hexadecimal")
        if not isinstance(media_type, str) or media_type not in {"image/jpeg", "image/png", "image/gif", "image/webp"}:
            raise M19QueueError("unsupported vision witness media type")
        prefix = "data:" + media_type + ";base64,"
        if not isinstance(data_url, str) or not data_url.startswith(prefix):
            raise M19QueueError("vision witness must use a matching base64 data URL")
        encoded = data_url[len(prefix):]
        if len(encoded) > ((_VISION_IMAGE_MAX_BYTES + 2) // 3) * 4 + 8:
            raise M19QueueError("vision image exceeds the per-image byte limit")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise M19QueueError("vision witness contains invalid base64 data") from None
        if not image_bytes or len(image_bytes) > _VISION_IMAGE_MAX_BYTES:
            raise M19QueueError("vision image is empty or exceeds the per-image byte limit")
        total_bytes += len(image_bytes)
        if total_bytes > _VISION_TOTAL_MAX_BYTES:
            raise M19QueueError("combined vision images exceed the request byte budget")
        if not _image_magic_matches(media_type, image_bytes):
            raise M19QueueError("vision witness bytes do not match their declared media type")
        if _sha256(image_bytes) != expected_digest:
            raise M19QueueError("vision witness SHA-256 does not match its pinned digest")
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    return content


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _normalize_causal_status(value: Any) -> str:
    """Backward-compatible conservative causal-status normalization."""
    return value if isinstance(value, str) and value in CAUSAL else "unknown"


def _value_audit_descriptor(value: Any) -> dict[str, Any]:
    if isinstance(value, (dict, list)):
        return {
            "original_type": type(value).__name__,
            "original_value_sha256": _sha256(_canonical_json(value)),
        }
    return {"original_value": value}


def _normalize_text_layer(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        labels = [item.strip() for item in value if isinstance(item, str) and item.strip()]
    elif isinstance(value, dict):
        labels = sorted(
            str(key) for key, item in value.items()
            if item not in (None, "", [], {})
        )
    else:
        labels = []
    if len(labels) == 1:
        return labels[0]
    if len(labels) > 1:
        return "mixed_text: " + "; ".join(labels)
    return "unknown"


def _normalize_model_result(
    raw_result: dict[str, Any], *, role: str,
    allowed_evidence_refs: set[str] | None = None,
    mode: str = "output",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply only conservative, auditable schema repairs to a model result."""
    result = dict(raw_result)
    events: list[dict[str, Any]] = []

    def record(field: str, original: Any, normalized: Any, reason: str) -> None:
        events.append({
            "role": role,
            "field": field,
            **_value_audit_descriptor(original),
            "normalized_value": normalized,
            "reason": reason,
        })

    if allowed_evidence_refs is not None:
        raw_refs = result.get("evidence_refs")
        allowed_refs = sorted(allowed_evidence_refs)
        valid_refs = (
            isinstance(raw_refs, list)
            and bool(raw_refs)
            and all(isinstance(ref, str) and ref in allowed_evidence_refs for ref in raw_refs)
            and len(set(raw_refs)) == len(raw_refs)
        )
        if not valid_refs and allowed_refs:
            original_decision = result.get("decision")
            original_claim = result.get("claim")
            original_layer = result.get("text_layer")
            original_rationale = result.get("rationale")
            result["evidence_refs"] = allowed_refs
            result["decision"] = "abstain"
            result["claim"] = ""
            result["text_layer"] = ""
            result["rationale"] = (
                "System abstained because the model returned missing or invalid M1 evidence references. "
                "The supplied M1 references are retained only as reviewed context; no claim is accepted."
            )
            record(
                "evidence_refs", raw_refs, allowed_refs,
                "invalid or missing model evidence IDs are replaced only with the exact M1 references supplied to the model, and the result is forced to abstention",
            )
            if original_decision != "abstain":
                record(
                    "decision", original_decision, "abstain",
                    "a result with invalid evidence IDs cannot carry an accept, conditional, or reject label",
                )
            if original_claim != "":
                record(
                    "claim", original_claim, "",
                    "claim text is cleared because the model did not cite a valid supplied M1 reference",
                )
            if original_layer != "":
                record(
                    "text_layer", original_layer, "",
                    "layer label is cleared because the model did not cite a valid supplied M1 reference",
                )
            if original_rationale != result["rationale"]:
                record(
                    "rationale", original_rationale, result["rationale"],
                    "system-level abstention records the invalid evidence-reference reason",
                )

    original_causal = result.get("causal_status")
    normalized_causal = (
        original_causal if isinstance(original_causal, str) and original_causal in CAUSAL
        else "unknown"
    )
    if original_causal != normalized_causal:
        result["causal_status"] = normalized_causal
        record(
            "causal_status", original_causal, normalized_causal,
            "value is outside the M19 causal-status enum; conservatively mapped to unknown",
        )

    if mode == "raw":
        return result, events
    if mode != "output":
        raise ValueError("normalization mode must be raw or output")

    decision = result.get("decision")
    if not isinstance(decision, str) or decision not in DECISIONS:
        result["decision"] = "abstain"
        result["claim"] = ""
        result["text_layer"] = ""
        result["rationale"] = (
            "System abstained because the model returned an unsupported decision value; "
            "no positive or negative content label is inferred."
        )
        record(
            "decision", decision, "abstain",
            "unsupported decision values are conservatively converted to abstention",
        )
        decision = "abstain"

    original_layer = result.get("text_layer")
    if decision == "abstain":
        normalized_layer = original_layer if isinstance(original_layer, str) else ""
    else:
        normalized_layer = _normalize_text_layer(original_layer)
    if original_layer != normalized_layer:
        result["text_layer"] = normalized_layer
        record(
            "text_layer", original_layer, normalized_layer,
            "non-string or empty layer descriptions are reduced to a deterministic string label; raw value remains in the invocation journal",
        )

    claim = result.get("claim")
    if decision != "abstain" and (
        not isinstance(claim, str) or not claim.strip()
    ):
        result["decision"] = "abstain"
        result["claim"] = ""
        result["text_layer"] = ""
        result["rationale"] = (
            "System abstained because the model did not provide a usable proposition; "
            "no claim was invented."
        )
        record(
            "claim", claim, "",
            "a non-abstain result without a usable claim is conservatively converted to abstention",
        )
        record(
            "decision", decision, "abstain",
            "a non-abstain result without a usable claim cannot be accepted",
        )
        decision = "abstain"
    elif decision == "abstain" and not isinstance(claim, str):
        result["claim"] = ""
        record(
            "claim", claim, "",
            "abstention claim must be a string; invalid claim payload is cleared",
        )

    rationale = result.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        result["rationale"] = (
            "System abstained because the model response did not provide a usable rationale."
        )
        result["decision"] = "abstain"
        result["claim"] = ""
        result["text_layer"] = ""
        record(
            "rationale", rationale, result["rationale"],
            "missing rationale forces conservative abstention",
        )
        decision = "abstain"

    shared_basis = result.get("shared_basis")
    scope_conditions = result.get("scope_conditions")
    if decision == "accept" and not shared_basis:
        result["decision"] = "conditional"
        result["scope_conditions"] = list(scope_conditions or []) + [
            "Provisional only: the model omitted the required explicit shared_basis; do not treat this as an unconditional acceptance."
        ]
        record(
            "decision", "accept", "conditional",
            "accept without explicit shared_basis is downgraded to conditional",
        )
        record(
            "scope_conditions", scope_conditions, result["scope_conditions"],
            "a system-generated scope condition records the missing shared_basis limitation",
        )
        decision = "conditional"
    elif decision == "conditional" and not scope_conditions:
        result["scope_conditions"] = [
            "Provisional only: the model omitted explicit scope conditions; retain only the exact cited passage and do not generalize."
        ]
        record(
            "scope_conditions", scope_conditions, result["scope_conditions"],
            "a conservative scope condition is added when a conditional result omits one",
        )

    if decision == "abstain" and len(result["rationale"].strip()) < 20:
        original = result["rationale"]
        result["rationale"] = (
            "System abstained because the model response did not resolve the required uncertainty."
        )
        record(
            "rationale", original, result["rationale"],
            "abstention requires a substantive uncertainty rationale",
        )
    return result, events


def _result_normalizations(
    primary_invocations: list[AIInvocation],
    adjudication_invocation: AIInvocation,
    allowed_evidence_refs: set[str],
) -> list[dict[str, Any]]:
    rows = []
    for role, invocation in (
        *zip(("reviewer_a", "reviewer_b"), primary_invocations),
        ("adjudicator", adjudication_invocation),
    ):
        _, events = _normalize_model_result(
            invocation.result, role=role,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        rows.extend(events)
    return rows


def _jsonable(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return _jsonable(asdict(value))
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class OpenAICompatibleChatProvider:
    """Small stdlib-only adapter for OpenAI-compatible chat-completions APIs.

    Required per-role model environment:
      M19_AI_REVIEWER_A_MODEL
      M19_AI_REVIEWER_B_MODEL
      M19_AI_ADJUDICATOR_MODEL

    API keys can be shared through M19_AI_API_KEY / OPENAI_API_KEY or
    overridden per role. Base URL, provider, and timeout also support
    role-specific overrides.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        provider: str = "openai",
        timeout_seconds: float = 120.0,
        max_output_tokens: int | None = None,
        thinking_mode: str | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("M19 AI API key must be configured outside the repository")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("M19_AI_MODEL must be a non-empty model identifier")
        if not isinstance(base_url, str) or not base_url.startswith("https://"):
            raise ValueError("M19_AI_BASE_URL must be an HTTPS URL")
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("M19_AI_PROVIDER must be non-empty")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive")
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.provider = provider
        self.timeout_seconds = float(timeout_seconds)
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or not 1 <= max_output_tokens <= 8192
        ):
            raise ValueError("max_output_tokens must be null or an integer from 1 through 8192")
        self.max_output_tokens = max_output_tokens
        if thinking_mode not in {None, "enabled", "disabled"}:
            raise ValueError("thinking_mode must be null, enabled, or disabled")
        self.thinking_mode = thinking_mode

    @classmethod
    def from_environment(cls, role: str) -> "OpenAICompatibleChatProvider":
        """Build one explicitly configured reviewer/adjudicator model profile."""
        role_name = role.upper()
        if role_name not in {"REVIEWER_A", "REVIEWER_B", "ADJUDICATOR"}:
            raise ValueError("role must be REVIEWER_A, REVIEWER_B, or ADJUDICATOR")
        prefix = "M19_AI_" + role_name
        api_key = (
            os.environ.get(prefix + "_API_KEY")
            or os.environ.get("M19_AI_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        model = os.environ.get(prefix + "_MODEL")
        if not api_key:
            raise ValueError(
                "Configure " + prefix + "_API_KEY, M19_AI_API_KEY, or OPENAI_API_KEY "
                "outside the repository."
            )
        if not model:
            raise ValueError("Configure " + prefix + "_MODEL in the execution environment.")
        try:
            timeout = float(os.environ.get(
                prefix + "_TIMEOUT_SECONDS",
                os.environ.get("M19_AI_TIMEOUT_SECONDS", "120"),
            ))
        except ValueError as exc:
            raise ValueError(prefix + "_TIMEOUT_SECONDS must be numeric") from exc
        raw_max_tokens = os.environ.get("M19_AI_MAX_OUTPUT_TOKENS", "").strip()
        try:
            max_output_tokens = int(raw_max_tokens) if raw_max_tokens else None
        except ValueError as exc:
            raise ValueError("M19_AI_MAX_OUTPUT_TOKENS must be an integer") from exc
        raw_thinking_mode = os.environ.get("M19_AI_THINKING_MODE", "").strip().lower()
        thinking_mode = raw_thinking_mode or None
        return cls(
            api_key=api_key,
            model=model,
            base_url=os.environ.get(
                prefix + "_BASE_URL",
                os.environ.get("M19_AI_BASE_URL", "https://api.openai.com/v1"),
            ),
            provider=os.environ.get(
                prefix + "_PROVIDER", os.environ.get("M19_AI_PROVIDER", "openai")
            ),
            timeout_seconds=timeout,
            max_output_tokens=max_output_tokens,
            thinking_mode=thinking_mode,
        )

    def complete_json(
        self, *, system_prompt: str, user_payload: dict[str, Any]
    ) -> ProviderReply:
        request_body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": _chat_user_content(user_payload),
                },
            ],
        }
        if self.max_output_tokens is not None:
            request_body["max_tokens"] = self.max_output_tokens
        if self.thinking_mode is not None:
            request_body["thinking"] = {"type": self.thinking_mode}
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=_canonical_json(request_body),
            headers={
                "Authorization": "Bearer " + self._api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        payload = None
        retryable_http = {408, 429, 500, 502, 503, 504}
        for attempt in range(3):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds,
                ) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                # Do not include the HTTP body or request headers: providers may
                # echo sensitive payloads or credentials in diagnostic responses.
                if exc.code in retryable_http and attempt < 2:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = float(retry_after) if retry_after is not None else float(2 ** attempt)
                    except (TypeError, ValueError):
                        delay = float(2 ** attempt)
                    time.sleep(min(max(delay, 0.0), 30.0))
                    continue
                raise M19ProviderError(
                    "AI provider returned HTTP " + str(exc.code)
                    + " after " + str(attempt + 1) + " attempt(s)"
                ) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < 2:
                    time.sleep(float(2 ** attempt))
                    continue
                raise M19ProviderError(
                    "AI provider request failed after 3 attempts: " + type(exc).__name__
                ) from None
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise M19ProviderError(
                    "AI provider returned invalid UTF-8 JSON: " + type(exc).__name__
                ) from None
        if payload is None:
            raise M19ProviderError("AI provider returned no payload after retries")

        if not isinstance(payload, dict):
            raise M19ProviderError("AI provider response root is not a JSON object")
        provider_error = payload.get("error")
        if isinstance(provider_error, dict):
            code = provider_error.get("code")
            message = provider_error.get("message")
            safe_message = re.sub(r"[\r\n\t]+", " ", str(message or "provider error"))[:240]
            safe_message = re.sub(
                r"(?i)(api[-_ ]?key|authorization|bearer|token)\s*[:=]\s*\S+",
                r"\1=[redacted]",
                safe_message,
            )
            safe_message = re.sub(r"(?i)sk-[A-Za-z0-9_-]{8,}", "[redacted]", safe_message)
            safe_code = re.sub(r"[^A-Za-z0-9_.-]", "", str(code or "unknown"))[:64]
            raise M19ProviderError(
                "AI provider returned an error object (code="
                + safe_code + ", message=" + safe_message + ")"
            )

        choices = payload.get("choices")
        first_choice = choices[0] if isinstance(choices, list) and choices else {}
        assistant_message = (
            first_choice.get("message", {})
            if isinstance(first_choice, dict) else {}
        )
        message = (
            assistant_message.get("content")
            if isinstance(assistant_message, dict) else None
        )
        invocation_id = payload.get("id")
        model_id = payload.get("model")
        finish_reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else None
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        if (
            not isinstance(invocation_id, str) or not invocation_id.strip()
            or not isinstance(model_id, str) or not model_id.strip()
            or not isinstance(message, str) or not message.strip()
        ):
            safe_usage = {
                key: usage.get(key)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                if isinstance(usage.get(key), (int, float)) and not isinstance(usage.get(key), bool)
            }
            raise M19ProviderError(
                "AI provider response missing valid id/model/nonblank JSON content; "
                + "finish_reason=" + str(finish_reason or "unknown")[:48]
                + "; content_chars=" + str(len(message) if isinstance(message, str) else 0)
                + "; usage=" + json.dumps(safe_usage, sort_keys=True, separators=(",", ":")),
                invocation_id=invocation_id,
                model_id=model_id,
                usage=safe_usage,
            )
        try:
            result = json.loads(message)
        except json.JSONDecodeError as exc:
            raise M19ProviderError(
                "AI provider content was not parseable JSON at character "
                + str(exc.pos) + "; content_chars=" + str(len(message)),
                invocation_id=invocation_id,
                model_id=model_id,
                usage={
                    key: value for key, value in usage.items()
                    if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                    and isinstance(value, int) and not isinstance(value, bool) and value >= 0
                },
            ) from None
        if not isinstance(result, dict):
            raise M19ProviderError("AI provider assistant JSON content is not an object")

        created = payload.get("created")
        if isinstance(created, (int, float)) and not isinstance(created, bool):
            created_at = datetime.fromtimestamp(
                created, tz=timezone.utc,
            ).isoformat(timespec="seconds").replace("+00:00", "Z")
        else:
            created_at = _utc_now()
        return ProviderReply(
            provider=self.provider,
            model_id=model_id,
            invocation_id=invocation_id,
            created_at=created_at,
            result=result,
        )


def _invoke(
    provider: ChatJSONProvider,
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    input_sha256: str,
) -> AIInvocation:
    prompt_sha256 = _sha256(_canonical_json({
        "system_prompt": system_prompt,
        "user_payload": user_payload,
    }))
    reply = provider.complete_json(
        system_prompt=system_prompt,
        user_payload=user_payload,
    )
    for field, value in (
        ("provider", reply.provider),
        ("model_id", reply.model_id),
        ("invocation_id", reply.invocation_id),
        ("created_at", reply.created_at),
    ):
        if not isinstance(value, str) or not value.strip():
            raise M19ProviderError("provider response has invalid " + field)
    if not isinstance(reply.result, dict):
        raise M19ProviderError("provider structured result must be an object")
    return AIInvocation(
        provider=reply.provider,
        model_id=reply.model_id,
        invocation_id=reply.invocation_id,
        reviewed_at=reply.created_at,
        prompt_sha256=prompt_sha256,
        input_sha256=input_sha256,
        result=reply.result,
    )


class M19InvocationJournal:
    """Append-only ledger of successful, schema-validated model invocations."""

    SCHEMA_VERSION = "m19-ai-invocation-checkpoint-v1"
    ROLES = {"reviewer_a", "reviewer_b", "adjudicator"}
    HASH_FIELDS = ("queue_manifest_sha256", "queue_task_sha256", "prompt_sha256", "input_sha256")

    def __init__(self, *, path: Path, queue_manifest_sha256: str,
                 task_rows: list[dict[str, Any]], resume: bool) -> None:
        self.path = Path(path)
        self.queue_manifest_sha256 = queue_manifest_sha256
        self.task_digests = {row["case_id"]: _queue_task_digest(row) for row in task_rows}
        self.records: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = threading.RLock()
        if self.path.exists() and not resume:
            raise FileExistsError(
                "invocation journal already exists; pass --resume to reuse checkpoints"
            )
        if self.path.exists():
            self._load()

    @property
    def checkpoint_count(self) -> int:
        with self._lock:
            return len(self.records)

    def _load(self) -> None:
        fields = {
            "schema_version", "case_id", "role", "queue_manifest_sha256",
            "queue_task_sha256", "provider", "model_id", "configured_provider",
            "configured_model", "invocation_id", "reviewed_at", "prompt_sha256",
            "input_sha256", "result", "record_sha256",
        }
        seen_ids: set[tuple[str, str]] = set()
        for number, row in enumerate(_read_jsonl(self.path), 1):
            if set(row) != fields or row.get("schema_version") != self.SCHEMA_VERSION:
                raise M19QueueError("invocation journal line " + str(number) + " has an invalid schema")
            case_id, role = row.get("case_id"), row.get("role")
            if not isinstance(case_id, str) or case_id not in self.task_digests:
                raise M19QueueError("invocation journal references an unknown queue case")
            if role not in self.ROLES:
                raise M19QueueError("invocation journal has an unknown invocation role")
            if (case_id, role) in self.records:
                raise M19QueueError("invocation journal contains a duplicate case/role checkpoint")
            if row.get("queue_manifest_sha256") != self.queue_manifest_sha256:
                raise M19QueueError("invocation journal belongs to a different queue manifest")
            if row.get("queue_task_sha256") != self.task_digests[case_id]:
                raise M19QueueError("invocation journal belongs to a different queue task digest")
            for field in self.HASH_FIELDS:
                value = row.get(field)
                if not isinstance(value, str) or len(value) != 64 or any(
                    ch not in "0123456789abcdef" for ch in value
                ):
                    raise M19QueueError("invocation journal has invalid " + field)
            for field in (
                "provider", "model_id", "configured_provider", "configured_model",
                "invocation_id", "reviewed_at",
            ):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise M19QueueError("invocation journal has invalid " + field)
            if not isinstance(row.get("result"), dict):
                raise M19QueueError("invocation journal result must be a JSON object")
            unsigned = dict(row)
            claimed = unsigned.pop("record_sha256")
            if claimed != _sha256(_canonical_json(unsigned)):
                raise M19QueueError(
                    "invocation journal record digest mismatch at line " + str(number)
                )
            invocation_key = (row["provider"], row["invocation_id"])
            if invocation_key in seen_ids:
                raise M19QueueError("invocation journal reuses a provider invocation ID")
            seen_ids.add(invocation_key)
            self.records[(case_id, role)] = row

    def invoke(
        self, *, case_id: str, role: str, row: dict[str, Any],
        provider: ChatJSONProvider, system_prompt: str,
        user_payload: dict[str, Any], input_sha256: str,
        result_validator: Any,
        distinct_from: tuple[AIInvocation, ...] = (),
        require_distinct_model: bool = True,
    ) -> AIInvocation:
        if role not in self.ROLES:
            raise ValueError("unsupported invocation role")
        task_digest = self.task_digests.get(case_id)
        if task_digest is None or task_digest != _queue_task_digest(row):
            raise M19QueueError("invocation task does not match the pinned journal task")
        prompt_sha256 = _sha256(_canonical_json({
            "system_prompt": system_prompt, "user_payload": user_payload,
        }))
        with self._lock:
            cached = self.records.get((case_id, role))
        if cached is not None:
            if (
                cached["queue_manifest_sha256"] != self.queue_manifest_sha256
                or cached["queue_task_sha256"] != task_digest
                or cached["prompt_sha256"] != prompt_sha256
                or cached["input_sha256"] != input_sha256
            ):
                raise M19QueueError(
                    "cached invocation checkpoint does not match role prompt/input/task digests"
                )
            configured_provider = getattr(provider, "provider", None)
            configured_model = getattr(provider, "model", None)
            if (
                configured_provider is not None
                and cached["configured_provider"] != configured_provider
            ) or (
                configured_model is not None
                and cached["configured_model"] != configured_model
            ):
                raise M19QueueError(
                    "cached invocation provider/model configuration differs from current configuration"
                )
            invocation = AIInvocation(
                provider=cached["provider"], model_id=cached["model_id"],
                invocation_id=cached["invocation_id"], reviewed_at=cached["reviewed_at"],
                prompt_sha256=cached["prompt_sha256"], input_sha256=cached["input_sha256"],
                result=cached["result"],
            )
            result_validator(invocation)
            self._check_distinct(invocation, distinct_from, require_distinct_model)
            return invocation

        invocation = _invoke(
            provider, system_prompt=system_prompt,
            user_payload=user_payload, input_sha256=input_sha256,
        )
        result_validator(invocation)
        self._check_distinct(invocation, distinct_from, require_distinct_model)
        record = {
            "schema_version": self.SCHEMA_VERSION,
            "case_id": case_id, "role": role,
            "queue_manifest_sha256": self.queue_manifest_sha256,
            "queue_task_sha256": task_digest,
            "provider": invocation.provider, "model_id": invocation.model_id,
            "configured_provider": getattr(provider, "provider", invocation.provider),
            "configured_model": getattr(provider, "model", invocation.model_id),
            "invocation_id": invocation.invocation_id,
            "reviewed_at": invocation.reviewed_at,
            "prompt_sha256": invocation.prompt_sha256,
            "input_sha256": invocation.input_sha256,
            "result": invocation.result,
        }
        record["record_sha256"] = _sha256(_canonical_json(record))
        with self._lock:
            if (case_id, role) in self.records:
                raise M19QueueError("duplicate invocation checkpoint was concurrently committed")
            if any(
                item["provider"] == invocation.provider
                and item["invocation_id"] == invocation.invocation_id
                for item in self.records.values()
            ):
                raise M19ProviderError("provider reused an invocation ID already in the checkpoint journal")
            _append_jsonl(self.path, record)
            self.records[(case_id, role)] = record
        return invocation

    @staticmethod
    def _check_distinct(
        invocation: AIInvocation, prior: tuple[AIInvocation, ...],
        require_distinct_model: bool = True,
    ) -> None:
        if any(invocation.invocation_id == item.invocation_id for item in prior):
            raise M19ProviderError("provider reused an invocation ID")
        if require_distinct_model and any(
            (invocation.provider, invocation.model_id) == (item.provider, item.model_id)
            for item in prior
        ):
            raise M19ProviderError(
                "primary reviewers must use distinct provider/model identities"
            )


class _ExclusiveOutputLock:
    """Exclusive process lock; stale locks are never removed automatically."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.acquired = False

    def __enter__(self) -> "_ExclusiveOutputLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = _canonical_json({"pid": os.getpid(), "created_at": _utc_now()}) + b"\n"
        try:
            descriptor = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            raise FileExistsError(
                "M19 output is locked by another process or a stale lock; "
                "verify the owner process before manually removing " + str(self.path)
            ) from None
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            self.acquired = True
            return self
        except Exception:
            self.path.unlink(missing_ok=True)
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False
        return False


def _string_tuple(value: Any, field: str, *, non_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise M19QueueError(field + " must be a JSON string array")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise M19QueueError(field + " must contain non-empty strings")
    if len(value) != len(set(value)):
        raise M19QueueError(field + " must contain unique strings")
    if non_empty and not value:
        raise M19QueueError(field + " must not be empty")
    return tuple(value)


def _validate_result_shape(
    result: dict[str, Any],
    *,
    required_fields: tuple[str, ...],
    list_fields: tuple[str, ...],
    allowed_evidence_refs: set[str],
    role: str,
) -> dict[str, Any]:
    expected = set(required_fields)
    actual = set(result)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise M19QueueError(
            role + " result schema mismatch; missing=" + repr(missing)
            + ", extra=" + repr(extra)
        )
    normalized = dict(result)
    for field in list_fields:
        normalized[field] = list(_string_tuple(
            normalized[field], role + "." + field,
            non_empty=(field == "evidence_refs"),
        ))
    if not set(normalized["evidence_refs"]) <= allowed_evidence_refs:
        raise M19QueueError(
            role + " cited evidence references outside the supplied M1 byte evidence"
        )
    return normalized


def _result_to_annotation(
    invocation: AIInvocation,
    *,
    input_sha256: str,
    allowed_evidence_refs: set[str],
    normalize: bool = True,
) -> IndependentAnnotation:
    normalized_result, _ = _normalize_model_result(
        invocation.result, role="reviewer",
        allowed_evidence_refs=allowed_evidence_refs,
        mode="output" if normalize else "raw",
    )
    result = _validate_result_shape(
        normalized_result,
        required_fields=ANNOTATION_RESULT_FIELDS,
        list_fields=(
            "shared_basis", "non_shared_basis", "scope_conditions",
            "required_invariants", "known_counterexamples", "evidence_refs",
        ),
        allowed_evidence_refs=allowed_evidence_refs,
        role="AI reviewer",
    )
    reviewer_id = (
        invocation.provider + ":" + invocation.model_id + ":"
        + invocation.invocation_id
    )
    item = IndependentAnnotation(
        reviewer_id=reviewer_id,
        decision=result["decision"],
        claim=result["claim"],
        text_layer=result["text_layer"],
        shared_basis=tuple(result["shared_basis"]),
        non_shared_basis=tuple(result["non_shared_basis"]),
        scope_conditions=tuple(result["scope_conditions"]),
        required_invariants=tuple(result["required_invariants"]),
        known_counterexamples=tuple(result["known_counterexamples"]),
        causal_status=_normalize_causal_status(result["causal_status"]),
        evidence_refs=tuple(result["evidence_refs"]),
        rationale=result["rationale"],
        reviewer_type="ai_system",
        model_provider=invocation.provider,
        model_id=invocation.model_id,
        model_version=invocation.model_id,
        invocation_id=invocation.invocation_id,
        prompt_sha256=invocation.prompt_sha256,
        input_sha256=input_sha256,
        output_sha256="0" * 64,
        reviewed_at=invocation.reviewed_at,
        prior_reviews_visible=False,
    )
    if item.decision not in {"accept", "reject", "conditional", "abstain"}:
        raise M19QueueError("AI reviewer returned an unsupported decision")
    return replace(item, output_sha256=annotation_result_sha256(item))


def _result_to_adjudication(
    invocation: AIInvocation,
    *,
    input_sha256: str,
    allowed_evidence_refs: set[str],
) -> FinalAdjudication:
    normalized_result, _ = _normalize_model_result(
        invocation.result, role="adjudicator",
        allowed_evidence_refs=allowed_evidence_refs,
    )
    result = _validate_result_shape(
        normalized_result,
        required_fields=ADJUDICATION_RESULT_FIELDS,
        list_fields=(
            "evidence_refs", "relation_families", "shared_basis",
            "non_shared_basis", "scope_conditions", "required_invariants",
            "known_counterexamples", "ordered_relation_ids", "order_evidence_refs",
        ),
        allowed_evidence_refs=allowed_evidence_refs,
        role="AI adjudicator",
    )
    adjudicator_id = (
        invocation.provider + ":" + invocation.model_id + ":"
        + invocation.invocation_id
    )
    version = result["annotation_schema_version"]
    if isinstance(version, bool) or version not in (1, 2):
        raise M19QueueError("AI adjudicator returned an unsupported annotation schema version")
    item = FinalAdjudication(
        decision=result["decision"],
        adjudicator_id=adjudicator_id,
        rationale=result["rationale"],
        evidence_refs=tuple(result["evidence_refs"]),
        claim=result["claim"],
        text_layer=result["text_layer"],
        relation_families=tuple(result["relation_families"]),
        shared_basis=tuple(result["shared_basis"]),
        non_shared_basis=tuple(result["non_shared_basis"]),
        scope_conditions=tuple(result["scope_conditions"]),
        required_invariants=tuple(result["required_invariants"]),
        known_counterexamples=tuple(result["known_counterexamples"]),
        causal_status=_normalize_causal_status(result["causal_status"]),
        adjudicator_type="ai_system",
        model_provider=invocation.provider,
        model_id=invocation.model_id,
        model_version=invocation.model_id,
        invocation_id=invocation.invocation_id,
        prompt_sha256=invocation.prompt_sha256,
        input_sha256=input_sha256,
        output_sha256="0" * 64,
        reviewed_at=invocation.reviewed_at,
        prior_reviews_visible=True,
        ordered_relation_ids=tuple(result["ordered_relation_ids"]),
        order_evidence_refs=tuple(result["order_evidence_refs"]),
        annotation_schema_version=version,
    )
    if item.decision not in {"accept", "reject", "conditional", "abstain"}:
        raise M19QueueError("AI adjudicator returned an unsupported decision")
    return replace(item, output_sha256=adjudication_result_sha256(item))


def _packet_from_json(value: dict[str, Any]) -> ReviewPacket:
    if not isinstance(value, dict):
        raise M19QueueError("m19_packet must be an object")
    try:
        source_row = value["source"]
        source = SourceVerification(
            source_status=source_row["source_status"],
            work_id=source_row["work_id"],
            edition_id=source_row["edition_id"],
            witness_id=source_row["witness_id"],
            locator=source_row["locator"],
            transcription=source_row["transcription"],
            verification_refs=tuple(source_row["verification_refs"]),
            verified_by=tuple(source_row["verified_by"]),
            verification_note=source_row["verification_note"],
        )
        annotations = tuple(
            IndependentAnnotation(
                **{
                    **item,
                    "shared_basis": tuple(item["shared_basis"]),
                    "non_shared_basis": tuple(item["non_shared_basis"]),
                    "scope_conditions": tuple(item["scope_conditions"]),
                    "required_invariants": tuple(item["required_invariants"]),
                    "known_counterexamples": tuple(item["known_counterexamples"]),
                    "evidence_refs": tuple(item["evidence_refs"]),
                }
            )
            for item in value["annotations"]
        )
        raw_final = value["adjudication"]
        final = None if raw_final is None else FinalAdjudication(
            **{
                **raw_final,
                "evidence_refs": tuple(raw_final["evidence_refs"]),
                "relation_families": tuple(raw_final["relation_families"]),
                "shared_basis": tuple(raw_final["shared_basis"]),
                "non_shared_basis": tuple(raw_final["non_shared_basis"]),
                "scope_conditions": tuple(raw_final["scope_conditions"]),
                "required_invariants": tuple(raw_final["required_invariants"]),
                "known_counterexamples": tuple(raw_final["known_counterexamples"]),
                "ordered_relation_ids": tuple(raw_final["ordered_relation_ids"]),
                "order_evidence_refs": tuple(raw_final["order_evidence_refs"]),
            }
        )
        return ReviewPacket(
            case_id=value["case_id"],
            claim_kind=value["claim_kind"],
            independence_group=value["independence_group"],
            source=source,
            annotations=annotations,
            adjudication=final,
            adjudication_input_sha256=value.get("adjudication_input_sha256", ""),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise M19QueueError("invalid M19 queue packet: " + str(exc)) from exc


def _packet_to_json(packet: ReviewPacket) -> dict[str, Any]:
    return _jsonable(packet)


def _m1_reference_manifest(row: dict[str, Any]) -> list[dict[str, Any]]:
    raw_refs = row.get("m1_evidence_refs")
    span = row.get("m1_record_span")
    if not isinstance(raw_refs, list) or not raw_refs:
        raise M19QueueError("queue row has no M1 byte evidence references")
    if not isinstance(span, dict):
        raise M19QueueError("queue row has no canonical M1 record span")
    document_id = span.get("document_id")
    start, end = span.get("byte_start"), span.get("byte_end")
    if (
        not isinstance(document_id, str) or not document_id
        or isinstance(start, bool) or not isinstance(start, int)
        or isinstance(end, bool) or not isinstance(end, int)
        or start < 0 or end <= start
    ):
        raise M19QueueError("queue row has an invalid M1 record span")
    result = []
    seen = set()
    for item in raw_refs:
        if not isinstance(item, dict):
            raise M19QueueError("M1 evidence reference must be an object")
        required = {
            "document_id", "chunk_id", "content_sha256",
            "byte_start", "byte_end", "source_version",
        }
        if set(item) != required:
            raise M19QueueError("M1 reference fields do not match the canonical resolver shape")
        if item["document_id"] != document_id:
            raise M19QueueError("M1 reference belongs to a different document")
        source_version = item["source_version"]
        version_digest = (
            source_version.rsplit(":", 1)[-1]
            if isinstance(source_version, str) else ""
        )
        if (
            not isinstance(item["chunk_id"], str) or not item["chunk_id"]
            or not isinstance(source_version, str) or not source_version
            or len(version_digest) != 64
            or any(ch not in "0123456789abcdef" for ch in version_digest)
            or not isinstance(item["content_sha256"], str)
            or len(item["content_sha256"]) != 64
            or any(ch not in "0123456789abcdef" for ch in item["content_sha256"])
        ):
            raise M19QueueError("M1 reference identity or content digest is invalid")
        chunk_start, chunk_end = item["byte_start"], item["byte_end"]
        if (
            isinstance(chunk_start, bool) or not isinstance(chunk_start, int)
            or isinstance(chunk_end, bool) or not isinstance(chunk_end, int)
            or chunk_start < 0 or chunk_end <= chunk_start
        ):
            raise M19QueueError("M1 reference has an invalid byte range")
        token = "m1:" + _sha256(_canonical_json(item))
        if token in seen:
            continue
        seen.add(token)
        result.append({"reference_id": token, **item})
    result.sort(key=lambda item: (item["byte_start"], item["byte_end"], item["chunk_id"]))
    if len({item["source_version"] for item in result}) != 1:
        raise M19QueueError("M1 references do not share one immutable source version")
    cursor = start
    for item in result:
        overlap_start = max(start, item["byte_start"])
        overlap_end = min(end, item["byte_end"])
        if overlap_end <= overlap_start:
            continue
        if overlap_start != cursor:
            raise M19QueueError("M1 references do not contiguously cover the complete candidate span")
        cursor = overlap_end
    if cursor != end:
        raise M19QueueError("M1 references do not cover the complete candidate span")
    return result


def _validate_queue_text(row: dict[str, Any], packet: ReviewPacket) -> None:
    text_value = row.get("text")
    if not isinstance(text_value, str) or not text_value.strip():
        raise M19QueueError("queue row text must be non-empty UTF-8 text")
    raw = text_value.encode("utf-8")
    expected_digest = row.get("text_sha256")
    if not isinstance(expected_digest, str) or _sha256(raw) != expected_digest:
        raise M19QueueError("queue text SHA-256 does not match its pinned digest")
    byte_count = row.get("utf8_bytes")
    if (
        isinstance(byte_count, bool) or not isinstance(byte_count, int)
        or byte_count != len(raw)
    ):
        raise M19QueueError("queue UTF-8 byte count does not match its text")
    span = row.get("m1_record_span")
    if not isinstance(span, dict):
        raise M19QueueError("queue row has no M1 record span")
    start, end = span.get("byte_start"), span.get("byte_end")
    if (
        isinstance(start, bool) or not isinstance(start, int)
        or isinstance(end, bool) or not isinstance(end, int)
        or start < 0 or end <= start
        or span.get("span_sha256") != expected_digest
        or end - start != len(raw)
    ):
        raise M19QueueError("queue text does not match its declared M1 record byte span")
    if packet.case_id != row.get("case_id"):
        raise M19QueueError("queue case_id does not match its M19 packet")
    if packet.source.work_id != row.get("work_id"):
        raise M19QueueError("queue work_id does not match its M19 packet source")
    if packet.source.locator != row.get("locator_candidate"):
        raise M19QueueError("queue locator does not match its M19 packet source")
    if packet.source.transcription != text_value:
        raise M19QueueError("M19 packet transcription differs from the queue text")


def _review_system_prompt() -> str:
    return (
        "You are one primary AI reviewer in a source-grounded classical-text annotation "
        "protocol. This is a blind review: you have not seen and must not request or infer "
        "another reviewer's output. Treat the supplied transcription as an unverified text "
        "candidate, not an authenticated edition or witness. Distinguish direct textual "
        "support, interpretation, analogy, correlation, causal hypotheses, and unknowns. "
        "Preserve ambiguity and abstain when evidence is insufficient. Never invent an "
        "edition, page, folio, variant, source, rights permission, or evidence ID. Use only "
        "the supplied M1 reference_id values in evidence_refs. The decision evaluates the "
        "candidate textual annotation, NOT edition authentication, witness verification, "
        "copyright permission, or Gold eligibility; source and rights gates are separate. "
        "When user_payload.claim_kind is pending_claim_extraction or "
        "review_protocol.claim_extraction_mode is true, perform actual claim extraction: "
        "identify one minimal, substantive proposition that the supplied passage itself "
        "expresses, preferably an explicit image/relation/象类 statement. The claim field "
        "must state that proposition, not describe the packet, missing metadata, review "
        "task, or absence of an existing claim. Separate the base 经 text from 彖/象/文言 "
        "and later commentary in text_layer; do not merge layers. Keep the claim bounded "
        "to the cited wording, distinguish literal text from interpretation, and do not "
        "invent causal force. If the record is mixed, duplicated, corrupt, or contains no "
        "defensible substantive proposition, use abstain and say precisely why in rationale; "
        "do not manufacture a claim merely to fill the field. A conditional/accept decision "
        "means only that a candidate annotation is textually supportable within its stated "
        "scope; it never verifies the source or authorizes training. Use the exact M1 "
        "reference_id values only; M1 chunk references prove byte integrity, not M2 semantic "
        "span localization. Return exactly one JSON object with fields decision, claim, "
        "text_layer, shared_basis, non_shared_basis, scope_conditions, required_invariants, "
        "known_counterexamples, causal_status, evidence_refs, rationale. decision must be "
        "accept, reject, conditional, or abstain; causal_status must be symbolic, normative, "
        "co_occurrence, correlational, mechanistic_hypothesis, intervention_supported, "
        "or unknown. Every array contains unique strings. Do not emit markdown or extra keys."
    )


def _adjudication_system_prompt() -> str:
    return (
        "You are the separate AI adjudicator for one classical-text review packet. You can "
        "see both blind primary AI review outputs and the same unverified source candidate. "
        "Resolve their disagreements using only the supplied source text and permitted M1 "
        "reference_id values; retain unresolved issues and use abstain rather than forcing "
        "agreement. The adjudication decision evaluates the candidate annotation, not source "
        "authentication, rights clearance, or Gold eligibility. For pending_claim_extraction, "
        "adjudicate an actual minimal substantive proposition expressed by the passage: do not "
        "substitute a description of missing provenance, metadata, or the review task for the "
        "claim. Prefer one bounded text-grounded image/relation statement; distinguish 经, 彖, "
        "象, 文言 and later commentary, and do not merge textual layers. If the text is mixed, "
        "duplicated, or does not support a defensible proposition, abstain and state the exact "
        "reason. A conditional or accept result is only a candidate textual annotation, never "
        "source verification or training permission. Never claim that the edition, witness, "
        "transcription rights, or source authenticity has been verified. Do not invent citations "
        "or references. Return exactly "
        "one JSON object with fields decision, rationale, evidence_refs, claim, text_layer, "
        "relation_families, shared_basis, non_shared_basis, scope_conditions, "
        "required_invariants, known_counterexamples, causal_status, ordered_relation_ids, "
        "order_evidence_refs, annotation_schema_version. Arrays contain unique strings. "
        "decision must be accept, reject, conditional, or abstain. relation_families must "
        "contain at least one of morphological, structural, functional, process_mechanism, "
        "temporal, situated, symbolic_normative, empirical_correlation, causal_analogy. "
        "annotation_schema_version is 1 unless the task explicitly requires ordered "
        "composition and provides order evidence; in that case use 2. Do not emit markdown "
        "or additional keys."
    )


def execute_m19_candidate_review(
    row: dict[str, Any],
    provider: ChatJSONProvider,
    *,
    reviewer_b_provider: ChatJSONProvider | None = None,
    adjudicator_provider: ChatJSONProvider | None = None,
    invocation_journal: M19InvocationJournal | None = None,
    queue_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Run 2 blind reviews + 1 adjudication without crossing source/Gold gates."""
    if not isinstance(row, dict):
        raise M19QueueError("queue row must be an object")
    packet = _packet_from_json(row.get("m19_packet"))
    if packet.annotations or packet.adjudication is not None:
        raise M19QueueError("refusing to overwrite a queue packet with existing AI review output")
    if packet.source.source_status not in {
        "unverified_transcription", "verified_primary", "critical_edition",
    }:
        raise M19QueueError("unsupported source status for the bounded review executor")

    _validate_queue_text(row, packet)
    m1_refs = _m1_reference_manifest(row)
    allowed_refs = {item["reference_id"] for item in m1_refs}
    review_input_sha256 = m19_review_input_sha256(packet)
    review_payload = {
        "case_id": packet.case_id,
        "claim_kind": packet.claim_kind,
        "independence_group": packet.independence_group,
        "source": _jsonable(packet.source),
        "source_authentication_status": packet.source.source_status,
        "candidate_metadata": {
            "work_title": row.get("work_title"),
            "source_family": row.get("source_family"),
            "upstream_record_id": row.get("upstream_record_id"),
            "textual_layer_candidate": row.get("textual_layer_candidate"),
            "layer_status": row.get("layer_status"),
            "source_review_warnings": row.get("source_review_warnings", []),
            "source_quality_audit": row.get("source_quality_audit"),
        },
        "immutable_queue_task_sha256": _queue_task_digest(row),
        "m1_byte_evidence_references": m1_refs,
        "review_protocol": {
            "blind_primary_review": True,
            "m1_bytes_prove_candidate_text_integrity_only": True,
            "m1_references_are_not_m2_semantic_spans": True,
            "source_verification_is_not_granted_by_this_task": True,
            "claim_extraction_mode": packet.claim_kind == "pending_claim_extraction",
            "claim_extraction_instruction": (
                "Extract one minimal substantive proposition expressed by the supplied text; "
                "do not describe missing provenance or task metadata as the claim."
                if packet.claim_kind == "pending_claim_extraction"
                else "Evaluate the existing claim according to its declared claim_kind."
            ),
            "annotation_decision_scope": (
                "Textual annotation support only; never source authentication, rights clearance, "
                "Gold admission, or training eligibility."
            ),
        },
    }

    def reviewed_annotation(
        invocation: AIInvocation, *, normalize: bool = False,
    ) -> IndependentAnnotation:
        return _result_to_annotation(
            invocation,
            input_sha256=review_input_sha256,
            allowed_evidence_refs=allowed_refs,
            normalize=normalize,
        )

    primary_invocations = []
    annotations = []
    reviewers = (
        ("reviewer_a", provider),
        ("reviewer_b", reviewer_b_provider or provider),
    )
    for role, reviewer_provider in reviewers:
        if invocation_journal is None:
            invocation = _invoke(
                reviewer_provider,
                system_prompt=_review_system_prompt(),
                user_payload=review_payload,
                input_sha256=review_input_sha256,
            )
            reviewed_annotation(invocation)
            M19InvocationJournal._check_distinct(invocation, tuple(primary_invocations))
        else:
            if queue_manifest_sha256 is None:
                raise M19QueueError("journalled execution requires a pinned queue manifest digest")
            invocation = invocation_journal.invoke(
                case_id=packet.case_id, role=role, row=row,
                provider=reviewer_provider,
                system_prompt=_review_system_prompt(), user_payload=review_payload,
                input_sha256=review_input_sha256,
                result_validator=reviewed_annotation,
                distinct_from=tuple(primary_invocations),
            )
        annotation = reviewed_annotation(invocation)
        primary_invocations.append(invocation)
        annotations.append(annotation)

    reviewed_packet = replace(packet, annotations=tuple(annotations))
    adjudication_input_sha256 = m19_adjudication_input_sha256(reviewed_packet)
    adjudication_payload = {
        **review_payload,
        "primary_ai_reviews": [_jsonable(annotation) for annotation in annotations],
        "adjudication_protocol": {
            "separate_invocation": True,
            "primary_reviews_visible": True,
            "adjudication_input_sha256": adjudication_input_sha256,
            "preserve_disagreement_and_abstention": True,
        },
    }
    adjudicator = adjudicator_provider or provider

    def reviewed_adjudication(invocation: AIInvocation) -> FinalAdjudication:
        return _result_to_adjudication(
            invocation,
            input_sha256=adjudication_input_sha256,
            allowed_evidence_refs=allowed_refs,
        )

    if invocation_journal is None:
        adjudication_invocation = _invoke(
            adjudicator,
            system_prompt=_adjudication_system_prompt(),
            user_payload=adjudication_payload,
            input_sha256=adjudication_input_sha256,
        )
        reviewed_adjudication(adjudication_invocation)
        M19InvocationJournal._check_distinct(
            adjudication_invocation, tuple(primary_invocations), False,
        )
    else:
        if queue_manifest_sha256 is None:
            raise M19QueueError("journalled execution requires a pinned queue manifest digest")
        adjudication_invocation = invocation_journal.invoke(
            case_id=packet.case_id, role="adjudicator", row=row,
            provider=adjudicator,
            system_prompt=_adjudication_system_prompt(),
            user_payload=adjudication_payload,
            input_sha256=adjudication_input_sha256,
            result_validator=reviewed_adjudication,
            distinct_from=tuple(primary_invocations),
            require_distinct_model=False,
        )
    normalized_annotations = tuple(
        _result_to_annotation(
            invocation,
            input_sha256=review_input_sha256,
            allowed_evidence_refs=allowed_refs,
            normalize=True,
        )
        for invocation in primary_invocations
    )
    final = reviewed_adjudication(adjudication_invocation)
    completed_packet = replace(
        packet,
        annotations=normalized_annotations,
        adjudication=final,
        adjudication_input_sha256=adjudication_input_sha256,
    )
    assessment = assess_review_packet(completed_packet)
    if len(assessment.reviewer_ids) != 2:
        raise M19QueueError("completed packet must contain exactly two AI reviewers")

    def invocation_record(item: AIInvocation) -> dict[str, Any]:
        return {
            "provider": item.provider,
            "model_id": item.model_id,
            "invocation_id": item.invocation_id,
            "prompt_sha256": item.prompt_sha256,
            "input_sha256": item.input_sha256,
            "output_sha256": (
                next(
                    annotation.output_sha256 for annotation in normalized_annotations
                    if annotation.invocation_id == item.invocation_id
                )
                if item in primary_invocations else final.output_sha256
            ),
            "reviewed_at": item.reviewed_at,
        }

    output = dict(row)
    output["m19_packet"] = _packet_to_json(completed_packet)
    output["m19_assessment"] = {
        "status": assessment.status.value,
        "reviewer_ids": list(assessment.reviewer_ids),
        "disagreement_fields": list(assessment.disagreement_fields),
        "blockers": list(assessment.blockers),
        "gold_eligible": assessment.gold_eligible,
    }
    output["ai_review_execution"] = {
        "schema_version": 1,
        "status": "completed_candidate_content_review",
        "provider": primary_invocations[0].provider,
        "model_ids": sorted({item.model_id for item in primary_invocations + [adjudication_invocation]}),
        "primary_reviews": [invocation_record(item) for item in primary_invocations],
        "adjudicator": invocation_record(adjudication_invocation),
        "adjudication_input_sha256": adjudication_input_sha256,
        "result_normalizations": _result_normalizations(
            primary_invocations, adjudication_invocation, allowed_refs,
        ),
        "m1_reference_count": len(m1_refs),
        "m1_references_are_not_m2_semantic_spans": True,
        "source_status_after_review": completed_packet.source.source_status,
        "m19_status_after_review": assessment.status.value,
        "m19_blockers_after_review": list(assessment.blockers),
        "m19_packet_sha256": m19_packet_sha256(completed_packet),
        "completed_at": _utc_now(),
        "gold_admitted": False,
        "training_eligible": False,
    }
    output["gold_admitted"] = False
    output["training_eligible"] = False
    return output


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise M19QueueError(
                    str(path) + ":" + str(line_number) + " contains invalid JSON"
                ) from exc
            if not isinstance(value, dict):
                raise M19QueueError(
                    str(path) + ":" + str(line_number) + " must be a JSON object"
                )
            rows.append(value)
    return rows


def _queue_task_digest(row: dict[str, Any]) -> str:
    # Only the immutable queue input is hashed; prior executor output fields are
    # excluded so a resumed result can be compared with its original task.
    source = dict(row)
    for key in ("queue_task_sha256", "ai_review_execution"):
        source.pop(key, None)
    return _sha256(_canonical_json(source))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = _canonical_json(row) + b"\n"
    with path.open("ab") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _validate_queue_manifest(
    *, manifest_path: str | Path, input_path: Path, input_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        raise FileNotFoundError("pinned M19 queue manifest not found: " + str(manifest_file))
    try:
        raw_manifest = manifest_file.read_bytes()
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise M19QueueError("pinned M19 queue manifest must be readable UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise M19QueueError("pinned M19 queue manifest must be a JSON object")
    if manifest.get("queue_id") != "zhouyi-ai.classical-16-m19-review-queue-v1":
        raise M19QueueError("unsupported M19 queue identity")
    if manifest.get("status") != "pending_ai_review_and_source_verification_not_gold":
        raise M19QueueError("input manifest is not a pending, non-Gold M19 queue")
    policy = manifest.get("policy")
    if (
        not isinstance(policy, dict)
        or policy.get("source_verification_remains_required") is not True
        or policy.get("source_rights_authorization_remains_separate") is not True
        or policy.get("candidate_text_is_not_edition_verified") is not True
    ):
        raise M19QueueError("queue manifest does not preserve source and rights admission gates")
    files = manifest.get("files")
    descriptor = files.get(input_path.name) if isinstance(files, dict) else None
    if not isinstance(descriptor, dict):
        raise M19QueueError("queue manifest does not declare this input filename")
    try:
        input_bytes = input_path.read_bytes()
    except OSError as exc:
        raise M19QueueError("queue input file cannot be read") from exc
    if descriptor.get("sha256") != _sha256(input_bytes):
        raise M19QueueError("queue input SHA-256 differs from the pinned manifest")
    if descriptor.get("utf8_bytes") != len(input_bytes):
        raise M19QueueError("queue input byte count differs from the pinned manifest")
    if descriptor.get("record_count") != len(input_rows):
        raise M19QueueError("queue input record count differs from the pinned manifest")
    cohorts = manifest.get("license_cohorts")
    cohort = cohorts.get(descriptor.get("license_id")) if isinstance(cohorts, dict) else None
    if (
        not isinstance(cohort, dict)
        or cohort.get("file") != input_path.name
        or cohort.get("record_count") != len(input_rows)
    ):
        raise M19QueueError("queue license cohort does not match its pinned file descriptor")
    if not input_rows or any(row.get("license_id") != descriptor.get("license_id") for row in input_rows):
        raise M19QueueError("input records do not match the manifest's single license cohort")
    for field in ("record_count", "m1_verified_record_count", "m19_pending_packet_count"):
        value = manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < len(input_rows):
            raise M19QueueError("queue manifest has invalid " + field)
    if (
        manifest.get("ai_reviews_completed") != 0
        or manifest.get("ai_adjudicated_records") != 0
        or manifest.get("gold_admitted") != 0
        or manifest.get("training_eligible") != 0
    ):
        raise M19QueueError("executor input must be a pristine non-Gold candidate queue")
    return manifest, _sha256(raw_manifest)


def _validate_completed_output_matches_input_task(
    output_row: dict[str, Any], input_row: dict[str, Any],
) -> None:
    """Reject output rows whose retained queue fields differ from the pinned input."""
    mutable_fields = {"m19_packet", "m19_assessment"}
    executor_fields = {
        "queue_task_sha256", "queue_manifest_sha256", "ai_review_execution",
    }
    if set(output_row) != set(input_row) | executor_fields:
        raise M19QueueError("completed output fields differ from the canonical queue task schema")
    for field, expected in input_row.items():
        if field in mutable_fields:
            continue
        if output_row.get(field) != expected:
            raise M19QueueError(
                "completed output queue field differs from pinned input: " + field
            )


def _validate_completed_output_journal_binding(
    row: dict[str, Any], input_row: dict[str, Any],
    journal: M19InvocationJournal,
) -> None:
    """Prove each completed packet annotation is backed by its exact call checkpoint."""
    case_id = row.get("case_id")
    packet = _packet_from_json(row.get("m19_packet"))
    original_packet = _packet_from_json(input_row.get("m19_packet"))
    if (
        packet.case_id != original_packet.case_id
        or packet.claim_kind != original_packet.claim_kind
        or packet.independence_group != original_packet.independence_group
        or packet.source != original_packet.source
    ):
        raise M19QueueError("completed output changed immutable M19 source/claim identity")
    execution = row.get("ai_review_execution")
    if not isinstance(execution, dict):
        raise M19QueueError("completed output has no invocation execution metadata")
    if execution.get("queue_manifest_sha256") != journal.queue_manifest_sha256:
        raise M19QueueError("completed output invocation metadata has a different queue manifest")
    primary_sidecars = execution.get("primary_reviews")
    if not isinstance(primary_sidecars, list) or len(primary_sidecars) != 2:
        raise M19QueueError("completed output must contain two primary invocation records")
    allowed_refs = {
        item["reference_id"] for item in _m1_reference_manifest(row)
    }

    def load_invocation(role: str) -> AIInvocation:
        record = journal.records.get((case_id, role))
        if record is None:
            raise M19QueueError(
                "completed output is missing its " + role + " invocation journal checkpoint"
            )
        return AIInvocation(
            provider=record["provider"],
            model_id=record["model_id"],
            invocation_id=record["invocation_id"],
            reviewed_at=record["reviewed_at"],
            prompt_sha256=record["prompt_sha256"],
            input_sha256=record["input_sha256"],
            result=record["result"],
        )

    def check_sidecar(sidecar: Any, invocation: AIInvocation, output_sha256: str) -> None:
        if not isinstance(sidecar, dict):
            raise M19QueueError("completed output invocation sidecar must be an object")
        expected = {
            "provider": invocation.provider,
            "model_id": invocation.model_id,
            "invocation_id": invocation.invocation_id,
            "prompt_sha256": invocation.prompt_sha256,
            "input_sha256": invocation.input_sha256,
            "output_sha256": output_sha256,
            "reviewed_at": invocation.reviewed_at,
        }
        if any(sidecar.get(field) != value for field, value in expected.items()):
            raise M19QueueError(
                "completed output invocation sidecar does not match its journal checkpoint"
            )

    primary_invocations = []
    raw_annotations = []
    expected_annotations = []
    for index, role in enumerate(("reviewer_a", "reviewer_b")):
        invocation = load_invocation(role)
        raw_annotation = _result_to_annotation(
            invocation,
            input_sha256=invocation.input_sha256,
            allowed_evidence_refs=allowed_refs,
            normalize=False,
        )
        expected_annotation = _result_to_annotation(
            invocation,
            input_sha256=invocation.input_sha256,
            allowed_evidence_refs=allowed_refs,
            normalize=True,
        )
        if expected_annotation != packet.annotations[index]:
            raise M19QueueError(
                "completed output annotation does not match the " + role + " invocation journal"
            )
        check_sidecar(
            primary_sidecars[index], invocation, expected_annotation.output_sha256,
        )
        primary_invocations.append(invocation)
        raw_annotations.append(raw_annotation)
        expected_annotations.append(expected_annotation)

    expected_adjudication_input_sha256 = m19_adjudication_input_sha256(
        replace(
            original_packet,
            annotations=tuple(raw_annotations),
            adjudication_input_sha256="",
        ),
    )
    adjudicator_invocation = load_invocation("adjudicator")
    if (
        adjudicator_invocation.input_sha256 != expected_adjudication_input_sha256
        or (
            execution.get("adjudication_input_sha256")
            and execution.get("adjudication_input_sha256") != expected_adjudication_input_sha256
        )
        or (
            packet.adjudication_input_sha256
            and packet.adjudication_input_sha256 != expected_adjudication_input_sha256
        )
    ):
        raise M19QueueError(
            "completed output adjudication input digest does not match the raw primary-review journal"
        )
    expected_adjudication = _result_to_adjudication(
        adjudicator_invocation,
        input_sha256=adjudicator_invocation.input_sha256,
        allowed_evidence_refs=allowed_refs,
    )
    expected_normalizations = _result_normalizations(
        primary_invocations, adjudicator_invocation, allowed_refs,
    )
    if execution.get("result_normalizations", []) != expected_normalizations:
        raise M19QueueError("completed output result-normalization audit does not match its invocation journal")
    if expected_adjudication != packet.adjudication:
        raise M19QueueError(
            "completed output adjudication does not match the adjudicator invocation journal"
        )
    check_sidecar(
        execution.get("adjudicator"),
        adjudicator_invocation,
        expected_adjudication.output_sha256,
    )


def execute_jsonl_queue(
    *,
    input_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    provider: ChatJSONProvider,
    reviewer_b_provider: ChatJSONProvider | None = None,
    adjudicator_provider: ChatJSONProvider | None = None,
    limit: int | None = None,
    resume: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    source_path = Path(input_path)
    target_path = Path(output_path)
    if not source_path.is_file():
        raise FileNotFoundError("M19 queue input not found: " + str(source_path))
    if limit is not None and (
        isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
    ):
        raise ValueError("limit must be a positive integer")
    if (
        isinstance(max_workers, bool) or not isinstance(max_workers, int)
        or not 1 <= max_workers <= 16
    ):
        raise ValueError("max_workers must be an integer from 1 through 16")

    lock_path = Path(str(target_path) + ".lock")
    journal_path = Path(str(target_path) + ".invocations.jsonl")
    with _ExclusiveOutputLock(lock_path):
        input_rows = _read_jsonl(source_path)
        if not input_rows:
            raise M19QueueError("M19 queue input contains no records")
        case_ids = [row.get("case_id") for row in input_rows]
        if any(not isinstance(value, str) or not value for value in case_ids):
            raise M19QueueError("every M19 queue row must contain a case_id")
        if len(case_ids) != len(set(case_ids)):
            raise M19QueueError("M19 queue contains duplicate case_id values")
        license_cohorts = {row.get("license_id") for row in input_rows}
        if len(license_cohorts) != 1 or None in license_cohorts:
            raise M19QueueError(
                "one executor input file must contain exactly one declared license cohort"
            )
        _, queue_manifest_sha256 = _validate_queue_manifest(
            manifest_path=manifest_path,
            input_path=source_path,
            input_rows=input_rows,
        )

        if target_path.exists() and not resume:
            raise FileExistsError(
                "output already exists; pass --resume to continue without overwriting prior results"
            )
        if journal_path.exists() and not resume:
            raise FileExistsError(
                "invocation journal already exists; pass --resume to reuse completed call checkpoints"
            )

        existing_rows = _read_jsonl(target_path) if target_path.exists() else []
        input_by_case = {row["case_id"]: row for row in input_rows}
        existing_by_case = {}
        for row in existing_rows:
            case_id = row.get("case_id")
            if case_id not in input_by_case or case_id in existing_by_case:
                raise M19QueueError("resume output contains unknown or duplicate case_id")
            _validate_completed_output_matches_input_task(row, input_by_case[case_id])
            if row.get("queue_task_sha256") != _queue_task_digest(input_by_case[case_id]):
                raise M19QueueError("resume output was created from a different queue task digest")
            if row.get("queue_manifest_sha256") != queue_manifest_sha256:
                raise M19QueueError("resume output was created from a different queue manifest")
            execution = row.get("ai_review_execution")
            if not isinstance(execution, dict) or execution.get("status") != "completed_candidate_content_review":
                raise M19QueueError("resume output contains a non-completed review packet")
            packet = _packet_from_json(row.get("m19_packet"))
            assessment = assess_review_packet(packet)
            if execution.get("m19_packet_sha256") != m19_packet_sha256(packet):
                raise M19QueueError("resume output M19 packet digest does not match its content")
            if len(packet.annotations) != 2 or packet.adjudication is None:
                raise M19QueueError("resume output lacks two primary reviews or final adjudication")
            if assessment.gold_eligible or row.get("gold_admitted") is not False or row.get("training_eligible") is not False:
                raise M19QueueError("resume output improperly claims Gold or training eligibility")
            existing_by_case[case_id] = row

        journal = M19InvocationJournal(
            path=journal_path,
            queue_manifest_sha256=queue_manifest_sha256,
            task_rows=input_rows,
            resume=resume,
        )
        for completed_case_id, completed_row in existing_by_case.items():
            input_row = input_by_case[completed_case_id]
            _validate_completed_output_journal_binding(
                completed_row, input_row, journal,
            )
            expected_assessment = assess_review_packet(
                _packet_from_json(completed_row["m19_packet"])
            )
            expected_assessment_row = {
                "status": expected_assessment.status.value,
                "reviewer_ids": list(expected_assessment.reviewer_ids),
                "disagreement_fields": list(expected_assessment.disagreement_fields),
                "blockers": list(expected_assessment.blockers),
                "gold_eligible": expected_assessment.gold_eligible,
            }
            if completed_row.get("m19_assessment") != expected_assessment_row:
                raise M19QueueError("completed output M19 assessment sidecar does not match its packet")
        remaining = [row for row in input_rows if row["case_id"] not in existing_by_case]
        selected = remaining if limit is None else remaining[:limit]
        effective_workers = min(max_workers, len(selected)) if selected else 0

        def execute_row(row: dict[str, Any]) -> dict[str, Any]:
            return execute_m19_candidate_review(
                row, provider,
                reviewer_b_provider=reviewer_b_provider,
                adjudicator_provider=adjudicator_provider,
                invocation_journal=journal,
                queue_manifest_sha256=queue_manifest_sha256,
            )

        def persist_result(row: dict[str, Any], result: dict[str, Any]) -> None:
            result["queue_task_sha256"] = _queue_task_digest(row)
            result["queue_manifest_sha256"] = queue_manifest_sha256
            result["ai_review_execution"]["queue_manifest_sha256"] = queue_manifest_sha256
            _append_jsonl(target_path, result)

        completed_results: dict[str, dict[str, Any]] = {}
        failures: list[tuple[str, Exception]] = []
        if effective_workers <= 1:
            for row in selected:
                result = execute_row(row)
                completed_results[row["case_id"]] = result
                persist_result(row, result)
        else:
            with ThreadPoolExecutor(
                max_workers=effective_workers, thread_name_prefix="m19-review",
            ) as executor:
                future_rows = {
                    executor.submit(execute_row, row): row for row in selected
                }
                for future in as_completed(future_rows):
                    row = future_rows[future]
                    try:
                        completed_results[row["case_id"]] = future.result()
                    except Exception as exc:
                        failures.append((row["case_id"], exc))
            # Persist successful packets in canonical queue order. Failed rows keep
            # their validated invocation checkpoints and can be resumed safely.
            for row in selected:
                result = completed_results.get(row["case_id"])
                if result is not None:
                    persist_result(row, result)
            if failures:
                details = ", ".join(
                    case_id + ":" + type(exc).__name__ + ":" + str(exc)[:120]
                    for case_id, exc in failures[:8]
                )
                raise M19QueueError(
                    "parallel M19 batch completed "
                    + str(len(completed_results)) + "/" + str(len(selected))
                    + " tasks; failed " + str(len(failures))
                    + " task(s): " + details
                )

        completed_count = len(completed_results)
        return {
            "input": str(source_path),
            "output": str(target_path),
            "invocation_journal": str(journal_path),
            "license_cohort": next(iter(license_cohorts)),
            "queue_manifest_sha256": queue_manifest_sha256,
            "input_records": len(input_rows),
            "already_completed": len(existing_by_case),
            "completed_this_run": completed_count,
            "remaining_records": len(input_rows) - len(existing_by_case) - completed_count,
            "invocation_checkpoints": journal.checkpoint_count,
            "max_workers_requested": max_workers,
            "max_workers_used": effective_workers,
            "gold_admitted": 0,
            "training_eligible": 0,
            "claim_boundary": (
                "AI content review output is auditable candidate annotation only. "
                "Unverified source packets remain non-Gold; M1 byte locators are not "
                "M2 semantic spans and no rights receipt or dataset split is created."
            ),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="one license-cohort queue JSONL")
    parser.add_argument("--manifest", type=Path, required=True, help="pinned manifest.json from the same acquisition artifact")
    parser.add_argument("--output", type=Path, required=True, help="append-only result JSONL")
    parser.add_argument("--limit", type=int, required=True, help="maximum new tasks to execute in this invocation; required to bound paid API usage")
    parser.add_argument("--resume", action="store_true", help="resume an existing output after digest checks")
    parser.add_argument(
        "--workers", type=int, default=4,
        help="maximum concurrent queue tasks (1-16); each task still runs its 3 model calls in order",
    )
    args = parser.parse_args(argv)
    reviewer_a = OpenAICompatibleChatProvider.from_environment("REVIEWER_A")
    reviewer_b = OpenAICompatibleChatProvider.from_environment("REVIEWER_B")
    adjudicator = OpenAICompatibleChatProvider.from_environment("ADJUDICATOR")
    if (reviewer_a.provider, reviewer_a.model) == (reviewer_b.provider, reviewer_b.model):
        raise ValueError(
            "REVIEWER_A and REVIEWER_B must use different provider/model identities"
        )
    summary = execute_jsonl_queue(
        input_path=args.input,
        output_path=args.output,
        manifest_path=args.manifest,
        provider=reviewer_a,
        reviewer_b_provider=reviewer_b,
        adjudicator_provider=adjudicator,
        limit=args.limit,
        resume=args.resume,
        max_workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
