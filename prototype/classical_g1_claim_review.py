"""Bounded one-reviewer G1 screening for the 16 existing classical claim suggestions.

This is a text-span G1 content-review path. It emits one blind AI reviewer
attestation per deduplicated evidence-locus group and never performs source
authentication, rights approval, M2 admission, split assignment, or training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from prototype.classical_one_pass_review import INPUT_RATE, OUTPUT_RATE
from prototype.m19_ai_review_executor import (
    AIInvocation,
    M19InvocationJournal,
    M19ProviderError,
    M19QueueError,
    OpenAICompatibleChatProvider,
    _canonical_json,
    _m1_reference_manifest,
    _queue_task_digest,
    _result_to_annotation,
    _read_jsonl,
    _sha256,
    _append_jsonl,
)
from prototype.yixiang_annotation_adjudication import (
    ANNOTATION_RESULT_FIELDS,
)

GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("zhouyi-shuogua-guanbian", ("zhouyi-shuogua-guanbian-001:shuogua-guanbian-001",)),
    ("mozi-xiaoqu-tuilei", ("mozi-xiaoqu-tuilei-001:mozi-xiaoqu-leiqu-001",)),
    ("mozi-xiaoqu-caution", ("mozi-xiaoqu-analogy-caution-001:mozi-xiaoqu-caution-001",)),
    ("xunzi-zhengming-tonglei", ("xunzi-zhengming-tonglei-001:xunzi-zhengming-samekind-001",)),
    ("lushi-chunqiu-yingtong", (
        "lushi-chunqiu-yingtong-001:lushi-yingtong-class-call-001",
        "lushi-chunqiu-yingtong-physical-analogy-001:lushi-yingtong-correspondence-001",
    )),
    ("xunzi-zhengming-tuilei", (
        "xunzi-zhengming-tuilei-001:xunzi-zhengming-tuilei-noncontradiction-001",
        "xunzi-zhengming-tuilei-001:xunzi-zhengming-distinction-boundary-001",
        "xunzi-zhengming-tuilei-001:xunzi-zhengming-bianyi-tuilei-001",
    )),
    ("xunzi-jiebi-multidifference", ("xunzi-jiebi-multidifference-001:xunzi-jiebi-multidifference-001",)),
    ("xunzi-jiebi-xuzhijing", ("xunzi-jiebi-xin-xuzhiyingjing-001:xunzi-jiebi-xuzhijing-001",)),
    ("zhouyi-shuogua-functional", ("zhouyi-shuogua-functional-001:shuogua-functional-001",)),
    ("guanzi-banfa", ("guanzi-banfa-normative-analogy-001:guanzi-banfa-normative-001",)),
    ("zhuangzi-qiwulun", ("zhuangzi-qiwulun-category-001:zhuangzi-qiwulun-naming-001",)),
    ("mojing-jingshuoshang-difference", ("mojing-jingshuoshang-difference-001:mojing-jingshuoshang-difference-001",)),
    ("zhouyi-xici-lower", ("zhouyi-xici-exhaustion-change-001:xici-xia-exhaustion-change-001",)),
)

G1_SYSTEM_PROMPT = (
    "You are the single blind AI content reviewer for a G1 classical-text candidate group. "
    "No prior AI review or adjudication is provided. Assess the existing candidate proposition(s) "
    "against the supplied complete source-record transcription and exact quoted M1 byte span(s). "
    "For a group containing several claims over the same or overlapping evidence locus, consolidate "
    "them into one minimal proposition only when the wording supports it; explicitly explain which "
    "parts were retained, narrowed, or not supported. Do not count overlapping quotes as independent "
    "evidence. Use only the supplied M1 evidence_reference_id values in evidence_refs. "
    "Distinguish direct wording from interpretation; separate 经、彖、象、文言、传文 and commentary "
    "where the supplied metadata permits, and otherwise state uncertainty. Do not project modern "
    "formal logic, statistical learning, physical causation, or historical claims into the text. "
    "The decision concerns textual support only. It does NOT authenticate a physical edition or "
    "witness, verify transcription against scans, determine copyright ownership, grant rights, "
    "create an M2 semantic span, admit Gold, or authorize training. "
    "Return exactly one strict json object. The word json is required because the API is in JSON "
    "Output mode. Use this exact JSON shape and replace the example values with your assessment: "
    '{"decision":"conditional","claim":"谨慎的一句话命题","text_layer":"传文或未知",'
    '"shared_basis":["直接支持该命题的原文关系"],"non_shared_basis":[],'
    '"scope_conditions":["仅限所引语境"],"required_invariants":["不超出原文"],'
    '"known_counterexamples":[],"causal_status":"unknown",'
    '"evidence_refs":["M1_REFERENCE_ID"],"rationale":"说明支持范围和不确定性。"} '
    "The required fields are decision, claim, text_layer, shared_basis, non_shared_basis, "
    "scope_conditions, required_invariants, known_counterexamples, causal_status, evidence_refs, "
    "rationale. decision must be accept, reject, conditional, or abstain. causal_status must be "
    "symbolic, normative, co_occurrence, correlational, mechanistic_hypothesis, "
    "intervention_supported, or unknown. Every array must contain unique strings. accept requires "
    "direct textual support in shared_basis; conditional requires explicit scope_conditions; "
    "abstain requires a specific uncertainty rationale of at least 20 characters. Never invent "
    "sources, folios, variants, evidence IDs, or rights permissions. Do not return markdown."
)


class G1ClaimReviewError(ValueError):
    """A candidate group or G1 review result failed validation."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise G1ClaimReviewError(f"{path}:{number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise G1ClaimReviewError(f"{path}:{number}: expected an object")
        rows.append(value)
    return rows


def _validate_suggestion(row: dict[str, Any]) -> None:
    if row.get("schema_version") != "classical-existing-claim-suggestion-v1":
        raise G1ClaimReviewError("unsupported existing claim suggestion schema")
    if row.get("suggestion_status") != "unreviewed_candidate_reuse":
        raise G1ClaimReviewError("only explicitly unreviewed candidate suggestions may enter G1")
    if row.get("gold_admitted") is not False or row.get("training_eligible") is not False:
        raise G1ClaimReviewError("candidate suggestion has an unsafe admission flag")
    suggestion_id = row.get("suggestion_id")
    if not isinstance(suggestion_id, str) or not suggestion_id:
        raise G1ClaimReviewError("suggestion_id is required")
    span = row.get("m1_quote_span")
    if not isinstance(span, dict):
        raise G1ClaimReviewError(f"{suggestion_id}: M1 quote span is missing")
    start, end = span.get("byte_start"), span.get("byte_end")
    document_id = span.get("document_id")
    quote = row.get("matched_m1_source_text")
    if (
        not isinstance(document_id, str) or not document_id
        or isinstance(start, bool) or not isinstance(start, int)
        or isinstance(end, bool) or not isinstance(end, int) or start < 0 or end <= start
        or not isinstance(quote, str) or not quote
    ):
        raise G1ClaimReviewError(f"{suggestion_id}: invalid M1 span metadata")
    raw = quote.encode("utf-8")
    digest = _sha256(raw)
    if end - start != len(raw):
        raise G1ClaimReviewError(f"{suggestion_id}: byte length does not match the exact M1 quote")
    if digest != span.get("span_sha256") or digest != row.get("quote_sha256"):
        raise G1ClaimReviewError(f"{suggestion_id}: quote SHA-256 mismatch")
    if span.get("document_id") != row.get("m1_quote_span", {}).get("document_id"):
        raise G1ClaimReviewError(f"{suggestion_id}: inconsistent document ID")
    refs = span.get("m1_evidence_spans")
    if not isinstance(refs, list) or not refs:
        raise G1ClaimReviewError(f"{suggestion_id}: missing M1 chunk evidence")
    cursor = start
    for item in refs:
        if not isinstance(item, dict):
            raise G1ClaimReviewError(f"{suggestion_id}: malformed M1 chunk reference")
        a, b = item.get("span_byte_start"), item.get("span_byte_end")
        if (
            item.get("document_id") != document_id
            or isinstance(a, bool) or not isinstance(a, int)
            or isinstance(b, bool) or not isinstance(b, int)
            or a != cursor or b <= a
        ):
            raise G1ClaimReviewError(f"{suggestion_id}: M1 references do not cover the quote contiguously")
        if not isinstance(item.get("span_sha256"), str) or len(item["span_sha256"]) != 64:
            raise G1ClaimReviewError(f"{suggestion_id}: invalid M1 chunk-span digest")
        cursor = b
    if cursor != end:
        raise G1ClaimReviewError(f"{suggestion_id}: M1 references do not cover the complete quote")
    claim = row.get("existing_claim")
    if not isinstance(claim, dict):
        raise G1ClaimReviewError(f"{suggestion_id}: existing_claim is required")
    for key in ("claim_id", "subject", "predicate", "object", "scope"):
        if not isinstance(claim.get(key), str) or not claim[key].strip():
            raise G1ClaimReviewError(f"{suggestion_id}: existing_claim.{key} is missing")


def build_review_units(
    *, suggestions: list[dict[str, Any]], queue_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind 16 candidate rows to 13 deduplicated source/evidence review groups."""
    by_suggestion: dict[str, dict[str, Any]] = {}
    for row in suggestions:
        _validate_suggestion(row)
        key = row["suggestion_id"]
        if key in by_suggestion:
            raise G1ClaimReviewError("duplicate suggestion_id: " + key)
        by_suggestion[key] = row

    by_case: dict[str, dict[str, Any]] = {}
    for row in queue_rows:
        case_id = row.get("case_id")
        if isinstance(case_id, str):
            if case_id in by_case:
                raise G1ClaimReviewError("duplicate source queue case_id: " + case_id)
            by_case[case_id] = row

    expected = {item for _, ids in GROUPS for item in ids}
    if set(by_suggestion) != expected:
        missing = sorted(expected - set(by_suggestion))
        extra = sorted(set(by_suggestion) - expected)
        raise G1ClaimReviewError(
            f"claim grouping does not cover the pinned 16 suggestions; missing={missing}, extra={extra}"
        )

    units: list[dict[str, Any]] = []
    used: set[str] = set()
    for group_id, suggestion_ids in GROUPS:
        members = [by_suggestion[item] for item in suggestion_ids]
        if any(item in used for item in suggestion_ids):
            raise G1ClaimReviewError("a suggestion appears in more than one G1 group")
        used.update(suggestion_ids)

        case_ids = {item.get("review_task_case_id") for item in members}
        if len(case_ids) != 1:
            raise G1ClaimReviewError(f"{group_id}: grouped suggestions must refer to one source task")
        source_case_id = next(iter(case_ids))
        task = by_case.get(source_case_id)
        if task is None:
            raise G1ClaimReviewError(f"{group_id}: source task is absent from the pinned M19 queue")
        packet = task.get("m19_packet")
        if not isinstance(packet, dict) or not isinstance(packet.get("source"), dict):
            raise G1ClaimReviewError(f"{group_id}: malformed source M19 packet")
        source = packet["source"]
        source_text = source.get("transcription")
        if not isinstance(source_text, str) or not source_text or source_text != task.get("text"):
            raise G1ClaimReviewError(f"{group_id}: source transcription differs from the queue text")
        source_bytes = source_text.encode("utf-8")
        record_span = task.get("m1_record_span")
        if not isinstance(record_span, dict):
            raise G1ClaimReviewError(f"{group_id}: canonical M1 record span is missing")
        record_start, record_end = record_span.get("byte_start"), record_span.get("byte_end")
        if (
            record_span.get("document_id") != members[0]["m1_quote_span"].get("document_id")
            or isinstance(record_start, bool) or not isinstance(record_start, int)
            or isinstance(record_end, bool) or not isinstance(record_end, int)
            or record_start < 0 or record_end <= record_start
            or record_end - record_start != len(source_bytes)
            or _sha256(source_bytes) != task.get("text_sha256")
            or record_span.get("span_sha256") != task.get("text_sha256")
        ):
            raise G1ClaimReviewError(f"{group_id}: complete source transcription does not match its M1 record span")
        if packet.get("claim_kind") != "pending_claim_extraction":
            raise G1ClaimReviewError(f"{group_id}: source packet has an unexpected claim kind")
        if len({item.get("work_id") for item in members}) != 1:
            raise G1ClaimReviewError(f"{group_id}: grouped suggestions refer to different works")
        if len({item.get("license_id") for item in members}) != 1:
            raise G1ClaimReviewError(f"{group_id}: grouped suggestions refer to different license cohorts")

        reference_manifest = _m1_reference_manifest(task)
        reference_by_chunk = {item["chunk_id"]: item["reference_id"] for item in reference_manifest}
        allowed_reference_ids: set[str] = set()
        quote_spans: list[dict[str, Any]] = []
        seen_spans: set[tuple[str, int, int, str]] = set()
        candidate_claims = []
        for item in members:
            quote = item["matched_m1_source_text"]
            if quote not in source_text:
                raise G1ClaimReviewError(
                    f"{item['suggestion_id']}: exact M1 quote is not present in its pinned source record"
                )
            span = item["m1_quote_span"]
            if span["document_id"] != record_span["document_id"]:
                raise G1ClaimReviewError(
                    f"{item['suggestion_id']}: quote belongs to a different M1 document"
                )
            relative_start = span["byte_start"] - record_start
            quote_bytes = quote.encode("utf-8")
            if (
                relative_start < 0
                or relative_start + len(quote_bytes) > len(source_bytes)
                or source_bytes[relative_start:relative_start + len(quote_bytes)] != quote_bytes
            ):
                raise G1ClaimReviewError(
                    f"{item['suggestion_id']}: M1 absolute byte offsets do not select the exact quote from the source record"
                )
            refs = span["m1_evidence_spans"]
            expected_refs = []
            for canonical in reference_manifest:
                overlap_start = max(span["byte_start"], canonical["byte_start"])
                overlap_end = min(span["byte_end"], canonical["byte_end"])
                if overlap_end > overlap_start:
                    expected_refs.append((canonical, overlap_start, overlap_end))
            if len(refs) != len(expected_refs):
                raise G1ClaimReviewError(
                    f"{item['suggestion_id']}: quote M1 reference count differs from canonical chunk coverage"
                )
            chunk_ids = []
            cursor = span["byte_start"]
            for raw_ref, (canonical, expected_start, expected_end) in zip(refs, expected_refs):
                required_ref_fields = {
                    "document_id", "chunk_id", "content_sha256", "byte_start",
                    "byte_end", "source_version", "span_byte_start", "span_byte_end",
                    "span_sha256",
                }
                if not isinstance(raw_ref, dict) or set(raw_ref) != required_ref_fields:
                    raise G1ClaimReviewError(
                        f"{item['suggestion_id']}: M1 quote chunk reference has an invalid schema"
                    )
                for key in (
                    "document_id", "chunk_id", "content_sha256",
                    "byte_start", "byte_end", "source_version",
                ):
                    if raw_ref[key] != canonical[key]:
                        raise G1ClaimReviewError(
                            f"{item['suggestion_id']}: M1 quote reference differs from the immutable queue chunk"
                        )
                if (
                    raw_ref["span_byte_start"] != expected_start
                    or raw_ref["span_byte_end"] != expected_end
                    or expected_start != cursor
                ):
                    raise G1ClaimReviewError(
                        f"{item['suggestion_id']}: M1 subspan coverage is not exact and contiguous"
                    )
                local_start = expected_start - record_start
                local_end = expected_end - record_start
                selected = source_bytes[local_start:local_end]
                if _sha256(selected) != raw_ref["span_sha256"]:
                    raise G1ClaimReviewError(
                        f"{item['suggestion_id']}: M1 subspan SHA-256 does not match source bytes"
                    )
                reference_id = reference_by_chunk.get(raw_ref["chunk_id"])
                if reference_id is None:
                    raise G1ClaimReviewError(
                        f"{item['suggestion_id']}: quote M1 chunk is absent from the source task manifest"
                    )
                allowed_reference_ids.add(reference_id)
                chunk_ids.append(reference_id)
                cursor = expected_end
            if cursor != span["byte_end"]:
                raise G1ClaimReviewError(
                    f"{item['suggestion_id']}: M1 chunk references do not cover the full quote"
                )
            token = (
                span["document_id"], span["byte_start"], span["byte_end"], span["span_sha256"],
            )
            if token not in seen_spans:
                seen_spans.add(token)
                quote_spans.append({
                    "document_id": span["document_id"],
                    "byte_start": span["byte_start"],
                    "byte_end": span["byte_end"],
                    "span_sha256": span["span_sha256"],
                    "text": quote,
                    "evidence_reference_ids": chunk_ids,
                    "suggestion_ids": [item["suggestion_id"]],
                })
            else:
                for quote_span in quote_spans:
                    if (
                        quote_span["document_id"], quote_span["byte_start"],
                        quote_span["byte_end"], quote_span["span_sha256"],
                    ) == token:
                        quote_span["suggestion_ids"].append(item["suggestion_id"])
            claim = item["existing_claim"]
            candidate_claims.append({
                "suggestion_id": item["suggestion_id"],
                "claim_id": claim["claim_id"],
                "subject": claim["subject"],
                "predicate": claim["predicate"],
                "object": claim["object"],
                "scope": claim["scope"],
                "conditions": claim.get("conditions", []),
                "counterevidence": claim.get("counterevidence", []),
                "interpretive_note": claim.get("interpretive_note", ""),
                "match_method": item.get("match_method"),
                "existing_claim": dict(claim),
            })

        if not allowed_reference_ids:
            raise G1ClaimReviewError(f"{group_id}: no M1 evidence references cover the claim quotes")
        unit = {
            "schema_version": "classical-g1-claim-review-task-v1",
            "case_id": "classical-g1:" + group_id,
            "group_id": group_id,
            "source_case_id": source_case_id,
            "work_id": members[0]["work_id"],
            "work_title": members[0]["work_title"],
            "source_record_id": task.get("upstream_record_id") or source_case_id,
            "candidate_source_record_ids": sorted({item["source_record_id"] for item in members}),
            "license_id": members[0]["license_id"],
            "source_family": task.get("source_family"),
            "source_uri": task.get("upstream_url"),
            "upstream_commit": task.get("upstream_commit"),
            "upstream_record_id": task.get("upstream_record_id"),
            "textual_layer_candidate": task.get("textual_layer_candidate"),
            "source_status": source.get("source_status"),
            "edition_id": source.get("edition_id"),
            "witness_id": source.get("witness_id"),
            "locator": source.get("locator"),
            "source_text": source_text,
            "text_sha256": task.get("text_sha256"),
            "m1_record_span": task.get("m1_record_span"),
            "m1_evidence_refs": task.get("m1_evidence_refs"),
            "m1_reference_manifest": reference_manifest,
            "allowed_evidence_reference_ids": sorted(allowed_reference_ids),
            "quote_spans": quote_spans,
            "candidate_claims": candidate_claims,
            "candidate_suggestion_ids": list(suggestion_ids),
            "gold_admitted": False,
            "training_eligible": False,
        }
        units.append(unit)

    if used != expected or len(units) != 13 or sum(len(item["candidate_suggestion_ids"]) for item in units) != 16:
        raise G1ClaimReviewError("expected exactly 13 G1 review units covering all 16 candidates")
    return units


def _review_payload(unit: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": unit["case_id"],
        "claim_kind": "existing_candidate_claim_review",
        "work_id": unit["work_id"],
        "work_title": unit["work_title"],
        "source_record_id": unit["source_record_id"],
        "source_family": unit["source_family"],
        "source_uri": unit["source_uri"],
        "upstream_commit": unit["upstream_commit"],
        "textual_layer_candidate": unit["textual_layer_candidate"],
        "source_authentication_status": unit["source_status"],
        "edition_id_candidate": unit["edition_id"],
        "witness_id_candidate": unit["witness_id"],
        "locator_candidate": unit["locator"],
        "complete_source_record_text": unit["source_text"],
        "candidate_claims": unit["candidate_claims"],
        "exact_m1_quote_spans": unit["quote_spans"],
        "m1_evidence_reference_ids": unit["allowed_evidence_reference_ids"],
        "review_protocol": {
            "admission_tier": "G1",
            "one_blind_ai_reviewer": True,
            "adjudicator_required": False,
            "prior_reviews_visible": False,
            "merge_overlapping_candidate_evidence": True,
            "m1_byte_integrity_is_not_m2_semantic_span_review": True,
            "decision_scope": "textual support of the supplied candidate claim(s) only",
            "source_authentication_rights_m2_and_training_are_out_of_scope": True,
        },
    }


def _validate_g1_annotation(annotation: Any) -> dict[str, Any]:
    result = {
        field: (
            list(getattr(annotation, field))
            if isinstance(getattr(annotation, field), tuple)
            else getattr(annotation, field)
        )
        for field in ANNOTATION_RESULT_FIELDS
    }
    if result["decision"] == "accept" and not result["shared_basis"]:
        raise G1ClaimReviewError("G1 accept requires direct textual support")
    if result["decision"] == "conditional" and not result["scope_conditions"]:
        raise G1ClaimReviewError("G1 conditional requires explicit scope conditions")
    if result["decision"] == "abstain" and len(result["rationale"].strip()) < 20:
        raise G1ClaimReviewError("G1 abstention requires an uncertainty rationale")
    if not result["evidence_refs"]:
        raise G1ClaimReviewError("G1 review must cite at least one exact M1 evidence reference")
    return result


def _estimate_unit_cost(unit: dict[str, Any], max_output_tokens: int) -> tuple[int, int, float]:
    payload = _review_payload(unit)
    prompt_chars = len(G1_SYSTEM_PROMPT) + len(_canonical_json(payload).decode("utf-8"))
    estimated_input_tokens = 3 * prompt_chars + 256
    estimated_output_tokens = max_output_tokens
    upper_cost = (
        estimated_input_tokens * INPUT_RATE / 1_000_000
        + estimated_output_tokens * OUTPUT_RATE / 1_000_000
    ) * 1.20
    return estimated_input_tokens, estimated_output_tokens, upper_cost


def _attestation(invocation: AIInvocation, annotation: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "independent_reviewer",
        "reviewer_id": annotation.reviewer_id,
        "provider": invocation.provider,
        "model_id": invocation.model_id,
        "model_version": invocation.model_id,
        "invocation_id": invocation.invocation_id,
        "prompt_sha256": invocation.prompt_sha256,
        "input_sha256": invocation.input_sha256,
        "output_sha256": annotation.output_sha256,
        "reviewed_at": invocation.reviewed_at,
        "prior_reviews_visible": False,
        "result": result,
    }


def execute_g1_claim_reviews(
    *,
    units: list[dict[str, Any]],
    output_path: Path,
    journal_path: Path,
    queue_manifest_sha256: str,
    provider: OpenAICompatibleChatProvider,
    budget_cny: float,
    max_output_tokens: int,
    unit_limit: int = 13,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one bounded G1 reviewer call per deduplicated claim-evidence group."""
    if provider.provider != "deepseek" or provider.model != "deepseek-flash":
        raise G1ClaimReviewError(
            "G1 budget profile is pinned to the previously verified deepseek/deepseek-flash configuration"
        )
    if not provider.base_url.startswith("https://"):
        raise G1ClaimReviewError("G1 provider URL must use HTTPS")
    if provider.max_output_tokens != max_output_tokens:
        raise G1ClaimReviewError("provider max_output_tokens differs from the bounded G1 request")
    if provider.thinking_mode != "disabled":
        raise G1ClaimReviewError("G1 DeepSeek profile must explicitly disable thinking mode")

    if isinstance(budget_cny, bool) or not isinstance(budget_cny, (int, float)) or not 0 < budget_cny <= 5.0:
        raise G1ClaimReviewError("G1 hard budget must be greater than zero and no more than CNY 5")
    if isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or not 128 <= max_output_tokens <= 1024:
        raise G1ClaimReviewError("G1 max_output_tokens must be between 128 and 1024")
    if len(units) != 13:
        raise G1ClaimReviewError("G1 batch must contain exactly 13 deduplicated evidence groups")
    if isinstance(unit_limit, bool) or not isinstance(unit_limit, int) or not 1 <= unit_limit <= len(units):
        raise G1ClaimReviewError("unit_limit must be an integer from 1 through 13")

    estimated = [_estimate_unit_cost(unit, max_output_tokens) for unit in units]
    total_upper = sum(item[2] for item in estimated)
    if total_upper > budget_cny:
        raise G1ClaimReviewError(
            f"G1 conservative whole-batch cost estimate CNY {total_upper:.6f} exceeds budget CNY {budget_cny:.2f}; no calls made"
        )

    unit_digests = {unit["case_id"]: _queue_task_digest(unit) for unit in units}
    system_prompt_sha256 = _sha256(G1_SYSTEM_PROMPT.encode("utf-8"))
    request_sha256 = _sha256(_canonical_json({
        "schema_version": "classical-g1-claim-review-request-v1",
        "queue_manifest_sha256": queue_manifest_sha256,
        "unit_digests": unit_digests,
        "budget_cny": budget_cny,
        "max_output_tokens": max_output_tokens,
        "system_prompt_sha256": system_prompt_sha256,
        "provider": provider.provider,
        "configured_model": provider.model,
        "base_url": provider.base_url,
        "thinking_mode": provider.thinking_mode,
    }))
    if output_path.exists() and not resume:
        raise FileExistsError("G1 output exists; pass --resume to continue without repeating calls")
    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for row in _read_jsonl(output_path):
            group_id = row.get("group_id")
            case_id = row.get("case_id")
            if case_id not in unit_digests or group_id != case_id.removeprefix("classical-g1:"):
                raise G1ClaimReviewError("G1 output contains an unknown group")
            if row.get("unit_sha256") != unit_digests[case_id] or row.get("g1_request_sha256") != request_sha256:
                raise G1ClaimReviewError("G1 output is bound to different candidate units or request")
            if case_id in existing:
                raise G1ClaimReviewError("G1 output contains a duplicate case")
            existing[case_id] = row

    journal = M19InvocationJournal(
        path=journal_path,
        queue_manifest_sha256=queue_manifest_sha256,
        task_rows=units,
        resume=resume,
    )
    results = dict(existing)
    for index, unit in enumerate(units):
        if index >= unit_limit:
            break
        case_id = unit["case_id"]
        if case_id in results:
            continue
        payload = _review_payload(unit)
        input_sha256 = _sha256(_canonical_json(payload))
        allowed_refs = set(unit["allowed_evidence_reference_ids"])
        input_tokens, output_tokens, upper_cost = estimated[index]

        def validate_invocation(invocation: AIInvocation):
            annotation = _result_to_annotation(
                invocation, input_sha256=input_sha256, allowed_evidence_refs=allowed_refs,
            )
            return _validate_g1_annotation(annotation)

        try:
            invocation = journal.invoke(
                case_id=case_id,
                role="reviewer_a",
                row=unit,
                provider=provider,
                system_prompt=G1_SYSTEM_PROMPT,
                user_payload=payload,
                input_sha256=input_sha256,
                result_validator=validate_invocation,
                require_distinct_model=False,
            )
            annotation = _result_to_annotation(
                invocation, input_sha256=input_sha256, allowed_evidence_refs=allowed_refs,
            )
            result = _validate_g1_annotation(annotation)
            attestation = _attestation(invocation, annotation, result)
            output = {
                "schema_version": "classical-g1-claim-review-result-v1",
                "case_id": case_id,
                "group_id": unit["group_id"],
                "source_case_id": unit["source_case_id"],
                "candidate_suggestion_ids": unit["candidate_suggestion_ids"],
                "candidate_claims": unit["candidate_claims"],
                "work_id": unit["work_id"],
                "work_title": unit["work_title"],
                "source_record_id": unit["source_record_id"],
                "candidate_source_record_ids": unit["candidate_source_record_ids"],
                "source_family": unit["source_family"],
                "source_uri": unit["source_uri"],
                "upstream_commit": unit["upstream_commit"],
                "license_id": unit["license_id"],
                "source_status": unit["source_status"],
                "edition_id_candidate": unit["edition_id"],
                "witness_id_candidate": unit["witness_id"],
                "textual_layer_candidate": unit["textual_layer_candidate"],
                "quote_spans": unit["quote_spans"],
                "m1_evidence_reference_ids": unit["allowed_evidence_reference_ids"],
                "admission_tier": "G1",
                "annotation_status": "ai_reviewed",
                "context_reviewed": True,
                "witness_verified": False,
                "ai_review_attestations": [attestation],
                "decision": result["decision"],
                "claim": result["claim"],
                "text_layer": result["text_layer"],
                "scope_conditions": result["scope_conditions"],
                "rationale": result["rationale"],
                "unit_sha256": unit_digests[case_id],
                "g1_request_sha256": request_sha256,
                "estimated_input_tokens_upper": input_tokens,
                "estimated_output_tokens_upper": output_tokens,
                "cost_estimate_cny_peak": round(upper_cost, 8),
                "usage_source": "conservative_upper_estimate",
                "status": "g1_ai_content_review_completed",
                "gold_admitted": False,
                "training_eligible": False,
                "remaining_admission_blockers": [
                    "source-specific human-authorized rights receipt is not included",
                    "M2 semantic evidence-span record and dataset split manifest are not included",
                    "G1 content review does not authenticate the physical edition or witness",
                ],
            }
        except (M19ProviderError, M19QueueError, ValueError) as exc:
            output = {
                "schema_version": "classical-g1-claim-review-result-v1",
                "case_id": case_id,
                "group_id": unit["group_id"],
                "source_case_id": unit["source_case_id"],
                "candidate_suggestion_ids": unit["candidate_suggestion_ids"],
                "work_id": unit["work_id"],
                "work_title": unit["work_title"],
                "source_record_id": unit["source_record_id"],
                "candidate_source_record_ids": unit["candidate_source_record_ids"],
                "license_id": unit["license_id"],
                "quote_spans": unit["quote_spans"],
                "unit_sha256": unit_digests[case_id],
                "g1_request_sha256": request_sha256,
                "estimated_input_tokens_upper": input_tokens,
                "estimated_output_tokens_upper": output_tokens,
                "cost_estimate_cny_peak": round(upper_cost, 8),
                "usage_source": "conservative_upper_estimate",
                "status": "provider_failure_or_invalid_result",
                "decision": "abstain",
                "claim": "",
                "text_layer": unit.get("textual_layer_candidate") or "unknown",
                "scope_conditions": [],
                "rationale": str(exc)[:500],
                "invocation_id": getattr(exc, "invocation_id", None),
                "provider_model_id": getattr(exc, "model_id", None),
                "provider_usage": getattr(exc, "usage", None),
                "gold_admitted": False,
                "training_eligible": False,
                "remaining_admission_blockers": [
                    "AI response did not produce a valid G1 annotation",
                    "source-specific human-authorized rights receipt is not included",
                    "M2 semantic evidence-span record and dataset split manifest are not included",
                ],
            }
        _append_jsonl(output_path, output)
        results[case_id] = output

    decisions = Counter(row.get("decision", "abstain") for row in results.values())
    cost_total = sum(float(row.get("cost_estimate_cny_peak", 0)) for row in results.values())
    reported_usage = {
        key: sum(
            int((row.get("provider_usage") or {}).get(key, 0))
            for row in results.values()
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    summary = {
        "schema_version": "classical-g1-claim-review-summary-v1",
        "request_sha256": request_sha256,
        "queue_manifest_sha256": queue_manifest_sha256,
        "system_prompt_sha256": system_prompt_sha256,
        "provider": provider.provider,
        "configured_model": provider.model,
        "thinking_mode": provider.thinking_mode,
        "total_review_units": len(units),
        "unit_limit_this_run": unit_limit,
        "review_units_with_results": len(results),
        "candidate_suggestions": sum(len(unit["candidate_suggestion_ids"]) for unit in units),
        "provider_attempt_results": len(results),
        "valid_provider_invocations": journal.checkpoint_count,
        "provider_invocation_ids_on_invalid_results": sum(
            bool(row.get("invocation_id")) and row.get("status") == "provider_failure_or_invalid_result"
            for row in results.values()
        ),
        "provider_reported_usage_tokens": reported_usage,
        "completed_g1_reviews": sum(row.get("status") == "g1_ai_content_review_completed" for row in results.values()),
        "invalid_or_failed_reviews": sum(row.get("status") != "g1_ai_content_review_completed" for row in results.values()),
        "decisions": dict(sorted(decisions.items())),
        "estimated_cost_cny_peak": round(cost_total, 8),
        "hard_budget_cny": budget_cny,
        "conservative_whole_batch_preflight_cny": round(total_upper, 8),
        "invocation_checkpoints": journal.checkpoint_count,
        "admission_tier": "G1",
        "gold_admitted": 0,
        "training_eligible": 0,
        "claim_boundary": (
            "One blind AI reviewer per deduplicated evidence group. This is a G1 content review only; "
            "no source authentication, human rights authorization, M2 Gold admission, source-family split, "
            "or training eligibility is created."
        ),
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suggestions", type=Path, required=True)
    parser.add_argument("--cc0", type=Path, required=True)
    parser.add_argument("--cc-by-sa", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--units-output", type=Path)
    parser.add_argument("--budget-cny", type=float, required=True)
    parser.add_argument("--max-output-tokens", type=int, default=768)
    parser.add_argument("--unit-limit", type=int, default=13)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    manifest_raw = args.manifest.read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise G1ClaimReviewError("acquisition manifest must be a JSON object")
    acquisition_manifest_sha256 = _sha256(manifest_raw)
    suggestions_raw = _read_jsonl(args.suggestions)
    queue_rows = _read_jsonl(args.cc0) + _read_jsonl(args.cc_by_sa)
    units = build_review_units(suggestions=suggestions_raw, queue_rows=queue_rows)
    if args.units_output:
        args.units_output.parent.mkdir(parents=True, exist_ok=True)
        args.units_output.write_text(
            "".join(json.dumps(unit, ensure_ascii=False, sort_keys=True) + "\n" for unit in units),
            encoding="utf-8",
        )
    queue_manifest_sha256 = _sha256(_canonical_json({
        "acquisition_manifest_sha256": acquisition_manifest_sha256,
        "grouping_policy": GROUPS,
        "unit_digests": {unit["case_id"]: _queue_task_digest(unit) for unit in units},
    }))
    # The configured provider is checked before the first paid request.
    provider = OpenAICompatibleChatProvider.from_environment("REVIEWER_A")
    if provider.max_output_tokens is None:
        raise G1ClaimReviewError("M19_AI_MAX_OUTPUT_TOKENS must be set for bounded G1 execution")
    summary = execute_g1_claim_reviews(
        units=units,
        output_path=args.output,
        journal_path=args.journal,
        queue_manifest_sha256=queue_manifest_sha256,
        provider=provider,
        budget_cny=args.budget_cny,
        max_output_tokens=args.max_output_tokens,
        unit_limit=args.unit_limit,
        resume=args.resume,
    )
    summary["acquisition_manifest_sha256"] = acquisition_manifest_sha256
    summary["suggestion_count"] = len(suggestions_raw)
    summary["request_file"] = "pinned-by-workflow"
    summary["unit_limit_this_run"] = args.unit_limit
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
