"""Bind existing unreviewed classical claim proposals to exact M1 source spans.

This adapter reuses the repository's existing 43-record/52-claim candidate
corpus. It performs exact text matching only; it does not review or promote
claims and never creates Gold labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _target_work_id(title: Any) -> str | None:
    if not isinstance(title, str):
        return None
    value = title.strip()
    if value.startswith("周易·"):
        return "zhouyi_shiyi"
    if value.startswith(("墨子", "墨经")):
        return "mozi"
    if value.startswith("荀子"):
        return "xunzi"
    if value.startswith("庄子"):
        return "zhuangzi"
    if value.startswith("吕氏春秋·"):
        return "lvshi_chunqiu"
    if value.startswith("管子"):
        return "guan_zi"
    if value.startswith("韩非子"):
        return "hanfeizi"
    if value.startswith("论语"):
        return "lunyu"
    if value.startswith("孟子"):
        return "mengzi"
    if value.startswith("尚书"):
        return "shangshu"
    if value.startswith("诗经"):
        return "shijing"
    if value.startswith("中庸"):
        return "zhongyong"
    if value.startswith("礼记"):
        return "liji"
    if value.startswith("左传"):
        return "zuozhuan"
    if value.startswith(("老子", "道德经")):
        return "laozi"
    if value == "周易":
        return "zhouyi_jing"
    return None


def _read_queue_rows(queue_dir: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for filename in ("cc0.jsonl", "cc_by_sa_4.0.jsonl"):
        path = queue_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"review queue cohort not found: {path}")
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = row.get("case_id")
            if not isinstance(case_id, str) or not case_id.strip() or case_id in seen:
                raise ValueError(f"invalid or duplicate review queue case_id in {filename}:{line_number}")
            seen.add(case_id)
            text = row.get("text")
            raw = text.encode("utf-8") if isinstance(text, str) else b""
            if not raw or _sha256(raw) != row.get("text_sha256"):
                raise ValueError(f"review queue text digest mismatch: {case_id}")
            span = row.get("m1_record_span")
            if not isinstance(span, dict) or int(span.get("byte_end", -1)) - int(span.get("byte_start", -1)) != len(raw):
                raise ValueError(f"review queue M1 record span mismatch: {case_id}")
            rows.append(row)
    return rows


def _exact_occurrences(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    return [match.start() for match in re.finditer(re.escape(needle), haystack)]


def _quote_m1_spans(row: dict[str, Any], quote: str) -> dict[str, Any]:
    quote_raw = quote.encode("utf-8")
    source_raw = row["text"].encode("utf-8")
    character_start = row["text"].find(quote)
    if character_start < 0 or row["text"].count(quote) != 1:
        raise ValueError("quote must occur exactly once in the matched M1 candidate record")
    local_start = len(row["text"][:character_start].encode("utf-8"))
    local_end = local_start + len(quote_raw)
    record_start = int(row["m1_record_span"]["byte_start"])
    absolute_start = record_start + local_start
    absolute_end = record_start + local_end
    refs = []
    cursor = absolute_start
    for ref in row["m1_evidence_refs"]:
        overlap_start = max(absolute_start, int(ref["byte_start"]))
        overlap_end = min(absolute_end, int(ref["byte_end"]))
        if overlap_end <= overlap_start:
            continue
        if overlap_start != cursor:
            raise ValueError("M1 evidence references do not contiguously cover matched claim quote")
        slice_start = overlap_start - record_start
        slice_end = overlap_end - record_start
        selected = source_raw[slice_start:slice_end]
        refs.append({
            **ref,
            "span_byte_start": overlap_start,
            "span_byte_end": overlap_end,
            "span_sha256": _sha256(selected),
        })
        cursor = overlap_end
    if cursor != absolute_end or source_raw[local_start:local_end] != quote_raw:
        raise ValueError("matched claim quote does not resolve to exact M1 bytes")
    return {
        "document_id": row["m1_record_span"]["document_id"],
        "byte_start": absolute_start,
        "byte_end": absolute_end,
        "span_sha256": _sha256(quote_raw),
        "m1_evidence_spans": refs,
    }


def build_existing_claim_reuse(
    *,
    review_queue_dir: str | Path,
    existing_corpus_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Exact-match existing unreviewed claim proposals against the 16-book M1 queue."""
    queue_dir = Path(review_queue_dir)
    corpus_path = Path(existing_corpus_path)
    destination = Path(output_dir) if output_dir is not None else queue_dir
    if not corpus_path.is_file():
        raise FileNotFoundError(f"existing classical corpus not found: {corpus_path}")
    queue_rows = _read_queue_rows(queue_dir)
    queue_by_work: dict[str, list[dict[str, Any]]] = {}
    for row in queue_rows:
        queue_by_work.setdefault(row["work_id"], []).append(row)

    corpus_raw = corpus_path.read_bytes()
    corpus = json.loads(corpus_raw.decode("utf-8"))
    if not isinstance(corpus, list):
        raise ValueError("existing classical corpus must be a JSON array")

    suggestions = []
    audit = []
    totals = {
        "corpus_record_count": len(corpus),
        "corpus_claim_count": 0,
        "target_scope_record_count": 0,
        "target_scope_claim_count": 0,
        "exact_match_record_count": 0,
        "exact_match_claim_count": 0,
        "unmatched_record_count": 0,
        "ambiguous_record_count": 0,
        "outside_16_book_scope_record_count": 0,
    }

    for source_record in corpus:
        if not isinstance(source_record, dict):
            raise ValueError("existing classical corpus contains a non-object record")
        record_id = str(source_record.get("record_id") or "")
        work_title = str((source_record.get("work") or {}).get("title") or "")
        excerpt = source_record.get("text")
        claims = source_record.get("claims")
        if not isinstance(claims, list):
            raise ValueError(f"existing candidate record has no claims list: {record_id}")
        totals["corpus_claim_count"] += len(claims)
        work_id = _target_work_id(work_title)
        if work_id is None:
            totals["outside_16_book_scope_record_count"] += 1
            audit.append({
                "source_record_id": record_id,
                "work_title": work_title,
                "status": "outside_16_book_scope",
                "claim_count": len(claims),
                "matched_review_task_case_ids": [],
            })
            continue
        totals["target_scope_record_count"] += 1
        totals["target_scope_claim_count"] += len(claims)
        if not isinstance(excerpt, str) or not excerpt.strip():
            totals["unmatched_record_count"] += 1
            audit.append({
                "source_record_id": record_id,
                "work_title": work_title,
                "work_id": work_id,
                "status": "empty_or_missing_excerpt",
                "claim_count": len(claims),
                "matched_review_task_case_ids": [],
            })
            continue

        matches = []
        for row in queue_by_work.get(work_id, []):
            for char_start in _exact_occurrences(row["text"], excerpt):
                matches.append((row, char_start))
        if len(matches) == 0:
            totals["unmatched_record_count"] += 1
            audit.append({
                "source_record_id": record_id,
                "work_title": work_title,
                "work_id": work_id,
                "status": "no_exact_m1_match",
                "claim_count": len(claims),
                "matched_review_task_case_ids": [],
            })
            continue
        if len(matches) > 1:
            totals["ambiguous_record_count"] += 1
            audit.append({
                "source_record_id": record_id,
                "work_title": work_title,
                "work_id": work_id,
                "status": "ambiguous_exact_m1_match",
                "claim_count": len(claims),
                "matched_review_task_case_ids": sorted({row["case_id"] for row, _ in matches}),
            })
            continue

        row, _ = matches[0]
        quote_span = _quote_m1_spans(row, excerpt)
        totals["exact_match_record_count"] += 1
        totals["exact_match_claim_count"] += len(claims)
        for index, claim in enumerate(claims):
            if not isinstance(claim, dict):
                raise ValueError(f"existing claim is not an object: {record_id}/{index}")
            claim_id = str(claim.get("claim_id") or f"{record_id}:claim:{index + 1}")
            suggestions.append({
                "schema_version": "classical-existing-claim-suggestion-v1",
                "suggestion_id": f"{record_id}:{claim_id}",
                "review_task_case_id": row["case_id"],
                "work_id": work_id,
                "work_title": work_title,
                "source_record_id": record_id,
                "source_locator": source_record.get("locator"),
                "license_id": row["license_id"],
                "quote": excerpt,
                "quote_sha256": _sha256(excerpt.encode("utf-8")),
                "m1_quote_span": quote_span,
                "existing_claim": claim,
                "existing_review_status": str(claim.get("review_status") or "unspecified"),
                "suggestion_status": "unreviewed_candidate_reuse",
                "gold_admitted": False,
                "training_eligible": False,
            })
        audit.append({
            "source_record_id": record_id,
            "work_title": work_title,
            "work_id": work_id,
            "status": "exact_m1_match",
            "claim_count": len(claims),
            "matched_review_task_case_ids": [row["case_id"]],
        })

    if totals["corpus_record_count"] != len(corpus):
        raise ValueError("existing corpus record count changed during alignment")
    destination.mkdir(parents=True, exist_ok=True)
    suggestions_payload = b"".join(_json_bytes(item) + b"\n" for item in suggestions)
    audit_payload = b"".join(_json_bytes(item) + b"\n" for item in audit)
    (destination / "existing_claim_suggestions.jsonl").write_bytes(suggestions_payload)
    (destination / "existing_claim_alignment_audit.jsonl").write_bytes(audit_payload)

    summary = {
        "schema_version": "classical-existing-claim-reuse-manifest-v1",
        "status": "unreviewed_suggestions_exactly_bound_to_m1",
        "existing_corpus_sha256": _sha256(corpus_raw),
        **totals,
        "suggestion_count": len(suggestions),
        "candidate_claims_reviewed": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
        "files": {
            "existing_claim_suggestions.jsonl": {
                "record_count": len(suggestions),
                "sha256": _sha256(suggestions_payload),
                "utf8_bytes": len(suggestions_payload),
            },
            "existing_claim_alignment_audit.jsonl": {
                "record_count": len(audit),
                "sha256": _sha256(audit_payload),
                "utf8_bytes": len(audit_payload),
            },
        },
        "policy": {
            "only_existing_repository_claims_reused": True,
            "exact_text_match_only": True,
            "ambiguous_matches_not_attached": True,
            "commentarial_and_non_target_sources_excluded": True,
            "claim_review_status_preserved": True,
            "no_auto_m19_annotations": True,
            "no_auto_gold_or_training_admission": True,
        },
    }
    (destination / "existing_claim_reuse_manifest.json").write_bytes(_json_bytes(summary) + b"\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-queue-dir", required=True)
    parser.add_argument("--existing-corpus", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    result = build_existing_claim_reuse(
        review_queue_dir=args.review_queue_dir,
        existing_corpus_path=args.existing_corpus,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
