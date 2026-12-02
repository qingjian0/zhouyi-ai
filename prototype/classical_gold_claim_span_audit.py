"""Audit reused classical claim suggestions against immutable M1 UTF-8 bytes.

This is an integrity audit only. It does not review claim semantics, verify an
edition/witness, authorize reuse, create M2 annotations, or admit Gold.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.observation_contract import EvidenceRef


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def audit_claim_suggestions(
    suggestions_path: str | Path,
    m1_database_path: str | Path,
) -> dict[str, Any]:
    """Re-resolve every suggested M1 quote span and report duplicates/overlaps."""
    source_path = Path(suggestions_path).resolve()
    database_path = Path(m1_database_path).resolve()
    if not source_path.is_file() or not database_path.is_file():
        raise FileNotFoundError("suggestions JSONL and M1 SQLite database must both exist")

    rows = _read_jsonl(source_path)
    if not rows:
        raise ValueError("suggestions JSONL is empty")
    resolver = SQLiteEvidenceRefResolver(database_path)
    verified_documents: set[str] = set()
    source_counts: Counter[str] = Counter()
    work_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()
    checked: list[dict[str, Any]] = []
    seen_suggestion_ids: set[str] = set()
    locations: dict[tuple[str, int, int], list[str]] = defaultdict(list)
    intervals: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

    for index, row in enumerate(rows):
        suggestion_id = row.get("suggestion_id")
        if not isinstance(suggestion_id, str) or not suggestion_id.strip():
            raise ValueError(f"suggestions[{index}] has no suggestion_id")
        if suggestion_id in seen_suggestion_ids:
            raise ValueError(f"duplicate suggestion_id: {suggestion_id}")
        seen_suggestion_ids.add(suggestion_id)
        if row.get("schema_version") != "classical-existing-claim-suggestion-v1":
            raise ValueError(f"{suggestion_id}: unsupported suggestion schema")
        if row.get("suggestion_status") != "unreviewed_candidate_reuse":
            raise ValueError(f"{suggestion_id}: suggestion is not marked unreviewed")
        if row.get("gold_admitted") is not False or row.get("training_eligible") is not False:
            raise ValueError(f"{suggestion_id}: candidate has an unsafe admission flag")

        span = row.get("m1_quote_span")
        if not isinstance(span, dict):
            raise ValueError(f"{suggestion_id}: missing m1_quote_span")
        document_id = span.get("document_id")
        start, end = span.get("byte_start"), span.get("byte_end")
        if (not isinstance(document_id, str) or not document_id
                or isinstance(start, bool) or not isinstance(start, int)
                or isinstance(end, bool) or not isinstance(end, int)
                or start < 0 or end <= start):
            raise ValueError(f"{suggestion_id}: invalid document or byte offsets")
        if document_id not in verified_documents:
            resolver.verify_document_manifest(document_id)
            verified_documents.add(document_id)

        refs = span.get("m1_evidence_spans")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"{suggestion_id}: no M1 evidence references")
        cursor = start
        assembled = bytearray()
        normalized_refs = []
        for ref_index, raw_ref in enumerate(refs):
            if not isinstance(raw_ref, dict):
                raise ValueError(f"{suggestion_id}: invalid M1 reference {ref_index}")
            try:
                reference = EvidenceRef(
                    document_id=raw_ref["document_id"],
                    chunk_id=raw_ref["chunk_id"],
                    content_sha256=raw_ref["content_sha256"],
                    byte_start=raw_ref["byte_start"],
                    byte_end=raw_ref["byte_end"],
                    source_version=raw_ref["source_version"],
                )
                span_start = raw_ref["span_byte_start"]
                span_end = raw_ref["span_byte_end"]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{suggestion_id}: malformed M1 reference {ref_index}") from exc
            if reference.document_id != document_id:
                raise ValueError(f"{suggestion_id}: M1 reference belongs to another document")
            if (isinstance(span_start, bool) or not isinstance(span_start, int)
                    or isinstance(span_end, bool) or not isinstance(span_end, int)):
                raise ValueError(f"{suggestion_id}: invalid overlap byte offsets")
            expected_start = max(start, reference.byte_start)
            expected_end = min(end, reference.byte_end)
            if span_start != expected_start or span_end != expected_end or span_start != cursor:
                raise ValueError(f"{suggestion_id}: M1 references are not the exact contiguous span coverage")
            resolved = resolver.resolve(reference)
            if resolved.reference != reference:
                raise ValueError(f"{suggestion_id}: resolver returned a different M1 reference")
            chunk_raw = resolved.text.encode("utf-8")
            local_start = span_start - reference.byte_start
            local_end = span_end - reference.byte_start
            selected = chunk_raw[local_start:local_end]
            if len(selected) != span_end - span_start:
                raise ValueError(f"{suggestion_id}: invalid UTF-8 byte slice")
            if _sha256(selected) != raw_ref.get("span_sha256"):
                raise ValueError(f"{suggestion_id}: M1 subspan digest mismatch")
            assembled.extend(selected)
            normalized_refs.append(reference)
            cursor = span_end

        actual = bytes(assembled)
        try:
            actual_text = actual.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{suggestion_id}: quote span is not valid UTF-8") from exc
        if cursor != end or len(actual) != end - start:
            raise ValueError(f"{suggestion_id}: M1 chunks do not cover the complete quote span")
        if _sha256(actual) != span.get("span_sha256"):
            raise ValueError(f"{suggestion_id}: quote span SHA-256 mismatch")
        if _sha256(actual) != row.get("quote_sha256"):
            raise ValueError(f"{suggestion_id}: quote_sha256 does not match the M1 bytes")
        if actual_text != row.get("matched_m1_source_text"):
            raise ValueError(f"{suggestion_id}: matched text differs from immutable M1 bytes")

        work_id = str(row.get("work_id") or "unknown")
        license_id = str(row.get("license_id") or "unknown")
        method = str(row.get("match_method") or "unknown")
        source_counts[document_id] += 1
        work_counts[work_id] += 1
        license_counts[license_id] += 1
        match_counts[method] += 1
        locations[(document_id, start, end)].append(suggestion_id)
        intervals[document_id].append((start, end, suggestion_id))
        checked.append({
            "suggestion_id": suggestion_id,
            "work_id": work_id,
            "license_id": license_id,
            "document_id": document_id,
            "byte_start": start,
            "byte_end": end,
            "span_sha256": _sha256(actual),
            "match_method": method,
            "verified": True,
            "matched_m1_source_text": actual_text,
            "m1_chunk_count": len(normalized_refs),
        })

    exact_duplicate_groups = [
        {"document_id": document_id, "byte_start": start, "byte_end": end,
         "suggestion_ids": sorted(ids)}
        for (document_id, start, end), ids in sorted(locations.items())
        if len(ids) > 1
    ]
    overlap_groups = []
    for document_id, entries in intervals.items():
        ordered = sorted(entries)
        active: list[tuple[int, int, str]] = []
        for current in ordered:
            active = [item for item in active if item[1] > current[0]]
            for previous in active:
                if (previous[0], previous[1]) != (current[0], current[1]):
                    overlap_groups.append({
                        "document_id": document_id,
                        "left_suggestion_id": previous[2],
                        "left_span": [previous[0], previous[1]],
                        "right_suggestion_id": current[2],
                        "right_span": [current[0], current[1]],
                    })
            active.append(current)

    summary = {
        "schema_version": "classical-gold-claim-m1-span-audit-v1",
        "suggestion_count": len(rows),
        "verified_count": len(checked),
        "failed_count": 0,
        "verified_document_count": len(verified_documents),
        "works": dict(sorted(work_counts.items())),
        "licenses": dict(sorted(license_counts.items())),
        "match_methods": dict(sorted(match_counts.items())),
        "exact_duplicate_span_group_count": len(exact_duplicate_groups),
        "overlap_pair_count": len(overlap_groups),
        "exact_duplicate_span_groups": exact_duplicate_groups,
        "overlap_pairs": overlap_groups,
        "claims_semantically_reviewed": 0,
        "source_witnesses_authenticated": 0,
        "human_rights_receipts": 0,
        "m2_gold_spans_admitted": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
        "claim_boundary": (
            "This audit proves only that each suggested quote span resolves to the "
            "exact immutable M1 UTF-8 bytes with matching chunk and span digests. "
            "It does not validate claim semantics, edition/witness authenticity, "
            "licensing rights, M19 review, M2 Gold annotation, or training eligibility."
        ),
        "suggestions": checked,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suggestions", required=True, type=Path)
    parser.add_argument("--m1-database", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_claim_suggestions(args.suggestions, args.m1_database)
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
