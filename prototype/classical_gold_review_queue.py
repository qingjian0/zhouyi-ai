"""Build M19 review-task packets for the agreed 16 classical works.

The output is a review queue, never Gold. It reuses the pinned acquisition
manifest, immutable M1 chunks, and the existing M19 assessment state machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.observation_contract import EvidenceRef
from prototype.yixiang_annotation_adjudication import (
    ReviewPacket,
    SourceVerification,
    assess_review_packet,
)

TARGET_WORK_IDS = (
    "zhouyi_jing", "zhouyi_shiyi", "shangshu", "shijing",
    "lunyu", "mengzi", "zhongyong", "liji", "zuozhuan",
    "xunzi", "laozi", "zhuangzi", "mozi", "hanfeizi",
    "guan_zi", "lvshi_chunqiu",
)
LICENSE_FILES = {
    "CC0-1.0": "cc0.jsonl",
    "CC BY-SA 4.0": "cc_by_sa_4.0.jsonl",
    "CC-BY-SA-4.0": "cc_by_sa_4.0.jsonl",
}


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")


def _license_cohort(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"unsupported or missing source license cohort: {value!r}")
    declaration = value.strip()
    if declaration.startswith("CC0-1.0"):
        return "CC0-1.0"
    if declaration.startswith(("CC BY-SA 4.0", "CC-BY-SA-4.0")):
        return "CC BY-SA 4.0"
    raise ValueError(f"unsupported or missing source license cohort: {value!r}")


def _record_text_and_refs(
    *,
    resolver: SQLiteEvidenceRefResolver,
    database: Path,
    document_id: str,
    byte_start: int,
    byte_end: int,
) -> tuple[bytes, list[dict[str, Any]]]:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("candidate record has no M1 document ID")
    if (
        isinstance(byte_start, bool) or not isinstance(byte_start, int)
        or isinstance(byte_end, bool) or not isinstance(byte_end, int)
        or byte_start < 0 or byte_end <= byte_start
    ):
        raise ValueError("candidate record has an invalid M1 byte span")

    connection = sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
    try:
        state = connection.execute(
            "SELECT manifest_digest,complete FROM ingest_documents WHERE document_id=?",
            (document_id,),
        ).fetchone()
        if state is None or not bool(state[1]) or not isinstance(state[0], str):
            raise ValueError(f"M1 document is absent or incomplete: {document_id}")
        source_version = state[0]
        chunks = connection.execute(
            """SELECT chunk_id,byte_start,byte_end,content_sha256
               FROM evidence_chunks
               WHERE document_id=? AND byte_end>? AND byte_start<?
               ORDER BY ordinal""",
            (document_id, byte_start, byte_end),
        ).fetchall()
    finally:
        connection.close()

    cursor = byte_start
    assembled = bytearray()
    references: list[dict[str, Any]] = []
    for chunk_id, chunk_start, chunk_end, content_sha256 in chunks:
        overlap_start = max(byte_start, int(chunk_start))
        overlap_end = min(byte_end, int(chunk_end))
        if overlap_start != cursor or overlap_end <= overlap_start:
            raise ValueError(f"M1 chunks do not contiguously cover candidate span: {document_id}")
        reference = EvidenceRef(
            document_id=document_id,
            chunk_id=str(chunk_id),
            content_sha256=str(content_sha256),
            byte_start=int(chunk_start),
            byte_end=int(chunk_end),
            source_version=source_version,
        )
        resolved = resolver.resolve(reference)
        raw_chunk = resolved.text.encode("utf-8")
        local_start = overlap_start - int(chunk_start)
        local_end = overlap_end - int(chunk_start)
        selected = raw_chunk[local_start:local_end]
        if len(selected) != overlap_end - overlap_start:
            raise ValueError("M1 candidate slice has an invalid UTF-8 byte length")
        assembled.extend(selected)
        references.append({
            "document_id": reference.document_id,
            "chunk_id": reference.chunk_id,
            "content_sha256": reference.content_sha256,
            "byte_start": reference.byte_start,
            "byte_end": reference.byte_end,
            "source_version": reference.source_version,
        })
        cursor = overlap_end

    if cursor != byte_end or not references:
        raise ValueError(f"M1 chunks do not cover the complete candidate span: {document_id}")
    return bytes(assembled), references


def _source_review_warnings(
    work_id: str,
    work: dict[str, Any],
    record: dict[str, Any],
) -> list[str]:
    """Surface known corpus-quality risks directly in each human review packet."""
    warnings: list[str] = []
    audit = work.get("source_quality_audit")
    record_id = str(record.get("upstream_record_id") or "")

    if isinstance(audit, dict):
        status = audit.get("status")
        if isinstance(status, str) and status not in {"verified", "clean"}:
            warnings.append(f"work_source_quality_audit:{status}")
        missing_fields = audit.get("missing_edition_witness_fields")
        if isinstance(missing_fields, list) and missing_fields:
            warnings.append("edition_witness_page_locators_missing")
        for item in audit.get("merged_records", []):
            if isinstance(item, dict) and item.get("record_id") == record_id:
                warnings.append("record_contains_multiple_hexagram_sections")
        duplicate_hexagrams = audit.get("duplicate_hexagrams")
        if isinstance(duplicate_hexagrams, dict):
            for hexagram, record_ids in duplicate_hexagrams.items():
                if isinstance(record_ids, list) and record_id in record_ids:
                    warnings.append(f"duplicate_hexagram_occurrence:{hexagram}")
        if audit.get("ten_wing_titles_not_separate"):
            warnings.append("base_corpus_has_embedded_ten_wing_layers")

    if work_id == "zhouyi_shiyi":
        warnings.append("derived_ten_wings_require_independent_layer_and_witness_review")
    return sorted(set(warnings))


def _serialize_packet(packet: ReviewPacket) -> dict[str, Any]:
    source = packet.source
    return {
        "case_id": packet.case_id,
        "claim_kind": packet.claim_kind,
        "independence_group": packet.independence_group,
        "source": {
            "source_status": source.source_status,
            "work_id": source.work_id,
            "edition_id": source.edition_id,
            "witness_id": source.witness_id,
            "locator": source.locator,
            "transcription": source.transcription,
            "verification_refs": list(source.verification_refs),
            "verified_by": list(source.verified_by),
            "verification_note": source.verification_note,
        },
        "annotations": [],
        "adjudication": None,
    }


def build_classical_16_review_queue(
    *,
    candidate_manifest_path: str | Path,
    m1_database_path: str | Path,
    output_dir: str | Path,
    work_ids: Iterable[str] = TARGET_WORK_IDS,
) -> dict[str, Any]:
    """Create byte-bound, M19-pending review packets for selected source works."""
    manifest_path = Path(candidate_manifest_path)
    database_path = Path(m1_database_path)
    destination = Path(output_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"candidate manifest not found: {manifest_path}")
    if not database_path.is_file():
        raise FileNotFoundError(f"M1 evidence database not found: {database_path}")

    selected_ids = tuple(work_ids)
    if not selected_ids or len(selected_ids) != len(set(selected_ids)):
        raise ValueError("work_ids must be a non-empty sequence of unique IDs")
    unknown_ids = set(selected_ids) - set(TARGET_WORK_IDS)
    if unknown_ids:
        raise ValueError(f"work_ids are outside the agreed 16-book scope: {sorted(unknown_ids)}")

    manifest_raw = manifest_path.read_bytes()
    candidate = json.loads(manifest_raw.decode("utf-8"))
    works = candidate.get("works")
    if not isinstance(works, list):
        raise ValueError("candidate manifest must contain a works list")
    work_map = {}
    for work in works:
        if not isinstance(work, dict) or not isinstance(work.get("work_id"), str):
            raise ValueError("candidate manifest contains an invalid work")
        if work["work_id"] in work_map:
            raise ValueError(f"duplicate work_id in candidate manifest: {work['work_id']}")
        work_map[work["work_id"]] = work
    missing = [work_id for work_id in selected_ids if work_id not in work_map]
    if missing:
        raise ValueError(f"candidate manifest is missing agreed works: {missing}")

    resolver = SQLiteEvidenceRefResolver(database_path)
    cohorts: dict[str, list[dict[str, Any]]] = {
        "CC0-1.0": [], "CC BY-SA 4.0": [],
    }
    per_work: dict[str, int] = {}
    total_text_bytes = 0
    status_counts: Counter[str] = Counter()
    blocker_counts: Counter[str] = Counter()

    for work_id in selected_ids:
        work = work_map[work_id]
        records = work.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError(f"selected work has no candidate records: {work_id}")
        license_id = _license_cohort(work.get("upstream_license_declaration"))
        work_count = 0
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"{work_id} candidate record {index} is invalid")
            document_id = record.get("m1_document_id") or work.get("m1_document_id")
            byte_start = record.get("m1_byte_start", 0)
            byte_end = record.get("m1_byte_end", record.get("utf8_bytes"))
            raw, m1_refs = _record_text_and_refs(
                resolver=resolver,
                database=database_path,
                document_id=document_id,
                byte_start=byte_start,
                byte_end=byte_end,
            )
            expected_digest = record.get("m1_span_sha256") or record.get("text_sha256")
            expected_bytes = record.get("utf8_bytes")
            if not isinstance(expected_digest, str) or _sha256(raw) != expected_digest:
                raise ValueError(f"M1 candidate text digest mismatch: {work_id}/{index}")
            if expected_bytes is not None and len(raw) != int(expected_bytes):
                raise ValueError(f"M1 candidate text byte count mismatch: {work_id}/{index}")
            text = raw.decode("utf-8")
            if not text.strip():
                raise ValueError(f"empty source text cannot become a review task: {work_id}/{index}")

            upstream_record_id = str(
                record.get("upstream_record_id")
                or record.get("wing_key")
                or f"{work_id}:{index + 1}"
            )
            metadata = record.get("upstream_metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            locator = str(
                record.get("chapter")
                or record.get("subchapter")
                or record.get("title")
                or record.get("wing_key")
                or upstream_record_id
            )
            text_layer = str(
                metadata.get("category")
                or record.get("title")
                or work.get("layer_status")
                or "unclassified_candidate_layer"
            )
            commit = str(work.get("upstream_commit") or "pinned-commit-unavailable")
            source_family = str(work.get("source_family") or "unknown-source-family")
            source_uri = str(work.get("upstream_url") or "")
            source_path = str(work.get("upstream_raw_path") or work.get("path") or upstream_record_id)
            case_id = f"classical16:{work_id}:{upstream_record_id}"
            source_quality_warnings = _source_review_warnings(work_id, work, record)
            note = (
                "Candidate text only. M1 immutable chunk bytes and the exact record span "
                "were hash-verified during queue generation. The upstream edition/witness, "
                "transcription fidelity, textual layer, and semantic claims have not been "
                "independently reviewed. This packet is not Gold and is not training-authorized."
            )
            if source_quality_warnings:
                note += " Source-quality warnings: " + "; ".join(source_quality_warnings) + "."
            packet = ReviewPacket(
                case_id=case_id,
                claim_kind="pending_claim_extraction",
                independence_group=f"work:{work_id}",
                source=SourceVerification(
                    source_status="unverified_transcription",
                    work_id=work_id,
                    edition_id=f"pending-edition:{work_id}:{commit}",
                    witness_id=source_path,
                    locator=locator,
                    transcription=text,
                    verification_refs=(),
                    verified_by=(),
                    verification_note=note,
                ),
                annotations=(),
                adjudication=None,
            )
            assessment = assess_review_packet(packet)
            status_counts[assessment.status.value] += 1
            blocker_counts.update(assessment.blockers)
            row = {
                "schema_version": "classical-16-m19-review-task-v1",
                "case_id": case_id,
                "work_id": work_id,
                "work_title": str(work.get("title") or work_id),
                "source_family": source_family,
                "upstream_commit": commit,
                "upstream_url": source_uri,
                "upstream_source_path": source_path,
                "license_id": license_id,
                "textual_layer_candidate": text_layer,
                "layer_status": str(work.get("layer_status") or "candidate_layer_unreviewed"),
                "source_quality_audit": (
                    work.get("source_quality_audit")
                    if isinstance(work.get("source_quality_audit"), dict) else None
                ),
                "source_review_warnings": source_quality_warnings,
                "upstream_record_id": upstream_record_id,
                "locator_candidate": locator,
                "text": text,
                "text_sha256": _sha256(raw),
                "utf8_bytes": len(raw),
                "m1_record_span": {
                    "document_id": document_id,
                    "byte_start": int(byte_start),
                    "byte_end": int(byte_end),
                    "span_sha256": _sha256(raw),
                },
                "m1_evidence_refs": m1_refs,
                "m19_packet": _serialize_packet(packet),
                "m19_assessment": {
                    "status": assessment.status.value,
                    "reviewer_ids": list(assessment.reviewer_ids),
                    "disagreement_fields": list(assessment.disagreement_fields),
                    "blockers": list(assessment.blockers),
                    "gold_eligible": assessment.gold_eligible,
                },
                "gold_admitted": False,
                "training_eligible": False,
            }
            cohorts[license_id].append(row)
            work_count += 1
            total_text_bytes += len(raw)
        per_work[work_id] = work_count

    if any(per_work.get(work_id, 0) < 1 for work_id in selected_ids):
        raise ValueError("every selected work must contribute at least one review task")
    if any(row["m19_assessment"]["gold_eligible"] for rows in cohorts.values() for row in rows):
        raise ValueError("unreviewed source packets must never be Gold eligible")

    destination.mkdir(parents=True, exist_ok=True)
    file_manifest = {}
    for license_id, filename in LICENSE_FILES.items():
        if license_id not in cohorts:
            continue
        rows = cohorts[license_id]
        if not rows:
            continue
        payload = b"".join(_json_bytes(row) + b"\n" for row in rows)
        path = destination / filename
        path.write_bytes(payload)
        file_manifest[filename] = {
            "license_id": license_id,
            "record_count": len(rows),
            "sha256": _sha256(payload),
            "utf8_bytes": len(payload),
            "work_ids": sorted({row["work_id"] for row in rows}),
        }

    summary = {
        "schema_version": "classical-16-m19-review-queue-manifest-v1",
        "queue_id": "zhouyi-ai.classical-16-m19-review-queue-v1",
        "status": "pending_ai_review_and_source_verification_not_gold",
        "candidate_manifest_sha256": _sha256(manifest_raw),
        "target_work_ids": list(selected_ids),
        "work_count": len(selected_ids),
        "record_count": sum(per_work.values()),
        "total_source_text_utf8_bytes": total_text_bytes,
        "m1_verified_record_count": sum(per_work.values()),
        "m19_pending_packet_count": sum(per_work.values()),
        "m19_status_counts": dict(sorted(status_counts.items())),
        "m19_blocker_counts": dict(sorted(blocker_counts.items())),
        "per_work_record_counts": per_work,
        "license_cohorts": {
            license_id: {
                "record_count": len(rows),
                "work_count": len({row["work_id"] for row in rows}),
                "work_ids": sorted({row["work_id"] for row in rows}),
                "file": LICENSE_FILES[license_id],
            }
            for license_id, rows in cohorts.items() if rows
        },
        "files": file_manifest,
        "ai_reviews_completed": 0,
        "ai_adjudicated_records": 0,
        # Backward-compatible legacy counter consumed by existing workflows.
        # It counts no completed human reviews and remains zero after AI migration.
        "independent_reviews_completed": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
        "policy": {
            "existing_m1_chunks_reused": True,
            "existing_m19_state_machine_reused": True,
            "candidate_text_is_not_edition_verified": True,
            "ai_claim_proposals_require_two_blind_reviews_and_adjudication": True,
            "human_content_review_required": False,
            "source_verification_remains_required": True,
            "source_rights_authorization_remains_separate": True,
            "unreviewed_spans_are_not_negative_examples": True,
            "license_cohorts_are_physically_separate": True,
            "zhouyi_and_ten_wings_remain_distinct_textual_layers": True,
        },
    }
    (destination / "manifest.json").write_bytes(_json_bytes(summary) + b"\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--m1-database", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--work-ids",
        default=",".join(TARGET_WORK_IDS),
        help="comma-separated subset of the agreed 16 work IDs",
    )
    args = parser.parse_args()
    work_ids = tuple(item.strip() for item in args.work_ids.split(",") if item.strip())
    result = build_classical_16_review_queue(
        candidate_manifest_path=args.candidate_manifest,
        m1_database_path=args.m1_database,
        output_dir=args.output_dir,
        work_ids=work_ids,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
