"""Build M19-pending review packets for the pinned NoPuzzle Zhouyi witness.

Each layer-scoped candidate is bound to exact M1 UTF-8 bytes. This does not
authenticate the historical witness, complete AI review, adjudicate, clear
training rights, or admit Gold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from prototype.classical_gold_review_queue import _record_text_and_refs
from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.yixiang_annotation_adjudication import (
    ReviewPacket,
    SourceVerification,
    assess_review_packet,
)

LICENSE_ID = "CC BY-SA 4.0"
SOURCE_FAMILY = "nopuzzle_zhiyi_wikisource"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_nopuzzle_zhouyi_m19_queue(*, candidate_manifest_path: str | Path,
                                    m1_database_path: str | Path,
                                    output_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(candidate_manifest_path)
    database_path = Path(m1_database_path)
    destination = Path(output_dir)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"NoPuzzle M1 manifest not found: {manifest_path}")
    if not database_path.is_file():
        raise FileNotFoundError(f"M1 evidence database not found: {database_path}")

    manifest_raw = manifest_path.read_bytes()
    candidate = json.loads(manifest_raw.decode("utf-8"))
    if candidate.get("status") != "m1_candidate_evidence_only":
        raise ValueError("NoPuzzle manifest is not an M1 candidate-only manifest")
    if candidate.get("source_family_id") != SOURCE_FAMILY:
        raise ValueError("unexpected NoPuzzle source family")
    if candidate.get("license_id") != "CC-BY-SA-4.0":
        raise ValueError("unexpected NoPuzzle license cohort")
    if candidate.get("m1_ingested") is not True:
        raise ValueError("NoPuzzle candidate manifest does not confirm M1 ingestion")
    layers = candidate.get("layers")
    if not isinstance(layers, list) or len(layers) != 12:
        raise ValueError("NoPuzzle manifest must contain 12 separated text layers")

    resolver = SQLiteEvidenceRefResolver(database_path)
    rows: list[dict[str, Any]] = []
    layer_counts: dict[str, int] = {}
    status_counts: Counter[str] = Counter()
    blocker_counts: Counter[str] = Counter()
    revision_ids: set[int] = set()

    for layer in layers:
        layer_id = layer.get("layer_id")
        records = layer.get("records")
        document_id = layer.get("m1_document_id")
        if not isinstance(layer_id, str) or not layer_id:
            raise ValueError("NoPuzzle layer has no stable layer ID")
        if not isinstance(records, list) or not records:
            raise ValueError(f"NoPuzzle layer has no records: {layer_id}")
        if not isinstance(document_id, str) or not document_id:
            raise ValueError(f"NoPuzzle layer has no M1 document: {layer_id}")
        resolver.verify_document_manifest(document_id)

        for record in records:
            start, end = record.get("m1_byte_start"), record.get("m1_byte_end")
            if (isinstance(start, bool) or not isinstance(start, int)
                    or isinstance(end, bool) or not isinstance(end, int)
                    or start < 0 or end <= start):
                raise ValueError(f"invalid M1 record byte span: {layer_id}")
            raw, evidence_refs = _record_text_and_refs(
                resolver=resolver, database=database_path, document_id=document_id,
                byte_start=start, byte_end=end,
            )
            expected_digest = record.get("m1_span_sha256")
            if not isinstance(expected_digest, str) or _sha256(raw) != expected_digest:
                raise ValueError(f"M1 record digest mismatch: {layer_id}/{record.get('upstream_record_id')}")
            if len(raw) != record.get("utf8_bytes"):
                raise ValueError(f"M1 record byte count mismatch: {layer_id}/{record.get('upstream_record_id')}")
            text = raw.decode("utf-8", errors="strict")
            if not text.strip():
                raise ValueError(f"empty NoPuzzle text cannot become an M19 task: {layer_id}")

            segments = record.get("segments")
            if not isinstance(segments, list) or not segments:
                raise ValueError(f"NoPuzzle record has no field-level byte map: {layer_id}")
            verified_segments = []
            for segment in segments:
                seg_start, seg_end = segment.get("m1_byte_start"), segment.get("m1_byte_end")
                segment_text = segment.get("text")
                if (isinstance(seg_start, bool) or not isinstance(seg_start, int)
                        or isinstance(seg_end, bool) or not isinstance(seg_end, int)
                        or seg_start < start or seg_end > end or seg_end <= seg_start
                        or not isinstance(segment_text, str)):
                    raise ValueError(f"invalid M1 segment byte span: {layer_id}")
                segment_raw = segment_text.encode("utf-8")
                if raw[seg_start - start:seg_end - start] != segment_raw:
                    raise ValueError(f"M1 segment bytes do not match source text: {layer_id}")
                if _sha256(segment_raw) != segment.get("span_sha256"):
                    raise ValueError(f"M1 segment digest mismatch: {layer_id}")
                verified_segments.append({
                    "field": segment.get("field"), "position": segment.get("position"),
                    "text": segment_text, "byte_start": seg_start, "byte_end": seg_end,
                    "span_sha256": segment.get("span_sha256"),
                })

            record_id = str(record.get("upstream_record_id") or "")
            locator = str(record.get("locator") or record_id)
            revision_id = record.get("source_revision_id")
            if not record_id or isinstance(revision_id, bool) or not isinstance(revision_id, int):
                raise ValueError(f"NoPuzzle record lacks stable source-page identity: {layer_id}")
            revision_ids.add(revision_id)
            source_file = str(layer.get("source_file") or "")
            source_commit = str(layer.get("source_commit") or "")
            source_edition = str(layer.get("source_edition") or "edition-unverified")
            source_url = str(record.get("source_revision_url") or "")
            note = (
                "M1 bytes and field-level UTF-8 offsets/digests were verified. "
                "The upstream source-recorded label establishes fixed-revision traceability only; "
                "edition authentication and transcription fidelity remain unverified. "
                "This packet is not Gold or training-authorized. CC BY-SA 4.0 applies to "
                "the digital transcription; exact training-use authorization is a separate gate."
            )
            packet = ReviewPacket(
                case_id=f"nopuzzle-zhouyi:{layer_id}:{record_id}",
                claim_kind="pending_claim_extraction",
                independence_group=f"source-family:{SOURCE_FAMILY}",
                source=SourceVerification(
                    source_status="unverified_transcription",
                    work_id="zhouyi_nopuzzle_witness",
                    edition_id=f"candidate-edition:{source_edition}:{source_commit}",
                    witness_id=f"{source_file}:{record_id}",
                    locator=f"{locator} (Wikisource oldid {revision_id})",
                    transcription=text, verification_refs=(), verified_by=(),
                    verification_note=note,
                ),
                annotations=(), adjudication=None,
            )
            assessment = assess_review_packet(packet)
            status_counts[assessment.status.value] += 1
            blocker_counts.update(assessment.blockers)
            rows.append({
                "schema_version": "nopuzzle-zhouyi-m19-review-task-v1",
                "case_id": packet.case_id,
                "work_id": "zhouyi_nopuzzle_witness",
                "work_title": "NoPuzzle/zhiyi《周易》及十翼数字文本见证",
                "source_family": SOURCE_FAMILY,
                "source_repository": layer.get("source_repository"),
                "source_commit": source_commit,
                "source_file": source_file,
                "source_file_git_blob_sha1": layer.get("source_file_git_blob_sha1"),
                "source_file_url": layer.get("source_file_url"),
                "source_revision_id": revision_id,
                "source_revision_url": source_url,
                "source_edition_candidate": source_edition,
                "license_id": LICENSE_ID,
                "textual_layer_candidate": layer_id,
                "layer_title": layer.get("title"),
                "upstream_record_id": record_id,
                "locator_candidate": locator,
                "text": text,
                "text_sha256": _sha256(raw),
                "utf8_bytes": len(raw),
                "m1_record_span": {
                    "document_id": document_id, "byte_start": start,
                    "byte_end": end, "span_sha256": _sha256(raw),
                },
                "m1_segments": verified_segments,
                "m1_evidence_refs": evidence_refs,
                "m19_packet": {
                    "case_id": packet.case_id, "claim_kind": packet.claim_kind,
                    "independence_group": packet.independence_group,
                    "source": {
                        "source_status": packet.source.source_status,
                        "work_id": packet.source.work_id,
                        "edition_id": packet.source.edition_id,
                        "witness_id": packet.source.witness_id,
                        "locator": packet.source.locator,
                        "transcription": packet.source.transcription,
                        "verification_refs": [], "verified_by": [],
                        "verification_note": packet.source.verification_note,
                    },
                    "annotations": [], "adjudication": None,
                },
                "m19_assessment": {
                    "status": assessment.status.value,
                    "reviewer_ids": list(assessment.reviewer_ids),
                    "disagreement_fields": list(assessment.disagreement_fields),
                    "blockers": list(assessment.blockers),
                    "gold_eligible": assessment.gold_eligible,
                },
                "gold_admitted": False, "training_eligible": False,
            })

        layer_counts[layer_id] = len(records)

    expected_count = candidate.get("record_count")
    if len(rows) != expected_count or sum(layer_counts.values()) != expected_count:
        raise ValueError("NoPuzzle M19 queue count does not match the M1 candidate manifest")
    if any(row["m19_assessment"]["gold_eligible"] for row in rows):
        raise ValueError("unreviewed NoPuzzle source packets must never be Gold eligible")

    destination.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_json_bytes(row) + b"\n" for row in rows)
    queue_path = destination / "cc_by_sa_4.0.jsonl"
    queue_path.write_bytes(payload)
    report = {
        "schema_version": "nopuzzle-zhouyi-m19-review-queue-v1",
        "queue_id": "zhouyi-ai.nopuzzle-zhouyi-m19-review-queue-v1",
        "status": "pending_ai_review_and_source_verification_not_gold",
        "candidate_manifest_sha256": _sha256(manifest_raw),
        "source_family_id": SOURCE_FAMILY, "source_family_count": 1,
        "source_revision_count": len(revision_ids),
        "layer_count": len(layer_counts),
        "layer_record_counts": dict(sorted(layer_counts.items())),
        "record_count": len(rows), "m1_verified_record_count": len(rows),
        "m19_pending_packet_count": len(rows),
        "total_source_text_utf8_bytes": sum(row["utf8_bytes"] for row in rows),
        "m19_status_counts": dict(sorted(status_counts.items())),
        "m19_blocker_counts": dict(sorted(blocker_counts.items())),
        "license_id": LICENSE_ID,
        "files": {queue_path.name: {
            "license_id": LICENSE_ID, "record_count": len(rows),
            "sha256": _sha256(payload), "utf8_bytes": len(payload),
        }},
        "ai_reviews_completed": 0, "ai_adjudicated_records": 0,
        "independent_reviews_completed": 0,
        "source_verification_complete": False, "training_rights_cleared": False,
        "gold_admitted": 0, "training_eligible": 0,
        "policy": {
            "existing_m1_documents_reused": True,
            "existing_m19_state_machine_reused": True,
            "source_recorded_is_not_source_authenticated": True,
            "single_source_family_not_independent_witnesses": True,
            "base_text_and_ten_wings_are_layer_separated": True,
            "two_blind_ai_reviews_and_separate_adjudication_pending": True,
            "source_specific_training_rights_receipt_pending": True,
            "candidate_records_are_not_gold_or_training_data": True,
        },
    }
    (destination / "manifest.json").write_bytes(_json_bytes(report) + b"\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", required=True)
    parser.add_argument("--m1-database", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    report = build_nopuzzle_zhouyi_m19_queue(
        candidate_manifest_path=args.candidate_manifest,
        m1_database_path=args.m1_database, output_dir=args.output_dir,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
