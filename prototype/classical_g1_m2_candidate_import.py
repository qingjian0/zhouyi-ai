"""Persist conditional G1 classical claim reviews as evidence-bound M2 candidates.

This importer writes UNKNOWN/UNRESOLVED SemanticUnitCandidate records to the
existing ZPCM M2 domain-event stream. It does not create Gold annotations,
rights receipts, source authentication, split manifests, or training records.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.m2_semantic_unit_store import PersistentSemanticUnitCandidateStore
from prototype.observation_contract import (
    EpistemicStatus, EvidenceRef, GroundingStatus, RecordEnvelope,
    SemanticUnitCandidate, TruthStatus, TypedAttribute, UnitKind,
    canonical_json,
)
from prototype.zpcm_memory import ZPCMMemory


class G1M2ImportError(ValueError):
    pass


ANNOTATION_FIELDS = (
    "decision", "claim", "text_layer", "shared_basis", "non_shared_basis",
    "scope_conditions", "required_invariants", "known_counterexamples",
    "causal_status", "evidence_refs", "rationale",
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canon(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise G1M2ImportError(f"{path}:{number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise G1M2ImportError(f"{path}:{number}: expected object")
        rows.append(value)
    return rows


def build_candidate(result, attestation, evidence_refs):
    if not evidence_refs:
        raise G1M2ImportError(f"{result['case_id']}: missing M1 evidence references")
    claim = result.get("claim")
    if not isinstance(claim, str) or not claim.strip():
        raise G1M2ImportError(f"{result['case_id']}: empty reviewed claim")
    surface_forms = tuple(dict.fromkeys(
        span["text"] for span in result["quote_spans"]
        if isinstance(span.get("text"), str) and span["text"].strip()
    ))
    if not surface_forms:
        raise G1M2ImportError(f"{result['case_id']}: no exact source quote")
    record_id = "classical-g1:" + result["group_id"]
    derivation_refs = (
        f"g1-case:{result['case_id']}",
        f"g1-request:{result['g1_request_sha256']}",
        f"g1-invocation:{attestation['invocation_id']}",
        f"g1-prompt:{attestation['prompt_sha256']}",
        f"g1-input:{attestation['input_sha256']}",
        f"g1-output:{attestation['output_sha256']}",
        *(f"g1-suggestion:{item}" for item in result["candidate_suggestion_ids"]),
    )
    envelope = RecordEnvelope(
        schema_version="m2-semantic-unit-candidate-v1",
        record_id=record_id,
        record_kind="SemanticUnitCandidate",
        producer="classical-g1-claim-review",
        producer_version="2026-12-03",
        recorded_at=attestation["reviewed_at"],
        scope="classical-g1-candidates",
        source_refs=evidence_refs,
        derivation_refs=derivation_refs,
    )
    attribute = TypedAttribute(
        name="g1_reviewed_proposition",
        value_type="text",
        value=claim,
        source_refs=evidence_refs,
    )
    return SemanticUnitCandidate(
        envelope=envelope,
        kind=UnitKind.UNKNOWN,
        surface_forms=surface_forms,
        typed_attributes=(attribute,),
        role_bindings=(),
        canonical_key=None,
        grounding_status=GroundingStatus.UNRESOLVED,
        epistemic_status=EpistemicStatus.UNKNOWN,
        extractor_confidence=None,
        source_reliability=None,
        truth_status=TruthStatus.UNKNOWN,
        calibrated_probability=None,
        ranking_score=None,
    )


def import_g1_candidates(
    *, g1_dir: Path, m1_database: Path, output_dir: Path,
    expected_g1_request_id: str | None = None,
    expected_acquisition_run_id: int | None = None,
) -> dict[str, Any]:
    required = ("g1-reviewed.jsonl", "g1-review-units.jsonl", "g1-invocations.jsonl", "summary.json")
    if any(not (g1_dir / name).is_file() for name in required):
        raise FileNotFoundError("G1 result artifact is incomplete")
    if not m1_database.is_file():
        raise FileNotFoundError("M1 SQLite database is missing")
    output_dir.mkdir(parents=True, exist_ok=True)

    request_files = sorted(g1_dir.glob("*.request.json"))
    if len(request_files) != 1:
        raise G1M2ImportError("G1 artifact must contain exactly one immutable request snapshot")
    request = json.loads(request_files[0].read_text(encoding="utf-8"))
    if expected_g1_request_id is not None and request.get("request_id") != expected_g1_request_id:
        raise G1M2ImportError("G1 artifact request ID does not match the pinned import request")
    if expected_acquisition_run_id is not None and request.get("acquisition_run_id") != expected_acquisition_run_id:
        raise G1M2ImportError("G1 artifact acquisition run ID does not match the pinned import request")
    results = read_jsonl(g1_dir / "g1-reviewed.jsonl")
    units = read_jsonl(g1_dir / "g1-review-units.jsonl")
    journal = read_jsonl(g1_dir / "g1-invocations.jsonl")
    summary = json.loads((g1_dir / "summary.json").read_text(encoding="utf-8"))
    if (
        len(results) != 13 or len(units) != 13 or len(journal) != 13
        or summary.get("total_review_units") != 13
        or summary.get("review_units_with_results") != 13
        or summary.get("completed_g1_reviews") != 13
        or summary.get("invocation_checkpoints") != 13
        or summary.get("decisions") != {"conditional": 13}
        or summary.get("provider") != "deepseek"
        or summary.get("configured_model") != "deepseek-flash"
        or summary.get("thinking_mode") != "disabled"
    ):
        raise G1M2ImportError("G1 artifact is not the exact 13-unit conditional cohort")

    by_result = {row["case_id"]: row for row in results}
    by_unit = {row["case_id"]: row for row in units}
    by_journal = {row["case_id"]: row for row in journal}
    if any(len(mapping) != 13 for mapping in (by_result, by_unit, by_journal)):
        raise G1M2ImportError("duplicate G1 case IDs")
    if set(by_result) != set(by_unit) or set(by_result) != set(by_journal):
        raise G1M2ImportError("G1 results, units and journal case IDs differ")

    resolver = SQLiteEvidenceRefResolver(m1_database)
    db = sqlite3.connect(f"file:{m1_database}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    verified_versions: dict[str, str] = {}
    candidates: list[SemanticUnitCandidate] = []
    sidecars: list[dict[str, Any]] = []
    used_suggestions: list[str] = []
    quote_count = 0

    try:
        for case_id in sorted(by_result):
            result, unit, journal_row = by_result[case_id], by_unit[case_id], by_journal[case_id]
            attestations = result.get("ai_review_attestations", [])
            if len(attestations) != 1:
                raise G1M2ImportError(f"{case_id}: expected one blind AI reviewer")
            att = attestations[0]
            annotation = {key: att.get("result", {}).get(key) for key in ANNOTATION_FIELDS}
            if (
                att.get("role") != "independent_reviewer"
                or att.get("prior_reviews_visible") is not False
                or att.get("provider") != "deepseek"
                or att.get("model_id") != "deepseek-flash"
                or att.get("invocation_id") != journal_row.get("invocation_id")
                or att.get("prompt_sha256") != journal_row.get("prompt_sha256")
                or att.get("input_sha256") != journal_row.get("input_sha256")
                or journal_row.get("result") != att.get("result")
                or sha(canon(annotation)) != att.get("output_sha256")
                or result.get("g1_request_sha256") != summary.get("request_sha256")
                or result.get("status") != "g1_ai_content_review_completed"
                or result.get("decision") != "conditional"
                or not result.get("scope_conditions")
                or result.get("gold_admitted") is not False
                or result.get("training_eligible") is not False
            ):
                raise G1M2ImportError(f"{case_id}: invalid G1 reviewer/journal binding or decision")

            source_text = unit.get("source_text")
            record_span = unit.get("m1_record_span")
            if not isinstance(source_text, str) or not isinstance(record_span, dict):
                raise G1M2ImportError(f"{case_id}: missing complete M1 source record")
            source_bytes = source_text.encode("utf-8")
            doc_id = record_span.get("document_id")
            if (
                not isinstance(doc_id, str)
                or isinstance(record_span.get("byte_start"), bool)
                or not isinstance(record_span.get("byte_start"), int)
                or isinstance(record_span.get("byte_end"), bool)
                or not isinstance(record_span.get("byte_end"), int)
                or record_span["byte_end"] - record_span["byte_start"] != len(source_bytes)
                or sha(source_bytes) != unit.get("text_sha256")
                or record_span.get("span_sha256") != unit.get("text_sha256")
            ):
                raise G1M2ImportError(f"{case_id}: source text does not match its absolute M1 record span")

            if doc_id not in verified_versions:
                verified_versions[doc_id] = resolver.verify_document_manifest(doc_id)
            ref_manifest = unit.get("m1_reference_manifest")
            if not isinstance(ref_manifest, list) or not ref_manifest:
                raise G1M2ImportError(f"{case_id}: canonical M1 reference manifest is empty")
            ref_map = {row["reference_id"]: row for row in ref_manifest}
            if len(ref_map) != len(ref_manifest):
                raise G1M2ImportError(f"{case_id}: duplicate M1 reference IDs")

            # Reassemble the full source-record span from its pinned M1 chunks,
            # not merely the smaller quoted spans used by the candidate claims.
            record_cursor = record_span["byte_start"]
            reconstructed_record = bytearray()
            for ref in sorted(ref_manifest, key=lambda row: (row["byte_start"], row["byte_end"])):
                if ref["document_id"] != doc_id or ref["source_version"] != verified_versions[doc_id]:
                    raise G1M2ImportError(f"{case_id}: source record includes a foreign M1 reference")
                a = max(record_span["byte_start"], ref["byte_start"])
                b = min(record_span["byte_end"], ref["byte_end"])
                if b <= a:
                    continue
                if a != record_cursor:
                    raise G1M2ImportError(f"{case_id}: full source record M1 chunks are not contiguous")
                chunk = db.execute(
                    """SELECT text_utf8,content_sha256,byte_start,byte_end
                       FROM evidence_chunks WHERE document_id=? AND chunk_id=?""",
                    (doc_id, ref["chunk_id"]),
                ).fetchone()
                if chunk is None:
                    raise G1M2ImportError(f"{case_id}: full source record M1 chunk is missing")
                chunk_bytes = bytes(chunk["text_utf8"])
                if (
                    sha(chunk_bytes) != ref["content_sha256"]
                    or chunk["content_sha256"] != ref["content_sha256"]
                    or chunk["byte_start"] != ref["byte_start"]
                    or chunk["byte_end"] != ref["byte_end"]
                ):
                    raise G1M2ImportError(f"{case_id}: full source record M1 chunk digest/bounds mismatch")
                reconstructed_record.extend(chunk_bytes[a-ref["byte_start"]:b-ref["byte_start"]])
                record_cursor = b
            if record_cursor != record_span["byte_end"] or bytes(reconstructed_record) != source_bytes:
                raise G1M2ImportError(f"{case_id}: full source text cannot be reconstructed from M1 chunks")

            ref_objects: dict[str, EvidenceRef] = {}
            for ref_id, row in ref_map.items():
                if row["document_id"] != doc_id or row["source_version"] != verified_versions[doc_id]:
                    raise G1M2ImportError(f"{case_id}: M1 reference is not on the current full manifest")
                ref_objects[ref_id] = EvidenceRef(
                    document_id=row["document_id"], chunk_id=row["chunk_id"],
                    content_sha256=row["content_sha256"], byte_start=row["byte_start"],
                    byte_end=row["byte_end"], source_version=row["source_version"],
                )

            result_spans = result.get("quote_spans", [])
            unit_spans = unit.get("quote_spans", [])
            if not result_spans or len(result_spans) != len(unit_spans):
                raise G1M2ImportError(f"{case_id}: G1 quote spans are missing or inconsistent")
            refs_used: set[str] = set()
            sidecar_spans = []
            for span, unit_span in zip(result_spans, unit_spans):
                for key in ("document_id", "byte_start", "byte_end", "span_sha256", "text",
                            "suggestion_ids", "evidence_reference_ids"):
                    if span.get(key) != unit_span.get(key):
                        raise G1M2ImportError(f"{case_id}: result/unit quote span mismatch")
                quote = span.get("text")
                start, end = span.get("byte_start"), span.get("byte_end")
                if not isinstance(quote, str) or not quote:
                    raise G1M2ImportError(f"{case_id}: empty quote")
                quote_bytes = quote.encode("utf-8")
                relative_start = start - record_span["byte_start"]
                relative_end = end - record_span["byte_start"]
                if (
                    isinstance(start, bool) or not isinstance(start, int)
                    or isinstance(end, bool) or not isinstance(end, int)
                    or end - start != len(quote_bytes)
                    or sha(quote_bytes) != span.get("span_sha256")
                    or span.get("document_id") != doc_id
                    or relative_start < 0 or relative_end > len(source_bytes)
                    or source_bytes[relative_start:relative_end] != quote_bytes
                ):
                    raise G1M2ImportError(f"{case_id}: quote not present at exact M1 absolute bytes")

                expected_ids = []
                subspans = []
                cursor = start
                for ref_id, ref in sorted(
                    ref_map.items(), key=lambda item: (item[1]["byte_start"], item[1]["byte_end"]),
                ):
                    if ref["document_id"] != doc_id:
                        continue
                    a, b = max(start, ref["byte_start"]), min(end, ref["byte_end"])
                    if b <= a:
                        continue
                    if a != cursor:
                        raise G1M2ImportError(f"{case_id}: M1 chunk subspans are not contiguous")
                    chunk = db.execute(
                        """SELECT text_utf8,content_sha256,byte_start,byte_end
                           FROM evidence_chunks WHERE document_id=? AND chunk_id=?""",
                        (doc_id, ref["chunk_id"]),
                    ).fetchone()
                    if chunk is None:
                        raise G1M2ImportError(f"{case_id}: M1 chunk is missing")
                    chunk_bytes = bytes(chunk["text_utf8"])
                    piece = chunk_bytes[a-ref["byte_start"]:b-ref["byte_start"]]
                    if (
                        sha(chunk_bytes) != ref["content_sha256"]
                        or chunk["content_sha256"] != ref["content_sha256"]
                        or chunk["byte_start"] != ref["byte_start"]
                        or chunk["byte_end"] != ref["byte_end"]
                        or len(piece) != b-a
                    ):
                        raise G1M2ImportError(f"{case_id}: M1 chunk checksum/bounds mismatch")
                    expected_ids.append(ref_id)
                    refs_used.add(ref_id)
                    subspans.append({
                        "reference_id": ref_id,
                        "evidence_ref": asdict(ref_objects[ref_id]),
                        "span_byte_start": a,
                        "span_byte_end": b,
                        "span_sha256": sha(piece),
                    })
                    cursor = b
                if cursor != end or expected_ids != span["evidence_reference_ids"]:
                    raise G1M2ImportError(f"{case_id}: exact M1 chunk reference coverage differs")
                sidecar_spans.append({
                    "document_id": doc_id, "byte_start": start, "byte_end": end,
                    "span_sha256": span["span_sha256"], "text": quote,
                    "suggestion_ids": span["suggestion_ids"], "m1_evidence_subspans": subspans,
                })
                quote_count += 1

            evidence_refs = tuple(ref_objects[ref_id] for ref_id in sorted(refs_used))
            candidate = build_candidate(result=result, attestation=att, evidence_refs=evidence_refs)
            candidates.append(candidate)
            used_suggestions.extend(result["candidate_suggestion_ids"])
            locator_anomalies = []
            if result["group_id"] == "zhouyi-xici-lower" and any(
                span.get("text", "").startswith("易》") for span in result["quote_spans"]
            ):
                locator_anomalies.append(
                    "Candidate quote span omits the opening title bracket 《 before 易》. "
                    "Exact M1 bytes are preserved; do not silently extend or rewrite this reviewed span."
                )
            sidecars.append({
                "record_id": candidate.envelope.record_id,
                "case_id": case_id, "group_id": result["group_id"],
                "candidate_suggestion_ids": result["candidate_suggestion_ids"],
                "source_record_id": result["source_record_id"],
                "source_family": result["source_family"],
                "source_uri": result["source_uri"],
                "upstream_commit": result["upstream_commit"],
                "license_id": result["license_id"],
                "source_status": result["source_status"],
                "edition_id_candidate": result.get("edition_id_candidate"),
                "witness_id_candidate": result.get("witness_id_candidate"),
                "textual_layer_candidate": result.get("textual_layer_candidate"),
                "g1_claim": result["claim"], "g1_rationale": result["rationale"],
                "decision": result["decision"], "scope_conditions": result["scope_conditions"],
                "ai_review_attestation": att, "quote_spans": sidecar_spans,
                "locator_anomalies": locator_anomalies,
                "m1_evidence_refs": [asdict(ref) for ref in evidence_refs],
                "witness_verified": False, "rights_receipt_present": False,
                "gold_admitted": False, "training_eligible": False,
            })

        if len(candidates) != 13 or len(used_suggestions) != 16 or len(set(used_suggestions)) != 16:
            raise G1M2ImportError("candidate batch must cover 13 G1 units and 16 unique suggestions")
        memory_path = output_dir / "m2-g1-candidates-zpcm.sqlite3"
        memory = ZPCMMemory(memory_path)
        try:
            store = PersistentSemanticUnitCandidateStore(
                memory, resolver, scope="classical-g1-candidates",
            )
            receipts = store.record_candidates(candidates)
            if len(receipts) != 13:
                raise G1M2ImportError("ZPCM store did not commit all candidate receipts")
            for candidate, receipt in zip(candidates, receipts):
                if store.get_candidate(candidate.envelope.record_id) != candidate:
                    raise G1M2ImportError(f"ZPCM candidate read-back failed: {candidate.envelope.record_id}")
                restored_receipt = store.get_receipt(candidate.envelope.record_id)
                if restored_receipt is None or restored_receipt.record_digest != receipt.record_digest:
                    raise G1M2ImportError(f"ZPCM receipt read-back failed: {candidate.envelope.record_id}")
            receipt_rows = [asdict(receipt) for receipt in receipts]
            persisted_count = len(list(store.iter_candidates(page_size=256)))
        finally:
            memory.close()
    finally:
        db.close()

    if persisted_count != 13:
        raise G1M2ImportError("ZPCM stream does not contain the exact 13 candidates")

    (output_dir / "m2-semantic-unit-candidates.jsonl").write_text(
        "".join(canonical_json(candidate) + "\n" for candidate in candidates),
        encoding="utf-8",
    )
    (output_dir / "m2-candidate-store-receipts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in receipt_rows),
        encoding="utf-8",
    )
    (output_dir / "m2-g1-candidate-review-sidecar.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sidecars),
        encoding="utf-8",
    )
    result_summary = {
        "schema_version": "classical-g1-m2-zpcm-import-summary-v1",
        "g1_review_units": 13,
        "candidate_suggestion_ids": 16,
        "unique_candidate_suggestion_ids": 16,
        "decision_distribution": dict(sorted(Counter(row["decision"] for row in results).items())),
        "valid_g1_invocation_checkpoints": len(journal),
        "m1_documents_full_manifest_reverified": len(verified_versions),
        "m1_quote_spans_reverified": quote_count,
        "m2_semantic_unit_candidates_persisted": 13,
        "m2_zpcm_domain_events": persisted_count,
        "m2_candidate_grounding_status": "UNRESOLVED",
        "m2_candidate_epistemic_status": "UNKNOWN",
        "m2_candidate_truth_status": "UNKNOWN",
        "m2_formal_gold_spans_admitted": 0,
        "gold_admitted": 0, "training_eligible": 0,
        "rights_receipts_present": 0, "physical_witnesses_verified": 0,
        "source_family_count": len({row["source_family"] for row in results}),
        "g1_request_sha256": summary["request_sha256"],
        "g1_cost_estimate_cny_peak": summary["estimated_cost_cny_peak"],
        "provider_reported_usage_tokens": summary["provider_reported_usage_tokens"],
        "actual_charges_confirmed": False,
        "zpcm_scope": "classical-g1-candidates",
        "verified_m1_document_versions": dict(sorted(verified_versions.items())),
        "interpretation": (
            "Thirteen typed SemanticUnitCandidate records have been persisted to the "
            "existing ZPCM M2 domain-event store and read back with verified M1 evidence. "
            "They remain unresolved candidates, not formal Gold or training data."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    # Keep the exact source and G1 provenance beside the append-only M2 database.
    for name in (
        "g1-reviewed.jsonl", "g1-review-units.jsonl",
        "g1-invocations.jsonl", "summary.json",
    ):
        (output_dir / name).write_bytes((g1_dir / name).read_bytes())
    for request_file in request_files:
        (output_dir / request_file.name).write_bytes(request_file.read_bytes())
    source_copy = output_dir / "m1-evidence.sqlite3"
    source_copy.write_bytes(m1_database.read_bytes())
    (output_dir / "README.md").write_text(
        "G1-to-M2 ZPCM candidate import (2026-12-03)\n\n"
        "This artifact persists 13 evidence-verified SemanticUnitCandidate records "
        "derived from 13 conditional G1 reviews covering 16 existing claim suggestions.\n\n"
        "Every record remains kind UNKNOWN, grounding UNRESOLVED, epistemic UNKNOWN, "
        "and truth UNKNOWN. Each record has exact M1 EvidenceRefs, which are resolved "
        "again by PersistentSemanticUnitCandidateStore before ZPCM append. The sidecar "
        "preserves each UTF-8 quote span, chunk intersections, G1 attestation and source lineage.\n\n"
        "This is not an AnnotatedExtractionRecord, GoldUnitEvidenceSpan, formal Gold set, "
        "source-family split, or training dataset. No source-specific rights receipts or "
        "physical witness authentication are present.\n\n"
        "The exact G1 results, invocation journal, unit inputs, request snapshot and M1 SQLite "
        "evidence database are bundled for reproducible replay. The sidecar flags the Xici quote "
        "whose candidate span omits the opening title bracket.\n",
        encoding="utf-8",
    )
    return result_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1-dir", required=True, type=Path)
    parser.add_argument("--m1-database", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--g1-request-id")
    parser.add_argument("--acquisition-run-id", type=int)
    args = parser.parse_args()
    summary = import_g1_candidates(
        g1_dir=args.g1_dir,
        m1_database=args.m1_database,
        output_dir=args.output_dir,
        expected_g1_request_id=args.g1_request_id,
        expected_acquisition_run_id=args.acquisition_run_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
