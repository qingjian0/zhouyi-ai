"""Import completed M19 reviews into the append-only ZPCM M2 candidate stream.

This importer never admits Gold. It persists only accepted/conditional M19
propositions as unresolved candidates, with complete M1 record references.
The entire source record is retained as the surface form; claim-level Gold
spans remain a separate future operation.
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
from prototype.m19_ai_review_executor import (
    M19InvocationJournal,
    _m1_reference_manifest,
    _packet_from_json,
    _queue_task_digest,
    _validate_completed_output_journal_binding,
    _validate_completed_output_matches_input_task,
)
from prototype.m2_semantic_unit_store import PersistentSemanticUnitCandidateStore
from prototype.observation_contract import (
    EpistemicStatus,
    EvidenceRef,
    GroundingStatus,
    RecordEnvelope,
    SemanticUnitCandidate,
    TruthStatus,
    TypedAttribute,
    UnitKind,
    canonical_json,
)
from prototype.yixiang_annotation_adjudication import (
    assess_review_packet,
    m19_packet_sha256,
)
from prototype.zpcm_memory import ZPCMMemory
from prototype.training_rights_receipts import (
    RightsAuthorizedSpan, load_training_rights_receipts, verify_training_rights_receipts,
)


def _assessment_to_json(assessment: Any) -> dict[str, Any]:
    """Match the compact assessment snapshot emitted by the M19 executor."""
    return {
        "status": assessment.status.value,
        "reviewer_ids": list(assessment.reviewer_ids),
        "disagreement_fields": list(assessment.disagreement_fields),
        "blockers": list(assessment.blockers),
        "gold_eligible": assessment.gold_eligible,
    }



def _matching_rights_receipt(
    receipts_by_document: dict[str, Any],
    input_row: dict[str, Any],
    source_version: str,
) -> Any | None:
    """Bind an approved training-use receipt to the exact M1 document version."""
    span = input_row.get("m1_record_span")
    if not isinstance(span, dict):
        raise M19M2ImportError("M19 queue row has no M1 record span for rights binding")
    document_id = span.get("document_id")
    receipt = receipts_by_document.get(document_id)
    if receipt is None:
        return None
    work_id = input_row.get("work_id")
    upstream_commit = input_row.get("upstream_commit")
    expected_edition_lineage = f"pending-edition:{work_id}:{upstream_commit}"
    if receipt.document_id != document_id or receipt.source_version != source_version:
        raise M19M2ImportError(f"{input_row.get('case_id')}: rights receipt does not bind the exact M1 document version")
    if receipt.source_lineage[0] != work_id or receipt.source_lineage[1] != expected_edition_lineage:
        raise M19M2ImportError(f"{input_row.get('case_id')}: rights receipt source lineage does not match the pinned upstream task")
    if receipt.decision != "approved" or "classiang_text_span_training" not in receipt.allowed_uses:
        raise M19M2ImportError(f"{input_row.get('case_id')}: rights receipt does not authorize text-span training")
    authorized_spans = getattr(receipt, "authorized_spans", None)
    if authorized_spans is not None:
        record_span = input_row.get("m1_record_span")
        if not isinstance(record_span, dict) or not any(
            item.byte_start == record_span.get("byte_start")
            and item.byte_end == record_span.get("byte_end")
            and item.span_sha256 == record_span.get("span_sha256")
            for item in authorized_spans
        ):
            raise M19M2ImportError(
                f"{input_row.get('case_id')}: byte-range rights receipt does not authorize this exact M1 record"
            )
    return receipt

class M19M2ImportError(ValueError):
    """An M19 artifact cannot be safely imported into the M2 candidate stream."""


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise M19M2ImportError(f"{path}:{number}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise M19M2ImportError(f"{path}:{number}: expected JSON object")
        rows.append(value)
    return rows


def find_request_snapshot(directory: Path, request_id: str) -> tuple[Path, dict[str, Any]]:
    matches = []
    for path in sorted(directory.glob("*.request.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and value.get("request_id") == request_id:
            matches.append((path, value))
    if len(matches) != 1:
        raise M19M2ImportError(
            f"{directory}: expected exactly one immutable request snapshot for {request_id}"
        )
    return matches[0]


def verify_request(
    directory: Path, *, request_id: str, cohort: str,
    acquisition_run_id: int, acquisition_pr_number: int,
) -> Path:
    path, request = find_request_snapshot(directory, request_id)
    if (
        request.get("schema_version") != "m19-ai-review-request-v1"
        or request.get("request_id") != request_id
        or request.get("license_cohort") != cohort
        or request.get("acquisition_run_id") != acquisition_run_id
        or request.get("acquisition_pr_number") != acquisition_pr_number
        or request.get("cost_authorized") is not True
        or request.get("batch_limit") != 25
    ):
        raise M19M2ImportError(f"{request_id}: immutable M19 request does not match import pins")
    return path


def verify_m1_record(
    *, row: dict[str, Any], resolver: SQLiteEvidenceRefResolver,
    db: sqlite3.Connection, verified_versions: dict[str, str],
) -> tuple[str, list[dict[str, Any]], dict[str, EvidenceRef]]:
    source_text = row.get("text")
    record_span = row.get("m1_record_span")
    if not isinstance(source_text, str) or not source_text:
        raise M19M2ImportError(f"{row.get('case_id')}: missing complete M1 source text")
    if not isinstance(record_span, dict):
        raise M19M2ImportError(f"{row.get('case_id')}: missing M1 record span")
    source_bytes = source_text.encode("utf-8")
    document_id = record_span.get("document_id")
    start, end = record_span.get("byte_start"), record_span.get("byte_end")
    if (
        not isinstance(document_id, str) or not document_id
        or isinstance(start, bool) or not isinstance(start, int)
        or isinstance(end, bool) or not isinstance(end, int)
        or start < 0 or end <= start
        or end - start != len(source_bytes)
        or sha(source_bytes) != row.get("text_sha256")
        or record_span.get("span_sha256") != row.get("text_sha256")
    ):
        raise M19M2ImportError(f"{row.get('case_id')}: source text does not match absolute M1 bytes")

    if document_id not in verified_versions:
        verified_versions[document_id] = resolver.verify_document_manifest(document_id)
    source_version = verified_versions[document_id]
    reference_manifest = _m1_reference_manifest(row)
    reference_objects: dict[str, EvidenceRef] = {}
    for item in reference_manifest:
        if item["source_version"] != source_version:
            raise M19M2ImportError(f"{row['case_id']}: M1 reference is not on the verified manifest")
        reference_objects[item["reference_id"]] = EvidenceRef(
            document_id=item["document_id"],
            chunk_id=item["chunk_id"],
            content_sha256=item["content_sha256"],
            byte_start=item["byte_start"],
            byte_end=item["byte_end"],
            source_version=item["source_version"],
        )

    cursor = start
    reconstructed = bytearray()
    for item in reference_manifest:
        overlap_start = max(start, item["byte_start"])
        overlap_end = min(end, item["byte_end"])
        if overlap_end <= overlap_start:
            continue
        if overlap_start != cursor:
            raise M19M2ImportError(f"{row['case_id']}: M1 chunks do not contiguously cover the record")
        chunk = db.execute(
            """SELECT text_utf8,content_sha256,byte_start,byte_end
               FROM evidence_chunks WHERE document_id=? AND chunk_id=?""",
            (document_id, item["chunk_id"]),
        ).fetchone()
        if chunk is None:
            raise M19M2ImportError(f"{row['case_id']}: referenced M1 chunk is missing")
        chunk_bytes = bytes(chunk["text_utf8"])
        if (
            sha(chunk_bytes) != item["content_sha256"]
            or chunk["content_sha256"] != item["content_sha256"]
            or chunk["byte_start"] != item["byte_start"]
            or chunk["byte_end"] != item["byte_end"]
        ):
            raise M19M2ImportError(f"{row['case_id']}: M1 chunk bytes/hash/bounds mismatch")
        reconstructed.extend(
            chunk_bytes[
                overlap_start - item["byte_start"]:
                overlap_end - item["byte_start"]
            ]
        )
        cursor = overlap_end
    if cursor != end or bytes(reconstructed) != source_bytes:
        raise M19M2ImportError(f"{row['case_id']}: full source record cannot be reconstructed from M1")
    return source_text, reference_manifest, reference_objects


def build_candidate(
    *, output_row: dict[str, Any], input_row: dict[str, Any],
    packet, execution: dict[str, Any], reference_objects: dict[str, EvidenceRef],
    run_id: int, request_id: str,
    rights_receipt: Any | None = None,
    rights_receipt_file_sha256: str | None = None,
) -> tuple[SemanticUnitCandidate, dict[str, Any]]:
    case_id = output_row["case_id"]
    adjudication = packet.adjudication
    if adjudication is None:
        raise M19M2ImportError(f"{case_id}: completed M19 packet has no adjudication")
    claim = adjudication.claim
    if not isinstance(claim, str) or not claim.strip():
        raise M19M2ImportError(f"{case_id}: accepted/conditional M19 result has an empty claim")

    claim_reference_ids = tuple(adjudication.evidence_refs)
    if not claim_reference_ids or any(ref_id not in reference_objects for ref_id in claim_reference_ids):
        raise M19M2ImportError(f"{case_id}: adjudication cites missing or non-M1 evidence references")
    context_refs = tuple(
        reference_objects[key] for key in sorted(reference_objects)
    )
    claim_refs = tuple(
        reference_objects[key] for key in sorted(set(claim_reference_ids))
    )

    primary = execution.get("primary_reviews", [])
    adjudicator = execution.get("adjudicator", {})
    if len(primary) != 2 or not isinstance(adjudicator, dict):
        raise M19M2ImportError(f"{case_id}: incomplete M19 invocation binding sidecar")
    invocation_refs = []
    for role, item in zip(("reviewer_a", "reviewer_b"), primary):
        invocation_refs.extend((
            f"m19-{role}-invocation:{item['invocation_id']}",
            f"m19-{role}-prompt:{item['prompt_sha256']}",
            f"m19-{role}-input:{item['input_sha256']}",
            f"m19-{role}-output:{item['output_sha256']}",
        ))
    invocation_refs.extend((
        f"m19-adjudicator-invocation:{adjudicator['invocation_id']}",
        f"m19-adjudicator-prompt:{adjudicator['prompt_sha256']}",
        f"m19-adjudicator-input:{adjudicator['input_sha256']}",
        f"m19-adjudicator-output:{adjudicator['output_sha256']}",
    ))
    derivation_refs = tuple(dict.fromkeys((
        f"m19-case:{case_id}",
        f"m19-run:{run_id}",
        f"m19-request:{request_id}",
        f"m19-queue-manifest:{execution['queue_manifest_sha256']}",
        f"m19-queue-task:{output_row['queue_task_sha256']}",
        f"m19-packet:{execution['m19_packet_sha256']}",
        f"m19-adjudication-input:{adjudicator['input_sha256']}",
        f"m19-license:{input_row['license_id']}",
        f"m19-source-record:{input_row.get('upstream_record_id') or input_row['case_id']}",
        f"m19-source-family:{input_row['source_family']}",
        f"m19-upstream-commit:{input_row.get('upstream_commit') or 'not-pinned'}",
        *(f"m1-context-reference:{key}" for key in sorted(reference_objects)),
        *(f"m1-claim-reference:{key}" for key in sorted(set(claim_reference_ids))),
        *invocation_refs,
    )))

    if rights_receipt is not None:
        if not rights_receipt_file_sha256:
            raise M19M2ImportError(f"{case_id}: rights receipt file digest is missing")
        derivation_refs = tuple(dict.fromkeys((
            *derivation_refs,
            f"m1-rights-receipt:{rights_receipt.receipt_id}",
            f"m1-rights-receipt-file-sha256:{rights_receipt_file_sha256}",
        )))

    recorded_at = adjudication.reviewed_at
    candidate = SemanticUnitCandidate(
        envelope=RecordEnvelope(
            schema_version="m2-semantic-unit-candidate-v1",
            record_id="classical-m19:" + case_id,
            record_kind="SemanticUnitCandidate",
            producer="m19-ai-content-review",
            producer_version="2026-12-03",
            recorded_at=recorded_at,
            scope="classical-m19-candidates",
            source_refs=context_refs,
            derivation_refs=derivation_refs,
        ),
        kind=UnitKind.UNKNOWN,
        # The full record is an exact M1 surface expression. No claim-level
        # Gold span is inferred from the chunk-level M19 references.
        surface_forms=(input_row["text"],),
        typed_attributes=(
            TypedAttribute(
                name="m19_reviewed_proposition",
                value_type="text",
                value=claim,
                source_refs=claim_refs,
            ),
        ),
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

    sidecar = {
        "record_id": candidate.envelope.record_id,
        "case_id": case_id,
        "license_id": input_row["license_id"],
        "work_id": input_row["work_id"],
        "source_record_id": input_row.get("upstream_record_id") or input_row["case_id"],
        "source_family": input_row["source_family"],
        "source_uri": input_row.get("upstream_url"),
        "upstream_commit": input_row.get("upstream_commit"),
        "source_status": packet.source.source_status,
        "textual_layer_candidate": input_row.get("textual_layer_candidate"),
        "source_quality_audit": input_row.get("source_quality_audit"),
        "source_review_warnings": input_row.get("source_review_warnings"),
        "locator_candidate": input_row.get("locator_candidate"),
        "edition_id_candidate": packet.source.edition_id,
        "witness_id_candidate": packet.source.witness_id,
        "verification_note": packet.source.verification_note,
        "verification_refs": list(packet.source.verification_refs),
        "m19_decision": adjudication.decision,
        "m19_claim": claim,
        "m19_scope_conditions": list(adjudication.scope_conditions),
        "m19_assessment": output_row["m19_assessment"],
        "m19_packet_sha256": execution["m19_packet_sha256"],
        "m19_adjudication_input_sha256": adjudicator["input_sha256"],
        "m19_invocation_bindings": {
            "reviewer_a": primary[0],
            "reviewer_b": primary[1],
            "adjudicator": adjudicator,
        },
        "m1_record_span": input_row["m1_record_span"],
        "m1_context_evidence_refs": [asdict(ref) for ref in context_refs],
        "m1_claim_evidence_refs": [asdict(ref) for ref in claim_refs],
        "surface_form_policy": "complete_exact_m1_record_not_claim_level_quote",
        "claim_level_quote_span_verified": False,
        "gold_unit_evidence_span_count": 0,
        "witness_verified": False,
        "rights_receipt_present": rights_receipt is not None,
        "rights_receipt_id": rights_receipt.receipt_id if rights_receipt is not None else None,
        "rights_receipt_source_version": rights_receipt.source_version if rights_receipt is not None else None,
        "rights_receipt_license_id": rights_receipt.license_id if rights_receipt is not None else None,
        "rights_receipt_review_tier": rights_receipt.review_tier if rights_receipt is not None else None,
        "rights_receipt_allowed_uses": list(rights_receipt.allowed_uses) if rights_receipt is not None else [],
        "rights_receipt_file_sha256": rights_receipt_file_sha256 if rights_receipt is not None else None,
        "gold_admitted": False,
        "training_eligible": False,
    }
    return candidate, sidecar


def import_m19_candidates(
    *, queue_dir: Path, m1_database: Path,
    cc0_dir: Path, cc_by_sa_dir: Path,
    output_dir: Path,
    cc0_run_id: int, cc0_request_id: str,
    cc_by_sa_run_id: int, cc_by_sa_request_id: str,
    acquisition_run_id: int, acquisition_pr_number: int,
    rights_receipts_path: Path | None = None,
) -> dict[str, Any]:
    if not m1_database.is_file():
        raise FileNotFoundError("M1 SQLite database is missing")
    manifest_path = queue_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("pinned M19 queue manifest is missing")
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw.decode("utf-8"))
    if (
        manifest.get("queue_id") != "zhouyi-ai.classical-16-m19-review-queue-v1"
        or manifest.get("status") != "pending_ai_review_and_source_verification_not_gold"
        or manifest.get("gold_admitted") != 0
        or manifest.get("training_eligible") != 0
    ):
        raise M19M2ImportError("input is not the pinned pending, non-Gold M19 queue")
    queue_manifest_sha256 = sha(manifest_raw)

    cohorts = (
        {
            "name": "cc0", "cohort": "cc0", "license_id": "CC0-1.0",
            "queue_file": "cc0.jsonl", "output_file": "cc0.reviewed.jsonl",
            "directory": cc0_dir, "run_id": cc0_run_id,
            "request_id": cc0_request_id,
        },
        {
            "name": "cc_by_sa_4_0", "cohort": "cc_by_sa_4_0", "license_id": "CC BY-SA 4.0",
            "queue_file": "cc_by_sa_4.0.jsonl", "output_file": "cc_by_sa_4.0.reviewed.jsonl",
            "directory": cc_by_sa_dir, "run_id": cc_by_sa_run_id,
            "request_id": cc_by_sa_request_id,
        },
    )

    rights_path = rights_receipts_path or (
        Path(__file__).resolve().parents[1] / "data" / "classical_m1_ai_rights_receipts_g1_2026-12-03.jsonl"
    )
    loaded_rights_receipts = load_training_rights_receipts(rights_path)
    required_rights_documents = {
        document_id: (receipt.source_version, receipt.source_lineage)
        for document_id, receipt in loaded_rights_receipts.items()
    }
    # Range-scoped receipts are checked against every complete M1 source record
    # in the pinned queue, not just the subset whose M19 review already finished.
    required_rights_spans: dict[str, list[RightsAuthorizedSpan]] = {}
    for cohort in cohorts:
        queue_path = queue_dir / cohort["queue_file"]
        if not queue_path.is_file():
            raise FileNotFoundError(f"missing rights-scope queue: {queue_path}")
        for queue_row in read_jsonl(queue_path):
            record_span = queue_row.get("m1_record_span")
            if not isinstance(record_span, dict):
                raise M19M2ImportError(f"{queue_row.get('case_id')}: missing M1 record span for rights scope")
            document_id = record_span.get("document_id")
            if not isinstance(document_id, str) or not document_id:
                raise M19M2ImportError(f"{queue_row.get('case_id')}: missing M1 document ID for rights scope")
            required_rights_spans.setdefault(document_id, []).append(
                RightsAuthorizedSpan(
                    byte_start=record_span["byte_start"],
                    byte_end=record_span["byte_end"],
                    span_sha256=record_span["span_sha256"],
                )
            )
    verified_rights_receipts = verify_training_rights_receipts(
        rights_path,
        required_documents=required_rights_documents,
        required_use="classiang_text_span_training",
        required_spans={key: tuple(value) for key, value in required_rights_spans.items()},
    )
    rights_receipts_by_document = {
        receipt.document_id: receipt for receipt in verified_rights_receipts
    }
    rights_receipts_file_sha256 = sha(rights_path.read_bytes())

    output_dir.mkdir(parents=True, exist_ok=True)
    resolver = SQLiteEvidenceRefResolver(m1_database)
    db = sqlite3.connect(f"file:{m1_database}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    verified_versions: dict[str, str] = {}
    candidates: list[SemanticUnitCandidate] = []
    sidecars: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    validated_rows = 0
    invocation_count = 0
    rights_receipt_ids: set[str] = set()
    rights_receipt_document_ids: set[str] = set()
    candidate_rights_receipt_count = 0
    decision_counts: Counter[str] = Counter()
    m19_case_ids: set[str] = set()

    try:
        for cohort in cohorts:
            queue_path = queue_dir / cohort["queue_file"]
            output_path = cohort["directory"] / cohort["output_file"]
            journal_path = cohort["directory"] / (cohort["output_file"] + ".invocations.jsonl")
            if not queue_path.is_file() or not output_path.is_file() or not journal_path.is_file():
                raise FileNotFoundError(f"{cohort['name']}: queue/output/invocation files are incomplete")

            request_path = verify_request(
                cohort["directory"],
                request_id=cohort["request_id"],
                cohort=cohort["cohort"],
                acquisition_run_id=acquisition_run_id,
                acquisition_pr_number=acquisition_pr_number,
            )
            queue_bytes = queue_path.read_bytes()
            descriptor = manifest.get("files", {}).get(cohort["queue_file"], {})
            if (
                descriptor.get("license_id") != cohort["license_id"]
                or descriptor.get("sha256") != sha(queue_bytes)
            ):
                raise M19M2ImportError(f"{cohort['name']}: queue bytes do not match pinned manifest")

            queue_rows = read_jsonl(queue_path)
            output_rows = read_jsonl(output_path)
            journal_rows = read_jsonl(journal_path)
            if not output_rows:
                raise M19M2ImportError(f"{cohort['name']}: no completed M19 outputs to import")
            input_by_case = {row["case_id"]: row for row in queue_rows}
            if len(input_by_case) != len(queue_rows):
                raise M19M2ImportError(f"{cohort['name']}: duplicate queue case IDs")
            journal = M19InvocationJournal(
                path=journal_path,
                queue_manifest_sha256=queue_manifest_sha256,
                task_rows=queue_rows,
                resume=True,
            )
            invocation_count += journal.checkpoint_count
            request_data = json.loads(request_path.read_text(encoding="utf-8"))

            for output_row in output_rows:
                case_id = output_row.get("case_id")
                if not isinstance(case_id, str) or case_id not in input_by_case:
                    raise M19M2ImportError(f"{cohort['name']}: output contains an unknown queue case")
                if case_id in m19_case_ids:
                    raise M19M2ImportError(f"duplicate M19 case across license cohorts: {case_id}")
                m19_case_ids.add(case_id)
                input_row = input_by_case[case_id]
                _validate_completed_output_matches_input_task(output_row, input_row)
                if (
                    output_row.get("queue_manifest_sha256") != queue_manifest_sha256
                    or output_row.get("queue_task_sha256") != _queue_task_digest(input_row)
                ):
                    raise M19M2ImportError(f"{case_id}: output queue manifest/task digest mismatch")
                _validate_completed_output_journal_binding(output_row, input_row, journal)

                packet = _packet_from_json(output_row.get("m19_packet"))
                execution = output_row.get("ai_review_execution")
                if not isinstance(execution, dict):
                    raise M19M2ImportError(f"{case_id}: missing execution sidecar")
                if m19_packet_sha256(packet) != execution.get("m19_packet_sha256"):
                    raise M19M2ImportError(f"{case_id}: M19 packet digest does not match execution sidecar")
                expected_assessment = _assessment_to_json(assess_review_packet(packet))
                if expected_assessment != output_row.get("m19_assessment"):
                    raise M19M2ImportError(f"{case_id}: M19 assessment does not match the typed packet")
                if (
                    execution.get("gold_admitted") is not False
                    or execution.get("training_eligible") is not False
                    or output_row["m19_assessment"].get("gold_eligible") is not False
                    or packet.source.source_status == "verified"
                ):
                    raise M19M2ImportError(f"{case_id}: source-unverified M19 candidate was incorrectly promoted")

                source_text, reference_manifest, reference_objects = verify_m1_record(
                    row=input_row, resolver=resolver, db=db,
                    verified_versions=verified_versions,
                )
                document_id = input_row["m1_record_span"]["document_id"]
                rights_receipt = _matching_rights_receipt(
                    rights_receipts_by_document, input_row, verified_versions[document_id],
                )
                if rights_receipt is not None:
                    rights_receipt_ids.add(rights_receipt.receipt_id)
                    rights_receipt_document_ids.add(rights_receipt.document_id)
                validated_rows += 1
                decision = packet.adjudication.decision if packet.adjudication else "missing"
                decision_counts[decision] += 1
                if decision not in {"accept", "conditional"}:
                    skipped.append({
                        "case_id": case_id,
                        "decision": decision,
                        "reason": "non-positive or abstaining M19 adjudication is not imported as a semantic candidate",
                        "m19_packet_sha256": execution["m19_packet_sha256"],
                        "m19_invocation_ids": [
                            item["invocation_id"] for item in execution["primary_reviews"]
                        ] + [execution["adjudicator"]["invocation_id"]],
                    })
                    continue

                candidate, sidecar = build_candidate(
                    output_row=output_row,
                    input_row=input_row,
                    packet=packet,
                    execution=execution,
                    reference_objects=reference_objects,
                    run_id=cohort["run_id"],
                    request_id=cohort["request_id"],
                    rights_receipt=rights_receipt,
                    rights_receipt_file_sha256=rights_receipts_file_sha256,
                )
                if rights_receipt is not None:
                    candidate_rights_receipt_count += 1
                candidates.append(candidate)
                sidecars.append(sidecar)
    finally:
        db.close()

    if validated_rows != len(m19_case_ids) or len(candidates) + len(skipped) != validated_rows:
        raise M19M2ImportError("M19 output validation/import accounting is inconsistent")
    if not candidates:
        raise M19M2ImportError("no accepted/conditional M19 candidates are available to persist")

    memory_path = output_dir / "m2-m19-candidates-zpcm.sqlite3"
    memory = ZPCMMemory(memory_path)
    try:
        store = PersistentSemanticUnitCandidateStore(
            memory, resolver, scope="classical-m19-candidates",
        )
        receipts = store.record_candidates(candidates)
        if len(receipts) != len(candidates):
            raise M19M2ImportError("ZPCM did not commit every M19 candidate")
        for candidate, receipt in zip(candidates, receipts):
            restored = store.get_candidate(candidate.envelope.record_id)
            if restored != candidate:
                raise M19M2ImportError(f"ZPCM candidate read-back failed: {candidate.envelope.record_id}")
            restored_receipt = store.get_receipt(candidate.envelope.record_id)
            if restored_receipt is None or restored_receipt.record_digest != receipt.record_digest:
                raise M19M2ImportError(f"ZPCM receipt read-back failed: {candidate.envelope.record_id}")
        persisted_count = len(list(store.iter_candidates(page_size=256)))
        receipt_rows = [asdict(receipt) for receipt in receipts]
    finally:
        memory.close()

    (output_dir / "m2-m19-semantic-unit-candidates.jsonl").write_text(
        "".join(canonical_json(candidate) + "\n" for candidate in candidates),
        encoding="utf-8",
    )
    (output_dir / "m2-m19-candidate-store-receipts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in receipt_rows),
        encoding="utf-8",
    )
    (output_dir / "m2-m19-review-sidecar.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sidecars),
        encoding="utf-8",
    )
    (output_dir / "m19-noncandidate-outcomes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in skipped),
        encoding="utf-8",
    )

    summary = {
        "schema_version": "m19-m2-zpcm-import-summary-v1",
        "acquisition_run_id": acquisition_run_id,
        "acquisition_pr_number": acquisition_pr_number,
        "m19_runs": {
            "cc0": {"run_id": cc0_run_id, "request_id": cc0_request_id},
            "cc_by_sa_4_0": {"run_id": cc_by_sa_run_id, "request_id": cc_by_sa_request_id},
        },
        "m19_output_rows_validated": validated_rows,
        "m19_invocation_checkpoints_validated": invocation_count,
        "m19_decision_distribution": dict(sorted(decision_counts.items())),
        "m19_candidates_imported": len(candidates),
        "m19_noncandidate_outcomes": len(skipped),
        "m1_documents_full_manifest_reverified": len(verified_versions),
        "m1_full_record_spans_reverified": validated_rows,
        "m2_semantic_unit_candidates_persisted_this_import": len(candidates),
        "m2_zpcm_semantic_unit_candidate_events_total": persisted_count,
        "m2_candidate_grounding_status": "UNRESOLVED",
        "m2_candidate_epistemic_status": "UNKNOWN",
        "m2_candidate_truth_status": "UNKNOWN",
        "m2_claim_level_gold_spans_admitted": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
        "rights_receipts_in_ledger": len(rights_receipts_by_document),
        "rights_receipts_present": len(rights_receipt_ids),
        "rights_receipt_documents_verified": len(rights_receipt_document_ids),
        "m2_candidates_with_rights_receipt": candidate_rights_receipt_count,
        "rights_receipt_ids": sorted(rights_receipt_ids),
        "rights_receipt_file_sha256": rights_receipts_file_sha256,
        "physical_witnesses_verified": 0,
        "surface_form_policy": "complete_exact_m1_record_not_claim_level_quote",
        "source_verification_remains_required": True,
        "rights_authorization_remains_separate": True,
        "zpcm_scope": "classical-m19-candidates",
        "verified_m1_document_versions": dict(sorted(verified_versions.items())),
        "queue_manifest_sha256": queue_manifest_sha256,
        "interpretation": (
            "Validated M19 accept/conditional outputs have been persisted as unresolved M2 "
            "SemanticUnitCandidate records with exact M1 chunk references. The surface form is "
            "the complete source record, not an admitted claim-level Gold span. Rights receipts are "
            "bound only when their exact M1 document/version and pinned work lineage match. "
            "Rights binding does not authenticate the edition or witness. No formal Gold span or "
            "training eligibility is inferred."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Preserve the exact inputs and review provenance beside the append-only ZPCM store.
    for name in ("manifest.json", "cc0.jsonl", "cc_by_sa_4.0.jsonl"):
        (output_dir / name).write_bytes((queue_dir / name).read_bytes())
    (output_dir / "m1-evidence.sqlite3").write_bytes(m1_database.read_bytes())
    (output_dir / "classical_m1_ai_rights_receipts_g1_2026-12-03.jsonl").write_bytes(rights_path.read_bytes())
    for cohort in cohorts:
        for name in (
            cohort["output_file"],
            cohort["output_file"] + ".invocations.jsonl",
        ):
            (output_dir / f"{cohort['name']}-{name}").write_bytes(
                (cohort["directory"] / name).read_bytes()
            )
        request_path, _ = find_request_snapshot(
            cohort["directory"], cohort["request_id"],
        )
        (output_dir / f"{cohort['name']}-{request_path.name}").write_bytes(
            request_path.read_bytes()
        )
    (output_dir / "README.md").write_text(
        "M19-to-M2 ZPCM candidate import (2026-12-03)\n\n"
        f"Validated {validated_rows} completed M19 packets and persisted {len(candidates)} "
        "accept/conditional results as typed, unresolved SemanticUnitCandidate records. "
        "The remaining outputs are retained as non-candidate outcomes.\n\n"
        "Every candidate uses its complete exact M1 source record as a surface form and "
        "carries the adjudicator's M1 chunk references. This is deliberately not a "
        "claim-level GoldUnitEvidenceSpan. All candidates remain kind UNKNOWN, grounding "
        "UNRESOLVED, epistemic UNKNOWN, truth UNKNOWN.\n\n"
        "Source-specific training-rights receipts are bound to candidate derivation refs when "
        "the exact M1 document/version, work and pinned upstream commit match. Rights clearance "
        "does not authenticate the edition or witness. Textual-layer/edition verification, "
        "claim-level quote spans, formal Gold admission and training eligibility remain separate gates.\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-dir", required=True, type=Path)
    parser.add_argument("--m1-database", required=True, type=Path)
    parser.add_argument("--cc0-dir", required=True, type=Path)
    parser.add_argument("--cc-by-sa-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cc0-run-id", required=True, type=int)
    parser.add_argument("--cc0-request-id", required=True)
    parser.add_argument("--cc-by-sa-run-id", required=True, type=int)
    parser.add_argument("--cc-by-sa-request-id", required=True)
    parser.add_argument("--acquisition-run-id", required=True, type=int)
    parser.add_argument("--acquisition-pr-number", required=True, type=int)
    parser.add_argument(
        "--rights-receipts-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "classical_m1_ai_rights_receipts_g1_2026-12-03.jsonl",
    )
    args = parser.parse_args()
    summary = import_m19_candidates(
        queue_dir=args.queue_dir,
        m1_database=args.m1_database,
        cc0_dir=args.cc0_dir,
        cc_by_sa_dir=args.cc_by_sa_dir,
        output_dir=args.output_dir,
        cc0_run_id=args.cc0_run_id,
        cc0_request_id=args.cc0_request_id,
        cc_by_sa_run_id=args.cc_by_sa_run_id,
        cc_by_sa_request_id=args.cc_by_sa_request_id,
        acquisition_run_id=args.acquisition_run_id,
        acquisition_pr_number=args.acquisition_pr_number,
        rights_receipts_path=args.rights_receipts_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
