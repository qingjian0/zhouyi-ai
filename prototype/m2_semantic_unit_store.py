"""Persistent, evidence-verified SemanticUnitCandidate stream on ZPCM.

Candidates are immutable append-only records. A revision is a new record_id
whose derivation_refs point to the prior candidate. This adapter does not
adjudicate truth or create a second event ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from threading import RLock
from typing import Any, Iterator, Sequence

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.observation_contract import (
    ContractError,
    EvidenceRef,
    EpistemicStatus,
    GroundingStatus,
    RecordEnvelope,
    RoleBinding,
    Score,
    SemanticUnitCandidate,
    TruthStatus,
    TypedAttribute,
    UnitKind,
    canonical_json,
    record_digest,
)
from prototype.zpcm_memory import ZPCMError, ZPCMMemory


EVENT_TYPE = "m2_semantic_unit_candidate"
EVENT_SCHEMA = "m2-semantic-unit-candidate-event-v1"


class SemanticUnitStoreError(RuntimeError):
    """A candidate cannot be committed or safely read from ZPCM."""


@dataclass(frozen=True)
class SemanticUnitReceipt:
    event_id: str
    sequence: int
    payload_digest: str
    record_digest: str
    replayed: bool = False


def _evidence_ref(value: dict[str, Any]) -> EvidenceRef:
    return EvidenceRef(**value)


def _candidate_from_dict(value: dict[str, Any]) -> SemanticUnitCandidate:
    envelope_value = dict(value["envelope"])
    envelope_value["source_refs"] = tuple(
        _evidence_ref(item) for item in envelope_value["source_refs"]
    )
    envelope_value["derivation_refs"] = tuple(envelope_value.get("derivation_refs", ()))
    envelope = RecordEnvelope(**envelope_value)

    attributes = []
    for item in value.get("typed_attributes", ()):
        row = dict(item)
        row["source_refs"] = tuple(_evidence_ref(ref) for ref in row.get("source_refs", ()))
        attributes.append(TypedAttribute(**row))

    roles = tuple(RoleBinding(**item) for item in value.get("role_bindings", ()))
    score_value = value.get("ranking_score")
    score = Score(**score_value) if score_value is not None else None
    return SemanticUnitCandidate(
        envelope=envelope,
        kind=UnitKind(value["kind"]),
        surface_forms=tuple(value["surface_forms"]),
        typed_attributes=tuple(attributes),
        role_bindings=roles,
        canonical_key=value.get("canonical_key"),
        grounding_status=GroundingStatus(value["grounding_status"]),
        epistemic_status=EpistemicStatus(value["epistemic_status"]),
        extractor_confidence=value.get("extractor_confidence"),
        source_reliability=value.get("source_reliability"),
        truth_status=TruthStatus(value["truth_status"]),
        calibrated_probability=value.get("calibrated_probability"),
        ranking_score=score,
    )


class PersistentSemanticUnitCandidateStore:
    """Append-only candidate stream backed by ZPCM and verified against M1."""

    def __init__(
        self,
        memory: ZPCMMemory,
        resolver: SQLiteEvidenceRefResolver,
        *,
        scope: str,
    ) -> None:
        if not isinstance(memory, ZPCMMemory):
            raise TypeError("memory must be ZPCMMemory")
        if not isinstance(resolver, SQLiteEvidenceRefResolver):
            raise TypeError("resolver must be SQLiteEvidenceRefResolver")
        if not isinstance(scope, str) or not scope.strip():
            raise ValueError("scope must be non-empty")
        self._memory = memory
        self._resolver = resolver
        self.scope = scope
        self._lock = RLock()
        self._last_sequence = memory.latest_domain_sequence(
            event_type=EVENT_TYPE, scope=scope,
        )

    def _candidate_references(self, candidate: SemanticUnitCandidate) -> list:
        if candidate.envelope.scope != self.scope:
            raise SemanticUnitStoreError("candidate scope does not match the store scope")
        references = list(candidate.envelope.source_refs)
        for attribute in candidate.typed_attributes:
            references.extend(attribute.source_refs)
        return references

    def _verify_evidence_many(self, candidates: list[SemanticUnitCandidate]) -> None:
        references = []
        for candidate in candidates:
            references.extend(self._candidate_references(candidate))
        if references:
            self._resolver.resolve_many(references)

    def _verify_evidence(self, candidate: SemanticUnitCandidate) -> None:
        self._verify_evidence_many([candidate])

    @staticmethod
    def _event_payload(candidate: SemanticUnitCandidate) -> tuple[dict[str, Any], str]:
        body = json.loads(canonical_json(candidate))
        body_digest = record_digest(candidate)
        return {
            "schema_version": EVENT_SCHEMA,
            "kind": "semantic_unit_candidate_recorded",
            "body": body,
            "body_digest": body_digest,
        }, body_digest

    def record_candidate(self, candidate: SemanticUnitCandidate) -> SemanticUnitReceipt:
        if not isinstance(candidate, SemanticUnitCandidate):
            raise TypeError("candidate must be SemanticUnitCandidate")
        with self._lock:
            self._verify_evidence(candidate)
            record_id = candidate.envelope.record_id
            event_id = f"m2:semantic-unit:{record_id}"
            payload, body_digest = self._event_payload(candidate)
            if body_digest != record_digest(candidate):
                raise SemanticUnitStoreError("canonical candidate digest changed during serialization")
            # Another store instance/process may have appended since this
            # instance captured its high-water mark. Reconcile from the
            # authoritative stream and retry boundedly; event-ID idempotency
            # is checked by ZPCM before its sequence guard.
            receipt = None
            for attempt in range(4):
                try:
                    receipt = self._memory.append_domain_event(
                        event_type=EVENT_TYPE,
                        event_id=event_id,
                        scope=self.scope,
                        payload=payload,
                        expected_sequence=self._last_sequence,
                    )
                    break
                except ZPCMError as exc:
                    if "event ID content conflict" in str(exc):
                        raise SemanticUnitStoreError(
                            "candidate record_id is immutable; use a new revision ID for changed content"
                        ) from exc
                    if "stale domain sequence" in str(exc):
                        self._last_sequence = self._memory.latest_domain_sequence(
                            event_type=EVENT_TYPE, scope=self.scope,
                        )
                        if attempt < 3:
                            continue
                        raise SemanticUnitStoreError(
                            "concurrent candidate append contention; retry the operation"
                        ) from exc
                    raise SemanticUnitStoreError(f"ZPCM candidate append failed: {exc}") from exc
            if receipt is None:
                raise SemanticUnitStoreError("candidate append did not produce a receipt")
            self._last_sequence = (
                self._memory.latest_domain_sequence(event_type=EVENT_TYPE, scope=self.scope)
                if receipt["replayed"] else receipt["sequence"]
            )
            return SemanticUnitReceipt(
                event_id=event_id,
                sequence=receipt["sequence"],
                payload_digest=receipt["payload_digest"],
                record_digest=body_digest,
                replayed=receipt["replayed"],
            )

    def record_candidates(
        self, candidates: Sequence[SemanticUnitCandidate],
    ) -> list[SemanticUnitReceipt]:
        """Commit one bounded candidate batch with shared evidence verification."""
        if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
            raise TypeError("candidates must be a bounded sequence")
        if not candidates:
            return []
        if len(candidates) > 256:
            raise ValueError("candidate batch cannot exceed 256 records")
        if any(not isinstance(candidate, SemanticUnitCandidate) for candidate in candidates):
            raise TypeError("every batch item must be SemanticUnitCandidate")
        record_ids = [candidate.envelope.record_id for candidate in candidates]
        if len(record_ids) != len(set(record_ids)):
            raise SemanticUnitStoreError("candidate batch contains duplicate record IDs")

        with self._lock:
            self._verify_evidence_many(list(candidates))
            events = []
            record_digests = []
            for candidate in candidates:
                payload, body_digest = self._event_payload(candidate)
                if body_digest != record_digest(candidate):
                    raise SemanticUnitStoreError(
                        "canonical candidate digest changed during batch serialization"
                    )
                events.append({
                    "event_id": f"m2:semantic-unit:{candidate.envelope.record_id}",
                    "payload": payload,
                })
                record_digests.append(body_digest)

            receipts = None
            for attempt in range(4):
                try:
                    receipts = self._memory.append_domain_events(
                        event_type=EVENT_TYPE, scope=self.scope, events=events,
                        expected_sequence=self._last_sequence,
                    )
                    break
                except ZPCMError as exc:
                    if "event ID content conflict" in str(exc):
                        raise SemanticUnitStoreError(
                            "candidate record_id is immutable; use new revision IDs for changed content"
                        ) from exc
                    if "partial domain batch replay conflict" in str(exc):
                        raise SemanticUnitStoreError(
                            "candidate batch partially overlaps persisted records; replay the exact batch or use new IDs"
                        ) from exc
                    if "stale domain sequence" in str(exc):
                        self._last_sequence = self._memory.latest_domain_sequence(
                            event_type=EVENT_TYPE, scope=self.scope,
                        )
                        if attempt < 3:
                            continue
                        raise SemanticUnitStoreError(
                            "concurrent candidate batch contention; retry the operation"
                        ) from exc
                    raise SemanticUnitStoreError(f"ZPCM candidate batch append failed: {exc}") from exc
            if receipts is None or len(receipts) != len(candidates):
                raise SemanticUnitStoreError("candidate batch append did not produce every receipt")
            self._last_sequence = (
                self._memory.latest_domain_sequence(event_type=EVENT_TYPE, scope=self.scope)
                if all(item["replayed"] for item in receipts)
                else max(item["sequence"] for item in receipts)
            )
            return [
                SemanticUnitReceipt(
                    event_id=events[index]["event_id"],
                    sequence=item["sequence"],
                    payload_digest=item["payload_digest"],
                    record_digest=record_digests[index],
                    replayed=item["replayed"],
                )
                for index, item in enumerate(receipts)
            ]

    def _decode_event(
        self, event: dict[str, Any], *, verify_evidence: bool = True,
    ) -> tuple[SemanticUnitCandidate, SemanticUnitReceipt]:
        """Decode one indexed event and verify its immutable body and evidence."""
        try:
            payload = event["payload"]
            if (payload.get("schema_version") != EVENT_SCHEMA
                    or payload.get("kind") != "semantic_unit_candidate_recorded"):
                raise SemanticUnitStoreError("unsupported semantic candidate event schema/kind")
            body = payload.get("body")
            if not isinstance(body, dict):
                raise SemanticUnitStoreError("semantic candidate event body must be an object")
            candidate = _candidate_from_dict(body)
            if verify_evidence:
                self._verify_evidence(candidate)
            body_digest = record_digest(candidate)
            if body_digest != payload.get("body_digest"):
                raise SemanticUnitStoreError("semantic candidate record digest mismatch")
            event_id = f"m2:semantic-unit:{candidate.envelope.record_id}"
            if event.get("event_id") != event_id:
                raise SemanticUnitStoreError("semantic candidate event identity mismatch")
            sequence = event.get("sequence")
            if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
                raise SemanticUnitStoreError("semantic candidate event sequence is invalid")
            payload_digest = event.get("payload_digest")
            if not isinstance(payload_digest, str) or not payload_digest:
                raise SemanticUnitStoreError("semantic candidate payload digest is missing")
            return candidate, SemanticUnitReceipt(
                event_id=event_id,
                sequence=sequence,
                payload_digest=payload_digest,
                record_digest=body_digest,
                replayed=False,
            )
        except (ZPCMError, ContractError, SemanticUnitStoreError):
            raise
        except Exception as exc:
            raise SemanticUnitStoreError(f"semantic candidate event is malformed: {exc}") from exc

    def _get_verified_event(self, record_id: str):
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("record_id must be non-empty")
        event_id = f"m2:semantic-unit:{record_id}"
        event = self._memory.get_domain_event(
            event_type=EVENT_TYPE, scope=self.scope, event_id=event_id,
        )
        if event is None:
            return None
        candidate, receipt = self._decode_event(event)
        if candidate.envelope.record_id != record_id:
            raise SemanticUnitStoreError("indexed semantic candidate record ID mismatch")
        return candidate, receipt

    def get_candidate(self, record_id: str) -> SemanticUnitCandidate | None:
        """Read one evidence-verified candidate through the indexed event ID."""
        result = self._get_verified_event(record_id)
        return None if result is None else result[0]

    def get_receipt(self, record_id: str) -> SemanticUnitReceipt | None:
        """Read the immutable receipt for one verified candidate event."""
        result = self._get_verified_event(record_id)
        return None if result is None else result[1]

    def iter_candidates(
        self, *, after_sequence: int = 0, page_size: int = 128,
    ) -> Iterator[SemanticUnitCandidate]:
        """Yield verified candidates with page-batched M1 evidence resolution."""
        if isinstance(after_sequence, bool) or not isinstance(after_sequence, int) or after_sequence < 0:
            raise ZPCMError("after_sequence must be a non-negative integer")
        if isinstance(page_size, bool) or not isinstance(page_size, int) or not 1 <= page_size <= 4096:
            raise ZPCMError("page_size must be an integer in [1, 4096]")
        try:
            pages = self._memory.iter_domain_event_pages(
                event_type=EVENT_TYPE,
                scope=self.scope,
                after_sequence=after_sequence,
                page_size=page_size,
            )
            for page in pages:
                decoded = [
                    self._decode_event(event, verify_evidence=False)
                    for event in page
                ]
                self._verify_evidence_many([candidate for candidate, _ in decoded])
                for candidate, _ in decoded:
                    yield candidate
        except (ZPCMError, ContractError, SemanticUnitStoreError):
            raise
        except Exception as exc:
            raise SemanticUnitStoreError(f"semantic candidate replay failed: {exc}") from exc
