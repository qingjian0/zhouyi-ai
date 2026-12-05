"""Durable E12-A6 lifecycle ledger backed by ZPCM's append-only event log."""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import os
import pickle
import sqlite3
import tempfile
import weakref
from collections.abc import MutableMapping, MutableSet, MutableSequence
from datetime import datetime
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any, Callable, Mapping
from prototype.e12a6_lifecycle_contract import Action, ActionType, Candidate, CandidateState, Evidence, LifecycleLedger, SplitRole
from prototype.e09_verification_receipt import VerifiedE09VerificationReceipt
from prototype.e09_native_prediction_receipt import VerifiedNativePredictionReceipt
from prototype.shared_evidence_protocol import canonical_json
from prototype.zpcm_memory import ZPCMMemory

EVENT_SCHEMA = "e12a6-lifecycle-event-v1"
CHECKPOINT_SCHEMA = "e12a6-lifecycle-checkpoint-v2"

class LifecyclePersistenceError(RuntimeError):
    """A persisted lifecycle stream cannot be safely reconstructed."""

@dataclass(frozen=True)
class LifecycleEventReceipt:
    event_id: str
    sequence: int
    payload_digest: str
    replayed: bool = False

@dataclass(frozen=True)
class LifecycleBundleReceipt:
    candidate: LifecycleEventReceipt
    evidence: tuple[LifecycleEventReceipt, ...]
    replayed: bool = False
    authorization: LifecycleEventReceipt | None = None
    native_prediction_receipt: LifecycleEventReceipt | None = None

def _candidate_to_dict(v: Candidate) -> dict[str, Any]:
    return {"candidate_id":v.candidate_id,"version":v.version,"canonical_expression":v.canonical_expression,
      "proposer_family":v.proposer_family,"supporting_families":list(v.supporting_families),
      "input_types":list(v.input_types),"operator":v.operator,"conditions":list(v.conditions),
      "uncertainty":v.uncertainty,"complexity":v.complexity,"proposal_cost":v.proposal_cost,
      "parent_refs":list(v.parent_refs),"evidence_ids":list(v.evidence_ids),"state":v.state.value}

def _candidate_from_dict(v: dict[str, Any]) -> Candidate:
    d=dict(v)
    for k in ("supporting_families","input_types","conditions","parent_refs","evidence_ids"): d[k]=tuple(d.get(k,()))
    d["state"]=CandidateState(d["state"])
    return Candidate(**d)

def _evidence_to_dict(v: Evidence) -> dict[str, Any]:
    return {"evidence_id":v.evidence_id,"episode_id":v.episode_id,"world_family":v.world_family,
      "split_role":v.split_role.value,"observation_id":v.observation_id,"outcome":v.outcome,
      "model_version":v.model_version,"measurement_cost":v.measurement_cost,
      "prediction_commit_step":v.prediction_commit_step,"label_visibility_step":v.label_visibility_step,
      "provenance":v.provenance,"domain_id":v.domain_id,
      "domain_registry_id":v.domain_registry_id,"domain_registry_version":v.domain_registry_version}

def _evidence_from_dict(v: dict[str, Any]) -> Evidence:
    d=dict(v); d["split_role"]=SplitRole(d["split_role"]); return Evidence(**d)

def _action_to_dict(v: Action) -> dict[str, Any]:
    return {"action_id":v.action_id,"action_type":v.action_type.value,"candidate_id":v.candidate_id,
      "candidate_version":v.candidate_version,"evidence_ids":list(v.evidence_ids),"cost":v.cost,
      "from_state":v.from_state.value if v.from_state else None,
      "to_state":v.to_state.value if v.to_state else None,"note":v.note}

def _action_from_dict(v: dict[str, Any]) -> Action:
    d=dict(v); d["action_type"]=ActionType(d["action_type"])
    d["evidence_ids"]=tuple(d.get("evidence_ids",()))
    d["from_state"]=CandidateState(d["from_state"]) if d.get("from_state") else None
    d["to_state"]=CandidateState(d["to_state"]) if d.get("to_state") else None
    return Action(**d)


def _safe_evidence(evidence: Evidence) -> Evidence:
    # E12-A6 consumes split/provenance metadata; E09 retains raw target values.
    return replace(
        evidence,
        outcome=f"opaque-evidence-ref:{evidence.evidence_id}",
        provenance=f"opaque-provenance-ref:{evidence.evidence_id}",
    )

class _SQLiteRuntimeState:
    """Disk-backed scratch state for semantic replay; Python retains only bounded pages."""
    def __init__(self) -> None:
        fd, self.path = tempfile.mkstemp(prefix="zhouyi-e12a6-replay-", suffix=".sqlite3")
        os.close(fd)
        self.connection = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.connection.execute("PRAGMA journal_mode=DELETE")
        self.connection.execute("PRAGMA synchronous=OFF")
        self.connection.execute("PRAGMA temp_store=FILE")
        self.connection.execute("PRAGMA cache_size=-2048")
        self.connection.execute("PRAGMA mmap_size=0")
        self.connection.executescript("""
            CREATE TABLE mapping_values(name TEXT NOT NULL, key BLOB NOT NULL, value BLOB NOT NULL,
                PRIMARY KEY(name,key));
            CREATE TABLE set_values(name TEXT NOT NULL, value BLOB NOT NULL, PRIMARY KEY(name,value));
            CREATE TABLE sequence_values(name TEXT NOT NULL, position INTEGER PRIMARY KEY AUTOINCREMENT,
                value BLOB NOT NULL);
        """)
        self._finalizer = weakref.finalize(self, self._cleanup, self.connection, self.path)

    @staticmethod
    def _cleanup(connection, path: str) -> None:
        try:
            connection.close()
        except Exception:
            pass
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    def close(self) -> None:
        """Close and remove the scratch database immediately; safe to call repeatedly."""
        self._finalizer()

    def begin(self) -> None:
        self.connection.execute("BEGIN IMMEDIATE")

    def commit(self) -> None:
        self.connection.execute("COMMIT")

    def rollback(self) -> None:
        if self.connection.in_transaction:
            self.connection.execute("ROLLBACK")


def _dump_state(value: Any) -> sqlite3.Binary:
    return sqlite3.Binary(pickle.dumps(value, protocol=5))


class _SQLiteMapping(MutableMapping):
    def __init__(self, state: _SQLiteRuntimeState, name: str) -> None:
        self.state, self.name = state, name

    def __getitem__(self, key):
        row = self.state.connection.execute(
            "SELECT value FROM mapping_values WHERE name=? AND key=?",
            (self.name, _dump_state(key)),
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return pickle.loads(row[0])

    def __setitem__(self, key, value) -> None:
        self.state.connection.execute(
            "INSERT OR REPLACE INTO mapping_values(name,key,value) VALUES(?,?,?)",
            (self.name, _dump_state(key), _dump_state(value)),
        )

    def __delitem__(self, key) -> None:
        cursor = self.state.connection.execute(
            "DELETE FROM mapping_values WHERE name=? AND key=?",
            (self.name, _dump_state(key)),
        )
        if cursor.rowcount == 0:
            raise KeyError(key)

    def __iter__(self):
        cursor = self.state.connection.execute(
            "SELECT key FROM mapping_values WHERE name=? ORDER BY rowid", (self.name,)
        )
        while True:
            rows = cursor.fetchmany(128)
            if not rows:
                return
            for row in rows:
                yield pickle.loads(row[0])

    def __len__(self) -> int:
        return int(self.state.connection.execute(
            "SELECT COUNT(*) FROM mapping_values WHERE name=?", (self.name,)
        ).fetchone()[0])

    def iter_items(self):
        """Stream key/value pairs from the scratch database without building a Python list."""
        cursor = self.state.connection.execute(
            "SELECT key,value FROM mapping_values WHERE name=? ORDER BY rowid", (self.name,)
        )
        while True:
            rows = cursor.fetchmany(128)
            if not rows:
                return
            for row in rows:
                yield pickle.loads(row[0]), pickle.loads(row[1])


class _SQLiteSet(MutableSet):
    def __init__(self, state: _SQLiteRuntimeState, name: str) -> None:
        self.state, self.name = state, name

    def __contains__(self, value) -> bool:
        return self.state.connection.execute(
            "SELECT 1 FROM set_values WHERE name=? AND value=?",
            (self.name, _dump_state(value)),
        ).fetchone() is not None

    def __iter__(self):
        cursor = self.state.connection.execute(
            "SELECT value FROM set_values WHERE name=? ORDER BY rowid", (self.name,)
        )
        while True:
            rows = cursor.fetchmany(128)
            if not rows:
                return
            for row in rows:
                yield pickle.loads(row[0])

    def __len__(self) -> int:
        return int(self.state.connection.execute(
            "SELECT COUNT(*) FROM set_values WHERE name=?", (self.name,)
        ).fetchone()[0])

    def add(self, value) -> None:
        self.state.connection.execute(
            "INSERT OR IGNORE INTO set_values(name,value) VALUES(?,?)",
            (self.name, _dump_state(value)),
        )

    def discard(self, value) -> None:
        self.state.connection.execute(
            "DELETE FROM set_values WHERE name=? AND value=?",
            (self.name, _dump_state(value)),
        )


class _SQLiteSequence(MutableSequence):
    def __init__(self, state: _SQLiteRuntimeState, name: str) -> None:
        self.state, self.name = state, name

    def __len__(self) -> int:
        return int(self.state.connection.execute(
            "SELECT COUNT(*) FROM sequence_values WHERE name=?", (self.name,)
        ).fetchone()[0])

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self)[index]
        if index < 0:
            index += len(self)
        row = self.state.connection.execute(
            "SELECT value FROM sequence_values WHERE name=? ORDER BY position LIMIT 1 OFFSET ?",
            (self.name, index),
        ).fetchone()
        if row is None:
            raise IndexError(index)
        return pickle.loads(row[0])

    def __setitem__(self, index, value) -> None:
        raise TypeError("SQLite lifecycle action history is append-only")

    def __delitem__(self, index) -> None:
        raise TypeError("SQLite lifecycle action history is append-only")

    def insert(self, index, value) -> None:
        if index != len(self):
            raise TypeError("SQLite lifecycle action history is append-only")
        self.append(value)

    def append(self, value) -> None:
        self.state.connection.execute(
            "INSERT INTO sequence_values(name,value) VALUES(?,?)",
            (self.name, _dump_state(value)),
        )

    def __iter__(self):
        cursor = self.state.connection.execute(
            "SELECT value FROM sequence_values WHERE name=? ORDER BY position", (self.name,)
        )
        while True:
            rows = cursor.fetchmany(128)
            if not rows:
                return
            for row in rows:
                yield pickle.loads(row[0])


def _new_sqlite_lifecycle_ledger() -> tuple[LifecycleLedger, _SQLiteRuntimeState]:
    state = _SQLiteRuntimeState()
    ledger = LifecycleLedger()
    ledger.candidates = _SQLiteMapping(state, "candidates")
    ledger.evidence = _SQLiteMapping(state, "evidence")
    ledger.actions = _SQLiteSequence(state, "actions")
    ledger._action_ids = _SQLiteSet(state, "action_ids")
    return ledger, state


class PersistentLifecycleLedger:
    """E12 validates; ZPCM persists immutable events; replay revalidates transitions."""
    def __init__(self, memory: ZPCMMemory, *, scope: str) -> None:
        if not isinstance(memory,ZPCMMemory): raise TypeError("memory must be ZPCMMemory")
        if not isinstance(scope,str) or not scope.strip(): raise ValueError("scope required")
        self._memory=memory; self.scope=scope; self._lock=RLock()
        self._ledger = None
        self._runtime_state = None
        self._last_sequence=0
        self._restore()

    @property
    def ledger(self) -> LifecycleLedger:
        """Explicitly materialize an ordinary in-memory snapshot of the current ledger."""
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            snapshot = LifecycleLedger()
            snapshot.candidates = dict(self._ledger.candidates.items())
            snapshot.evidence = dict(self._ledger.evidence.items())
            snapshot.actions = list(self._ledger.actions)
            snapshot._action_ids = set(self._ledger._action_ids)
            return snapshot

    def _refresh_if_stale(self) -> None:
        """Rebuild this adapter's local view whenever the durable stream advanced.

        SQLite's append-only lifecycle event log is authoritative. Multiple
        adapters can share one ZPCMMemory handle or open the same database
        independently, so an instance-local cursor is never sufficient proof
        that its ledger is current.
        """
        with self._memory.lock:
            latest = self._memory.latest_domain_sequence(
                event_type="e12a6_lifecycle", scope=self.scope,
            )
            if self._ledger is None or self._runtime_state is None or latest != self._last_sequence:
                self._restore()
                confirmed = self._memory.latest_domain_sequence(
                    event_type="e12a6_lifecycle", scope=self.scope,
                )
                if self._last_sequence != confirmed:
                    raise LifecyclePersistenceError(
                        "lifecycle stream changed during adapter synchronization; retry the operation"
                    )

    def close(self) -> None:
        """Release disk-backed replay state; safe after normal close or fail-closed recovery."""
        with self._lock:
            state = self._runtime_state
            if state is not None:
                state.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def _get_event_payload(self, event_id: str) -> dict[str, Any] | None:
        """Read one immutable payload from the authoritative ZPCM event log."""
        event = self._memory.get_domain_event(
            event_type="e12a6_lifecycle", scope=self.scope, event_id=event_id,
        )
        return None if event is None else event["payload"]

    def _get_event_receipt(self, event_id: str) -> LifecycleEventReceipt | None:
        event = self._memory.get_domain_event(event_type="e12a6_lifecycle", scope=self.scope, event_id=event_id)
        if event is None:
            return None
        return LifecycleEventReceipt(event_id, event["sequence"], event["payload_digest"], True)

    def _get_consumed_authorization(self, receipt_id: str) -> dict[str, Any] | None:
        with self._memory.lock:
            row = self._memory.db.execute(
                "SELECT event_id FROM e12a6_authorization_consumptions WHERE receipt_id=? AND scope=?",
                (receipt_id, self.scope),
            ).fetchone()
        return None if row is None else self._get_consumed_authorization_by_event(row["event_id"])

    def _has_consumed_nonce(self, nonce: str) -> bool:
        with self._memory.lock:
            row = self._memory.db.execute(
                "SELECT 1 FROM e12a6_authorization_consumptions WHERE nonce=? AND scope=? LIMIT 1",
                (nonce, self.scope),
            ).fetchone()
        return row is not None

    def _authorization_projection_matches(self, receipt_id: str, nonce: str, event_id: str) -> bool:
        with self._memory.lock:
            row = self._memory.db.execute(
                "SELECT event_id FROM e12a6_authorization_consumptions WHERE receipt_id=? AND nonce=? AND scope=?",
                (receipt_id, nonce, self.scope),
            ).fetchone()
        return row is not None and row["event_id"] == event_id

    def _native_prediction_projection_matches(self, body: Mapping[str, Any], event_id: str) -> bool:
        with self._memory.lock:
            row = self._memory.db.execute(
                "SELECT receipt_id,nonce,event_id,scope,candidate_id,candidate_version,"
                "candidate_digest,input_digest,split "
                "FROM e12a6_native_prediction_receipt_consumptions "
                "WHERE receipt_id=? AND nonce=? AND scope=?",
                (body["receipt_id"], body["nonce"], self.scope),
            ).fetchone()
        expected = (
            body["receipt_id"], body["nonce"], event_id, self.scope,
            body["candidate_id"], body["candidate_version"],
            body["candidate_digest"], body["input_digest"], body["split"],
        )
        return row is not None and tuple(row) == expected

    def _find_consumed_authorization_for_candidate(self, candidate_id: str, candidate_version: int) -> list[dict[str, Any]]:
        with self._memory.lock:
            rows = self._memory.db.execute(
                "SELECT event_id FROM memory_events WHERE event_type='e12a6_lifecycle' AND scope=? "
                "AND json_extract(payload_json,'$.kind')='authorization_consumed' "
                "AND json_extract(payload_json,'$.body.candidate_id')=? "
                "AND json_extract(payload_json,'$.body.candidate_version')=? ORDER BY seq",
                (self.scope, candidate_id, candidate_version),
            ).fetchall()
        return [self._get_consumed_authorization_by_event(row["event_id"]) for row in rows]

    def _list_consumed_authorizations(self, *, through_sequence: int | None = None) -> list[dict[str, Any]]:
        with self._memory.lock:
            if through_sequence is None:
                rows = self._memory.db.execute(
                    "SELECT event_id FROM e12a6_authorization_consumptions WHERE scope=? ORDER BY receipt_id",
                    (self.scope,),
                ).fetchall()
            else:
                rows = self._memory.db.execute(
                    "SELECT c.event_id FROM e12a6_authorization_consumptions c "
                    "JOIN memory_events e ON e.event_id=c.event_id "
                    "WHERE c.scope=? AND e.seq<=? ORDER BY c.receipt_id",
                    (self.scope, through_sequence),
                ).fetchall()
        return [self._get_consumed_authorization_by_event(row["event_id"]) for row in rows]

    def _get_consumed_authorization_by_event(self, event_id: str) -> dict[str, Any]:
        payload = self._get_event_payload(event_id)
        if payload is None or payload.get("kind") != "authorization_consumed":
            raise LifecyclePersistenceError("authorization projection points to an invalid event")
        return payload["body"]

    def _hydrate_checkpoint_snapshot(self, snapshot: dict[str, Any], checkpoint_sequence: int):
        required = {
            "schema_version", "scope", "last_sequence", "candidates", "evidence",
            "actions", "consumed_authorizations",
        }
        if (set(snapshot) != required or snapshot.get("schema_version") != EVENT_SCHEMA
                or snapshot.get("scope") != self.scope
                or snapshot.get("last_sequence") != checkpoint_sequence):
            raise LifecyclePersistenceError("checkpoint snapshot metadata mismatch")
        for name in ("candidates", "evidence", "actions", "consumed_authorizations"):
            if not isinstance(snapshot[name], list):
                raise LifecyclePersistenceError(f"checkpoint {name} must be a list")
        staged, state = _new_sqlite_lifecycle_ledger()
        try:
            state.begin()
            for raw in snapshot["candidates"]:
                candidate = _candidate_from_dict(raw)
                key = (candidate.candidate_id, candidate.version)
                if key in staged.candidates:
                    raise LifecyclePersistenceError("checkpoint contains duplicate candidates")
                staged.candidates[key] = candidate
            for raw in snapshot["evidence"]:
                evidence = _evidence_from_dict(raw)
                if evidence.evidence_id in staged.evidence:
                    raise LifecyclePersistenceError("checkpoint contains duplicate evidence")
                staged.evidence[evidence.evidence_id] = evidence
            for raw in snapshot["actions"]:
                action = _action_from_dict(raw)
                if action.action_id in staged._action_ids:
                    raise LifecyclePersistenceError("checkpoint contains duplicate action IDs")
                staged.actions.append(action)
                staged._action_ids.add(action.action_id)
            expected_authorizations = self._list_consumed_authorizations(
                through_sequence=checkpoint_sequence,
            )
            if snapshot["consumed_authorizations"] != expected_authorizations:
                raise LifecyclePersistenceError("checkpoint authorization projection mismatch")
            return staged, state
        except Exception:
            state.rollback()
            state.close()
            raise

    def _hydrate_checkpoint_pages(self, checkpoint: dict[str, Any]):
        header = checkpoint["snapshot"]
        required = {
            "schema_version", "scope", "last_sequence", "candidate_count",
            "evidence_count", "action_count", "authorization_count", "authorization_digest",
        }
        if (not isinstance(header, dict) or set(header) != required
                or header.get("schema_version") != EVENT_SCHEMA
                or header.get("scope") != self.scope
                or header.get("last_sequence") != checkpoint["checkpoint_sequence"]):
            raise LifecyclePersistenceError("checkpoint page header metadata mismatch")
        staged, state = _new_sqlite_lifecycle_ledger()
        counts = {"candidates": 0, "evidence": 0, "actions": 0}
        try:
            state.begin()
            for page in self._memory.iter_e12a6_lifecycle_checkpoint_pages(
                scope=self.scope,
                checkpoint_sequence=checkpoint["checkpoint_sequence"],
                expected_pages_digest=checkpoint["pages_digest"],
            ):
                if page["kind"] == "candidates":
                    for raw in page["items"]:
                        candidate = _candidate_from_dict(raw)
                        key = (candidate.candidate_id, candidate.version)
                        if key in staged.candidates:
                            raise LifecyclePersistenceError("checkpoint contains duplicate candidates")
                        staged.candidates[key] = candidate
                        counts["candidates"] += 1
                elif page["kind"] == "evidence":
                    for raw in page["items"]:
                        evidence = _evidence_from_dict(raw)
                        if evidence.evidence_id in staged.evidence:
                            raise LifecyclePersistenceError("checkpoint contains duplicate evidence")
                        staged.evidence[evidence.evidence_id] = evidence
                        counts["evidence"] += 1
                elif page["kind"] == "actions":
                    for raw in page["items"]:
                        action = _action_from_dict(raw)
                        if action.action_id in staged._action_ids:
                            raise LifecyclePersistenceError("checkpoint contains duplicate action IDs")
                        staged.actions.append(action)
                        staged._action_ids.add(action.action_id)
                        counts["actions"] += 1
                else:
                    raise LifecyclePersistenceError("checkpoint contains an unknown page kind")
            expected_counts = {
                "candidates": header["candidate_count"],
                "evidence": header["evidence_count"],
                "actions": header["action_count"],
            }
            if counts != expected_counts:
                raise LifecyclePersistenceError("checkpoint page row counts do not match its header")
            auth_count, auth_digest = self._memory.e12a6_authorization_projection_digest(
                scope=self.scope, through_sequence=checkpoint["checkpoint_sequence"],
            )
            if (auth_count != header["authorization_count"]
                    or auth_digest != header["authorization_digest"]):
                raise LifecyclePersistenceError("checkpoint authorization projection mismatch")
            return staged, state
        except Exception:
            state.rollback()
            state.close()
            raise

    def _restore(self) -> None:
        staged_state = None
        self._memory.lock.acquire()
        try:
            checkpoint = None
            try:
                candidate_checkpoint = self._memory.load_e12a6_lifecycle_checkpoint(scope=self.scope)
                if (candidate_checkpoint is not None
                        and candidate_checkpoint["checkpoint_schema"] == CHECKPOINT_SCHEMA
                        and candidate_checkpoint["scope"] == self.scope):
                    checkpoint_sequence = candidate_checkpoint["checkpoint_sequence"]
                    prefix_count, prefix_digest = self._memory.e12a6_lifecycle_prefix_digest(
                        scope=self.scope, through_sequence=checkpoint_sequence,
                    )
                    if (prefix_count == candidate_checkpoint["event_count"]
                            and prefix_digest == candidate_checkpoint["prefix_digest"]):
                        checkpoint = candidate_checkpoint
            except Exception:
                # A stale, incompatible, or corrupt checkpoint is disposable; the event log is authoritative.
                checkpoint = None

            staged = None
            if checkpoint is not None:
                try:
                    staged, staged_state = self._hydrate_checkpoint_pages(checkpoint)
                    previous = checkpoint["checkpoint_sequence"]
                except Exception:
                    # The snapshot is only an acceleration artifact; replay remains authoritative.
                    checkpoint = None
                    staged = None
                    staged_state = None
            if checkpoint is None:
                staged, staged_state = _new_sqlite_lifecycle_ledger()
                previous = 0
            events = self._memory.iter_domain_events(
                event_type="e12a6_lifecycle", scope=self.scope, after_sequence=previous,
            )
            if not staged_state.connection.in_transaction:
                staged_state.begin()
            for event in events:
                seq=event["sequence"]
                if isinstance(seq,bool) or not isinstance(seq,int) or seq<=previous:
                    raise LifecyclePersistenceError("event sequence is not strictly increasing")
                previous=seq; payload=event["payload"]
                if payload.get("schema_version")!=EVENT_SCHEMA:
                    raise LifecyclePersistenceError("unsupported lifecycle event schema")
                kind=payload.get("kind"); body=payload.get("body")
                if not isinstance(body,dict): raise LifecyclePersistenceError("event body must be an object")
                if kind=="candidate_registered": staged.add_candidate(_candidate_from_dict(body["candidate"]))
                elif kind=="evidence_registered": staged.add_evidence(_evidence_from_dict(body["evidence"]))
                elif kind=="action_applied": staged.apply(_action_from_dict(body["action"]))
                elif kind=="revision_created":
                    args=dict(body["arguments"])
                    for k in ("conditions","supporting_families","input_types","evidence_ids"): args[k]=tuple(args.get(k,()))
                    made=staged.create_revision(**args)
                    if _candidate_to_dict(made)!=body["candidate"]:
                        raise LifecyclePersistenceError("revision replay mismatch")
                elif kind=="authorization_consumed":
                    required = {
                        "receipt_id", "nonce", "authorization_ref", "episode_id", "scope",
                        "parent_state_ref", "branch_ids", "authorization_evidence_refs",
                        "evidence_refs", "issuer_id", "verifier_id", "authorization_event_digest",
                        "receipt_issued_at", "receipt_expires_at", "candidate_id", "candidate_version", "consumed_at",
                        "submitter_workload_id", "submitter_identity_provider",
                        "submitter_authentication_method", "submitter_credential_fingerprint",
                    }
                    if set(body) != required:
                        raise LifecyclePersistenceError("authorization consumption has an invalid schema")
                    receipt_id, nonce = body["receipt_id"], body["nonce"]
                    if (not isinstance(receipt_id, str) or not receipt_id.strip()
                            or not isinstance(nonce, str) or not nonce.strip()
                            or not self._authorization_projection_matches(receipt_id, nonce, event["event_id"])):
                        raise LifecyclePersistenceError("authorization receipt/nonce is missing from its SQLite uniqueness projection")
                    if body["scope"] != self.scope:
                        raise LifecyclePersistenceError("authorization consumption scope mismatch")
                    candidate = staged.candidates.get((body["candidate_id"], body["candidate_version"]))
                    if candidate is None:
                        raise LifecyclePersistenceError("authorization consumed before candidate registration")
                    if set(body["evidence_refs"]) != set(candidate.evidence_ids):
                        raise LifecyclePersistenceError("authorization evidence does not cover candidate evidence")
                    if any(ref not in staged.evidence for ref in body["evidence_refs"]):
                        raise LifecyclePersistenceError("authorization consumed before evidence registration")
                    if any(staged.evidence[ref].episode_id != body["episode_id"] for ref in body["evidence_refs"]):
                        raise LifecyclePersistenceError("authorization receipt evidence episode mismatch")
                    try:
                        definition = json.loads(candidate.canonical_expression)
                        merge = definition["branch_merge"]
                        consumed_at = datetime.fromisoformat(body["consumed_at"].replace("Z", "+00:00"))
                        receipt_issued_at = datetime.fromisoformat(body["receipt_issued_at"].replace("Z", "+00:00"))
                        receipt_expires_at = datetime.fromisoformat(body["receipt_expires_at"].replace("Z", "+00:00"))
                    except (TypeError, ValueError, KeyError) as exc:
                        raise LifecyclePersistenceError("authorization candidate binding is malformed") from exc
                    identity_fields = (
                        "submitter_workload_id", "submitter_identity_provider",
                        "submitter_authentication_method", "submitter_credential_fingerprint",
                    )
                    if any(not isinstance(body.get(field), str) or not body[field].strip() for field in identity_fields):
                        raise LifecyclePersistenceError("authorization consumption submitter identity is incomplete")
                    if (len(body["submitter_credential_fingerprint"]) != 64
                            or any(char not in "0123456789abcdef" for char in body["submitter_credential_fingerprint"])):
                        raise LifecyclePersistenceError("authorization consumption submitter fingerprint is invalid")
                    if (not isinstance(merge, dict)
                            or merge.get("authorization_ref") != body["authorization_ref"]
                            or set(definition.get("branch_ids", ())) != set(body["branch_ids"])
                            or set(merge.get("authorization_evidence_refs", ())) != set(body["authorization_evidence_refs"])
                            or body["parent_state_ref"] not in candidate.parent_refs
                            or consumed_at.tzinfo is None or receipt_issued_at.tzinfo is None
                            or receipt_expires_at.tzinfo is None
                            or consumed_at < receipt_issued_at or consumed_at >= receipt_expires_at):
                        raise LifecyclePersistenceError("authorization consumption does not bind the candidate merge")
                    if event["event_id"] != f"e12a6:authorization-consumed:{receipt_id}":
                        raise LifecyclePersistenceError("authorization consumption event ID mismatch")
                elif kind == "native_prediction_receipt_consumed":
                    required = {
                        "receipt_id", "nonce", "scope", "candidate_id",
                        "candidate_version", "candidate_digest", "input_digest", "split",
                    }
                    if set(body) != required:
                        raise LifecyclePersistenceError("native prediction receipt consumption has an invalid schema")
                    receipt_id, nonce = body["receipt_id"], body["nonce"]
                    if (not isinstance(receipt_id, str) or not receipt_id.strip()
                            or not isinstance(nonce, str) or not nonce.strip()
                            or event["event_id"] != f"e12a6:native-prediction-receipt-consumed:{receipt_id}"
                            or not self._native_prediction_projection_matches(body, event["event_id"])):
                        raise LifecyclePersistenceError(
                            "native prediction receipt/nonce is missing from its SQLite uniqueness projection"
                        )
                    if body["scope"] != self.scope:
                        raise LifecyclePersistenceError("native prediction receipt scope mismatch")
                    if (not isinstance(body["candidate_id"], str) or not body["candidate_id"].strip()
                            or type(body["candidate_version"]) is not int or body["candidate_version"] < 1
                            or any(not isinstance(body[field], str) or len(body[field]) != 64
                                   or any(char not in "0123456789abcdef" for char in body[field])
                                   for field in ("candidate_digest", "input_digest"))
                            or body["split"] not in {"SUPPORT", "GATE_DEV", "GATE_FINAL", "LOCKED_TEST"}):
                        raise LifecyclePersistenceError("native prediction receipt consumption fields are invalid")
                    candidate = staged.candidates.get((body["candidate_id"], body["candidate_version"]))
                    if candidate is None or candidate.state is not CandidateState.OBSERVED:
                        raise LifecyclePersistenceError("native prediction receipt consumed before OBSERVED candidate registration")
                    if (hashlib.sha256(candidate.canonical_expression.encode("utf-8")).hexdigest()
                            != body["candidate_digest"]):
                        raise LifecyclePersistenceError("native prediction receipt candidate digest mismatch")
                    try:
                        definition = json.loads(candidate.canonical_expression)
                    except (TypeError, ValueError) as exc:
                        raise LifecyclePersistenceError("native prediction candidate expression is malformed") from exc
                    if (not isinstance(definition, dict)
                            or canonical_json(definition) != candidate.canonical_expression
                            or definition.get("schema") != "cpg-ei-native-prediction@1"
                            or definition.get("semantic_status") != "HYPOTHESIS_ONLY"
                            or definition.get("scope") != self.scope
                            or definition.get("input_digest") != body["input_digest"]
                            or definition.get("track_id") != candidate.proposer_family):
                        raise LifecyclePersistenceError("native prediction receipt does not bind candidate definition")
                    evidence_ids = candidate.evidence_ids
                    reveal_ids = definition.get("reveal_event_ids")
                    if (not evidence_ids or len(evidence_ids) != len(set(evidence_ids))
                            or not isinstance(reveal_ids, list)
                            or reveal_ids != sorted(evidence_ids)
                            or any(ref not in staged.evidence for ref in evidence_ids)):
                        raise LifecyclePersistenceError("native prediction receipt evidence lineage is incomplete")
                    expected_role = {
                        "SUPPORT": SplitRole.TRAIN,
                        "GATE_DEV": SplitRole.GATE_DEV,
                        "GATE_FINAL": SplitRole.GATE_FINAL,
                        "LOCKED_TEST": SplitRole.LOCKED_TEST,
                    }[body["split"]]
                    candidate_evidence = [staged.evidence[ref] for ref in evidence_ids]
                    if (any(item.split_role is not expected_role
                            or item.episode_id != candidate_evidence[0].episode_id
                            for item in candidate_evidence)
                            or definition.get("reveal_event_ids") != sorted(evidence_ids)):
                        raise LifecyclePersistenceError("native prediction receipt evidence split/episode mismatch")
                else: raise LifecyclePersistenceError(f"unknown lifecycle event kind: {kind!r}")
            staged_state.commit()
            previous_state = self._runtime_state
            self._ledger=staged; self._runtime_state=staged_state; self._last_sequence=previous
            if previous_state is not None and previous_state is not staged_state:
                previous_state.close()
        except LifecyclePersistenceError:
            if staged_state is not None:
                staged_state.rollback()
                staged_state.close()
            raise
        except Exception as exc:
            if staged_state is not None:
                staged_state.rollback()
                staged_state.close()
            raise LifecyclePersistenceError(f"lifecycle replay failed: {exc}") from exc
        finally:
            self._memory.lock.release()

    def _apply_durable_state(self, mutation: Callable[[], None]) -> None:
        """Apply scratch mutations atomically; rebuild from authoritative events on failure."""
        state = self._runtime_state
        try:
            state.begin()
            mutation()
            state.commit()
        except Exception as mutation_error:
            try:
                state.rollback()
            except Exception:
                pass
            try:
                self._restore()
            except Exception as restore_error:
                if self._runtime_state is state:
                    state.close()
                    self._runtime_state = None
                    self._ledger = None
                    self._last_sequence = 0
                raise LifecyclePersistenceError(
                    "durable lifecycle event committed but runtime state recovery failed; adapter is fail-closed"
                ) from restore_error
            # The authoritative event is durable and replay has reconstructed its state.
            return

    def _commit(self,event_id: str,payload: dict[str,Any],apply_state: Callable[[], None]) -> LifecycleEventReceipt:
        raw=self._memory.append_lifecycle_event(event_id=event_id,scope=self.scope,
          payload=payload,expected_sequence=self._last_sequence)
        receipt=LifecycleEventReceipt(event_id,raw["sequence"],raw["payload_digest"],raw["replayed"])
        if receipt.replayed:
            if self._get_event_payload(event_id)!=payload:
                raise LifecyclePersistenceError("replayed event differs from local history")
            # A concurrent writer may have committed this exact event after our
            # last refresh. Rehydrate rather than leaving this instance stale.
            self._restore()
            return receipt
        self._apply_durable_state(apply_state)
        self._last_sequence=receipt.sequence
        return receipt

    def register_candidate(self,candidate: Candidate) -> LifecycleEventReceipt:
        eid=f"e12a6:candidate:{candidate.candidate_id}@{candidate.version}"
        payload={"schema_version":EVENT_SCHEMA,"kind":"candidate_registered","body":{"candidate":_candidate_to_dict(candidate)}}
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            key=(candidate.candidate_id,candidate.version); old=self._ledger.candidates.get(key)
            if old is not None:
                if old!=candidate or self._get_event_payload(eid)!=payload: raise LifecyclePersistenceError("candidate ID content conflict")
                r=self._get_event_receipt(eid); return r
            self._ledger.validate_candidate(candidate)
            return self._commit(eid,payload,lambda: self._ledger.add_candidate(candidate))

    def register_evidence(self,evidence: Evidence) -> LifecycleEventReceipt:
        safe_evidence = _safe_evidence(evidence)
        eid=f"e12a6:evidence:{safe_evidence.evidence_id}"
        payload={"schema_version":EVENT_SCHEMA,"kind":"evidence_registered","body":{"evidence":_evidence_to_dict(safe_evidence)}}
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            old=self._ledger.evidence.get(safe_evidence.evidence_id)
            if old is not None:
                if old!=safe_evidence or self._get_event_payload(eid)!=payload: raise LifecyclePersistenceError("evidence ID content conflict")
                r=self._get_event_receipt(eid); return r
            self._ledger.validate_evidence(safe_evidence)
            return self._commit(eid,payload,lambda: self._ledger.add_evidence(safe_evidence))


    def register_native_prediction_bundle(
        self,
        candidate: Candidate,
        evidence: tuple[Evidence, ...] | list[Evidence],
        *,
        receipt: VerifiedNativePredictionReceipt,
    ) -> LifecycleBundleReceipt:
        """Atomically register a verified native prediction and consume its E09 receipt."""
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be Candidate")
        if candidate.state is not CandidateState.OBSERVED:
            raise LifecyclePersistenceError("native prediction candidate must enter as OBSERVED")
        if not isinstance(receipt, VerifiedNativePredictionReceipt):
            raise TypeError("receipt must be a VerifiedNativePredictionReceipt")
        if not isinstance(evidence, (tuple, list)) or not evidence or any(
            not isinstance(item, Evidence) for item in evidence
        ):
            raise TypeError("native evidence must be a non-empty sequence of Evidence")
        if receipt.scope != self.scope:
            raise LifecyclePersistenceError("native receipt scope does not match lifecycle ledger")
        try:
            definition = json.loads(candidate.canonical_expression)
        except (TypeError, ValueError) as exc:
            raise LifecyclePersistenceError("native candidate expression is invalid JSON") from exc
        native_fields = {
            "schema", "semantic_status", "candidate_ref", "track_id", "scope",
            "grammar_version", "definition_digest", "input_digest",
            "interop_commit_digest", "inference_status", "prediction",
            "abstention_reason", "source_evidence_refs", "reveal_event_ids",
        }
        if (not isinstance(definition, dict) or set(definition) != native_fields
                or canonical_json(definition) != candidate.canonical_expression
                or definition.get("schema") != "cpg-ei-native-prediction@1"
                or definition.get("semantic_status") != "HYPOTHESIS_ONLY"
                or definition.get("scope") != self.scope
                or definition.get("track_id") != candidate.proposer_family
                or definition.get("input_digest") != receipt.input_digest
                or definition.get("interop_commit_digest") != receipt.interop_commit_digest):
            raise LifecyclePersistenceError("native candidate definition is not bound to the verified receipt")
        if (candidate.candidate_id != receipt.candidate_id
                or candidate.version != receipt.candidate_version
                or hashlib.sha256(candidate.canonical_expression.encode("utf-8")).hexdigest()
                != receipt.candidate_digest):
            raise LifecyclePersistenceError("native receipt does not bind the exact candidate identity/digest")
        source_refs = definition.get("source_evidence_refs")
        if (not isinstance(source_refs, list) or not source_refs
                or any(not isinstance(item, str) or not item.strip() for item in source_refs)
                or len(source_refs) != len(set(source_refs))
                or tuple(sorted(source_refs)) != tuple(receipt.source_evidence_refs)):
            raise LifecyclePersistenceError("native candidate source evidence lineage differs from receipt")
        reveal_ids = definition.get("reveal_event_ids")
        expected_reveals = tuple(sorted(event_id for event_id, _digest in receipt.reveal_events))
        if (not isinstance(reveal_ids, list) or reveal_ids != list(expected_reveals)
                or tuple(sorted(candidate.evidence_ids)) != expected_reveals):
            raise LifecyclePersistenceError("native candidate reveal lineage differs from verified receipt")
        split_to_role = {
            "SUPPORT": SplitRole.TRAIN,
            "GATE_DEV": SplitRole.GATE_DEV,
            "GATE_FINAL": SplitRole.GATE_FINAL,
            "LOCKED_TEST": SplitRole.LOCKED_TEST,
        }
        expected_role = split_to_role.get(receipt.split)
        if expected_role is None:
            raise LifecyclePersistenceError("native receipt split is unsupported")
        verified_evidence = tuple(sorted(receipt.evidence, key=lambda item: item.evidence_id))
        provided_evidence = tuple(sorted(evidence, key=lambda item: item.evidence_id))
        if provided_evidence != verified_evidence:
            raise LifecyclePersistenceError("native evidence DTOs differ from the signed receipt projection")
        safe_evidence = tuple(_safe_evidence(item) for item in verified_evidence)
        evidence_ids = tuple(item.evidence_id for item in safe_evidence)
        if (len(set(evidence_ids)) != len(evidence_ids)
                or set(evidence_ids) != set(expected_reveals)
                or any(item.episode_id != receipt.episode_id
                       or item.model_version != receipt.model_version
                       or item.split_role is not expected_role
                       for item in verified_evidence)):
            raise LifecyclePersistenceError("native evidence identity, model, episode, or split mismatch")

        candidate_event_id = f"e12a6:candidate:{candidate.candidate_id}@{candidate.version}"
        candidate_payload = {
            "schema_version": EVENT_SCHEMA, "kind": "candidate_registered",
            "body": {"candidate": _candidate_to_dict(candidate)},
        }
        evidence_events = [
            (
                f"e12a6:evidence:{item.evidence_id}",
                {"schema_version": EVENT_SCHEMA, "kind": "evidence_registered",
                 "body": {"evidence": _evidence_to_dict(item)}},
            )
            for item in safe_evidence
        ]
        consumed_event_id = f"e12a6:native-prediction-receipt-consumed:{receipt.receipt_id}"
        consumed_payload = {
            "schema_version": EVENT_SCHEMA,
            "kind": "native_prediction_receipt_consumed",
            "body": {
                "receipt_id": receipt.receipt_id,
                "nonce": receipt.nonce,
                "scope": receipt.scope,
                "candidate_id": candidate.candidate_id,
                "candidate_version": candidate.version,
                "candidate_digest": receipt.candidate_digest,
                "input_digest": receipt.input_digest,
                "split": receipt.split,
            },
        }
        events = [
            {"event_id": event_id, "payload": payload}
            for event_id, payload in evidence_events
        ]
        events.append({"event_id": candidate_event_id, "payload": candidate_payload})
        events.append({"event_id": consumed_event_id, "payload": consumed_payload})

        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            prior = self._memory.db.execute(
                "SELECT receipt_id,nonce,event_id,scope,candidate_id,candidate_version,"
                "candidate_digest,input_digest,split "
                "FROM e12a6_native_prediction_receipt_consumptions "
                "WHERE receipt_id=? OR nonce=?",
                (receipt.receipt_id, receipt.nonce),
            ).fetchone()
            expected_consumption = (
                receipt.receipt_id, receipt.nonce, consumed_event_id, receipt.scope,
                candidate.candidate_id, candidate.version, receipt.candidate_digest,
                receipt.input_digest, receipt.split,
            )
            if prior is not None and tuple(prior) != expected_consumption:
                raise LifecyclePersistenceError("native receipt ID or nonce was consumed for another binding")

            key = (candidate.candidate_id, candidate.version)
            old_candidate = self._ledger.candidates.get(key)
            old_evidence = [self._ledger.evidence.get(item.evidence_id) for item in safe_evidence]
            present = [old_candidate is not None] + [item is not None for item in old_evidence]
            if any(present):
                if not all(present):
                    raise LifecyclePersistenceError("partial native candidate bundle already exists")
                if old_candidate != candidate or any(
                    old != item for old, item in zip(old_evidence, safe_evidence)
                ):
                    raise LifecyclePersistenceError("native candidate bundle identity/content conflict")
                expected_payloads = dict(evidence_events + [
                    (candidate_event_id, candidate_payload),
                    (consumed_event_id, consumed_payload),
                ])
                if any(self._get_event_payload(event_id) != payload
                       for event_id, payload in expected_payloads.items()):
                    raise LifecyclePersistenceError("native candidate bundle event history mismatch")
                if prior is None:
                    raise LifecyclePersistenceError("native candidate exists without its receipt consumption")
                evidence_receipts = tuple(
                    self._get_event_receipt(event_id) for event_id, _payload in evidence_events
                )
                candidate_receipt = self._get_event_receipt(candidate_event_id)
                consumed_receipt = self._get_event_receipt(consumed_event_id)
                if candidate_receipt is None or consumed_receipt is None or any(
                    item is None for item in evidence_receipts
                ):
                    raise LifecyclePersistenceError("native candidate bundle event receipt is missing")
                return LifecycleBundleReceipt(
                    candidate_receipt, evidence_receipts, True, None, consumed_receipt,
                )

            for item in safe_evidence:
                self._ledger.validate_evidence(item)
            self._ledger.validate_candidate(candidate)
            raw_receipts = self._memory.append_lifecycle_events(
                events=events, scope=self.scope, expected_sequence=self._last_sequence,
            )
            receipts = {
                raw["event_id"]: LifecycleEventReceipt(
                    raw["event_id"], raw["sequence"], raw["payload_digest"], raw["replayed"],
                )
                for raw in raw_receipts
            }
            if any(item.replayed for item in receipts.values()):
                self._restore()
                if (self._ledger.candidates.get(key) != candidate
                        or any(self._ledger.evidence.get(item.evidence_id) != item
                               for item in safe_evidence)):
                    raise LifecyclePersistenceError("replayed native bundle differs from restored ledger")
                return LifecycleBundleReceipt(
                    receipts[candidate_event_id],
                    tuple(receipts[event_id] for event_id, _payload in evidence_events),
                    True, None, receipts[consumed_event_id],
                )

            def apply_native_bundle() -> None:
                for item in safe_evidence:
                    self._ledger.add_evidence(item)
                self._ledger.add_candidate(candidate)

            self._apply_durable_state(apply_native_bundle)
            self._last_sequence = raw_receipts[-1]["sequence"]
            return LifecycleBundleReceipt(
                receipts[candidate_event_id],
                tuple(receipts[event_id] for event_id, _payload in evidence_events),
                False, None, receipts[consumed_event_id],
            )

    def register_candidate_bundle(
        self,
        candidate: Candidate,
        evidence: tuple[Evidence, ...] | list[Evidence],
        *,
        authorization_receipt: VerifiedE09VerificationReceipt | None = None,
        consumed_at: datetime | None = None,
        writer_identity: Mapping[str, str] | None = None,
    ) -> LifecycleBundleReceipt:
        """Atomically register a candidate/evidence bundle and consume its verifier receipt."""
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be Candidate")
        if not isinstance(evidence, (tuple, list)) or any(not isinstance(x, Evidence) for x in evidence):
            raise TypeError("evidence must be a sequence of Evidence")
        safe_evidence = tuple(sorted((_safe_evidence(x) for x in evidence), key=lambda x: x.evidence_id))
        evidence_ids = [x.evidence_id for x in safe_evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise LifecyclePersistenceError("candidate bundle contains duplicate evidence IDs")
        candidate_id = f"e12a6:candidate:{candidate.candidate_id}@{candidate.version}"
        candidate_payload = {
            "schema_version": EVENT_SCHEMA, "kind": "candidate_registered",
            "body": {"candidate": _candidate_to_dict(candidate)},
        }
        evidence_events = [
            (
                f"e12a6:evidence:{item.evidence_id}",
                {"schema_version": EVENT_SCHEMA, "kind": "evidence_registered",
                 "body": {"evidence": _evidence_to_dict(item)}},
            )
            for item in safe_evidence
        ]

        authorization_event = None
        authorization_body = None
        if authorization_receipt is None:
            if consumed_at is not None or writer_identity is not None:
                raise LifecyclePersistenceError("receipt consumption metadata requires a verified authorization receipt")
        else:
            if not isinstance(authorization_receipt, VerifiedE09VerificationReceipt):
                raise TypeError("authorization_receipt must be a VerifiedE09VerificationReceipt")
            if not isinstance(consumed_at, datetime) or consumed_at.tzinfo is None:
                raise LifecyclePersistenceError("receipt consumption requires timezone-aware writer time")
            receipt = authorization_receipt
            identity_fields = {
                "workload_id", "identity_provider", "authentication_method", "credential_fingerprint",
            }
            if not isinstance(writer_identity, Mapping) or set(writer_identity) != identity_fields:
                raise LifecyclePersistenceError("receipt consumption requires authenticated writer identity")
            if any(not isinstance(writer_identity[field], str) or not writer_identity[field].strip()
                   for field in identity_fields):
                raise LifecyclePersistenceError("authenticated writer identity fields must be non-empty strings")
            fingerprint = writer_identity["credential_fingerprint"]
            if len(fingerprint) != 64 or any(char not in "0123456789abcdef" for char in fingerprint):
                raise LifecyclePersistenceError("writer credential fingerprint must be lowercase SHA-256")
            consumed_at = consumed_at.astimezone(receipt.expires_at.tzinfo)
            if receipt.scope != self.scope:
                raise LifecyclePersistenceError("authorization receipt scope does not match lifecycle ledger")
            if consumed_at < receipt.issued_at or consumed_at >= receipt.expires_at:
                raise LifecyclePersistenceError("authorization receipt is not valid at consumption time")
            if (len(set(receipt.evidence_refs)) != len(receipt.evidence_refs)
                    or set(receipt.evidence_refs) != set(evidence_ids)):
                raise LifecyclePersistenceError("authorization receipt does not cover the candidate evidence bundle")
            if (not set(receipt.authorization_evidence_refs).issubset(set(receipt.evidence_refs))
                    or len(set(receipt.branch_ids)) != len(receipt.branch_ids)):
                raise LifecyclePersistenceError("authorization receipt branch/evidence bindings are invalid")
            if {item.evidence_id for item in receipt.evidence} != set(evidence_ids):
                raise LifecyclePersistenceError("authorization receipt evidence DTOs do not match bundle evidence")
            if any(item.episode_id != receipt.episode_id for item in receipt.evidence):
                raise LifecyclePersistenceError("receipt DTO episode differs from receipt")
            if any(item.episode_id != receipt.episode_id for item in safe_evidence):
                raise LifecyclePersistenceError("candidate evidence episode differs from authorization receipt")
            try:
                definition = json.loads(candidate.canonical_expression)
                merge = definition["branch_merge"]
            except (TypeError, ValueError, KeyError) as exc:
                raise LifecyclePersistenceError("authorized candidate must contain a typed branch merge definition") from exc
            if (not isinstance(merge, dict)
                    or merge.get("authorization_ref") != receipt.authorization_ref
                    or set(definition.get("branch_ids", ())) != set(receipt.branch_ids)
                    or set(merge.get("authorization_evidence_refs", ())) != set(receipt.authorization_evidence_refs)
                    or receipt.parent_state_ref not in candidate.parent_refs):
                raise LifecyclePersistenceError("authorization receipt does not bind the candidate branch merge")
            authorization_body = {
                "receipt_id": receipt.receipt_id,
                "nonce": receipt.nonce,
                "authorization_ref": receipt.authorization_ref,
                "episode_id": receipt.episode_id,
                "scope": receipt.scope,
                "parent_state_ref": receipt.parent_state_ref,
                "branch_ids": list(receipt.branch_ids),
                "authorization_evidence_refs": list(receipt.authorization_evidence_refs),
                "evidence_refs": list(receipt.evidence_refs),
                "issuer_id": receipt.issuer_id,
                "verifier_id": receipt.verifier_id,
                "authorization_event_digest": receipt.authorization_event_digest,
                "receipt_issued_at": receipt.issued_at.isoformat(),
                "receipt_expires_at": receipt.expires_at.isoformat(),
                "candidate_id": candidate.candidate_id,
                "candidate_version": candidate.version,
                "consumed_at": consumed_at.isoformat(),
                "submitter_workload_id": writer_identity["workload_id"],
                "submitter_identity_provider": writer_identity["identity_provider"],
                "submitter_authentication_method": writer_identity["authentication_method"],
                "submitter_credential_fingerprint": writer_identity["credential_fingerprint"],
            }
            prior_receipt_use = self._get_consumed_authorization(receipt.receipt_id)
            if prior_receipt_use is not None:
                prior_binding = dict(prior_receipt_use)
                current_binding = dict(authorization_body)
                prior_binding.pop("consumed_at", None)
                current_binding.pop("consumed_at", None)
                if prior_binding != current_binding:
                    raise LifecyclePersistenceError("authorization receipt was already consumed for another binding")
                authorization_body["consumed_at"] = prior_receipt_use["consumed_at"]
            authorization_event = (
                f"e12a6:authorization-consumed:{receipt.receipt_id}",
                {"schema_version": EVENT_SCHEMA, "kind": "authorization_consumed",
                 "body": authorization_body},
            )

        events = [
            {"event_id": event_id, "payload": payload}
            for event_id, payload in evidence_events
        ]
        events.append({"event_id": candidate_id, "payload": candidate_payload})
        if authorization_event is not None:
            events.append({"event_id": authorization_event[0], "payload": authorization_event[1]})

        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            if authorization_receipt is not None:
                prior_use = self._get_consumed_authorization(authorization_receipt.receipt_id)
                nonce_used = self._has_consumed_nonce(authorization_receipt.nonce)
                if ((prior_use is not None and prior_use != authorization_body)
                        or (nonce_used and prior_use is None)):
                    raise LifecyclePersistenceError("authorization receipt or nonce was already consumed")
            key = (candidate.candidate_id, candidate.version)
            old_candidate = self._ledger.candidates.get(key)
            old_evidence = [self._ledger.evidence.get(item.evidence_id) for item in safe_evidence]
            present = [old_candidate is not None] + [item is not None for item in old_evidence]
            if any(present):
                if not all(present):
                    raise LifecyclePersistenceError("partial candidate bundle already exists")
                if old_candidate != candidate or any(
                    old != item for old, item in zip(old_evidence, safe_evidence)
                ):
                    raise LifecyclePersistenceError("candidate bundle identity/content conflict")
                prior_consumptions = self._find_consumed_authorization_for_candidate(
                    candidate.candidate_id, candidate.version,
                )
                if prior_consumptions and authorization_receipt is None:
                    raise LifecyclePersistenceError("receipt-backed candidate replay requires the same receipt")
                expected_payloads = dict(evidence_events + [(candidate_id, candidate_payload)])
                if authorization_event is not None:
                    expected_payloads[authorization_event[0]] = authorization_event[1]
                if any(self._get_event_payload(eid) != payload for eid, payload in expected_payloads.items()):
                    raise LifecyclePersistenceError("candidate bundle event history mismatch")
                evidence_receipts = tuple(self._get_event_receipt(eid) for eid, _ in evidence_events)
                prior = self._get_event_receipt(candidate_id)
                auth_receipt = None
                if authorization_event is not None:
                    auth_receipt = self._get_event_receipt(authorization_event[0])
                return LifecycleBundleReceipt(
                    LifecycleEventReceipt(prior.event_id, prior.sequence, prior.payload_digest, True),
                    evidence_receipts, True, auth_receipt,
                )

            for item in safe_evidence:
                self._ledger.validate_evidence(item)
            self._ledger.validate_candidate(candidate)
            raw_receipts = self._memory.append_lifecycle_events(
                events=events, scope=self.scope, expected_sequence=self._last_sequence,
            )
            receipts = {
                raw["event_id"]: LifecycleEventReceipt(
                    raw["event_id"], raw["sequence"], raw["payload_digest"], raw["replayed"],
                )
                for raw in raw_receipts
            }
            if any(item.replayed for item in receipts.values()):
                # append_lifecycle_events guarantees all-or-none replay. Rebuild
                # the local ledger from that committed bundle before returning.
                self._restore()
                if (self._ledger.candidates.get(key) != candidate
                        or any(self._ledger.evidence.get(item.evidence_id) != item
                               for item in safe_evidence)):
                    raise LifecyclePersistenceError(
                        "replayed bundle does not match the reconstructed lifecycle ledger"
                    )
                auth_receipt = (
                    receipts[authorization_event[0]] if authorization_event is not None else None
                )
                return LifecycleBundleReceipt(
                    receipts[candidate_id],
                    tuple(receipts[event_id] for event_id, _ in evidence_events),
                    True,
                    auth_receipt,
                )
            def apply_bundle_state() -> None:
                for item in safe_evidence:
                    self._ledger.add_evidence(item)
                self._ledger.add_candidate(candidate)

            self._apply_durable_state(apply_bundle_state)
            self._last_sequence = raw_receipts[-1]["sequence"]
            auth_receipt = None
            if authorization_event is not None:
                auth_event_id, auth_payload = authorization_event
                auth_receipt = receipts[auth_event_id]
            return LifecycleBundleReceipt(
                receipts[candidate_id],
                tuple(receipts[event_id] for event_id, _ in evidence_events),
                False,
                auth_receipt,
            )

    def apply(self,action: Action) -> LifecycleEventReceipt:
        eid=f"e12a6:action:{action.action_id}"
        payload={"schema_version":EVENT_SCHEMA,"kind":"action_applied","body":{"action":_action_to_dict(action)}}
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            if action.action_id in self._ledger._action_ids:
                r=self._get_event_receipt(eid)
                if r is None or self._get_event_payload(eid)!=payload: raise LifecyclePersistenceError("action ID content conflict")
                return r
            self._ledger.validate_action(action)
            return self._commit(eid,payload,lambda: self._ledger.apply(action))

    def create_revision(self,candidate_id: str,version: int,**kwargs: Any):
        args=dict(kwargs)
        for k in ("conditions","supporting_families","input_types","evidence_ids"):
            if k in args: args[k]=tuple(args[k])
        eid=f"e12a6:revision:{candidate_id}@{version+1}"
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            existing=self._ledger.candidates.get((candidate_id,version+1))
            if existing is not None:
                recorded={"candidate_id":candidate_id,"version":version,**args}
                recorded={k:list(v) if isinstance(v,tuple) else v for k,v in recorded.items()}
                expected={"schema_version":EVENT_SCHEMA,"kind":"revision_created",
                  "body":{"arguments":recorded,"candidate":_candidate_to_dict(existing)}}
                if self._get_event_payload(eid)!=expected:
                    raise LifecyclePersistenceError("revision identity reused with different content")
                r=self._get_event_receipt(eid)
                if r is None: raise LifecyclePersistenceError("revision event receipt is missing")
                return existing,r
            made=self._ledger.build_revision(candidate_id,version,**args)
            recorded={"candidate_id":candidate_id,"version":version,**args}
            recorded={k:list(v) if isinstance(v,tuple) else v for k,v in recorded.items()}
            payload={"schema_version":EVENT_SCHEMA,"kind":"revision_created",
              "body":{"arguments":recorded,"candidate":_candidate_to_dict(made)}}
            receipt=self._commit(eid,payload,lambda: self._ledger.add_revision(made))
            return made,receipt

    def snapshot(self) -> dict[str,Any]:
        with self._lock, self._memory.lock:
            self._refresh_if_stale()
            return {"schema_version":EVENT_SCHEMA,"scope":self.scope,"last_sequence":self._last_sequence,
              "candidates":[_candidate_to_dict(v) for _,v in sorted(self._ledger.candidates.items())],
              "evidence":[_evidence_to_dict(v) for _,v in sorted(self._ledger.evidence.items())],
              "actions":[_action_to_dict(v) for v in self._ledger.actions],
              "consumed_authorizations":self._list_consumed_authorizations()}

    def _iter_checkpoint_pages(self, *, page_size: int = 128):
        """Yield bounded JSON pages from the disk-backed runtime state."""
        def emit(kind: str, values, convert):
            page_index = 0
            page = []
            for value in values:
                page.append(convert(value))
                if len(page) >= page_size:
                    yield kind, page_index, page
                    page_index += 1
                    page = []
            if page:
                yield kind, page_index, page

        yield from emit(
            "candidates",
            (value for _key, value in self._ledger.candidates.iter_items()),
            _candidate_to_dict,
        )
        yield from emit(
            "evidence",
            (value for _key, value in self._ledger.evidence.iter_items()),
            _evidence_to_dict,
        )
        yield from emit("actions", iter(self._ledger.actions), _action_to_dict)

    def checkpoint(self) -> dict[str, Any]:
        """Publish a bounded-page checkpoint without materializing the full ledger in Python."""
        with self._lock:
            with self._memory.lock:
                self._refresh_if_stale()
                sequence = self._last_sequence
                event_count, prefix_digest = self._memory.e12a6_lifecycle_prefix_digest(
                    scope=self.scope, through_sequence=sequence,
                )
                authorization_count, authorization_digest = (
                    self._memory.e12a6_authorization_projection_digest(
                        scope=self.scope, through_sequence=sequence,
                    )
                )
                header = {
                    "schema_version": EVENT_SCHEMA,
                    "scope": self.scope,
                    "last_sequence": sequence,
                    "candidate_count": len(self._ledger.candidates),
                    "evidence_count": len(self._ledger.evidence),
                    "action_count": len(self._ledger.actions),
                    "authorization_count": authorization_count,
                    "authorization_digest": authorization_digest,
                }
                try:
                    return self._memory.save_e12a6_lifecycle_checkpoint_pages(
                        scope=self.scope, checkpoint_schema=CHECKPOINT_SCHEMA,
                        checkpoint_sequence=sequence, event_count=event_count,
                        prefix_digest=prefix_digest, snapshot_header=header,
                        pages=self._iter_checkpoint_pages(),
                    )
                except Exception as exc:
                    raise LifecyclePersistenceError(f"checkpoint publication failed: {exc}") from exc
