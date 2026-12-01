import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import prototype.e12a6_zpcm_persistence as persistence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from prototype.e12a6_lifecycle_contract import Action,ActionType,Candidate,CandidateState,Evidence,SplitRole
from prototype.e12a6_zpcm_persistence import (EVENT_SCHEMA, LifecyclePersistenceError, PersistentLifecycleLedger, _candidate_to_dict, _evidence_to_dict, _safe_evidence)
from prototype.e09_verification_receipt import VerifiedE09VerificationReceipt
from prototype.zpcm_memory import ZPCMError,ZPCMMemory

def candidate():
    return Candidate(candidate_id="rel:greater-than",version=1,canonical_expression="x > y",
      proposer_family="relational",supporting_families=("relational","residual"),
      input_types=("number","number"),operator="GT")
def evidence():
    return Evidence(evidence_id="train-1",episode_id="ep-1",world_family="finite-rule-world",
      split_role=SplitRole.TRAIN,observation_id="obs-1",outcome="true",model_version="model-0",
      prediction_commit_step=1,label_visibility_step=2)

def authorized_candidate():
    definition = {
        "schema": "csg-gcr-typed-candidate-v1",
        "parent_state_ref": "parent-1",
        "branch_ids": ["left", "right"],
        "branch_merge": {
            "authorization_ref": "grant-1",
            "authorization_evidence_refs": ["train-1"],
        },
    }
    return replace(
        candidate(),
        canonical_expression=json.dumps(definition, sort_keys=True, separators=(",", ":")),
        parent_refs=("parent-1",),
        evidence_ids=("train-1",),
    )


def verified_receipt(evidence_item=None, *, receipt_id="receipt-1", nonce="nonce-1"):
    item = evidence_item or evidence()
    item = replace(item, outcome=f"opaque-e09-evidence-ref:{item.evidence_id}",
                   provenance="opaque-e09-event-digest:" + "b" * 64)
    now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
    return VerifiedE09VerificationReceipt(
        receipt_id=receipt_id,
        nonce=nonce,
        episode_id="ep-1",
        authorization_ref="grant-1",
        scope="project-a",
        parent_state_ref="parent-1",
        branch_ids=("left", "right"),
        authorization_evidence_refs=("train-1",),
        evidence_refs=("train-1",),
        issuer_id="issuer-A",
        authorization_event_digest="a" * 64,
        verifier_id="verifier-A",
        issued_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(minutes=1),
        evidence=(item,),
    )


def writer_identity():
    return {
        "workload_id": "spiffe://zhouyi/test-writer",
        "identity_provider": "test-spiffe",
        "authentication_method": "mTLS",
        "credential_fingerprint": "c" * 64,
    }


def propose():
    return Action(action_id="propose-1",action_type=ActionType.PROPOSE,candidate_id="rel:greater-than",
      candidate_version=1,from_state=CandidateState.OBSERVED,to_state=CandidateState.PROPOSED)

def _writer_bundle_commit_then_block(path, candidate_item, evidence_item, receipt, now, identity, committed_sender):
    memory = ZPCMMemory(path)
    try:
        store = PersistentLifecycleLedger(memory, scope="project-a")
        append = memory.append_lifecycle_events

        def commit_then_block(**kwargs):
            result = append(**kwargs)
            committed_sender.send([dict(item) for item in result])
            time.sleep(60)
            return result

        memory.append_lifecycle_events = commit_then_block
        store.register_candidate_bundle(
            candidate_item, (evidence_item,), authorization_receipt=receipt,
            consumed_at=now, writer_identity=identity,
        )
    finally:
        memory.close()


def _writer_kill_after_first_projection_update(path, events, sender):
    memory = ZPCMMemory(path)
    try:
        advance = memory._advance_authorization_consumption_checkpoint

        def advance_then_block(scope, sequence):
            result = advance(scope, sequence)
            if sequence == 1:
                sender.send({"sequence": sequence, "inside_transaction": True})
                time.sleep(60)
            return result

        memory._advance_authorization_consumption_checkpoint = advance_then_block
        memory.append_lifecycle_events(events=events, scope="project-a", expected_sequence=0)
    finally:
        memory.close()
        sender.close()


class PersistentLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/"zpcm.db"
        self.memory=ZPCMMemory(self.path); self.store=PersistentLifecycleLedger(self.memory,scope="project-a")
    def tearDown(self):
        if getattr(self, "store", None) is not None:
            self.store.close()
        self.memory.close(); self.tmp.cleanup()
    def test_registration_and_action_survive_reopen(self):
        self.store.register_candidate(candidate()); self.store.register_evidence(evidence()); self.store.apply(propose())
        before=self.store.snapshot()
        self.assertNotIn("true", str(self.memory.replay_lifecycle_events(scope="project-a")))
        self.assertIn("opaque-evidence-ref:train-1", str(before))
        self.memory.close(); self.memory=ZPCMMemory(self.path)
        self.store=PersistentLifecycleLedger(self.memory,scope="project-a")
        self.assertEqual(self.store.snapshot(),before)
        self.assertEqual(self.store.ledger.candidates[("rel:greater-than",1)].state,CandidateState.PROPOSED)
    def test_checkpoint_restores_prefix_and_replays_only_suffix(self):
        self.store.register_candidate(candidate())
        checkpoint = self.store.checkpoint()
        self.assertEqual(checkpoint["checkpoint_sequence"], self.store._last_sequence)
        self.assertEqual(checkpoint["event_count"], 1)
        self.store.apply(propose())
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        original_iter = self.memory.iter_domain_events
        requested_cursors = []

        def record_cursor(**kwargs):
            requested_cursors.append(kwargs.get("after_sequence", 0))
            yield from original_iter(**kwargs)

        self.memory.iter_domain_events = record_cursor
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.memory.iter_domain_events = original_iter
        self.assertIn(checkpoint["checkpoint_sequence"], requested_cursors)
        self.assertEqual(
            self.store.ledger.candidates[("rel:greater-than", 1)].state,
            CandidateState.PROPOSED,
        )
        self.assertEqual(self.store._last_sequence, 2)

    def test_checkpoint_with_actions_restores_manifest_in_canonical_page_order(self):
        self.store.register_candidate(candidate())
        self.store.register_evidence(evidence())
        self.store.apply(propose())
        expected = self.store.snapshot()
        checkpoint = self.store.checkpoint()
        self.assertEqual(checkpoint["checkpoint_sequence"], 3)
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        original_iter = self.memory.iter_domain_events
        requested_cursors = []

        def record_cursor(**kwargs):
            requested_cursors.append(kwargs.get("after_sequence", 0))
            yield from original_iter(**kwargs)

        self.memory.iter_domain_events = record_cursor
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.memory.iter_domain_events = original_iter
        self.assertIn(3, requested_cursors)
        self.assertEqual(self.store.snapshot(), expected)

    def test_checkpoint_streams_pages_without_materializing_snapshot(self):
        self.store.register_candidate(candidate())
        self.store.register_evidence(evidence())
        with patch.object(self.store, "snapshot", side_effect=AssertionError("checkpoint must not materialize snapshot")):
            checkpoint = self.store.checkpoint()
        self.assertEqual(checkpoint["checkpoint_schema"], persistence.CHECKPOINT_SCHEMA)
        pages = self.memory.db.execute(
            "SELECT page_kind,page_index FROM e12a6_lifecycle_checkpoint_pages "
            "WHERE scope=? ORDER BY page_kind,page_index",
            ("project-a",),
        ).fetchall()
        self.assertEqual({row["page_kind"] for row in pages}, {"candidates", "evidence"})
        self.assertEqual([row["page_index"] for row in pages if row["page_kind"] == "candidates"], [0])
        self.assertEqual([row["page_index"] for row in pages if row["page_kind"] == "evidence"], [0])

    def test_corrupt_checkpoint_page_falls_back_to_full_replay(self):
        self.store.register_candidate(candidate())
        self.store.checkpoint()
        self.memory.db.execute(
            "UPDATE e12a6_lifecycle_checkpoint_pages SET page_digest=? "
            "WHERE scope=? AND page_kind='candidates' AND page_index=0",
            ("0" * 64, "project-a"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertIn(("rel:greater-than", 1), self.store.ledger.candidates)
        self.assertEqual(self.store._last_sequence, 1)

    def test_interrupted_checkpoint_publication_preserves_previous_checkpoint(self):
        self.store.register_candidate(candidate())
        previous = self.store.checkpoint()
        self.store.register_evidence(evidence())

        original_pages = self.store._iter_checkpoint_pages

        def interrupted_pages():
            iterator = original_pages()
            yield next(iterator)
            raise RuntimeError("simulated checkpoint writer interruption")

        with patch.object(self.store, "_iter_checkpoint_pages", side_effect=interrupted_pages):
            with self.assertRaises(LifecyclePersistenceError):
                self.store.checkpoint()

        retained = self.memory.load_e12a6_lifecycle_checkpoint(scope="project-a")
        self.assertEqual(retained["checkpoint_sequence"], previous["checkpoint_sequence"])
        self.assertEqual(retained["pages_digest"], previous["pages_digest"])

        self.store.close()
        self.memory.close()
        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertEqual(
            self.store.snapshot()["evidence"],
            [ _evidence_to_dict(_safe_evidence(evidence())) ],
        )
        self.assertEqual(self.store._last_sequence, 2)

    def test_checkpoint_refuses_to_publish_stale_runtime_state(self):
        self.store.register_candidate(candidate())
        self.memory.append_lifecycle_event(
            event_id="external-after-checkpoint",
            scope="project-a",
            payload={"schema_version": "external-v1", "kind": "external", "body": {}},
            expected_sequence=1,
        )
        with self.assertRaises(LifecyclePersistenceError):
            self.store.checkpoint()
        self.assertIsNone(self.memory.load_e12a6_lifecycle_checkpoint(scope="project-a"))

    def test_corrupt_checkpoint_prefix_metadata_falls_back_to_full_replay(self):
        self.store.register_candidate(candidate())
        self.store.checkpoint()
        self.memory.db.execute(
            "UPDATE e12a6_lifecycle_checkpoints SET prefix_digest=? WHERE scope=?",
            ("0" * 64, "project-a"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertIn(("rel:greater-than", 1), self.store.ledger.candidates)
        self.assertEqual(self.store._last_sequence, 1)

    def test_corrupt_checkpoint_snapshot_digest_falls_back_to_full_replay(self):
        self.store.register_candidate(candidate())
        self.store.checkpoint()
        self.memory.db.execute(
            "UPDATE e12a6_lifecycle_checkpoints SET snapshot_json=? WHERE scope=?",
            ("{}", "project-a"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertIn(("rel:greater-than", 1), self.store.ledger.candidates)

    def test_restore_streams_events_without_materializing_full_history(self):
        self.store.register_candidate(candidate())
        self.store.register_evidence(evidence())
        self.store.apply(propose())
        expected = self.store.snapshot()
        original = self.memory.replay_lifecycle_events
        self.memory.replay_lifecycle_events = lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("restore must use bounded domain-event iteration")
        )
        try:
            restored = PersistentLifecycleLedger(self.memory, scope="project-a")
        finally:
            self.memory.replay_lifecycle_events = original
        self.assertEqual(restored.snapshot(), expected)
        event = self.memory.get_domain_event(
            event_type="e12a6_lifecycle", scope="project-a",
            event_id="e12a6:candidate:rel:greater-than@1",
        )
        self.assertEqual(
            restored._get_event_payload("e12a6:candidate:rel:greater-than@1"),
            event["payload"],
        )
        self.assertEqual(
            restored._get_event_receipt("e12a6:candidate:rel:greater-than@1").payload_digest,
            event["payload_digest"],
        )
        self.assertFalse(hasattr(restored, "_receipts"))
        self.assertFalse(hasattr(restored, "_event_payload_digests"))
        self.assertFalse(hasattr(restored, "_consumed_receipts"))

    def test_same_action_is_idempotent_but_content_reuse_is_rejected(self):
        self.store.register_candidate(candidate()); first=self.store.apply(propose()); second=self.store.apply(propose())
        self.assertTrue(second.replayed); self.assertEqual(first.sequence,second.sequence)
        changed=Action(action_id="propose-1",action_type=ActionType.PROPOSE,candidate_id="rel:greater-than",
          candidate_version=1,from_state=CandidateState.OBSERVED,to_state=CandidateState.PROPOSED,note="different")
        with self.assertRaises(LifecyclePersistenceError): self.store.apply(changed)
    def test_invalid_transition_does_not_append_or_mutate(self):
        self.store.register_candidate(candidate()); before=self.store.snapshot()
        bad=Action(action_id="bad",action_type=ActionType.GATE_VALIDATE,candidate_id="rel:greater-than",
          candidate_version=1,from_state=CandidateState.OBSERVED,to_state=CandidateState.GATE_VALIDATED)
        with self.assertRaises(ValueError): self.store.apply(bad)
        self.assertEqual(self.store.snapshot(),before)
        self.assertEqual(len(self.memory.replay_lifecycle_events(scope="project-a")),1)
    def test_append_failure_does_not_mutate_in_memory_ledger(self):
        self.store.register_candidate(candidate()); before=self.store.snapshot(); original=self.memory.append_lifecycle_event
        self.memory.append_lifecycle_event=lambda **kwargs: (_ for _ in ()).throw(ZPCMError("disk failure"))
        with self.assertRaises(ZPCMError): self.store.apply(propose())
        self.memory.append_lifecycle_event=original; self.assertEqual(self.store.snapshot(),before)
    def test_hard_process_exit_after_durable_append_recovers_by_replay(self):
        self.store.register_candidate(candidate())
        self.store.close()
        self.memory.close()
        script = """
import os
import sys
from prototype.e12a6_zpcm_persistence import PersistentLifecycleLedger
from prototype.zpcm_memory import ZPCMMemory
from tests.test_e12a6_zpcm_persistence import propose
memory = ZPCMMemory(sys.argv[1])
store = PersistentLifecycleLedger(memory, scope="project-a")
store._apply_durable_state = lambda mutation: os._exit(73)
store.apply(propose())
os._exit(74)  # The durable append must terminate the process first.
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.path)],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 73, result.stderr)
        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertEqual(
            self.store.ledger.candidates[("rel:greater-than", 1)].state,
            CandidateState.PROPOSED,
        )

    def test_crash_after_durable_append_recovers_by_replay(self):
        self.store.register_candidate(candidate()); original=self.memory.append_lifecycle_event
        def commit_then_crash(**kwargs):
            original(**kwargs); raise RuntimeError("simulated crash after commit")
        self.memory.append_lifecycle_event=commit_then_crash
        with self.assertRaises(RuntimeError): self.store.apply(propose())
        self.memory.append_lifecycle_event=original; self.memory.close(); self.memory=ZPCMMemory(self.path)
        restored=PersistentLifecycleLedger(self.memory,scope="project-a")
        self.assertEqual(restored.ledger.candidates[("rel:greater-than",1)].state,CandidateState.PROPOSED)
    def test_stale_stream_cursor_rejects_unrecognized_external_event(self):
        self.store.register_candidate(candidate())
        self.memory.append_lifecycle_event(event_id="external",scope="project-a",
          payload={"schema_version":"external-v1","kind":"external","body":{}},expected_sequence=1)
        with self.assertRaises(LifecyclePersistenceError):
            self.store.apply(propose())

    def test_stale_adapter_replays_and_advances_from_authoritative_stream(self):
        second_memory = ZPCMMemory(self.path)
        second_store = PersistentLifecycleLedger(second_memory, scope="project-a")
        try:
            # The second adapter starts at sequence zero, before the first writer.
            self.store.register_candidate(candidate())
            replay = second_store.register_candidate(candidate())
            self.assertTrue(replay.replayed)
            self.assertEqual(second_store.snapshot()["last_sequence"], 1)

            evidence_receipt = second_store.register_evidence(evidence())
            action_receipt = second_store.apply(propose())
            self.assertEqual((evidence_receipt.sequence, action_receipt.sequence), (2, 3))
            self.assertEqual(second_store.snapshot()["last_sequence"], 3)
            self.assertEqual(
                second_store.ledger.candidates[("rel:greater-than", 1)].state,
                CandidateState.PROPOSED,
            )
            # The first adapter must also refresh before exposing a snapshot.
            self.assertEqual(self.store.snapshot()["last_sequence"], 3)
            self.assertEqual(self.store.snapshot(), second_store.snapshot())
        finally:
            second_store.close()
            second_memory.close()

    def test_stale_adapter_replays_complete_candidate_bundle(self):
        second_memory = ZPCMMemory(self.path)
        second_store = PersistentLifecycleLedger(second_memory, scope="project-a")
        try:
            first = self.store.register_candidate_bundle(candidate(), [evidence()])
            replay = second_store.register_candidate_bundle(candidate(), [evidence()])
            self.assertFalse(first.replayed)
            self.assertTrue(replay.replayed)
            self.assertTrue(replay.candidate.replayed)
            self.assertTrue(all(item.replayed for item in replay.evidence))
            self.assertEqual(second_store.snapshot()["last_sequence"], 2)
            self.assertEqual(self.store.snapshot(), second_store.snapshot())
        finally:
            second_store.close()
            second_memory.close()
    def test_scope_isolation(self):
        self.store.register_candidate(candidate()); other=PersistentLifecycleLedger(self.memory,scope="project-b")
        self.assertEqual(other.snapshot()["candidates"],[]); self.assertEqual(len(self.store.snapshot()["candidates"]),1)
    def test_revision_event_is_idempotent(self):
        self.store.register_candidate(candidate())
        revised=Action(action_id="propose",action_type=ActionType.PROPOSE,candidate_id="rel:greater-than",
          candidate_version=1,from_state=CandidateState.OBSERVED,to_state=CandidateState.PROPOSED)
        self.store.apply(revised)
        # Exercise the revision contract using a small valid lifecycle sequence.
        challenged=Action(action_id="discriminate",action_type=ActionType.REQUEST_DISCRIMINATION,
          candidate_id="rel:greater-than",candidate_version=1,
          from_state=CandidateState.PROPOSED,to_state=CandidateState.DISCRIMINATION_PENDING)
        self.store.apply(challenged)
        self.store.register_evidence(Evidence(evidence_id="train2",episode_id="ep-1",
          world_family="finite-rule-world",split_role=SplitRole.TRAIN,observation_id="obs-2",
          outcome="private-label",model_version="model-0"))
        self.store.apply(Action(action_id="train",action_type=ActionType.TRAIN_SUPPORT,
          candidate_id="rel:greater-than",candidate_version=1,evidence_ids=("train2",),
          from_state=CandidateState.DISCRIMINATION_PENDING,to_state=CandidateState.TRAIN_SUPPORTED))
        self.store.register_evidence(Evidence(evidence_id="gate",episode_id="ep-1",
          world_family="finite-rule-world",split_role=SplitRole.GATE_FINAL,observation_id="obs-g",
          outcome="gate-label",model_version="model-0"))
        self.store.apply(Action(action_id="gate",action_type=ActionType.GATE_VALIDATE,
          candidate_id="rel:greater-than",candidate_version=1,evidence_ids=("gate",),
          from_state=CandidateState.TRAIN_SUPPORTED,to_state=CandidateState.GATE_VALIDATED))
        self.store.register_evidence(Evidence(evidence_id="counter",episode_id="ep-1",
          world_family="finite-rule-world",split_role=SplitRole.LOCKED_TEST,observation_id="obs-c",
          outcome="locked-secret",model_version="model-0"))
        self.store.apply(Action(action_id="challenge",action_type=ActionType.CHALLENGE,
          candidate_id="rel:greater-than",candidate_version=1,evidence_ids=("counter",),
          from_state=CandidateState.GATE_VALIDATED,to_state=CandidateState.CHALLENGED))
        self.store.apply(Action(action_id="revise",action_type=ActionType.REVISE,
          candidate_id="rel:greater-than",candidate_version=1,evidence_ids=("counter",),
          from_state=CandidateState.CHALLENGED,to_state=CandidateState.REVISED))
        args=dict(canonical_expression="x - y > 0",operator="THRESHOLD_DIFF",conditions=("threshold>=0",),
          proposer_family="revision",supporting_families=("revision",),input_types=("number","number"),
          complexity=3,proposal_cost=0.2,evidence_ids=("counter",))
        one,receipt1=self.store.create_revision("rel:greater-than",1,**args)
        two,receipt2=self.store.create_revision("rel:greater-than",1,**args)
        self.assertEqual(one,two); self.assertTrue(receipt2.replayed)
        self.assertEqual(receipt1.sequence,receipt2.sequence)
        self.assertNotIn("locked-secret",str(self.memory.replay_lifecycle_events(scope="project-a")))
    def test_authorization_receipt_consumed_atomically_and_survives_reopen(self):
        candidate_item = authorized_candidate()
        evidence_item = evidence()
        receipt = verified_receipt(evidence_item)
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        bundle = self.store.register_candidate_bundle(
            candidate_item, (evidence_item,), authorization_receipt=receipt, consumed_at=now, writer_identity=writer_identity(),
        )
        self.assertIsNotNone(bundle.authorization)
        self.assertFalse(bundle.authorization.replayed)
        by_receipt = self.memory.get_authorization_consumption(receipt_id="receipt-1")
        by_nonce = self.memory.get_authorization_consumption(nonce="nonce-1")
        self.assertEqual(by_receipt["event_id"], by_nonce["event_id"])
        self.assertEqual(by_receipt["body"]["candidate_id"], candidate_item.candidate_id)
        self.assertEqual(
            list(self.memory.iter_candidate_authorization_consumptions(
                scope="project-a", candidate_id=candidate_item.candidate_id,
                candidate_version=candidate_item.version,
            )),
            [by_receipt["body"]],
        )
        self.assertEqual(
            [event["payload"]["kind"] for event in self.memory.replay_lifecycle_events(scope="project-a")],
            ["evidence_registered", "candidate_registered", "authorization_consumed"],
        )
        self.store.checkpoint()
        before = self.store.snapshot()
        self.memory.close()
        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertEqual(self.store.snapshot(), before)
        replay = self.store.register_candidate_bundle(
            candidate_item, (evidence_item,), authorization_receipt=receipt,
            consumed_at=now + timedelta(seconds=10), writer_identity=writer_identity(),
        )
        self.assertTrue(replay.replayed)
        self.assertTrue(replay.authorization.replayed)

    def test_real_process_kill_mid_bundle_rolls_back_event_and_projection(self):
        if not hasattr(os, "fork"):
            self.skipTest("fork-based crash test requires Linux")
        context = multiprocessing.get_context("fork")
        candidate_a = candidate()
        candidate_b = replace(candidate(), candidate_id="rel:second-candidate")
        events = [
            {
                "event_id": f"e12a6:candidate:{item.candidate_id}@{item.version}",
                "payload": {
                    "schema_version": EVENT_SCHEMA,
                    "kind": "candidate_registered",
                    "body": {"candidate": _candidate_to_dict(item)},
                },
            }
            for item in (candidate_a, candidate_b)
        ]
        self.store.close()
        self.memory.close()
        self.store = None
        receiver, sender = context.Pipe(duplex=False)
        child = context.Process(
            target=_writer_kill_after_first_projection_update,
            args=(str(self.path), events, sender),
        )
        child.start()
        sender.close()
        try:
            self.assertTrue(receiver.poll(10), "writer did not reach the in-transaction projection boundary")
            self.assertEqual(receiver.recv(), {"sequence": 1, "inside_transaction": True})
            child.kill()
            child.join(timeout=5)
            self.assertFalse(child.is_alive())
            self.assertNotEqual(child.exitcode, 0)

            self.memory = ZPCMMemory(self.path)
            self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
            self.assertEqual(self.memory.replay_lifecycle_events(scope="project-a"), [])
            self.assertEqual(
                self.memory.db.execute(
                    "SELECT COUNT(*) FROM memory_events WHERE event_type='e12a6_lifecycle' AND scope=?",
                    ("project-a",),
                ).fetchone()[0],
                0,
            )
            counts = self.memory.lifecycle_state_projection_counts(scope="project-a")
            self.assertEqual(counts, {"candidates": 0, "evidence": 0, "actions": 0})
            self.assertEqual(
                self.memory.db.execute(
                    "SELECT COUNT(*) FROM e12a6_lifecycle_candidate_history WHERE scope=?",
                    ("project-a",),
                ).fetchone()[0],
                0,
            )
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
            receiver.close()

    def test_real_process_kill_after_atomic_bundle_commit_recovers_and_replays(self):
        if not hasattr(os, "fork"):
            self.skipTest("fork-based crash test requires Linux")
        context = multiprocessing.get_context("fork")
        candidate_item = authorized_candidate()
        evidence_item = evidence()
        receipt = verified_receipt(
            evidence_item, receipt_id="receipt-process-kill", nonce="nonce-process-kill",
        )
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        identity = writer_identity()

        self.store.close()
        self.memory.close()
        self.store = None
        committed_receiver, committed_sender = context.Pipe(duplex=False)
        child = context.Process(
            target=_writer_bundle_commit_then_block,
            args=(
                str(self.path), candidate_item, evidence_item, receipt,
                now, identity, committed_sender,
            ),
        )
        child.start()
        committed_sender.close()
        try:
            self.assertTrue(
                committed_receiver.poll(10),
                "child did not publish committed lifecycle bundle",
            )
            committed_rows = committed_receiver.recv()
            self.assertEqual(
                [row["event_id"] for row in committed_rows],
                [
                    "e12a6:evidence:train-1",
                    "e12a6:candidate:rel:greater-than@1",
                    "e12a6:authorization-consumed:receipt-process-kill",
                ],
            )
            child.kill()
            child.join(timeout=5)
            self.assertFalse(child.is_alive())
            self.assertNotEqual(child.exitcode, 0)

            self.memory = ZPCMMemory(self.path)
            self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
            events = self.memory.replay_lifecycle_events(scope="project-a")
            self.assertEqual(
                [event["payload"]["kind"] for event in events],
                ["evidence_registered", "candidate_registered", "authorization_consumed"],
            )
            self.assertEqual(
                self.store.ledger.candidates[(candidate_item.candidate_id, candidate_item.version)],
                candidate_item,
            )
            replay = self.store.register_candidate_bundle(
                candidate_item, (evidence_item,), authorization_receipt=receipt,
                consumed_at=now + timedelta(seconds=10), writer_identity=identity,
            )
            self.assertTrue(replay.replayed)
            self.assertTrue(replay.authorization.replayed)
            self.assertEqual(len(self.memory.replay_lifecycle_events(scope="project-a")), 3)
        finally:
            if child.is_alive():
                child.kill()
                child.join(timeout=5)
            committed_receiver.close()

    def test_receipt_consumption_requires_and_audits_authenticated_writer_identity(self):
        item = evidence()
        receipt = verified_receipt(item)
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        candidate_item = authorized_candidate()
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(
                candidate_item, (item,), authorization_receipt=receipt, consumed_at=now,
            )
        self.assertEqual(self.memory.replay_lifecycle_events(scope="project-a"), [])
        identity = writer_identity()
        identity["credential_fingerprint"] = "not-a-sha256-fingerprint"
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(
                candidate_item, (item,), authorization_receipt=receipt,
                consumed_at=now, writer_identity=identity,
            )
        self.assertEqual(self.memory.replay_lifecycle_events(scope="project-a"), [])
        identity = writer_identity()
        self.store.register_candidate_bundle(
            candidate_item, (item,), authorization_receipt=receipt,
            consumed_at=now, writer_identity=identity,
        )
        events = self.memory.replay_lifecycle_events(scope="project-a")
        consumption = events[-1]["payload"]["body"]
        self.assertEqual(consumption["submitter_workload_id"], identity["workload_id"])
        self.assertEqual(consumption["submitter_identity_provider"], identity["identity_provider"])
        self.assertEqual(consumption["submitter_authentication_method"], identity["authentication_method"])
        self.assertEqual(consumption["submitter_credential_fingerprint"], identity["credential_fingerprint"])

    def test_receipt_backed_candidate_requires_same_receipt_on_replay(self):
        evidence_item = evidence()
        receipt = verified_receipt(evidence_item)
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        candidate_item = authorized_candidate()
        self.store.register_candidate_bundle(
            candidate_item, (evidence_item,), authorization_receipt=receipt, consumed_at=now,
            writer_identity=writer_identity(),
        )
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(candidate_item, (evidence_item,))

    def test_same_receipt_or_nonce_cannot_authorize_another_candidate(self):
        evidence_item = evidence()
        receipt = verified_receipt(evidence_item)
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        self.store.register_candidate_bundle(
            authorized_candidate(), (evidence_item,), authorization_receipt=receipt, consumed_at=now,
            writer_identity=writer_identity(),
        )
        altered_definition = {
            "schema": "csg-gcr-typed-candidate-v1",
            "parent_state_ref": "parent-1",
            "branch_ids": ["left", "right"],
            "branch_merge": {
                "authorization_ref": "grant-1",
                "authorization_evidence_refs": ["train-1"],
            },
        }
        other = replace(
            authorized_candidate(),
            candidate_id="rel:other",
            canonical_expression=json.dumps(altered_definition, sort_keys=True, separators=(",", ":")),
        )
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(
                other, (evidence_item,), authorization_receipt=receipt, consumed_at=now,
                writer_identity=writer_identity(),
            )
        reused_nonce = verified_receipt(evidence_item, receipt_id="receipt-2", nonce="nonce-1")
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(
                other, (evidence_item,), authorization_receipt=reused_nonce, consumed_at=now, writer_identity=writer_identity(),
            )

    def test_sqlite_unique_nonce_constraint_blocks_stale_second_writer(self):
        first_evidence = evidence()
        first_receipt = verified_receipt(first_evidence)
        now = datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc)
        self.store.register_candidate_bundle(
            authorized_candidate(), (first_evidence,),
            authorization_receipt=first_receipt, consumed_at=now, writer_identity=writer_identity(),
        )

        second_evidence = replace(evidence(), evidence_id="train-2", observation_id="obs-2")
        second_definition = {
            "schema": "csg-gcr-typed-candidate-v1",
            "parent_state_ref": "parent-1",
            "branch_ids": ["left", "right"],
            "branch_merge": {
                "authorization_ref": "grant-2",
                "authorization_evidence_refs": ["train-2"],
            },
        }
        second_candidate = replace(
            authorized_candidate(), candidate_id="rel:other",
            canonical_expression=json.dumps(second_definition, sort_keys=True, separators=(",", ":")),
            evidence_ids=("train-2",),
        )
        safe_second_evidence = _safe_evidence(second_evidence)
        receipt_body = {
            "receipt_id": "receipt-2", "nonce": "nonce-1",
            "authorization_ref": "grant-2", "episode_id": "ep-1",
            "scope": "project-a", "parent_state_ref": "parent-1",
            "branch_ids": ["left", "right"], "authorization_evidence_refs": ["train-2"],
            "evidence_refs": ["train-2"], "issuer_id": "issuer-A",
            "verifier_id": "verifier-A", "authorization_event_digest": "c" * 64,
            "receipt_issued_at": "2026-11-12T00:29:00+00:00",
            "receipt_expires_at": "2026-11-12T00:31:00+00:00",
            "candidate_id": "rel:other", "candidate_version": 1,
            "consumed_at": "2026-11-12T00:30:00+00:00",
            "submitter_workload_id": "spiffe://zhouyi/test-writer",
            "submitter_identity_provider": "test-spiffe",
            "submitter_authentication_method": "mTLS",
            "submitter_credential_fingerprint": "c" * 64,
        }
        events = [
            {"event_id": "e12a6:evidence:train-2", "payload": {
                "schema_version": EVENT_SCHEMA, "kind": "evidence_registered",
                "body": {"evidence": _evidence_to_dict(safe_second_evidence)},
            }},
            {"event_id": "e12a6:candidate:rel:other@1", "payload": {
                "schema_version": EVENT_SCHEMA, "kind": "candidate_registered",
                "body": {"candidate": _candidate_to_dict(second_candidate)},
            }},
            {"event_id": "e12a6:authorization-consumed:receipt-2", "payload": {
                "schema_version": EVENT_SCHEMA, "kind": "authorization_consumed",
                "body": receipt_body,
            }},
        ]
        second_connection = ZPCMMemory(self.path)
        try:
            with self.assertRaises(ZPCMError):
                second_connection.append_lifecycle_events(
                    events=events, scope="project-a", expected_sequence=3,
                )
        finally:
            second_connection.close()
        self.assertEqual(len(self.memory.replay_lifecycle_events(scope="project-a")), 3)

    def test_expired_receipt_is_not_consumed(self):
        evidence_item = evidence()
        receipt = verified_receipt(evidence_item)
        with self.assertRaises(LifecyclePersistenceError):
            self.store.register_candidate_bundle(
                authorized_candidate(), (evidence_item,), authorization_receipt=receipt,
                consumed_at=datetime(2026, 11, 12, 0, 32, tzinfo=timezone.utc),
                writer_identity=writer_identity(),
            )
        self.assertEqual(self.store.snapshot()["candidates"], [])
        self.assertEqual(self.memory.replay_lifecycle_events(scope="project-a"), [])

    def test_receipt_consumption_append_failure_is_atomic(self):
        before = self.store.snapshot()
        original = self.memory.append_lifecycle_events
        self.memory.append_lifecycle_events = lambda **kwargs: (_ for _ in ()).throw(ZPCMError("disk failure"))
        with self.assertRaises(ZPCMError):
            self.store.register_candidate_bundle(
                authorized_candidate(), (evidence(),),
                authorization_receipt=verified_receipt(),
                consumed_at=datetime(2026, 11, 12, 0, 30, tzinfo=timezone.utc),
                writer_identity=writer_identity(),
            )
        self.memory.append_lifecycle_events = original
        self.assertEqual(self.store.snapshot(), before)
        self.assertEqual(self.memory.replay_lifecycle_events(scope="project-a"), [])

    def test_authorization_iterators_keyset_page_beyond_first_page(self):
        total = 205
        with self.memory.lock:
            self.memory.db.execute("BEGIN IMMEDIATE")
            try:
                for index in range(total):
                    receipt_id = f"page-receipt-{index:03d}"
                    body = {
                        "receipt_id": receipt_id,
                        "nonce": f"page-nonce-{index:03d}",
                        "scope": "project-a",
                        "candidate_id": "rel:paged",
                        "candidate_version": 1,
                        "evidence_refs": [],
                    }
                    event_id = f"e12a6:authorization-consumed:{receipt_id}"
                    payload = {
                        "schema_version": EVENT_SCHEMA,
                        "kind": "authorization_consumed",
                        "body": body,
                    }
                    sequence, replayed = self.memory._append(
                        event_id, "e12a6_lifecycle", "project-a", payload,
                    )
                    self.assertFalse(replayed)
                    self.memory.db.execute(
                        "INSERT INTO e12a6_authorization_consumptions(receipt_id,nonce,event_id,scope) "
                        "VALUES(?,?,?,?)",
                        (receipt_id, body["nonce"], event_id, "project-a"),
                    )
                    self.memory._index_e12a6_candidate_event(
                        "project-a", sequence, event_id, payload,
                    )
                self.memory.db.execute("COMMIT")
            except Exception:
                self.memory.db.execute("ROLLBACK")
                raise

        all_authorizations = list(self.memory.iter_authorization_consumptions(
            scope="project-a", page_size=37,
        ))
        candidate_authorizations = list(self.memory.iter_candidate_authorization_consumptions(
            scope="project-a", candidate_id="rel:paged",
            candidate_version=1, page_size=31,
        ))
        expected_receipts = [f"page-receipt-{index:03d}" for index in range(total)]
        self.assertEqual([item["receipt_id"] for item in all_authorizations], expected_receipts)
        self.assertEqual([item["receipt_id"] for item in candidate_authorizations], expected_receipts)

    def test_replay_rejects_tampered_event_digest(self):
        self.store.register_candidate(candidate())
        # Simulate offline database corruption, bypassing in-process guards.
        self.memory.db.execute("DROP TRIGGER memory_events_reject_update")
        self.memory.db.execute("UPDATE memory_events SET payload_json=? WHERE event_id=?",
          ('{"tampered":true}',"e12a6:candidate:rel:greater-than@1"))
        with self.assertRaises(LifecyclePersistenceError): PersistentLifecycleLedger(self.memory,scope="project-a")

    def test_authoritative_event_log_rejects_update_and_delete(self):
        self.store.register_candidate(candidate())
        event_id = "e12a6:candidate:rel:greater-than@1"
        with self.assertRaises(sqlite3.IntegrityError):
            self.memory.db.execute("UPDATE memory_events SET payload_json='{}' WHERE event_id=?", (event_id,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.memory.db.execute("DELETE FROM memory_events WHERE event_id=?", (event_id,))
        restored = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertIn(("rel:greater-than", 1), restored.ledger.candidates)
        restored.close()

    def test_normal_writes_do_not_deepcopy_the_full_ledger(self):
        with patch("prototype.e12a6_zpcm_persistence.deepcopy", side_effect=AssertionError("write path copied full ledger")):
            self.store.register_candidate(candidate())
            self.store.register_evidence(evidence())
            self.store.apply(propose())
        self.assertEqual(self.store.ledger.candidates[("rel:greater-than", 1)].state, CandidateState.PROPOSED)

    def test_runtime_ledger_collections_are_disk_backed_and_snapshot_is_explicit(self):
        self.assertFalse(self.store._runtime_state.connection.in_transaction)
        self.assertEqual(type(self.store._ledger.candidates).__name__, "_SQLiteMapping")
        self.assertEqual(type(self.store._ledger.evidence).__name__, "_SQLiteMapping")
        self.assertEqual(type(self.store._ledger.actions).__name__, "_SQLiteSequence")
        self.assertEqual(type(self.store._ledger._action_ids).__name__, "_SQLiteSet")
        self.store.register_candidate(candidate())
        self.store.register_evidence(evidence())
        self.store.apply(propose())
        snapshot = self.store.ledger
        self.assertIsInstance(snapshot.candidates, dict)
        self.assertIsInstance(snapshot.evidence, dict)
        self.assertIsInstance(snapshot.actions, list)
        self.assertIsInstance(snapshot._action_ids, set)
        before = self.store.snapshot()
        self.store.close()
        self.memory.close()
        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertEqual(self.store.snapshot(), before)
        self.assertEqual(type(self.store._ledger.candidates).__name__, "_SQLiteMapping")

    def test_close_removes_temporary_replay_database(self):
        scratch_path = Path(self.store._runtime_state.path)
        self.assertTrue(scratch_path.exists())
        self.store.close()
        self.assertFalse(scratch_path.exists())
        self.store.close()

    def test_restore_uses_one_scratch_store_and_cleans_it_on_replay_failure(self):
        created_states = []
        original_factory = persistence._new_sqlite_lifecycle_ledger

        def tracked_factory():
            ledger, state = original_factory()
            created_states.append(state)
            return ledger, state

        with patch.object(persistence, "_new_sqlite_lifecycle_ledger", side_effect=tracked_factory):
            restored = PersistentLifecycleLedger(self.memory, scope="scratch-success")
        self.assertEqual(len(created_states), 1)
        restored.close()
        self.assertFalse(Path(created_states[0].path).exists())

        self.memory.append_lifecycle_event(
            event_id="e12a6:invalid-kind",
            scope="scratch-corrupt",
            payload={"schema_version": EVENT_SCHEMA, "kind": "unknown_kind", "body": {}},
            expected_sequence=0,
        )
        created_states.clear()
        with patch.object(persistence, "_new_sqlite_lifecycle_ledger", side_effect=tracked_factory):
            with self.assertRaises(LifecyclePersistenceError):
                PersistentLifecycleLedger(self.memory, scope="scratch-corrupt")
        self.assertEqual(len(created_states), 1)
        self.assertFalse(Path(created_states[0].path).exists())

    def test_scratch_mutation_failure_replays_durable_event_atomically(self):
        original_ledger = self.store._ledger
        with patch.object(original_ledger, "add_candidate", side_effect=RuntimeError("scratch write failed")):
            receipt = self.store.register_candidate(candidate())
        self.assertEqual(receipt.sequence, 1)
        self.assertEqual(self.store.ledger.candidates[("rel:greater-than", 1)].state, CandidateState.OBSERVED)
        self.assertIsNot(self.store._ledger, original_ledger)
        self.assertEqual(self.store._last_sequence, 1)

    def test_bundle_scratch_mutation_failure_replays_all_durable_events(self):
        original_ledger = self.store._ledger
        with patch.object(original_ledger, "add_candidate", side_effect=RuntimeError("scratch write failed")):
            bundle = self.store.register_candidate_bundle(candidate(), (evidence(),))
        self.assertFalse(bundle.replayed)
        self.assertIn("train-1", self.store.ledger.evidence)
        self.assertIn(("rel:greater-than", 1), self.store.ledger.candidates)
        self.assertEqual(self.store._last_sequence, 2)
        self.assertIsNot(self.store._ledger, original_ledger)

    def test_close_is_safe_after_fail_closed_recovery(self):
        original_ledger = self.store._ledger
        with patch.object(original_ledger, "add_candidate", side_effect=RuntimeError("scratch write failed")):
            with patch.object(persistence, "_new_sqlite_lifecycle_ledger", side_effect=RuntimeError("replay state unavailable")):
                with self.assertRaises(LifecyclePersistenceError):
                    self.store.register_candidate(candidate())
        self.assertIsNone(self.store._runtime_state)
        self.assertIsNone(self.store._ledger)
        self.store.close()
        self.store.close()



    def test_sqlite_current_state_projection_matches_authoritative_lifecycle_after_reopen(self):
        self.store.register_candidate(candidate())
        self.store.register_evidence(evidence())
        receipt = self.store.apply(propose())
        projected = self.memory.get_lifecycle_candidate_projection(
            scope="project-a", candidate_id="rel:greater-than", candidate_version=1,
        )
        self.assertEqual(projected["candidate"]["state"], "proposed")
        self.assertEqual(projected["source_seq"], receipt.sequence)
        evidence_projection = self.memory.get_lifecycle_evidence_projection(
            scope="project-a", evidence_id="train-1",
        )
        self.assertEqual(evidence_projection["evidence"]["outcome"], "opaque-evidence-ref:train-1")
        action_projection = self.memory.get_lifecycle_action_projection(
            scope="project-a", action_id="propose-1",
        )
        self.assertEqual(action_projection["action"]["to_state"], "proposed")
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])
        checkpoint = self.memory.db.execute(
            "SELECT initialized_through_seq,initialized_event_count FROM e12a6_current_state_projection_meta WHERE singleton=1"
        ).fetchone()
        self.assertEqual(checkpoint["initialized_through_seq"], 3)
        self.assertEqual(checkpoint["initialized_event_count"], 3)
        before = self.memory.lifecycle_state_projection_counts(scope="project-a")
        self.store.close()
        self.memory.close()
        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        self.assertEqual(
            self.memory.get_lifecycle_candidate_projection(
                scope="project-a", candidate_id="rel:greater-than", candidate_version=1,
            )["candidate"]["state"],
            "proposed",
        )
        self.assertEqual(self.memory.lifecycle_state_projection_counts(scope="project-a"), before)
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])

    def test_current_state_projection_detects_missing_rows_and_rebuilds(self):
        self.store.register_candidate(candidate())
        self.memory.db.execute(
            "DELETE FROM e12a6_candidate_state_projection WHERE scope=? AND candidate_id=?",
            ("project-a", "rel:greater-than"),
        )
        report = self.memory.verify_e12a6_current_state_projection(scope="project-a")
        self.assertFalse(report["ok"])
        self.assertEqual(report["candidate_missing"], 1)
        self.memory.rebuild_e12a6_current_state_projection()
        repaired = self.memory.verify_e12a6_current_state_projection(scope="project-a")
        self.assertTrue(repaired["ok"])

    def test_current_state_projection_missing_rows_are_rebuilt_on_reopen(self):
        self.store.register_candidate(candidate())
        self.memory.db.execute(
            "DELETE FROM e12a6_candidate_state_projection WHERE scope=? AND candidate_id=?",
            ("project-a", "rel:greater-than"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        projected = self.memory.get_lifecycle_candidate_projection(
            scope="project-a", candidate_id="rel:greater-than", candidate_version=1,
        )
        self.assertIsNotNone(projected)
        self.assertEqual(projected["candidate"]["state"], "observed")
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])

    def test_current_state_projection_missing_evidence_is_rebuilt_on_reopen(self):
        self.store.register_evidence(evidence())
        self.memory.db.execute(
            "DELETE FROM e12a6_evidence_state_projection WHERE scope=? AND evidence_id=?",
            ("project-a", "train-1"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        projected = self.memory.get_lifecycle_evidence_projection(
            scope="project-a", evidence_id="train-1",
        )
        self.assertIsNotNone(projected)
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])

    def test_current_state_projection_missing_action_is_rebuilt_on_reopen(self):
        self.store.register_candidate(candidate())
        self.store.apply(propose())
        self.memory.db.execute(
            "DELETE FROM e12a6_action_state_projection WHERE scope=? AND action_id=?",
            ("project-a", "propose-1"),
        )
        self.store.close()
        self.memory.close()

        self.memory = ZPCMMemory(self.path)
        self.store = PersistentLifecycleLedger(self.memory, scope="project-a")
        projected = self.memory.get_lifecycle_action_projection(
            scope="project-a", action_id="propose-1",
        )
        self.assertIsNotNone(projected)
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])

    def test_current_state_projection_supports_unbound_actions(self):
        action = Action(action_id="abstain-1", action_type=ActionType.ABSTAIN)
        self.store.apply(action)
        projected = self.memory.get_lifecycle_action_projection(
            scope="project-a", action_id="abstain-1",
        )
        self.assertIsNone(projected["action"]["candidate_id"])
        self.assertIsNone(projected["action"]["candidate_version"])
        self.assertTrue(self.memory.verify_e12a6_current_state_projection(scope="project-a")["ok"])



    def test_current_state_projection_rebuild_fails_closed_on_event_digest_mismatch(self):
        self.store.register_candidate(candidate())
        # Simulate offline database corruption, bypassing in-process guards.
        self.memory.db.execute("DROP TRIGGER memory_events_reject_update")
        self.memory.db.execute(
            "UPDATE memory_events SET payload_json=? WHERE event_id=?",
            ('{"tampered":true}', "e12a6:candidate:rel:greater-than@1"),
        )
        with self.assertRaises(ZPCMError):
            self.memory.rebuild_e12a6_current_state_projection()


if __name__=="__main__": unittest.main()
