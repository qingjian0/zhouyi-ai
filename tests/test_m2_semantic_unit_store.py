import io
import multiprocessing
import tempfile
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prototype.evidence_ref_resolver import EvidenceResolutionError, SQLiteEvidenceRefResolver
from prototype.m2_memory_packet import MemoryQuery, build_memory_packet_from_store
from prototype.m2_semantic_unit_store import (
    PersistentSemanticUnitCandidateStore,
    SemanticUnitStoreError,
)
from prototype.observation_contract import (
    EpistemicStatus,
    GroundingStatus,
    RecordEnvelope,
    SemanticUnitCandidate,
    TruthStatus,
    UnitKind,
)
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor
from prototype.zpcm_memory import ZPCMMemory
from prototype.trlw_working_set import PacketStatus, TRLWQuery, build_trlw_working_set


def _multiprocess_record_candidate(memory_db, evidence_db, reference, record_id, surface, start_event, sender):
    memory = None
    try:
        resolver = SQLiteEvidenceRefResolver(evidence_db)
        memory = ZPCMMemory(memory_db)
        store = PersistentSemanticUnitCandidateStore(memory, resolver, scope="project-a")
        candidate = SemanticUnitCandidate(
            envelope=RecordEnvelope(
                schema_version="m2-record-v1",
                record_id=record_id,
                record_kind="SemanticUnitCandidate",
                producer="multiprocess-writer",
                producer_version="1.0",
                recorded_at="2026-11-20T00:00:00Z",
                scope="project-a",
                source_refs=(reference,),
            ),
            kind=UnitKind.ENTITY,
            surface_forms=(surface,),
            grounding_status=GroundingStatus.GROUNDED,
            epistemic_status=EpistemicStatus.ASSERTED,
            truth_status=TruthStatus.UNKNOWN,
        )
        if not start_event.wait(timeout=15):
            raise TimeoutError("parent did not release concurrent writers")
        receipt = store.record_candidate(candidate)
        sender.send({
            "ok": True,
            "event_id": receipt.event_id,
            "sequence": receipt.sequence,
            "replayed": receipt.replayed,
        })
    except Exception as exc:
        try:
            sender.send({"ok": False, "error_type": type(exc).__name__, "error": str(exc)})
        except Exception:
            pass
    finally:
        if memory is not None:
            memory.close()
        sender.close()


class PersistentSemanticUnitCandidateStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.evidence_db = root / "evidence.sqlite3"
        self.memory_db = root / "zpcm.sqlite3"
        ingestor = SQLiteEvidenceIngestor(self.evidence_db)
        source = "甲使用工具处理乙".encode("utf-8")
        result = ingestor.ingest("doc-1", "fixture.txt", io.BytesIO(source), chunk_bytes=128)
        self.assertTrue(result.complete)
        chunk = ingestor.get_chunks("doc-1")[0]
        self.resolver = SQLiteEvidenceRefResolver(self.evidence_db)
        self.reference = self.resolver.make_reference("doc-1", chunk.chunk_id)
        self.memory = ZPCMMemory(self.memory_db)
        self.store = PersistentSemanticUnitCandidateStore(
            self.memory, self.resolver, scope="project-a",
        )

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def make_candidate(self, *, record_id="candidate-1", surface="甲"):
        return SemanticUnitCandidate(
            envelope=RecordEnvelope(
                schema_version="m2-record-v1",
                record_id=record_id,
                record_kind="SemanticUnitCandidate",
                producer="test-grounder",
                producer_version="1.0",
                recorded_at="2026-11-12T00:00:00Z",
                scope="project-a",
                source_refs=(self.reference,),
            ),
            kind=UnitKind.ENTITY,
            surface_forms=(surface,),
            grounding_status=GroundingStatus.GROUNDED,
            epistemic_status=EpistemicStatus.ASSERTED,
            truth_status=TruthStatus.UNKNOWN,
        )

    def test_persists_and_streams_candidate_without_a_second_ledger(self):
        candidate = self.make_candidate()
        receipt = self.store.record_candidate(candidate)
        self.assertFalse(receipt.replayed)
        self.assertEqual(
            self.memory.db.execute("SELECT COUNT(*) FROM memory_events").fetchone()[0],
            1,
        )
        self.assertEqual(
            self.memory.db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name LIKE '%semantic%'"
            ).fetchone()[0],
            0,
        )
        restored = list(self.store.iter_candidates(page_size=1))
        self.assertEqual(restored, [candidate])
        event = next(self.memory.iter_domain_events(
            event_type="m2_semantic_unit_candidate", scope="project-a", page_size=1,
        ))
        self.assertEqual(event["event_id"], "m2:semantic-unit:candidate-1")
        self.assertEqual(event["payload"]["body_digest"], receipt.record_digest)

    def test_identical_retry_is_idempotent_and_record_id_is_immutable(self):
        candidate = self.make_candidate()
        first = self.store.record_candidate(candidate)
        retry = self.store.record_candidate(candidate)
        self.assertTrue(retry.replayed)
        self.assertEqual(first.sequence, retry.sequence)
        with self.assertRaises(SemanticUnitStoreError):
            self.store.record_candidate(self.make_candidate(surface="甲（修订）"))

    def test_stale_writer_reconciles_across_independent_sqlite_connections(self):
        second_memory = ZPCMMemory(self.memory_db)
        self.addCleanup(second_memory.close)
        second_store = PersistentSemanticUnitCandidateStore(
            second_memory, self.resolver, scope="project-a",
        )
        first = self.store.record_candidate(self.make_candidate(record_id="candidate-1"))
        second = second_store.record_candidate(self.make_candidate(record_id="candidate-2"))
        self.assertFalse(first.replayed)
        self.assertFalse(second.replayed)
        self.assertGreater(second.sequence, first.sequence)
        self.assertEqual(
            [item.envelope.record_id for item in second_store.iter_candidates(page_size=1)],
            ["candidate-1", "candidate-2"],
        )

    def _synchronize_first_append(self, second_memory):
        barrier = threading.Barrier(2)
        for memory in (self.memory, second_memory):
            original = memory.append_domain_event
            calls = [0]

            def synchronized_append(*, event_type, event_id, scope, payload,
                                    expected_sequence, _original=original, _calls=calls):
                if _calls[0] == 0:
                    _calls[0] += 1
                    barrier.wait(timeout=10)
                return _original(
                    event_type=event_type,
                    event_id=event_id,
                    scope=scope,
                    payload=payload,
                    expected_sequence=expected_sequence,
                )

            memory.append_domain_event = synchronized_append

    @staticmethod
    def _record_without_raising(store, candidate):
        try:
            return store.record_candidate(candidate)
        except Exception as exc:
            return exc

    def test_simultaneous_distinct_writers_reconcile_stale_sequence(self):
        second_memory = ZPCMMemory(self.memory_db)
        self.addCleanup(second_memory.close)
        second_store = PersistentSemanticUnitCandidateStore(
            second_memory, self.resolver, scope="project-a",
        )
        self._synchronize_first_append(second_memory)

        candidates = (
            self.make_candidate(record_id="simultaneous-a"),
            self.make_candidate(record_id="simultaneous-b"),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (
                pool.submit(self.store.record_candidate, candidates[0]),
                pool.submit(second_store.record_candidate, candidates[1]),
            )
            receipts = [future.result(timeout=30) for future in futures]

        self.assertEqual(len({receipt.sequence for receipt in receipts}), 2)
        self.assertEqual(sorted(receipt.replayed for receipt in receipts), [False, False])
        persisted = list(self.store.iter_candidates(page_size=1))
        self.assertEqual(
            {item.envelope.record_id for item in persisted},
            {"simultaneous-a", "simultaneous-b"},
        )

    def test_simultaneous_identical_idempotent_writers_commit_one_event(self):
        second_memory = ZPCMMemory(self.memory_db)
        self.addCleanup(second_memory.close)
        second_store = PersistentSemanticUnitCandidateStore(
            second_memory, self.resolver, scope="project-a",
        )
        self._synchronize_first_append(second_memory)
        candidate = self.make_candidate(record_id="simultaneous-replay")

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (
                pool.submit(self.store.record_candidate, candidate),
                pool.submit(second_store.record_candidate, candidate),
            )
            receipts = [future.result(timeout=30) for future in futures]

        self.assertEqual(receipts[0].event_id, receipts[1].event_id)
        self.assertEqual(receipts[0].sequence, receipts[1].sequence)
        self.assertEqual(sorted(receipt.replayed for receipt in receipts), [False, True])
        events = list(self.memory.iter_domain_events(
            event_type="m2_semantic_unit_candidate", scope="project-a",
        ))
        self.assertEqual(len(events), 1)

    def test_simultaneous_conflicting_same_id_writers_fail_closed(self):
        second_memory = ZPCMMemory(self.memory_db)
        self.addCleanup(second_memory.close)
        second_store = PersistentSemanticUnitCandidateStore(
            second_memory, self.resolver, scope="project-a",
        )
        self._synchronize_first_append(second_memory)
        candidates = (
            self.make_candidate(record_id="simultaneous-conflict", surface="甲"),
            self.make_candidate(record_id="simultaneous-conflict", surface="乙"),
        )

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = (
                pool.submit(self._record_without_raising, self.store, candidates[0]),
                pool.submit(self._record_without_raising, second_store, candidates[1]),
            )
            results = [future.result(timeout=30) for future in futures]

        receipts = [item for item in results if not isinstance(item, Exception)]
        errors = [item for item in results if isinstance(item, Exception)]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], SemanticUnitStoreError)
        persisted = self.store.get_candidate("simultaneous-conflict")
        self.assertIn(persisted, candidates)
        events = list(self.memory.iter_domain_events(
            event_type="m2_semantic_unit_candidate", scope="project-a",
        ))
        self.assertEqual(len(events), 1)

    def test_identical_retry_from_stale_writer_remains_idempotent(self):
        second_memory = ZPCMMemory(self.memory_db)
        self.addCleanup(second_memory.close)
        second_store = PersistentSemanticUnitCandidateStore(
            second_memory, self.resolver, scope="project-a",
        )
        candidate = self.make_candidate(record_id="same-candidate")
        first = self.store.record_candidate(candidate)
        replay = second_store.record_candidate(candidate)
        self.assertFalse(first.replayed)
        self.assertTrue(replay.replayed)
        self.assertEqual(first.sequence, replay.sequence)
        self.assertEqual(
            self.memory.latest_domain_sequence(
                event_type="m2_semantic_unit_candidate", scope="project-a",
            ),
            first.sequence,
        )

    def _run_multiprocess_race(self, *, record_ids, surfaces):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork-based SQLite multi-process test requires Linux")
        context = multiprocessing.get_context("fork")
        start_event = context.Event()
        processes = []
        receivers = []
        for record_id, surface in zip(record_ids, surfaces):
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(
                target=_multiprocess_record_candidate,
                args=(
                    str(self.memory_db), str(self.evidence_db), self.reference,
                    record_id, surface, start_event, sender,
                ),
            )
            process.start()
            sender.close()
            processes.append(process)
            receivers.append(receiver)
        try:
            start_event.set()
            results = []
            for receiver in receivers:
                self.assertTrue(receiver.poll(20), "writer process did not return a result")
                results.append(receiver.recv())
            for process in processes:
                process.join(timeout=5)
                self.assertFalse(process.is_alive(), "writer process failed to exit")
                self.assertEqual(process.exitcode, 0)
            return results
        finally:
            for process in processes:
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
            for receiver in receivers:
                receiver.close()

    def test_real_process_distinct_writers_reconcile_stale_sequence(self):
        results = self._run_multiprocess_race(
            record_ids=("process-a", "process-b"),
            surfaces=("甲", "乙"),
        )
        self.assertTrue(all(item["ok"] for item in results), results)
        self.assertEqual(sorted(item["replayed"] for item in results), [False, False])
        self.assertEqual(len({item["sequence"] for item in results}), 2)
        persisted = list(self.store.iter_candidates(page_size=1))
        self.assertEqual(
            {item.envelope.record_id for item in persisted},
            {"process-a", "process-b"},
        )

    def test_real_process_identical_writers_commit_one_event(self):
        results = self._run_multiprocess_race(
            record_ids=("process-replay", "process-replay"),
            surfaces=("同一内容", "同一内容"),
        )
        self.assertTrue(all(item["ok"] for item in results), results)
        self.assertEqual(sorted(item["replayed"] for item in results), [False, True])
        self.assertEqual(len({item["sequence"] for item in results}), 1)
        events = list(self.memory.iter_domain_events(
            event_type="m2_semantic_unit_candidate", scope="project-a",
        ))
        self.assertEqual([item["event_id"] for item in events], [
            "m2:semantic-unit:process-replay",
        ])

    def test_real_process_conflicting_same_id_writer_fails_closed(self):
        results = self._run_multiprocess_race(
            record_ids=("process-conflict", "process-conflict"),
            surfaces=("甲", "乙"),
        )
        successes = [item for item in results if item["ok"]]
        failures = [item for item in results if not item["ok"]]
        self.assertEqual(len(successes), 1, results)
        self.assertEqual(len(failures), 1, results)
        self.assertEqual(failures[0]["error_type"], "SemanticUnitStoreError")
        persisted = self.store.get_candidate("process-conflict")
        self.assertIn(persisted.surface_forms[0], {"甲", "乙"})
        events = list(self.memory.iter_domain_events(
            event_type="m2_semantic_unit_candidate", scope="project-a",
        ))
        self.assertEqual(len(events), 1)

    def test_rejects_wrong_scope_and_invalid_source_evidence(self):
        wrong_scope = self.make_candidate()
        object.__setattr__(wrong_scope.envelope, "scope", "project-b")
        with self.assertRaises(SemanticUnitStoreError):
            self.store.record_candidate(wrong_scope)

        forged = type(self.reference)(
            document_id=self.reference.document_id,
            chunk_id=self.reference.chunk_id,
            content_sha256="0" * 64,
            byte_start=self.reference.byte_start,
            byte_end=self.reference.byte_end,
            source_version=self.reference.source_version,
        )
        forged_candidate = self.make_candidate()
        object.__setattr__(forged_candidate.envelope, "source_refs", (forged,))
        with self.assertRaises(EvidenceResolutionError):
            self.store.record_candidate(forged_candidate)
        self.assertEqual(
            list(self.store.iter_candidates()),
            [],
        )

    def test_paged_iteration_is_ordered_and_resumable(self):
        receipts = [
            self.store.record_candidate(self.make_candidate(record_id=f"candidate-{i}", surface=f"实体{i}"))
            for i in range(3)
        ]
        iterator = self.store.iter_candidates(page_size=1)
        first = next(iterator)
        self.assertEqual(first.envelope.record_id, "candidate-0")
        tail = list(self.store.iter_candidates(after_sequence=receipts[0].sequence, page_size=1))
        self.assertEqual(
            [item.envelope.record_id for item in tail],
            ["candidate-1", "candidate-2"],
        )

    def test_paged_iteration_batches_evidence_resolution_per_page(self):
        for index in range(3):
            self.store.record_candidate(self.make_candidate(
                record_id=f"batch-candidate-{index}", surface=f"批量实体{index}",
            ))
        original_many = self.resolver.resolve_many
        original_one = self.resolver.resolve
        calls = []
        def tracked_many(references):
            calls.append(len(references))
            return original_many(references)
        def forbidden_one(reference):
            raise AssertionError("paged iteration must not resolve evidence one reference at a time")
        self.resolver.resolve_many = tracked_many
        self.resolver.resolve = forbidden_one
        try:
            restored = list(self.store.iter_candidates(page_size=2))
        finally:
            self.resolver.resolve_many = original_many
            self.resolver.resolve = original_one
        self.assertEqual(
            [item.envelope.record_id for item in restored],
            ["batch-candidate-0", "batch-candidate-1", "batch-candidate-2"],
        )
        self.assertEqual(calls, [2, 1])

    def test_record_candidates_commits_and_replays_one_verified_batch(self):
        candidates = [
            self.make_candidate(record_id=f"bulk-candidate-{index}", surface=f"批量实体{index}")
            for index in range(2)
        ]
        original_many = self.resolver.resolve_many
        calls = []
        def tracked_many(references):
            calls.append(len(references))
            return original_many(references)
        self.resolver.resolve_many = tracked_many
        try:
            receipts = self.store.record_candidates(candidates)
            replay = self.store.record_candidates(candidates)
        finally:
            self.resolver.resolve_many = original_many
        self.assertEqual([item.sequence for item in receipts], [1, 2])
        self.assertTrue(all(not item.replayed for item in receipts))
        self.assertTrue(all(item.replayed for item in replay))
        self.assertEqual([item.sequence for item in replay], [1, 2])
        self.assertEqual(calls, [2, 2])
        self.assertEqual(
            [item.envelope.record_id for item in self.store.iter_candidates(page_size=2)],
            ["bulk-candidate-0", "bulk-candidate-1"],
        )

    def test_persistent_candidate_stream_feeds_bounded_trlw_packet(self):
        for index in range(3):
            self.store.record_candidate(self.make_candidate(
                record_id=f"candidate-{index}", surface=f"实体{index}",
            ))
        query = TRLWQuery(
            query_goal="retrieve grounded entities",
            scope="project-a",
            max_records=2,
            byte_budget=8192,
        )
        packet = build_trlw_working_set(
            self.store.iter_candidates(page_size=1),
            query,
            source_complete=True,
        )
        self.assertEqual(packet.returned_records, 2)
        self.assertTrue(packet.source_complete)
        self.assertTrue(packet.budget_exhausted)
        self.assertEqual(packet.status, PacketStatus.BUDGET_EXHAUSTED)
        self.assertEqual(
            {entry.record.envelope.record_id for entry in packet.entries},
            {"candidate-0", "candidate-1"},
        )

    def test_persistent_candidate_store_feeds_bounded_memory_packet(self):
        for index in range(3):
            self.store.record_candidate(self.make_candidate(record_id=f"packet-{index}"))
        query = MemoryQuery(
            query_goal="retrieve grounded entities",
            scope="project-a",
            required_types=(UnitKind.ENTITY,),
            max_records=2,
            byte_budget=8192,
            ranking_policy="append-sequence-asc-v1",
        )
        packet = build_memory_packet_from_store(self.store, query)
        self.assertEqual(
            [item.record_id for item in packet.items],
            ["packet-0", "packet-1"],
        )
        self.assertEqual(packet.completeness.value, "BUDGET_EXHAUSTED")
        self.assertLessEqual(packet.serialized_bytes, query.byte_budget)

    def test_replay_fails_closed_when_source_evidence_changes(self):
        self.store.record_candidate(self.make_candidate())
        import sqlite3
        with sqlite3.connect(self.evidence_db) as db:
            db.execute(
                "UPDATE evidence_chunks SET text_utf8 = ? WHERE chunk_id = ?",
                (b"tampered", self.reference.chunk_id),
            )
        with self.assertRaises(EvidenceResolutionError):
            list(self.store.iter_candidates(page_size=1))

    def test_end_to_end_lexical_retrieval_and_source_hydration(self):
        from prototype.m2_memory_hydration import hydrate_memory_packet
        from prototype.m2_memory_lexical_retrieval import retrieve_lexical_memory

        source = "甲使用工具处理乙"
        self.store.record_candidate(self.make_candidate(
            record_id="lexical-relevant", surface="甲 使用 工具",
        ))
        self.store.record_candidate(self.make_candidate(
            record_id="lexical-distractor", surface="天气 新闻",
        ))
        query = MemoryQuery(
            query_goal="甲 使用 工具",
            scope="project-a",
            required_types=(UnitKind.ENTITY,),
            max_records=8,
            byte_budget=8192,
            ranking_policy="lexical-overlap-v1",
            max_scan_events=20,
        )
        report = retrieve_lexical_memory(self.store, query)
        self.assertEqual(
            [item.record_id for item in report.packet.items],
            ["lexical-relevant", "lexical-distractor"],
        )
        self.assertEqual(report.packet.completeness.value, "COMPLETE")

        hydrated = hydrate_memory_packet(
            report.packet, self.resolver,
            max_evidence_refs=8, max_evidence_bytes=4096,
        )
        self.assertEqual(hydrated.completeness.value, "COMPLETE")
        self.assertEqual(hydrated.resolved_references, 1)
        self.assertEqual(
            [(item.record_id, item.text) for item in hydrated.evidence],
            [
                ("lexical-relevant", source),
                ("lexical-distractor", source),
            ],
        )

    def test_end_to_end_store_packet_and_source_evidence_hydration(self):
        from prototype.m2_memory_hydration import hydrate_memory_packet

        source = "甲使用工具处理乙"
        self.store.record_candidate(self.make_candidate(record_id="e2e-candidate"))
        query = MemoryQuery(
            query_goal="恢复实体候选的原始证据",
            scope="project-a",
            required_types=(UnitKind.ENTITY,),
            max_records=8,
            byte_budget=8192,
            ranking_policy="append-sequence-asc-v1",
        )
        packet = build_memory_packet_from_store(self.store, query)
        self.assertEqual([item.record_id for item in packet.items], ["e2e-candidate"])
        self.assertEqual(packet.items[0].source_refs, (self.reference,))

        hydrated = hydrate_memory_packet(
            packet,
            self.resolver,
            max_evidence_refs=8,
            max_evidence_bytes=4096,
        )
        self.assertEqual(hydrated.completeness.value, "COMPLETE")
        self.assertEqual(hydrated.resolved_references, 1)
        self.assertEqual(len(hydrated.evidence), 1)
        self.assertEqual(hydrated.evidence[0].record_id, "e2e-candidate")
        self.assertEqual(hydrated.evidence[0].reference, self.reference)
        self.assertEqual(hydrated.evidence[0].text, source)
        self.assertEqual(hydrated.evidence_bytes, len(source.encode("utf-8")))


    def test_store_construction_reads_only_high_water_metadata(self):
        # Seed a non-trivial event history with payload bodies that must not be
        # materialized merely to construct the append/read facade.
        sequence = 0
        body = "x" * 4096
        for index in range(128):
            receipt = self.memory.append_domain_event(
                event_type="m2_semantic_unit_candidate",
                event_id=f"startup-probe:{index}",
                scope="project-a",
                payload={"body": body, "index": index},
                expected_sequence=sequence,
            )
            sequence = receipt["sequence"]

        statements = []
        self.memory.db.set_trace_callback(statements.append)
        try:
            reopened = PersistentSemanticUnitCandidateStore(
                self.memory, self.resolver, scope="project-a",
            )
        finally:
            self.memory.db.set_trace_callback(None)

        self.assertEqual(reopened._last_sequence, sequence)
        payload_reads = [
            statement for statement in statements
            if "payload_json" in statement.casefold()
        ]
        self.assertEqual(payload_reads, [])
        self.assertTrue(any(
            "MAX(seq)" in statement and "memory_events" in statement
            for statement in statements
        ))


if __name__ == "__main__":
    unittest.main()
