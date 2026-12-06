import hashlib
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
from dataclasses import asdict
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_interop import NativeInteropExchange, build_native_interop_exchange
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.cpg_interop import (
    CandidateProposal, EvidenceSplit, InferenceResult, InferenceStatus, PredictionCommit,
)
from prototype.cpg_ei_native_cycle import run_cpg_ei_native_cycle
from prototype.cpg_ei_native_lifecycle import (
    NativeLifecycleInProcessTestServices,
    persist_native_interop_exchange_in_process_for_tests,
)
from prototype.e09_authority_ipc import (
    E09AuthorityAccessServer, E09AuthorityIPCClient, E09RemoteEventReceipt,
)
from prototype.e12a6_uds_writer_application import (
    E12A6NativePredictionUDSWriterReceipt,
    E12A6PeerWorkloadBinding,
    E12A6UDSWriterApplication,
    E12A6UDSWriterClient,
)
from prototype.cpg_ei_native_lifecycle_ipc import (
    NativeObservationIPCReceipt,
    NativePredictionIPCReceipt,
    NativeRevealIPCReceipt,
    append_native_evaluator_reveal_ipc,
    append_native_observation_ipc,
    append_native_prediction_commit_ipc,
    register_native_candidate_bundle_ipc,
)
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.srok0_kernel import Node as SrokNode
from prototype.yixiang_analogy import Relation as YixiangRelation
from prototype.yixiang_role_transform import RoleTransform
from prototype.e09_authority_services import (
    E09AuthenticatedWorkload,
    E09AuthorizationError,
    E09AuthorityService,
    E09VerifierService,
    StaticE09LearnerBindingResolver,
)
from prototype.e09_evidence_access_service import (
    E09EvidenceAccessError,
    E09EvidenceAccessRuntime,
    E09EvidenceReadService,
    request_e09_evidence,
)
from prototype.e09_domain_registry import E09DomainBinding, StaticE09DomainRegistry
from prototype.e09_native_prediction_receipt import verify_native_prediction_receipt
from prototype.e12a6_lifecycle_contract import CandidateState, SplitRole
from prototype.e12a6_writer_service import E12A6AuthenticatedWorkload
from prototype.e12a6_zpcm_persistence import PersistentLifecycleLedger
from prototype.shared_evidence_protocol import SQLiteEvidenceStore
from prototype.zpcm_memory import ZPCMMemory


class _FakeRoleIPC:
    def __init__(self):
        self.calls = []

    def put_observation_input(self, **request):
        self.calls.append(("put_observation_input", request))
        from prototype.shared_evidence_protocol import canonical_json
        payload_ref = hashlib.sha256(canonical_json(request["payload"]).encode("utf-8")).hexdigest()
        return {"payload_ref": payload_ref, "feature_schema_version": request["feature_schema_version"]}

    def _append(self, operation, **request):
        self.calls.append((operation, request))
        return E09RemoteEventReceipt(
            episode_id=request["episode_id"], event_id=request["event_id"],
            sequence_no=len(self.calls),
            payload_digest=hashlib.sha256(request["event_id"].encode("utf-8")).hexdigest(),
            replayed=False,
        )

    def append_observation(self, **request):
        return self._append("append_observation", **request)

    def append_prediction_commit(self, **request):
        return self._append("append_prediction_commit", **request)

    def append_evidence_reveal(self, **request):
        return self._append("append_evidence_reveal", **request)


class _FakeNativeWriter:
    def __init__(self):
        self.request = None

    def submit_native_prediction_bundle(self, **request):
        self.request = request
        candidate = request["candidate"]
        return E12A6NativePredictionUDSWriterReceipt(
            native_prediction_receipt_id="native-writer-receipt",
            submitter_workload_id="spiffe://test/native-writer-client",
            candidate_id=candidate.candidate_id,
            candidate_version=candidate.version,
            replayed=False,
        )


class _MismatchedNativeWriter(_FakeNativeWriter):
    def submit_native_prediction_bundle(self, **request):
        receipt = super().submit_native_prediction_bundle(**request)
        return E12A6NativePredictionUDSWriterReceipt(
            native_prediction_receipt_id=receipt.native_prediction_receipt_id,
            submitter_workload_id=receipt.submitter_workload_id,
            candidate_id="cpg-ei-native-prediction:substituted",
            candidate_version=receipt.candidate_version,
            replayed=receipt.replayed,
        )


class _Authenticator:
    def __init__(self, identities):
        self.identities = identities

    def authenticate(self, credential):
        if credential not in self.identities:
            raise ValueError("unknown credential")
        return self.identities[credential]


class _Signer:
    def sign(self, issuer_id, message):
        return "unused-test-signature"


class _AbstainingNativeModel:
    def to_dict(self):
        return {"model_type": "native-lifecycle-abstain-v1", "weights": [0.4, 0.6]}

    def predict_query(self, graph, query):
        query.validate(graph)
        return {
            "decision": None,
            "decision_status": "abstained",
            "predicted_class": None,
            "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2},
            "abstention_reason": "LOW_CONFIDENCE",
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "evidence_ids": ["e1", "e2"],
            "evidence_reviewed": True,
            "context": list(query.context),
        }


class _NativeModel:
    def to_dict(self):
        return {"model_type": "native-lifecycle-test-v1", "weights": [0.2, 0.8]}

    def predict_query(self, graph, query):
        query.validate(graph)
        return {
            "decision": 1,
            "decision_status": "classified",
            "predicted_class": 1,
            "probabilities": {"0": 0.1, "1": 0.8, "2": 0.1},
            "abstention_reason": None,
            "ordered_relation_ids": list(query.ordered_relation_ids),
            "evidence_ids": ["e1", "e2"],
            "evidence_reviewed": True,
            "context": list(query.context),
        }


def _identity(name, role, scope):
    return E09AuthenticatedWorkload(
        workload_id=f"spiffe://native/{name}",
        issuer_id=f"issuer:{name}",
        roles=frozenset({role}),
        scopes=frozenset({scope}),
        identity_provider="test-spiffe-native",
        authentication_method="mTLS",
        credential_fingerprint=hashlib.sha256(name.encode()).hexdigest(),
    )


class NativeCpgLifecycleIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.episode = "episode-native-lifecycle"
        self.scope = "world/native-lifecycle"
        self.track = "classiang-native"
        self.e09 = SQLiteEvidenceStore(Path(self.tmp.name) / "e09.db")
        self.zpcm_path = Path(self.tmp.name) / "zpcm.db"
        self.memory = ZPCMMemory(self.zpcm_path)
        self.ledger = PersistentLifecycleLedger(self.memory, scope="project/native-lifecycle")
        self.registry = StaticE09DomainRegistry({
            self.scope: E09DomainBinding(
                "domain:native", "finite-rule-world", "registry:native", "v1",
            )
        })
        self.authenticator = _Authenticator({
            "observer": _identity("observer", "observer", self.scope),
            "learner": _identity("learner", "learner", self.scope),
            "evaluator": _identity("evaluator", "evaluator", self.scope),
            "selector": _identity("selector", "selector", self.scope),
        })
        self.learner_resolver = StaticE09LearnerBindingResolver({
            (self.episode, self.scope, self.track): "spiffe://native/learner",
        })
        self.authority = E09AuthorityService(
            self.e09, authenticator=self.authenticator, signer=_Signer(),
            domain_registry=self.registry, learner_binding_resolver=self.learner_resolver,
        )
        evidence = (
            EvidenceRef("e1", "source-1", "family-1", "book#1", "CC0-1.0", True),
            EvidenceRef("e2", "source-2", "family-2", "book#2", "CC0-1.0", True),
        )
        symbols = (
            Symbol("s1", "test", "actor", (), ("e1",)),
            Symbol("s2", "test", "state", (), ("e2",)),
        )
        relation = Relation(
            "r1", "causes", (("actor", "s1"), ("effect", "s2")), ("e1", "e2"),
        )
        relation_context = Relation(
            "r2", "supports", (("source", "s1"), ("target", "s2")), ("e1", "e2"),
        )
        self.graph = SymbolGraph(evidence, symbols, (relation, relation_context))
        self.exchange = build_native_interop_exchange(
            _NativeModel(), self.graph, NativeCompositionQuery(("r1", "r2"), ("domain:causal",)),
            query_id="native-query-1", scope=self.scope,
            episode_id=self.episode, learner_track=self.track,
            split=EvidenceSplit.SUPPORT, budget_used={"relation_evaluations": 1},
        )

    def tearDown(self):
        self.e09.close()
        self.memory.close()
        self.tmp.cleanup()

    def ingest(self, exchange=None, measurement_cost_by_evidence=None):
        return persist_native_interop_exchange_in_process_for_tests(
            exchange or self.exchange,
            authority=self.authority,
            e09_store=self.e09,
            ledger=self.ledger,
            domain_registry=self.registry,
            episode_id=self.episode,
            observer_credential="observer",
            learner_credential="learner",
            evaluator_credential="evaluator",
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports", "review_id": "review-e1"},
                "e2": {"adjudicated": "supports", "review_id": "review-e2"},
            },
            measurement_cost_by_evidence=measurement_cost_by_evidence,
        )

    def test_role_scoped_ipc_stages_keep_evidence_inside_e09_and_writer(self):
        observer, learner, evaluator, writer = (
            _FakeRoleIPC(), _FakeRoleIPC(), _FakeRoleIPC(), _FakeNativeWriter()
        )
        observation = append_native_observation_ipc(
            self.exchange, authority=observer, episode_id=self.episode,
        )
        prediction = append_native_prediction_commit_ipc(
            self.exchange, authority=learner, observation=observation,
        )
        reveal = append_native_evaluator_reveal_ipc(
            self.exchange,
            authority=evaluator,
            prediction=prediction,
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports", "review_id": "private-review-e1"},
                "e2": {"adjudicated": "supports", "review_id": "private-review-e2"},
            },
            measurement_cost_by_evidence={"e1": 0.25, "e2": 0.5},
        )
        ingestion = register_native_candidate_bundle_ipc(
            self.exchange, writer=writer, observation=observation,
            prediction=prediction, reveal=reveal,
        )
        self.assertEqual(ingestion.observation_event_id, observation.event.event_id)
        self.assertEqual(ingestion.prediction_event_id, prediction.event.event_id)
        self.assertEqual(ingestion.reveal_event_ids, (reveal.event.event_id,))
        self.assertEqual(ingestion.writer_receipt.candidate_id, ingestion.candidate_id)
        self.assertEqual(
            evaluator.calls[0][1]["payload"]["target_or_feedback"]["measurement_cost_by_evidence_ref"],
            {"e1": 0.25, "e2": 0.5},
        )
        self.assertNotIn("evidence", writer.request)
        self.assertNotIn("private-review-e1", writer.request["candidate"].canonical_expression)
        self.assertEqual(writer.request["prediction_event_id"], prediction.event.event_id)
        self.assertEqual(writer.request["episode_id"], self.episode)

    def test_ipc_bundle_rejects_writer_ack_for_another_candidate(self):
        observer, learner, evaluator, writer = (
            _FakeRoleIPC(), _FakeRoleIPC(), _FakeRoleIPC(), _MismatchedNativeWriter()
        )
        observation = append_native_observation_ipc(
            self.exchange, authority=observer, episode_id=self.episode,
        )
        prediction = append_native_prediction_commit_ipc(
            self.exchange, authority=learner, observation=observation,
        )
        reveal = append_native_evaluator_reveal_ipc(
            self.exchange, authority=evaluator, prediction=prediction,
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports"},
                "e2": {"adjudicated": "supports"},
            },
        )
        with self.assertRaisesRegex(ValueError, "acknowledged another candidate"):
            register_native_candidate_bundle_ipc(
                self.exchange, writer=writer, observation=observation,
                prediction=prediction, reveal=reveal,
            )
        self.assertIsNotNone(writer.request)

    def test_ipc_bundle_rejects_crossed_evaluator_receipt_before_writer_call(self):
        observer, learner, evaluator, writer = (
            _FakeRoleIPC(), _FakeRoleIPC(), _FakeRoleIPC(), _FakeNativeWriter()
        )
        observation = append_native_observation_ipc(
            self.exchange, authority=observer, episode_id=self.episode,
        )
        prediction = append_native_prediction_commit_ipc(
            self.exchange, authority=learner, observation=observation,
        )
        reveal = append_native_evaluator_reveal_ipc(
            self.exchange, authority=evaluator, prediction=prediction,
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports"},
                "e2": {"adjudicated": "supports"},
            },
        )
        crossed = NativeRevealIPCReceipt(
            episode_id=reveal.episode_id, scope=reveal.scope,
            learner_track=reveal.learner_track,
            prediction_event_id=reveal.prediction_event_id, event=reveal.event,
            source_evidence_refs=("unrelated-evidence",),
        )
        with self.assertRaises(ValueError):
            register_native_candidate_bundle_ipc(
                self.exchange, writer=writer, observation=observation,
                prediction=prediction, reveal=crossed,
            )
        self.assertIsNone(writer.request)

    def test_native_cycle_entrypoint_persists_real_e09_e12_lifecycle(self):
        nodes = (
            SrokNode("s1", "actor", evidence_ids=("e1",)),
            SrokNode("s2", "state", evidence_ids=("e2",)),
        )
        relation = YixiangRelation("causes", ("s1", "s2"))
        transform = RoleTransform(
            "cause-effect-role-view", "1.0.0", "causes", "effect_of", (1, 0),
            scope_conditions=("domain:causal-relations",),
            evidence_refs=("prior:transform-v1",),
        )
        services = NativeLifecycleInProcessTestServices(
            authority=self.authority,
            e09_store=self.e09,
            ledger=self.ledger,
            domain_registry=self.registry,
            observer_credential="observer",
            learner_credential="learner",
            evaluator_credential="evaluator",
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports", "review_id": "cycle-review-e1"},
                "e2": {"adjudicated": "supports", "review_id": "cycle-review-e2"},
            },
        )
        result = run_cpg_ei_native_cycle(
            relation,
            transform,
            nodes,
            self.graph,
            _NativeModel(),
            context_relation_ids=("r1", "r2"),
            parent_state_ref="world:0",
            branch_id="branch:native-lifecycle",
            query_id="native-cycle-real-entrypoint",
            scope=self.scope,
            episode_id=self.episode,
            learner_track=self.track,
            split=EvidenceSplit.SUPPORT,
            in_process_test_services=services,
            constraints=GlobalConstraints(result_limit=1),
            srok_limit=1,
        )
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.lifecycle_status, "PERSISTED")
        self.assertEqual(len(result.lifecycle_ingestions), 1)
        self.assertEqual(result.candidates[0].semantic_status, "HYPOTHESIS_ONLY")
        events = self.e09.replay_episode(self.episode)
        self.assertEqual(
            [event["event_type"] for event in events],
            ["observation", "prediction_commit", "evidence_reveal"],
        )
        ingestion = result.lifecycle_ingestions[0]
        candidate = self.ledger.ledger.candidates[
            (ingestion.candidate_id, ingestion.candidate_version)
        ]
        self.assertEqual(candidate.state, CandidateState.OBSERVED)
        self.assertIn('"semantic_status":"HYPOTHESIS_ONLY"', candidate.canonical_expression)
        self.assertEqual(set(candidate.evidence_ids), set(ingestion.reveal_event_ids))

    def test_cycle_retries_after_e09_success_and_e12_bundle_failure_without_duplicate_events(self):
        nodes = (
            SrokNode("s1", "actor", evidence_ids=("e1",)),
            SrokNode("s2", "state", evidence_ids=("e2",)),
        )
        relation = YixiangRelation("causes", ("s1", "s2"))
        transform = RoleTransform(
            "cause-effect-role-view", "1.0.0", "causes", "effect_of", (1, 0),
            scope_conditions=("domain:causal-relations",),
            evidence_refs=("prior:transform-v1",),
        )
        services = NativeLifecycleInProcessTestServices(
            authority=self.authority,
            e09_store=self.e09,
            ledger=self.ledger,
            domain_registry=self.registry,
            observer_credential="observer",
            learner_credential="learner",
            evaluator_credential="evaluator",
            feedback_by_evidence_id={
                "e1": {"adjudicated": "supports", "review_id": "retry-review-e1"},
                "e2": {"adjudicated": "supports", "review_id": "retry-review-e2"},
            },
        )

        def run_cycle():
            return run_cpg_ei_native_cycle(
                relation, transform, nodes, self.graph, _NativeModel(),
                context_relation_ids=("r1", "r2"),
                parent_state_ref="world:0",
                branch_id="branch:native-lifecycle-retry",
                query_id="native-cycle-e12-retry",
                scope=self.scope,
                episode_id=self.episode,
                learner_track=self.track,
                split=EvidenceSplit.SUPPORT,
                in_process_test_services=services,
                constraints=GlobalConstraints(result_limit=1),
                srok_limit=1,
            )

        with patch.object(
            self.ledger,
            "register_candidate_bundle",
            side_effect=RuntimeError("injected E12-A6 write failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "lifecycle persistence failed"):
                run_cycle()

        first_attempt_events = self.e09.replay_episode(self.episode)
        self.assertEqual(
            [event["event_type"] for event in first_attempt_events],
            ["observation", "prediction_commit", "evidence_reveal"],
        )

        retried = run_cycle()
        self.assertEqual(retried.lifecycle_status, "PERSISTED")
        self.assertEqual(len(retried.lifecycle_ingestions), 1)
        self.assertEqual(len(self.e09.replay_episode(self.episode)), 3)
        ingestion = retried.lifecycle_ingestions[0]
        self.assertIn(
            (ingestion.candidate_id, ingestion.candidate_version),
            self.ledger.ledger.candidates,
        )

    def test_abstention_uses_a_valid_e09_decision_status_without_fabricating_prediction(self):
        exchange = build_native_interop_exchange(
            _AbstainingNativeModel(), self.graph,
            NativeCompositionQuery(("r1", "r2"), ("domain:causal",)),
            query_id="native-query-abstain", scope=self.scope,
            episode_id=self.episode, learner_track=self.track,
            split=EvidenceSplit.SUPPORT, budget_used={"relation_evaluations": 1},
        )
        self.assertFalse(exchange.commit.identifiable)
        self.assertEqual(exchange.inference.status.value, "abstained")
        result = self.ingest(exchange)
        events = self.e09.replay_episode(self.episode)
        commit = next(event for event in events if event["event_type"] == "prediction_commit")
        self.assertEqual(commit["payload"]["decision_status"], "ABSTAIN_AMBIGUOUS")
        self.assertIsNone(exchange.commit.prediction_json)
        candidate = self.ledger.ledger.candidates[(result.candidate_id, result.candidate_version)]
        self.assertIn("LOW_CONFIDENCE", candidate.canonical_expression)

    def test_native_prediction_commits_reveals_and_registers_redacted_lifecycle_bundle(self):
        result = self.ingest()
        events = self.e09.replay_episode(self.episode)
        self.assertEqual(
            [event["event_type"] for event in events],
            ["observation", "prediction_commit", "evidence_reveal"],
        )
        self.assertEqual(events[0]["payload_schema"], "observation@7")
        self.assertEqual(events[1]["payload"]["interop_commit_digest"], self.exchange.commit.commit_digest)
        self.assertEqual(len(result.reveal_event_ids), 1)

        snapshot = self.ledger.ledger
        candidate = snapshot.candidates[(result.candidate_id, result.candidate_version)]
        self.assertEqual(candidate.state, CandidateState.OBSERVED)
        self.assertIn('"semantic_status":"HYPOTHESIS_ONLY"', candidate.canonical_expression)
        self.assertEqual(set(candidate.evidence_ids), set(result.reveal_event_ids))
        self.assertEqual({item.split_role for item in snapshot.evidence.values()}, {SplitRole.TRAIN})
        self.assertNotIn("review-e1", str(snapshot.evidence))
        self.assertNotIn("review-e2", str(snapshot.evidence))

        replayed = self.ingest()
        self.assertTrue(replayed.bundle_receipt.replayed)
        self.assertEqual(len(self.e09.replay_episode(self.episode)), 3)

        self.memory.close()
        self.memory = ZPCMMemory(self.zpcm_path)
        self.ledger = PersistentLifecycleLedger(self.memory, scope="project/native-lifecycle")
        restored = self.ledger.ledger
        self.assertIn((result.candidate_id, result.candidate_version), restored.candidates)
        self.assertEqual(len(restored.evidence), 1)


    def test_locked_test_is_denied_over_uid_authenticated_ipc_and_e09_db_is_private(self):
        support = self.ingest()
        locked_exchange = build_native_interop_exchange(
            _NativeModel(),
            self.graph,
            NativeCompositionQuery(("r1", "r2"), ("domain:causal",)),
            query_id="native-query-locked-test",
            scope=self.scope,
            episode_id=self.episode,
            learner_track=self.track,
            split=EvidenceSplit.LOCKED_TEST,
            budget_used={"relation_evaluations": 1},
        )
        locked = self.ingest(locked_exchange)
        support_ref = support.reveal_event_ids[0]
        locked_ref = locked.reveal_event_ids[0]

        reader = E09EvidenceReadService(
            self.e09,
            authenticator=self.authenticator,
            domain_registry=self.registry,
            learner_binding_resolver=self.learner_resolver,
        )
        with self.assertRaises(PermissionError):
            reader.read_reveal(
                "learner", episode_id=self.episode, evidence_ref=locked_ref,
                scope=self.scope, learner_track=self.track,
            )
        with self.assertRaises(PermissionError):
            reader.read_reveal(
                "selector", episode_id=self.episode, evidence_ref=locked_ref,
                scope=self.scope, learner_track=self.track,
            )
        evaluator_view = reader.read_reveal(
            "evaluator", episode_id=self.episode, evidence_ref=locked_ref,
            scope=self.scope, learner_track=self.track,
        )
        self.assertIs(evaluator_view.split_role, SplitRole.LOCKED_TEST)

        sudo = shutil.which("sudo")
        if sudo is None:
            self.skipTest("sudo is unavailable; cross-UID IPC is exercised on Linux CI")
        try:
            nobody = pwd.getpwnam("nobody")
        except KeyError:
            self.skipTest("the unprivileged nobody account is unavailable")

        database = Path(self.e09.path)
        os.chmod(database.parent, 0o700)
        os.chmod(database, 0o600)
        self.assertEqual(stat.S_IMODE(database.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(database.stat().st_mode), 0o600)

        socket_tmp = tempfile.TemporaryDirectory(prefix="e09-ipc-")
        socket_dir = Path(socket_tmp.name)
        os.chmod(socket_dir, 0o700)
        socket_path = socket_dir / "e09.sock"
        server = E09EvidenceAccessRuntime(
            database,
            reader,
            socket_path,
            allowed_uids={os.geteuid(), nobody.pw_uid},
            credential_by_uid={
                os.geteuid(): "evaluator",
                nobody.pw_uid: "learner",
            },
        )
        try:
            os.chmod(database.parent, 0o755)
            with self.assertRaises(E09EvidenceAccessError):
                server.start()
            os.chmod(database.parent, 0o700)
            server.start()
            for command in (
                [sudo, "-n", "chgrp", str(nobody.pw_gid), str(socket_dir)],
                [sudo, "-n", "chmod", "0710", str(socket_dir)],
                [sudo, "-n", "chgrp", str(nobody.pw_gid), str(socket_path)],
                [sudo, "-n", "chmod", "0660", str(socket_path)],
            ):
                changed = subprocess.run(
                    command, capture_output=True, text=True, check=False,
                )
                self.assertEqual(changed.returncode, 0, changed.stderr)
            evaluator_view = request_e09_evidence(
                socket_path,
                episode_id=self.episode,
                evidence_ref=locked_ref,
                scope=self.scope,
                learner_track=self.track,
            )
            self.assertEqual(evaluator_view["split_role"], SplitRole.LOCKED_TEST.value)

            probe = (
                "from pathlib import Path\n"
                "import json, socket, sys\n"
                "sock, db, episode, scope, track, support_ref, locked_ref = sys.argv[1:]\n"
                "def read(ref):\n"
                " request = {'operation':'resolve_reveal','episode_id':episode,"
                "'evidence_ref':ref,'scope':scope,'learner_track':track}\n"
                " with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:\n"
                "  client.settimeout(5)\n"
                "  client.connect(sock)\n"
                "  client.sendall(json.dumps(request,separators=(',',':')).encode()+b'\\n')\n"
                "  data = bytearray()\n"
                "  while b'\\n' not in data:\n"
                "   data.extend(client.recv(65536))\n"
                " return json.loads(bytes(data).split(b'\\n',1)[0])\n"
                "support = read(support_ref)\n"
                "assert support['ok'] is True and support['result']['split_role'] == 'train'\n"
                "locked = read(locked_ref)\n"
                "assert locked['ok'] is False, locked\n"
                "try:\n"
                " Path(db).read_bytes()\n"
                "except PermissionError:\n"
                " pass\n"
                "else:\n"
                " raise SystemExit(22)\n"
            )
            result = subprocess.run(
                [
                    sudo, "-n", "-u", "nobody", "--", sys.executable,
                    "-c", probe, str(socket_path), str(database), self.episode,
                    self.scope, self.track, support_ref, locked_ref,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            try:
                server.close()
            finally:
                socket_tmp.cleanup()


    def test_e09_verifier_issues_native_prediction_receipt_bound_to_exact_events(self):
        result = self.ingest(measurement_cost_by_evidence={"e1": 0.25, "e2": 0.5})
        candidate = self.ledger.ledger.candidates[(result.candidate_id, result.candidate_version)]
        definition = json.loads(candidate.canonical_expression)
        events = self.e09.replay_episode(self.episode)
        prediction = next(event for event in events if event["event_id"] == result.prediction_event_id)
        verifier = E09VerifierService(
            self.e09,
            signature_verifier=lambda *args: True,
            verifier_id="native-verifier-test",
            receipt_signer=_Signer(),
            domain_registry=self.registry,
        )
        receipt = verifier.issue_native_prediction_receipt(
            episode_id=self.episode,
            prediction_event_id=result.prediction_event_id,
            candidate_id=result.candidate_id,
            candidate_version=result.candidate_version,
            candidate_canonical_expression=candidate.canonical_expression,
            scope=self.scope,
            learner_track=self.track,
        )
        retry_receipt = verifier.issue_native_prediction_receipt(
            episode_id=self.episode,
            prediction_event_id=result.prediction_event_id,
            candidate_id=result.candidate_id,
            candidate_version=result.candidate_version,
            candidate_canonical_expression=candidate.canonical_expression,
            scope=self.scope,
            learner_track=self.track,
        )
        self.assertEqual(retry_receipt["receipt_id"], receipt["receipt_id"])
        self.assertEqual(retry_receipt["nonce"], receipt["nonce"])
        self.assertEqual(receipt["evidence"][0]["measurement_cost"], 0.75)
        verified = verify_native_prediction_receipt(
            receipt,
            signature_verifier=lambda *args: True,
            trusted_verifier_id="native-verifier-test",
            now=datetime.now(timezone.utc),
            expected_episode_id=self.episode,
            expected_scope=self.scope,
            expected_learner_track=self.track,
            expected_split="SUPPORT",
            expected_candidate_id=result.candidate_id,
            expected_candidate_version=result.candidate_version,
            candidate_canonical_expression=candidate.canonical_expression,
            expected_input_digest=definition["input_digest"],
            expected_model_version=prediction["payload"]["model_version"],
            expected_source_evidence_refs=definition["source_evidence_refs"],
        )
        self.assertEqual(verified.prediction_event_digest, prediction["payload_digest"])
        self.assertEqual(verified.reveal_events[0][0], result.reveal_event_ids[0])
        self.assertEqual(verified.evidence[0].split_role, SplitRole.TRAIN)
        self.assertNotIn("review-e1", str(receipt))
        self.assertNotIn("review-e2", str(receipt))

    def test_e09_verifier_rejects_substituted_native_candidate_identity(self):
        result = self.ingest()
        candidate = self.ledger.ledger.candidates[(result.candidate_id, result.candidate_version)]
        verifier = E09VerifierService(
            self.e09,
            signature_verifier=lambda *args: True,
            verifier_id="native-verifier-test",
            receipt_signer=_Signer(),
            domain_registry=self.registry,
        )
        with self.assertRaisesRegex(E09AuthorizationError, "identity/version"):
            verifier.issue_native_prediction_receipt(
                episode_id=self.episode,
                prediction_event_id=result.prediction_event_id,
                candidate_id="cpg-ei-native-prediction:forged",
                candidate_version=1,
                candidate_canonical_expression=candidate.canonical_expression,
                scope=self.scope,
                learner_track=self.track,
            )



    def test_joined_process_role_adapters_replay_after_crash_before_writer_commit(self):
        """Exercise the joined E09->E12-A6 adapter path across real local IPC processes."""
        sudo = shutil.which("sudo")
        if sudo is None:
            self.skipTest("sudo is required for role-separated process IPC acceptance")
        try:
            observer_user = pwd.getpwnam("nobody")
            learner_user = pwd.getpwnam("daemon")
            evaluator_user = pwd.getpwnam("www-data")
            coordinator_user = pwd.getpwnam("messagebus")
        except KeyError:
            self.skipTest("the required unprivileged service accounts are unavailable")
        role_uids = {
            os.getuid(), observer_user.pw_uid, learner_user.pw_uid,
            evaluator_user.pw_uid, coordinator_user.pw_uid,
        }
        if len(role_uids) != 5:
            self.skipTest("E09 roles, writer service and coordinator require distinct UIDs")

        root = Path(self.tmp.name)
        os.chmod(root, 0o711)
        e09_database = Path(self.e09.path)
        os.chmod(e09_database, 0o600)
        self.assertEqual(stat.S_IMODE(e09_database.stat().st_mode), 0o600)
        repo_root = Path(__file__).resolve().parents[1]
        client_root = root / "public-client-code"
        shutil.copytree(repo_root / "prototype", client_root / "prototype")
        for directory, _subdirs, filenames in os.walk(client_root):
            os.chmod(directory, 0o755)
            for filename in filenames:
                os.chmod(Path(directory) / filename, 0o644)

        def privileged(*arguments):
            result = subprocess.run(
                [sudo, "-n", *arguments],
                capture_output=True, text=True, check=False, timeout=5,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

        def write_json(destination, value, mode=0o644):
            destination.write_text(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                encoding="utf-8",
            )
            os.chmod(destination, mode)

        reader = E09EvidenceReadService(
            self.e09,
            authenticator=self.authenticator,
            domain_registry=self.registry,
            learner_binding_resolver=self.learner_resolver,
        )
        receipt_verifier = E09VerifierService(
            self.e09,
            signature_verifier=lambda *_args: True,
            verifier_id="native-process-e2e-verifier",
            receipt_signer=_Signer(),
            domain_registry=self.registry,
        )

        servers = []
        role_sockets = {}
        writer_app = None
        writer_memory = None
        try:
            direct_database_probe = subprocess.run(
                [
                    sudo, "-n", "-u", learner_user.pw_name, "--", sys.executable, "-c",
                    "from pathlib import Path; import sys; Path(sys.argv[1]).read_bytes()",
                    str(e09_database),
                ],
                capture_output=True, text=True, check=False, timeout=5,
            )
            self.assertNotEqual(direct_database_probe.returncode, 0)
            self.assertIn("PermissionError", direct_database_probe.stderr)

            for role, account, credential in (
                ("observer", observer_user, "observer"),
                ("learner", learner_user, "learner"),
                ("evaluator", evaluator_user, "evaluator"),
            ):
                socket_dir = root / f"{role}-ipc"
                socket_dir.mkdir(mode=0o700)
                privileged("chgrp", str(account.pw_gid), str(socket_dir))
                privileged("chmod", "2710", str(socket_dir))
                socket_path = socket_dir / "authority.sock"
                server = E09AuthorityAccessServer(
                    self.authority,
                    reader,
                    socket_path,
                    allowed_uids={account.pw_uid},
                    credential_by_uid={account.pw_uid: credential},
                    parent_mode=0o2710,
                    socket_mode=0o660,
                    socket_gid=account.pw_gid,
                ).start()
                servers.append(server)
                role_sockets[role] = socket_path

            receipt_dir = root / "native-receipt-ipc"
            receipt_dir.mkdir(mode=0o700)
            receipt_socket = receipt_dir / "authority.sock"
            servers.append(E09AuthorityAccessServer(
                self.authority,
                reader,
                receipt_socket,
                allowed_uids={os.getuid()},
                credential_by_uid={},
                native_receipt_verifier=receipt_verifier,
                native_receipt_uids={os.getuid()},
            ).start())

            writer_state = root / "writer-private-state"
            writer_state.mkdir(mode=0o700)
            os.chmod(writer_state, 0o700)
            writer_database = writer_state / "writer.sqlite3"

            writer_socket_dir = root / "writer-ipc"
            writer_socket_dir.mkdir(mode=0o700)
            privileged("chgrp", str(coordinator_user.pw_gid), str(writer_socket_dir))
            privileged("chmod", "2710", str(writer_socket_dir))
            writer_socket = writer_socket_dir / "writer.sock"

            writer_identity = E12A6AuthenticatedWorkload(
                workload_id="spiffe://native-process-e2e/coordinator",
                roles=frozenset({"native_prediction_submitter"}),
                scopes=frozenset({self.scope}),
                identity_provider="test-process-e2e",
                authentication_method="local-test-credential",
                credential_fingerprint=hashlib.sha256(b"native-process-e2e-writer").hexdigest(),
            )
            writer_app = E12A6UDSWriterApplication(
                writer_database,
                writer_socket,
                scope=self.scope,
                peer_bindings=(
                    E12A6PeerWorkloadBinding(
                        coordinator_user.pw_uid,
                        coordinator_user.pw_gid,
                        "writer-client-cert",
                    ),
                ),
                authenticator=_Authenticator({"writer-client-cert": writer_identity}),
                receipt_signature_verifier=lambda *_args: True,
                trusted_verifier_id=receipt_verifier.verifier_id,
                allowed_uids={coordinator_user.pw_uid},
                socket_parent_mode=0o2710,
                socket_mode=0o660,
                socket_gid=coordinator_user.pw_gid,
                native_receipt_issuer=E09AuthorityIPCClient(receipt_socket),
            ).start()

            exchange = self.exchange
            candidate = asdict(exchange.candidate)
            candidate["evidence_refs"] = list(exchange.candidate.evidence_refs)
            commit = asdict(exchange.commit)
            commit["split"] = exchange.commit.split.value
            inference = asdict(exchange.inference)
            inference["status"] = exchange.inference.status.value
            inference["ranked_hypothesis_refs"] = list(exchange.inference.ranked_hypothesis_refs)
            inference["evidence_refs"] = list(exchange.inference.evidence_refs)
            inference["budget_used"] = [list(item) for item in exchange.inference.budget_used]
            exchange_wire = {
                "candidate": candidate,
                "commit": commit,
                "inference": inference,
                "prediction": exchange.prediction,
                "input_payload_json": exchange.input_payload_json,
            }
            public_inputs = client_root / "handoff"
            public_inputs.mkdir(mode=0o755)
            os.chmod(public_inputs, 0o755)
            observer_input = public_inputs / "observer.json"
            write_json(observer_input, {"exchange": exchange_wire})

            evaluator_private = root / "evaluator-private-handoff"
            evaluator_private.mkdir(mode=0o700)
            privileged("chgrp", str(evaluator_user.pw_gid), str(evaluator_private))
            privileged("chmod", "2710", str(evaluator_private))
            feedback_input = evaluator_private / "feedback.json"
            write_json(feedback_input, {
                "feedback_by_evidence_id": {
                    "e1": {"adjudicated": "supports", "review_id": "private-e2e-e1"},
                    "e2": {"adjudicated": "supports", "review_id": "private-e2e-e2"},
                },
                "measurement_cost_by_evidence": {"e1": 0.25, "e2": 0.5},
            }, mode=0o640)
            privileged("chgrp", str(evaluator_user.pw_gid), str(feedback_input))

            stage_script = r"""
import json, os, sys
from dataclasses import asdict
from prototype.classiang_native_interop import NativeInteropExchange
from prototype.cpg_interop import (
    CandidateProposal, EvidenceSplit, InferenceResult, InferenceStatus, PredictionCommit,
)
from prototype.e09_authority_ipc import E09AuthorityIPCClient, E09RemoteEventReceipt
from prototype.cpg_ei_native_lifecycle_ipc import (
    NativeObservationIPCReceipt, NativePredictionIPCReceipt, NativeRevealIPCReceipt,
    append_native_evaluator_reveal_ipc, append_native_observation_ipc,
    append_native_prediction_commit_ipc, register_native_candidate_bundle_ipc,
)
from prototype.e12a6_uds_writer_application import E12A6UDSWriterClient

def exchange_from(row):
    c = dict(row["candidate"])
    c["evidence_refs"] = tuple(c["evidence_refs"])
    m = dict(row["commit"])
    m["split"] = EvidenceSplit(m["split"])
    i = dict(row["inference"])
    i["status"] = InferenceStatus(i["status"])
    i["ranked_hypothesis_refs"] = tuple(i["ranked_hypothesis_refs"])
    i["evidence_refs"] = tuple(i["evidence_refs"])
    i["budget_used"] = tuple(tuple(item) for item in i["budget_used"])
    return NativeInteropExchange(
        CandidateProposal(**c), PredictionCommit(**m), InferenceResult(**i),
        row["prediction"], row["input_payload_json"],
    )

def event_receipt(row):
    return E09RemoteEventReceipt(**row["event"])

def observation_from(row):
    return NativeObservationIPCReceipt(
        row["episode_id"], row["scope"], row["learner_track"], row["observation_id"],
        event_receipt(row), row["payload_ref"],
    )

def prediction_from(row):
    return NativePredictionIPCReceipt(
        row["episode_id"], row["scope"], row["learner_track"], row["prediction_id"],
        event_receipt(row), row["observation_event_id"],
    )

def reveal_from(row):
    return NativeRevealIPCReceipt(
        row["episode_id"], row["scope"], row["learner_track"], row["prediction_event_id"],
        event_receipt(row), tuple(row["source_evidence_refs"]),
    )

mode, socket_path, input_path, feedback_path, crash = sys.argv[1:]
with open(input_path, encoding="utf-8") as stream:
    payload = json.load(stream)
exchange = exchange_from(payload["exchange"])
if mode == "observer":
    result = append_native_observation_ipc(
        exchange, authority=E09AuthorityIPCClient(socket_path),
        episode_id=exchange.commit.episode_id,
    )
elif mode == "learner":
    result = append_native_prediction_commit_ipc(
        exchange, authority=E09AuthorityIPCClient(socket_path),
        observation=observation_from(payload["observation"]),
    )
elif mode == "evaluator":
    with open(feedback_path, encoding="utf-8") as stream:
        feedback = json.load(stream)
    result = append_native_evaluator_reveal_ipc(
        exchange, authority=E09AuthorityIPCClient(socket_path),
        prediction=prediction_from(payload["prediction"]),
        feedback_by_evidence_id=feedback["feedback_by_evidence_id"],
        measurement_cost_by_evidence=feedback["measurement_cost_by_evidence"],
    )
    if crash == "1":
        os._exit(86)
elif mode == "coordinator":
    result = register_native_candidate_bundle_ipc(
        exchange, writer=E12A6UDSWriterClient(socket_path),
        observation=observation_from(payload["observation"]),
        prediction=prediction_from(payload["prediction"]),
        reveal=reveal_from(payload["reveal"]),
    )
else:
    raise SystemExit("unknown process role")
print(json.dumps(asdict(result), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
"""
            def run_role(username, mode, socket_path, input_path, feedback_path=""):
                return subprocess.run(
                    [
                        sudo, "-n", "-u", username, "--", sys.executable, "-c",
                        stage_script, mode, str(socket_path), str(input_path),
                        str(feedback_path), "0",
                    ],
                    cwd=client_root,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=20,
                )

            observer_result = run_role(
                observer_user.pw_name, "observer", role_sockets["observer"], observer_input,
            )
            self.assertEqual(observer_result.returncode, 0, observer_result.stderr)
            observation_data = json.loads(observer_result.stdout)

            learner_input = public_inputs / "learner.json"
            write_json(learner_input, {
                "exchange": exchange_wire,
                "observation": observation_data,
            })
            learner_result = run_role(
                learner_user.pw_name, "learner", role_sockets["learner"], learner_input,
            )
            self.assertEqual(learner_result.returncode, 0, learner_result.stderr)
            prediction_data = json.loads(learner_result.stdout)

            evaluator_input = public_inputs / "evaluator.json"
            write_json(evaluator_input, {
                "exchange": exchange_wire,
                "prediction": prediction_data,
            })
            crashed_evaluator = subprocess.run(
                [
                    sudo, "-n", "-u", evaluator_user.pw_name, "--", sys.executable, "-c",
                    stage_script, "evaluator", str(role_sockets["evaluator"]),
                    str(evaluator_input), str(feedback_input), "1",
                ],
                cwd=client_root,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            self.assertEqual(crashed_evaluator.returncode, 86)
            first_attempt_events = self.e09.replay_episode(self.episode)
            self.assertEqual(
                [event["event_type"] for event in first_attempt_events],
                ["observation", "prediction_commit", "evidence_reveal"],
            )

            # Restart every role stage with the same immutable IDs. E09 must replay
            # the original chain rather than append duplicate events.
            observer_replay = run_role(
                observer_user.pw_name, "observer", role_sockets["observer"], observer_input,
            )
            self.assertEqual(observer_replay.returncode, 0, observer_replay.stderr)
            observation_data = json.loads(observer_replay.stdout)
            self.assertTrue(observation_data["event"]["replayed"])

            write_json(learner_input, {"exchange": exchange_wire, "observation": observation_data})
            learner_replay = run_role(
                learner_user.pw_name, "learner", role_sockets["learner"], learner_input,
            )
            self.assertEqual(learner_replay.returncode, 0, learner_replay.stderr)
            prediction_data = json.loads(learner_replay.stdout)
            self.assertTrue(prediction_data["event"]["replayed"])

            write_json(evaluator_input, {"exchange": exchange_wire, "prediction": prediction_data})
            evaluator_replay = run_role(
                evaluator_user.pw_name, "evaluator", role_sockets["evaluator"],
                evaluator_input, feedback_input,
            )
            self.assertEqual(evaluator_replay.returncode, 0, evaluator_replay.stderr)
            reveal_data = json.loads(evaluator_replay.stdout)
            self.assertTrue(reveal_data["event"]["replayed"])
            self.assertEqual(len(self.e09.replay_episode(self.episode)), 3)

            coordinator_input = public_inputs / "coordinator.json"
            write_json(coordinator_input, {
                "exchange": exchange_wire,
                "observation": observation_data,
                "prediction": prediction_data,
                "reveal": reveal_data,
            })
            coordinator_result = run_role(
                coordinator_user.pw_name, "coordinator", writer_socket, coordinator_input,
            )
            self.assertEqual(coordinator_result.returncode, 0, coordinator_result.stderr)
            ingestion = json.loads(coordinator_result.stdout)
            self.assertEqual(ingestion["observation_event_id"], observation_data["event"]["event_id"])
            self.assertEqual(ingestion["prediction_event_id"], prediction_data["event"]["event_id"])
            self.assertEqual(ingestion["reveal_event_ids"], [reveal_data["event"]["event_id"]])
            self.assertEqual(ingestion["writer_receipt"]["candidate_id"], ingestion["candidate_id"])
            self.assertEqual(ingestion["writer_receipt"]["candidate_version"], 1)
            self.assertEqual(len(self.e09.replay_episode(self.episode)), 3)
        finally:
            if writer_app is not None:
                writer_app.close()
            for server in reversed(servers):
                server.close()

        writer_memory = ZPCMMemory(writer_database)
        try:
            committed = writer_memory.replay_lifecycle_events(scope=self.scope)
            self.assertEqual(
                [event["payload"]["kind"] for event in committed],
                ["evidence_registered", "candidate_registered", "native_prediction_receipt_consumed"],
            )
        finally:
            writer_memory.close()


if __name__ == "__main__":
    unittest.main()
