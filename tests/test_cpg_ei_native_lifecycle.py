import hashlib
import os
import pwd
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_interop import build_native_interop_exchange
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.cpg_interop import EvidenceSplit
from prototype.cpg_ei_native_cycle import run_cpg_ei_native_cycle
from prototype.cpg_ei_native_lifecycle import (
    NativeLifecycleServices,
    persist_native_interop_exchange,
)
from prototype.csg_gcr_coordinator import GlobalConstraints
from prototype.srok0_kernel import Node as SrokNode
from prototype.yixiang_analogy import Relation as YixiangRelation
from prototype.yixiang_role_transform import RoleTransform
from prototype.e09_authority_services import (
    E09AuthenticatedWorkload,
    E09AuthorityService,
    StaticE09LearnerBindingResolver,
)
from prototype.e09_evidence_access_service import (
    E09EvidenceAccessError,
    E09EvidenceAccessRuntime,
    E09EvidenceReadService,
    request_e09_evidence,
)
from prototype.e09_domain_registry import E09DomainBinding, StaticE09DomainRegistry
from prototype.e12a6_lifecycle_contract import CandidateState, SplitRole
from prototype.e12a6_zpcm_persistence import PersistentLifecycleLedger
from prototype.shared_evidence_protocol import SQLiteEvidenceStore
from prototype.zpcm_memory import ZPCMMemory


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

    def ingest(self, exchange=None):
        return persist_native_interop_exchange(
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
        )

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
        services = NativeLifecycleServices(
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
            lifecycle_services=services,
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
        services = NativeLifecycleServices(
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
                lifecycle_services=services,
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


if __name__ == "__main__":
    unittest.main()
