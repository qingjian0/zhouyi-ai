import hashlib
import json
import os
import pwd
from contextlib import ExitStack
import shutil
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

from prototype.e09_authority_ipc import (
    E09AuthorityAccessServer,
    E09AuthorityIPCClient,
    E09AuthorityIPCError,
    PROTOCOL_VERSION,
)
from prototype.e09_authority_services import (
    E09AuthenticatedWorkload,
    E09AuthorityService,
    StaticE09LearnerBindingResolver,
)
from prototype.e09_domain_registry import E09DomainBinding, StaticE09DomainRegistry
from prototype.e09_evidence_access_service import E09EvidenceReadService
from prototype.e12a6_lifecycle_contract import SplitRole
from prototype.shared_evidence_protocol import SQLiteEvidenceStore


class _Authenticator:
    def __init__(self, identities):
        self.identities = identities

    def authenticate(self, credential):
        if credential not in self.identities:
            raise ValueError("unknown test credential")
        return self.identities[credential]


class _Signer:
    def sign(self, issuer_id, message):
        return "unused-test-signature"


def _identity(name, role, scope):
    return E09AuthenticatedWorkload(
        workload_id=f"spiffe://ipc-test/{name}",
        issuer_id=f"issuer:{name}",
        roles=frozenset({role}),
        scopes=frozenset({scope}),
        identity_provider="test-ipc",
        authentication_method="test-credential",
        credential_fingerprint=hashlib.sha256(name.encode()).hexdigest(),
    )


class E09AuthorityIPCTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        os.chmod(self.root, 0o700)
        self.database = self.root / "e09.sqlite3"
        self.socket_path = self.root / "authority.sock"
        self.scope = "world/e09-ipc"
        self.episode = "episode:e09-ipc"
        self.track = "learner-main"
        self.store = SQLiteEvidenceStore(self.database)
        self.registry = StaticE09DomainRegistry({
            self.scope: E09DomainBinding(
                "domain:e09-ipc", "family:e09-ipc", "registry:e09-ipc", "v1",
            ),
        })
        self.resolver = StaticE09LearnerBindingResolver({
            (self.episode, self.scope, self.track): "spiffe://ipc-test/learner",
        })
        self.authenticator = _Authenticator({
            "observer": _identity("observer", "observer", self.scope),
            "learner": _identity("learner", "learner", self.scope),
            "selector": _identity("selector", "selector", self.scope),
            "evaluator": _identity("evaluator", "evaluator", self.scope),
            "tool_executor": _identity("tool_executor", "tool_executor", self.scope),
        })
        self.authority = E09AuthorityService(
            self.store,
            authenticator=self.authenticator,
            signer=_Signer(),
            domain_registry=self.registry,
            learner_binding_resolver=self.resolver,
        )
        self.reader = E09EvidenceReadService(
            self.store,
            authenticator=self.authenticator,
            domain_registry=self.registry,
            learner_binding_resolver=self.resolver,
        )
        self.client = E09AuthorityIPCClient(self.socket_path)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def server(self, credential, *, health_probe_uids=frozenset()):
        health_uids = frozenset(health_probe_uids)
        return E09AuthorityAccessServer(
            self.authority,
            self.reader,
            self.socket_path,
            allowed_uids=frozenset({os.getuid()} | set(health_uids)),
            credential_by_uid={os.getuid(): credential},
            health_probe_uids=health_uids,
        )

    def create_prediction(self, prediction_id, split):
        observation_id = f"obs:{prediction_id}"
        observation_event_id = f"{self.episode}:observation:{prediction_id}"
        input_payload = {"features": ["actor", "state"], "query": prediction_id}
        with self.server("observer"):
            vault = self.client.put_observation_input(
                    episode_id=self.episode,
                    scope=self.scope,
                    learner_track=self.track,
                    feature_schema_version="cpg-ei-native-input-v1",
                    payload=input_payload,
                )
            observation = self.client.append_observation(
                episode_id=self.episode,
                event_id=observation_event_id,
                idempotency_key=observation_event_id,
                payload={
                    "observation_id": observation_id,
                    "query_id": prediction_id,
                    "scope": self.scope,
                    "split": split,
                    "learner_track": self.track,
                    **vault,
                },
            )
        prediction_event_id = f"{self.episode}:prediction:{prediction_id}"
        commit_digest = hashlib.sha256(prediction_id.encode("utf-8")).hexdigest()
        with self.server("learner"):
            commit = self.client.append_prediction_commit(
                episode_id=self.episode,
                event_id=prediction_event_id,
                idempotency_key=prediction_event_id,
                causation_refs=[observation_event_id],
                payload={
                    "prediction_id": prediction_id,
                    "observation_id": observation_id,
                    "model_version": "native-model-v1",
                    "learner_track": self.track,
                    "decision_status": "PREDICT",
                    "query_id": prediction_id,
                    "scope": self.scope,
                    "split": split,
                    "input_digest": vault["payload_ref"],
                    "interop_commit_digest": commit_digest,
                },
            )
        reveal_event_id = f"{self.episode}:reveal:{prediction_id}"
        with self.server("evaluator"):
            reveal = self.client.append_evidence_reveal(
                episode_id=self.episode,
                event_id=reveal_event_id,
                idempotency_key=reveal_event_id,
                causation_refs=[prediction_event_id],
                payload={
                    "prediction_id": prediction_id,
                    "learner_track": self.track,
                    "target_or_feedback": {"adjudicated": "supports"},
                    "query_id": prediction_id,
                    "scope": self.scope,
                    "split": split,
                    "commit_digest": commit_digest,
                    "event_digest": commit.payload_digest,
                },
            )
        self.assertEqual(observation.event_id, observation_event_id)
        self.assertEqual(commit.event_id, prediction_event_id)
        self.assertEqual(reveal.event_id, reveal_event_id)
        return reveal_event_id

    def test_peer_uid_selects_role_and_split_policy_is_enforced(self):
        support_ref = self.create_prediction("support-1", "SUPPORT")
        locked_ref = self.create_prediction("locked-1", "LOCKED_TEST")

        with self.server("learner"):
            support = self.client.resolve_reveal(
                episode_id=self.episode, evidence_ref=support_ref,
                scope=self.scope, learner_track=self.track,
            )
            self.assertIs(support.split_role, SplitRole.TRAIN)
            with self.assertRaises(E09AuthorityIPCError):
                self.client.resolve_reveal(
                    episode_id=self.episode, evidence_ref=locked_ref,
                    scope=self.scope, learner_track=self.track,
                )
            with self.assertRaises(E09AuthorityIPCError):
                self.client.append_evidence_reveal(
                    episode_id=self.episode,
                    event_id=f"{self.episode}:forged-reveal",
                    idempotency_key=f"{self.episode}:forged-reveal",
                    causation_refs=["not-a-commit"],
                    payload={
                        "prediction_id": "locked-1",
                        "learner_track": self.track,
                        "target_or_feedback": {"adjudicated": "supports"},
                        "query_id": "locked-1",
                        "scope": self.scope,
                        "split": "LOCKED_TEST",
                        "commit_digest": "0" * 64,
                        "event_digest": "0" * 64,
                    },
                )

        with self.server("selector"):
            with self.assertRaises(E09AuthorityIPCError):
                self.client.resolve_reveal(
                    episode_id=self.episode, evidence_ref=locked_ref,
                    scope=self.scope, learner_track=self.track,
                )

        with self.server("evaluator"):
            locked = self.client.resolve_reveal(
                episode_id=self.episode, evidence_ref=locked_ref,
                scope=self.scope, learner_track=self.track,
            )
            self.assertIs(locked.split_role, SplitRole.LOCKED_TEST)

    def test_observer_learner_evaluator_roles_are_bound_to_distinct_process_uids(self):
        sudo = shutil.which("sudo")
        if sudo is None or not hasattr(socket, "SO_PEERCRED"):
            self.skipTest("Linux SO_PEERCRED and sudo are required for cross-UID IPC")
        try:
            observer_user = pwd.getpwnam("nobody")
            learner_user = pwd.getpwnam("daemon")
        except KeyError:
            self.skipTest("distinct unprivileged test users are unavailable")
        evaluator_uid = os.getuid()
        if len({observer_user.pw_uid, learner_user.pw_uid, evaluator_uid}) != 3:
            self.skipTest("observer, learner and evaluator UIDs must be distinct")

        def role_server(username, credential, socket_path, user_gid):
            socket_dir = socket_path.parent
            socket_dir.mkdir(mode=0o700)
            os.chmod(socket_dir, 0o710)
            changed = subprocess.run(
                [sudo, "-n", "chgrp", str(user_gid), str(socket_dir)],
                capture_output=True, text=True, timeout=5,
            )
            mode = subprocess.run(
                [sudo, "-n", "chmod", "2710", str(socket_dir)],
                capture_output=True, text=True, timeout=5,
            )
            if changed.returncode != 0 or mode.returncode != 0:
                self.skipTest("runner cannot configure setgid role-specific IPC socket groups")
            return E09AuthorityAccessServer(
                self.authority, self.reader, socket_path,
                allowed_uids={pwd.getpwnam(username).pw_uid},
                credential_by_uid={pwd.getpwnam(username).pw_uid: credential},
                parent_mode=0o2710, socket_mode=0o660, socket_gid=user_gid,
            )

        observer_socket = self.root / "observer" / "authority.sock"
        learner_socket = self.root / "learner" / "authority.sock"
        evaluator_socket = self.root / "evaluator" / "authority.sock"
        os.chmod(self.root, 0o711)
        client_root = self.root / "public-client-code"
        shutil.copytree(Path.cwd() / "prototype", client_root / "prototype")
        for directory, subdirs, filenames in os.walk(client_root):
            os.chmod(directory, 0o755)
            for filename in filenames:
                os.chmod(Path(directory) / filename, 0o644)
        observer_server = role_server(
            observer_user.pw_name, "observer", observer_socket, observer_user.pw_gid,
        )
        learner_server = role_server(
            learner_user.pw_name, "learner", learner_socket, learner_user.pw_gid,
        )
        evaluator_dir = evaluator_socket.parent
        evaluator_dir.mkdir(mode=0o700)
        evaluator_server = E09AuthorityAccessServer(
            self.authority, self.reader, evaluator_socket,
            allowed_uids={evaluator_uid},
            credential_by_uid={evaluator_uid: "evaluator"},
        )

        script = r"""
import json, sys
sys.path.insert(0, sys.argv[4])
from prototype.e09_authority_ipc import E09AuthorityIPCClient, E09AuthorityIPCError
client = E09AuthorityIPCClient(sys.argv[1])
mode = sys.argv[2]
request = json.loads(sys.argv[3])
try:
    if mode == "observer":
        vault = client.put_observation_input(
            episode_id=request["episode_id"], scope=request["scope"],
            learner_track=request["learner_track"],
            feature_schema_version=request["feature_schema_version"],
            payload=request["input_payload"],
        )
        event = client.append_observation(
            episode_id=request["episode_id"], event_id=request["event_id"],
            idempotency_key=request["event_id"],
            payload={**request["observation_payload"], **vault},
        )
        result = {"event_id": event.event_id, "payload_ref": vault["payload_ref"]}
    elif mode == "learner":
        event = client.append_prediction_commit(
            episode_id=request["episode_id"], event_id=request["event_id"],
            idempotency_key=request["event_id"],
            causation_refs=request["causation_refs"], payload=request["payload"],
        )
        result = {"event_id": event.event_id, "payload_digest": event.payload_digest}
    elif mode == "reveal":
        event = client.append_evidence_reveal(
            episode_id=request["episode_id"], event_id=request["event_id"],
            idempotency_key=request["event_id"],
            causation_refs=request["causation_refs"], payload=request["payload"],
        )
        result = {"event_id": event.event_id}
    else:
        raise ValueError("unknown test mode")
except E09AuthorityIPCError:
    result = {"denied": True}
print(json.dumps(result, separators=(",", ":")))
"""
        def run_as(username, socket_path, mode, request):
            result = subprocess.run(
                [
                    sudo, "-n", "-u", username, "--", sys.executable, "-c", script,
                    str(socket_path), mode, json.dumps(request, separators=(",", ":")),
                    str(client_root),
                ],
                cwd=str(client_root), capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        observation_id = "obs:cross-uid"
        observation_event_id = f"{self.episode}:observation:cross-uid"
        prediction_id = "prediction:cross-uid"
        prediction_event_id = f"{self.episode}:prediction:{prediction_id}"
        reveal_event_id = f"{self.episode}:reveal:{prediction_id}"
        commit_digest = hashlib.sha256(prediction_id.encode("utf-8")).hexdigest()
        with observer_server:
            observed = run_as(observer_user.pw_name, observer_socket, "observer", {
                "episode_id": self.episode, "scope": self.scope,
                "learner_track": self.track,
                "feature_schema_version": "cpg-ei-native-input-v1",
                "input_payload": {"query": prediction_id, "features": ["actor", "state"]},
                "event_id": observation_event_id,
                "observation_payload": {
                    "observation_id": observation_id, "query_id": prediction_id,
                    "scope": self.scope, "split": "SUPPORT",
                    "learner_track": self.track,
                },
            })
        self.assertEqual(observed["event_id"], observation_event_id)

        commit_payload = {
            "prediction_id": prediction_id, "observation_id": observation_id,
            "model_version": "native-model-v1", "learner_track": self.track,
            "decision_status": "PREDICT", "query_id": prediction_id,
            "scope": self.scope, "split": "SUPPORT",
            "input_digest": observed["payload_ref"],
            "interop_commit_digest": commit_digest,
        }
        with learner_server:
            committed = run_as(learner_user.pw_name, learner_socket, "learner", {
                "episode_id": self.episode, "event_id": prediction_event_id,
                "causation_refs": [observation_event_id], "payload": commit_payload,
            })
            denied = run_as(learner_user.pw_name, learner_socket, "reveal", {
                "episode_id": self.episode, "event_id": reveal_event_id,
                "causation_refs": [prediction_event_id],
                "payload": {
                    "prediction_id": prediction_id, "learner_track": self.track,
                    "target_or_feedback": {"adjudicated": "supports"},
                    "query_id": prediction_id, "scope": self.scope,
                    "split": "SUPPORT", "commit_digest": commit_digest,
                    "event_digest": committed["payload_digest"],
                },
            })
        self.assertEqual(committed["event_id"], prediction_event_id)
        self.assertEqual(denied, {"denied": True})

        with evaluator_server:
            evaluator_client = E09AuthorityIPCClient(evaluator_socket)
            reveal = evaluator_client.append_evidence_reveal(
                episode_id=self.episode, event_id=reveal_event_id,
                idempotency_key=reveal_event_id,
                causation_refs=[prediction_event_id],
                payload={
                    "prediction_id": prediction_id, "learner_track": self.track,
                    "target_or_feedback": {"adjudicated": "supports"},
                    "query_id": prediction_id, "scope": self.scope,
                    "split": "SUPPORT", "commit_digest": commit_digest,
                    "event_digest": committed["payload_digest"],
                },
            )
        self.assertEqual(reveal.event_id, reveal_event_id)

    def test_request_cannot_self_assert_role_or_peer_uid(self):
        with self.server("learner"):
            request = {
                "protocol_version": PROTOCOL_VERSION,
                "operation": "resolve_reveal",
                "episode_id": self.episode,
                "evidence_ref": "not-used",
                "scope": self.scope,
                "learner_track": self.track,
                "role": "evaluator",
                "uid": 0,
            }
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(3)
                client.connect(str(self.socket_path))
                client.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
                response = bytearray()
                while b"\n" not in response:
                    response.extend(client.recv(4096))
            envelope = json.loads(bytes(response).split(b"\n", 1)[0])
            self.assertIs(envelope.get("ok"), False)


    def test_tool_executor_reads_only_the_exact_plan_after_committed_input_binding(self):
        plan = {
            "schema": "cpg-ei-execution-plan@1",
            "plan_id": "plan:read-only-lookup-1",
            "tool_id": "world.lookup",
            "arguments": {"query": "observable-property"},
            "expected_output_schema": {"type": "object"},
            "budget": {"max_output_bytes": 4096, "timeout_ms": 1500, "max_calls": 1},
        }
        observation_id = "obs:sealed-plan"
        observation_event_id = f"{self.episode}:observation:sealed-plan"
        prediction_id = "prediction:sealed-plan"
        prediction_event_id = f"{self.episode}:prediction:{prediction_id}"
        input_payload = {
            "query": "sealed-plan",
            "private_model_context": {"graph_nodes": ["hidden-internal-context"]},
            "execution_plan": plan,
        }

        with self.server("observer"):
            vault = self.client.put_observation_input(
                episode_id=self.episode,
                scope=self.scope,
                learner_track=self.track,
                feature_schema_version="cpg-ei-native-input-v1",
                payload=input_payload,
            )
            observed = self.client.append_observation(
                episode_id=self.episode,
                event_id=observation_event_id,
                idempotency_key=observation_event_id,
                payload={
                    "observation_id": observation_id,
                    "query_id": prediction_id,
                    "scope": self.scope,
                    "split": "SUPPORT",
                    "learner_track": self.track,
                    **vault,
                },
            )

        request = {
            "episode_id": self.episode,
            "observation_event_id": observation_event_id,
            "prediction_event_id": prediction_event_id,
            "scope": self.scope,
            "learner_track": self.track,
        }
        with self.server("tool_executor"):
            with self.assertRaises(E09AuthorityIPCError):
                self.client.read_committed_execution_plan(**request)

        bad_payload = {
            "prediction_id": prediction_id,
            "observation_id": observation_id,
            "model_version": "native-model-v1",
            "learner_track": self.track,
            "decision_status": "PREDICT",
            "query_id": prediction_id,
            "scope": self.scope,
            "split": "SUPPORT",
            "input_digest": hashlib.sha256(b"substituted-plan").hexdigest(),
            "interop_commit_digest": hashlib.sha256(b"sealed-plan-commit").hexdigest(),
        }
        with self.server("learner"):
            with self.assertRaises(E09AuthorityIPCError):
                self.client.append_prediction_commit(
                    episode_id=self.episode,
                    event_id=prediction_event_id,
                    idempotency_key=prediction_event_id,
                    causation_refs=[observation_event_id],
                    payload=bad_payload,
                )

            committed = self.client.append_prediction_commit(
                episode_id=self.episode,
                event_id=prediction_event_id,
                idempotency_key=prediction_event_id,
                causation_refs=[observation_event_id],
                payload={**bad_payload, "input_digest": vault["payload_ref"]},
            )
        self.assertEqual(committed.event_id, prediction_event_id)

        with self.server("tool_executor"):
            result = self.client.read_committed_execution_plan(**request)
        self.assertEqual(
            set(result),
            {"plan", "plan_digest", "input_digest", "prediction_event_id"},
        )
        self.assertEqual(result["plan"], plan)
        self.assertEqual(result["plan_digest"], hashlib.sha256(
            json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest())
        self.assertEqual(result["input_digest"], vault["payload_ref"])
        self.assertEqual(result["prediction_event_id"], prediction_event_id)
        self.assertNotIn("private_model_context", result)
        self.assertNotIn("target_or_feedback", result)

        with self.server("learner"):
            with self.assertRaises(E09AuthorityIPCError):
                self.client.read_committed_execution_plan(**request)

        wrong_request = {**request, "observation_event_id": "episode:e09-ipc:observation:other"}
        with self.server("tool_executor"):
            with self.assertRaises(E09AuthorityIPCError):
                self.client.read_committed_execution_plan(**wrong_request)

    def test_health_probe_is_authenticated_separate_from_business_credentials(self):
        health_uid = os.getuid()
        observer_uid = os.getuid() + 100000
        server = E09AuthorityAccessServer(
            self.authority,
            self.reader,
            self.socket_path,
            allowed_uids={health_uid, observer_uid},
            credential_by_uid={observer_uid: "observer"},
            health_probe_uids={health_uid},
        )
        with server:
            self.assertTrue(self.client.health())
            with self.assertRaises(E09AuthorityIPCError):
                self.client.append_observation(
                    episode_id=self.episode,
                    event_id="health-probe-must-not-write",
                    idempotency_key="health-probe-must-not-write",
                    payload={
                        "observation_id": "health-probe-must-not-write",
                        "query_id": "health-probe-must-not-write",
                        "scope": self.scope,
                        "split": "SUPPORT",
                    },
                )
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "operation": "health",
        }
        with self.assertRaisesRegex(E09AuthorityIPCError, "not authorized for readiness"):
            server._dispatch(SimpleNamespace(uid=observer_uid), request)
        self.assertEqual(
            self.store._db.execute(
                "SELECT COUNT(*) FROM events WHERE episode_id=?", (self.episode,)
            ).fetchone()[0],
            0,
        )

    def test_native_receipt_projection_is_restricted_to_writer_uid(self):
        class _Verifier:
            def issue_native_prediction_receipt(self, **request):
                return {"audience": "e12a6-native-prediction-writer", "candidate_id": request["candidate_id"]}

        learner_uid = os.getuid() + 100000
        writer_uid = os.getuid()
        server = E09AuthorityAccessServer(
            self.authority,
            self.reader,
            self.socket_path,
            allowed_uids={learner_uid, writer_uid},
            credential_by_uid={learner_uid: "learner"},
            native_receipt_verifier=_Verifier(),
            native_receipt_uids={writer_uid},
        )
        request = {
            "protocol_version": PROTOCOL_VERSION,
            "operation": "issue_native_prediction_receipt",
            "episode_id": self.episode,
            "prediction_event_id": f"{self.episode}:prediction:native-1",
            "candidate_id": "cpg-ei-native-prediction:abc",
            "candidate_version": 1,
            "candidate_canonical_expression": "{}",
            "scope": self.scope,
            "learner_track": self.track,
        }
        with self.assertRaisesRegex(E09AuthorityIPCError, "not authorized"):
            server._dispatch(SimpleNamespace(uid=learner_uid), request)
        result = server._dispatch(SimpleNamespace(uid=writer_uid), request)
        self.assertEqual(
            result["receipt"]["audience"], "e12a6-native-prediction-writer",
        )
        with server:
            client_result = self.client.issue_native_prediction_receipt(
                episode_id=self.episode,
                prediction_event_id=request["prediction_event_id"],
                candidate_id=request["candidate_id"],
                candidate_version=request["candidate_version"],
                candidate_canonical_expression=request["candidate_canonical_expression"],
                scope=request["scope"],
                learner_track=request["learner_track"],
            )
        self.assertEqual(
            client_result["candidate_id"], request["candidate_id"],
        )


if __name__ == "__main__":
    unittest.main()
