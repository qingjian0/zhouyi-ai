import hashlib
import json
import os
import pwd
import grp
import select
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from prototype.e09_authority_runtime import E09AuthorityRuntime, E09AuthorityRuntimeError
from prototype.e09_authority_ipc import E09AuthorityIPCClient
from prototype.e09_authority_services import E09AuthenticatedWorkload, StaticE09LearnerBindingResolver
from prototype.e09_domain_registry import E09DomainBinding, StaticE09DomainRegistry
from prototype.shared_evidence_protocol import digest_payload


class Authenticator:
    def __init__(self, identity):
        self.identity = identity
    def authenticate(self, credential):
        if credential != "observer-cert":
            raise ValueError("unknown credential")
        return self.identity


class Signer:
    def sign(self, issuer_id, message):
        return "unused-test-signature"


def send_request(path, request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(3)
        client.connect(str(path))
        client.sendall(json.dumps(request, separators=(",", ":")).encode() + b"\n")
        data = bytearray()
        while b"\n" not in data:
            data.extend(client.recv(65536))
        return json.loads(bytes(data).split(b"\n", 1)[0])


class E09AuthorityRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.db_dir = root / "private-db"
        self.socket_dir = root / "client-ipc"
        self.db_dir.mkdir()
        self.socket_dir.mkdir()
        os.chmod(self.db_dir, 0o700)
        os.chmod(self.socket_dir, 0o710)
        self.scope = "world/runtime"
        identity = E09AuthenticatedWorkload(
            workload_id="spiffe://runtime/observer",
            issuer_id="issuer:runtime-observer",
            roles=frozenset({"observer"}),
            scopes=frozenset({self.scope}),
            identity_provider="test-spiffe",
            authentication_method="mTLS",
            credential_fingerprint="a" * 64,
        )
        self.authenticator = Authenticator(identity)
        self.registry = StaticE09DomainRegistry({
            self.scope: E09DomainBinding("domain:runtime", "family:runtime",
                                         "registry:runtime", "v1"),
        })
        self.db_path = self.db_dir / "e09.sqlite"
        self.socket_path = self.socket_dir / "authority.sock"

    def tearDown(self):
        self.tmp.cleanup()

    def runtime(self, uid=None, learner_binding_resolver=None, authenticator=None, uid_to_credential=None,
                native_ipc=False, native_receipt_verifier=None, native_receipt_uids=frozenset(),
                health_probe_uids=frozenset()):
        uid = os.getuid() if uid is None else uid
        # Simulate a distinct service UID only for constructor policy validation.
        # The UDS tests still run as this process UID and do not claim OS isolation.
        with patch("prototype.e09_authority_runtime.os.geteuid", return_value=uid + 1):
            return E09AuthorityRuntime(
                database_path=self.db_path,
                socket_path=self.socket_path,
                authenticator=self.authenticator if authenticator is None else authenticator,
                signer=Signer(),
                domain_registry=self.registry,
                uid_to_credential={uid: "observer-cert"} if uid_to_credential is None else uid_to_credential,
                socket_gid=os.getgid(),
                learner_binding_resolver=learner_binding_resolver,
                native_ipc=native_ipc,
                native_receipt_verifier=native_receipt_verifier,
                native_receipt_uids=native_receipt_uids,
                health_probe_uids=health_probe_uids,
            )

    def test_same_uid_client_is_rejected_without_runtime_bypass(self):
        with self.assertRaisesRegex(
            E09AuthorityRuntimeError, "client UIDs must be distinct"
        ):
            E09AuthorityRuntime(
                database_path=self.db_path,
                socket_path=self.socket_path,
                authenticator=self.authenticator,
                signer=Signer(),
                domain_registry=self.registry,
                uid_to_credential={os.getuid(): "observer-cert"},
                socket_gid=os.getgid(),
            )

    def observation_request(self):
        return {
            "operation": "append_observation",
            "episode_id": "ipc-episode",
            "event_id": "ipc-observation-1",
            "idempotency_key": "ipc-observation-1",
            "payload": {
                "observation_id": "obs-1", "query_id": "query-1",
                "scope": self.scope, "split": "SUPPORT",
            },
        }

    def test_native_ipc_runtime_starts_versioned_authority_access_server(self):
        client = E09AuthorityIPCClient(self.socket_path)
        episode = "native-runtime-episode"
        event_id = f"{episode}:observation:1"
        payload = {
            "observation_id": "native-runtime-observation",
            "query_id": "native-runtime-query",
            "scope": self.scope,
            "split": "SUPPORT",
        }
        with self.runtime(native_ipc=True) as runtime:
            receipt = client.append_observation(
                episode_id=episode, event_id=event_id,
                idempotency_key=event_id, payload=payload,
            )
            replay = client.append_observation(
                episode_id=episode, event_id=event_id,
                idempotency_key=event_id, payload=payload,
            )
            self.assertEqual(receipt.event_id, event_id)
            self.assertFalse(receipt.replayed)
            self.assertTrue(replay.replayed)
            self.assertIsNotNone(runtime._reader)
            self.assertEqual(len(runtime._store.replay_episode(episode)), 1)

    def test_health_probe_uid_requires_native_mode_and_separate_service_identity(self):
        business_uid = os.getuid()
        health_uid = os.getuid() + 100000
        with self.assertRaisesRegex(ValueError, "health probe UIDs require native_ipc"):
            self.runtime(health_probe_uids={health_uid})
        with self.assertRaisesRegex(ValueError, "separate from business client UIDs"):
            self.runtime(native_ipc=True, health_probe_uids={business_uid})
        with self.assertRaisesRegex(E09AuthorityRuntimeError, "distinct from the Authority service UID"):
            self.runtime(
                native_ipc=True,
                health_probe_uids={business_uid + 1},
            )

    def test_native_receipt_configuration_requires_native_ipc(self):
        with self.assertRaisesRegex(ValueError, "require native_ipc=True"):
            self.runtime(native_receipt_uids={os.getuid()})

    def test_private_database_and_peer_authenticated_socket(self):
        with self.runtime() as runtime:
            db_info = self.db_path.stat()
            socket_info = self.socket_path.stat()
            self.assertEqual(stat.S_IMODE(self.db_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(db_info.st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(self.socket_dir.stat().st_mode), 0o710)
            self.assertEqual(stat.S_IMODE(socket_info.st_mode), 0o660)
            self.assertEqual(socket_info.st_gid, os.getgid())

            response = send_request(self.socket_path, self.observation_request())
            self.assertTrue(response["ok"])
            self.assertEqual(response["result"]["event_id"], "ipc-observation-1")

            # Caller-supplied identity/role claims are not part of the IPC schema.
            spoofed = {**self.observation_request(), "actor_role": "evaluator",
                       "credential": "evaluator-cert", "uid": 0}
            rejected = send_request(self.socket_path, spoofed)
            self.assertFalse(rejected["ok"])
            events = runtime._store.replay_episode("ipc-episode")
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["actor_role"], "observer")
            self.assertEqual(events[0]["payload"]["domain_id"], "domain:runtime")

    def test_uds_dispatches_authenticated_structure_and_revision_lineage(self):
        identities = {
            "observer-cert": E09AuthenticatedWorkload(
                workload_id="spiffe://runtime/observer", issuer_id="issuer:observer",
                roles=frozenset({"observer"}), scopes=frozenset({self.scope}),
                identity_provider="test-spiffe", authentication_method="mTLS",
                credential_fingerprint="1" * 64,
            ),
            "learner-cert": E09AuthenticatedWorkload(
                workload_id="spiffe://runtime/learner", issuer_id="issuer:learner",
                roles=frozenset({"learner"}), scopes=frozenset({self.scope}),
                identity_provider="test-spiffe", authentication_method="mTLS",
                credential_fingerprint="2" * 64,
            ),
            "evaluator-cert": E09AuthenticatedWorkload(
                workload_id="spiffe://runtime/evaluator", issuer_id="issuer:evaluator",
                roles=frozenset({"evaluator"}), scopes=frozenset({self.scope}),
                identity_provider="test-spiffe", authentication_method="mTLS",
                credential_fingerprint="3" * 64,
            ),
        }

        class MultiAuthenticator:
            def authenticate(self, credential):
                if credential not in identities:
                    raise ValueError("unknown credential")
                return identities[credential]

        runtime = self.runtime(
            uid=os.getuid(), authenticator=MultiAuthenticator(),
            uid_to_credential={os.getuid(): "learner-cert"},
        )
        with runtime:
            authority = runtime._authority
            episode = "ipc-structure-revision"
            observation_id = "obs-lineage"
            observation_event_id = f"{episode}:observation:{observation_id}"
            input_payload = {"query": observation_id}
            input_digest = digest_payload(input_payload)
            runtime._store.put_payload(input_digest, input_payload)
            authority.append_observation(
                "observer-cert", episode_id=episode, event_id=observation_event_id,
                idempotency_key=observation_event_id,
                payload={"observation_id": observation_id, "query_id": observation_id,
                         "scope": self.scope, "split": "SUPPORT",
                         "payload_ref": input_digest, "feature_schema_version": "test-input-v1"},
            )
            prediction_id = "prediction-lineage"
            commit_event_id = f"{episode}:prediction:{prediction_id}"
            semantic_digest = hashlib.sha256(prediction_id.encode()).hexdigest()
            commit_receipt = authority.append_prediction_commit(
                "learner-cert", episode_id=episode, event_id=commit_event_id,
                idempotency_key=commit_event_id, causation_refs=[observation_event_id],
                payload={"prediction_id": prediction_id, "observation_id": observation_id,
                         "model_version": "model-v1", "learner_track": "track-a",
                         "decision_status": "PREDICT", "query_id": observation_id,
                         "scope": self.scope, "split": "SUPPORT",
                         "input_digest": input_digest,
                          "interop_commit_digest": semantic_digest},
            )
            reveal_event_id = f"{episode}:reveal:{prediction_id}"
            authority.append_evidence_reveal(
                "evaluator-cert", episode_id=episode, event_id=reveal_event_id,
                idempotency_key=reveal_event_id, causation_refs=[commit_event_id],
                payload={"prediction_id": prediction_id, "learner_track": "track-a",
                         "target_or_feedback": "yes", "query_id": observation_id,
                         "scope": self.scope, "split": "SUPPORT",
                         "commit_digest": semantic_digest,
                         "event_digest": commit_receipt.payload_digest},
            )

            def request(operation, event_id, payload, causation_refs=None):
                body = {
                    "operation": operation, "episode_id": episode, "event_id": event_id,
                    "idempotency_key": event_id, "payload": payload,
                }
                if causation_refs is not None:
                    body["causation_refs"] = causation_refs
                response = send_request(self.socket_path, body)
                self.assertTrue(response["ok"], response)
                self.assertEqual(response["result"]["event_id"], event_id)

            initial_id = f"{episode}:structure:v1"
            initial_payload = {
                "structure_id": "rules", "version_id": "v1", "kind": "rule_set",
                "definition": {}, "parent_version_ids": [], "support_evidence_ids": [],
                "learner_track": "track-a", "scope": self.scope,
            }
            request("append_structure_version", initial_id, initial_payload, [])

            next_id = f"{episode}:structure:v2"
            next_payload = {
                **initial_payload, "version_id": "v2",
                "parent_version_ids": ["v1"], "support_evidence_ids": [reveal_event_id],
            }
            request("append_structure_version", next_id, next_payload, [initial_id, reveal_event_id])

            revision_id = f"{episode}:revision:r1"
            request("append_revision", revision_id, {
                "revision_id": "r1", "operation": "INCREMENTAL_INDEX",
                "trigger_evidence_ids": [reveal_event_id], "before_version_ids": ["v1"],
                "after_version_ids": ["v2"], "learner_track": "track-a",
                "training_example_count": 1, "candidate_evaluations": 8,
                "scope": self.scope,
            }, [reveal_event_id, initial_id, next_id])
            events = runtime._store.replay_episode(episode)
            self.assertEqual(events[-1]["event_type"], "revision")
            self.assertEqual(events[-1]["payload"]["domain_id"], "domain:runtime")

    def test_uds_observation_uses_server_resolved_learner_assignment(self):
        resolver = StaticE09LearnerBindingResolver({
            ("ipc-episode", self.scope, "learner-track-a"): "spiffe://runtime/learner-a",
        })
        request = self.observation_request()
        request["payload"]["learner_track"] = "learner-track-a"
        with self.runtime(learner_binding_resolver=resolver) as runtime:
            response = send_request(self.socket_path, request)
            self.assertTrue(response["ok"])
            event = runtime._store.replay_episode("ipc-episode")[0]
            self.assertEqual(event["payload"]["learner_track"], "learner-track-a")
            self.assertEqual(
                event["payload"]["learner_workload_id"], "spiffe://runtime/learner-a"
            )
            self.assertEqual(event["payload_schema"], "observation@5")

    def test_uds_observation_input_upload_uses_server_side_track_binding(self):
        resolver = StaticE09LearnerBindingResolver({
            ("ipc-episode", self.scope, "learner-track-a"): "spiffe://runtime/learner-a",
        })
        request = {
            "operation": "put_observation_input",
            "episode_id": "ipc-episode",
            "scope": self.scope,
            "learner_track": "learner-track-a",
            "feature_schema_version": "e09-features-v1",
            "payload": {"features": [1, 2, 3]},
        }
        with self.runtime(learner_binding_resolver=resolver) as runtime:
            response = send_request(self.socket_path, request)
            self.assertTrue(response["ok"])
            payload_ref = response["result"]["payload_ref"]
            self.assertEqual(
                runtime._store.get_payload(payload_ref), {"features": [1, 2, 3]}
            )
            forged = {**request, "learner_workload_id": "spiffe://attacker/learner"}
            rejected = send_request(self.socket_path, forged)
            self.assertFalse(rejected["ok"])

    def test_uds_observation_rejects_unassigned_learner_track(self):
        resolver = StaticE09LearnerBindingResolver({})
        request = self.observation_request()
        request["payload"]["learner_track"] = "not-assigned"
        with self.runtime(learner_binding_resolver=resolver) as runtime:
            response = send_request(self.socket_path, request)
            self.assertFalse(response["ok"])
            self.assertEqual(runtime._store.replay_episode("ipc-episode"), [])

    def test_unallowlisted_peer_uid_is_rejected(self):
        with self.runtime(uid=os.getuid() + 100000) as runtime:
            response = send_request(self.socket_path, self.observation_request())
            self.assertFalse(response["ok"])
            self.assertEqual(runtime._store.replay_episode("ipc-episode"), [])

    def test_native_authority_runtime_is_owned_by_a_distinct_os_service_process(self):
        sudo = shutil.which("sudo")
        if sudo is None or not hasattr(socket, "SO_PEERCRED"):
            self.skipTest("sudo and Linux SO_PEERCRED are required for service-owner isolation")
        if not Path("/proc").is_dir():
            self.skipTest("Linux procfs is required for the service-process integration test")
        try:
            service_user = pwd.getpwnam("daemon")
            client_user = pwd.getpwnam("nobody")
            socket_group = grp.getgrnam("nogroup")
        except KeyError:
            self.skipTest("daemon, nobody and nogroup test identities are required")
        if service_user.pw_uid == client_user.pw_uid:
            self.skipTest("Authority service and observer client UIDs must be distinct")
        if os.geteuid() == service_user.pw_uid:
            self.skipTest("test controller must not run as the Authority service UID")

        temp = tempfile.TemporaryDirectory(prefix="e09-native-service-owner-")
        root = Path(temp.name)
        staging_root = root / "runtime-code"
        staging_root.mkdir()
        shutil.copytree(
            Path.cwd() / "prototype",
            staging_root / "prototype",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        for staged_path in staging_root.rglob("*"):
            os.chmod(staged_path, 0o755 if staged_path.is_dir() else 0o644)
        os.chmod(staging_root, 0o755)

        def cleanup_temp():
            subprocess.run(
                [sudo, "-n", "rm", "-rf", str(root)],
                capture_output=True, text=True, timeout=10,
            )
            temp.cleanup()

        self.addCleanup(cleanup_temp)
        # Use an independently readable staging copy: hosted runner workspaces
        # may intentionally be private to the checkout owner. Do not relax those
        # workspace permissions just to launch the service under another UID.
        # The database and socket directories below retain their own strict modes.
        os.chmod(root, 0o711)
        database_dir = root / "private-db"
        socket_dir = root / "client-ipc"
        database_path = database_dir / "e09.sqlite"
        socket_path = socket_dir / "authority.sock"
        setup = subprocess.run(
            [
                sudo, "-n", "install", "-d",
                "-o", str(service_user.pw_uid), "-g", str(socket_group.gr_gid),
                "-m", "0700", str(database_dir),
            ],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(setup.returncode, 0, setup.stderr)
        setup = subprocess.run(
            [
                sudo, "-n", "install", "-d",
                "-o", str(service_user.pw_uid), "-g", str(socket_group.gr_gid),
                "-m", "2710", str(socket_dir),
            ],
            capture_output=True, text=True, timeout=5,
        )
        self.assertEqual(setup.returncode, 0, setup.stderr)

        scope = "world/native-service-owner"
        service_script = r'''
import hashlib
import os
import sys
import traceback
repo_root, database_path, socket_path, observer_uid, socket_gid, scope = sys.argv[1:]
sys.path.insert(0, repo_root)
from prototype.e09_authority_runtime import E09AuthorityRuntime
from prototype.e09_authority_services import E09AuthenticatedWorkload
from prototype.e09_domain_registry import E09DomainBinding, StaticE09DomainRegistry

identity = E09AuthenticatedWorkload(
    workload_id="spiffe://integration/observer",
    issuer_id="issuer:integration-observer",
    roles=frozenset({"observer"}),
    scopes=frozenset({scope}),
    identity_provider="integration-test",
    authentication_method="test-credential",
    credential_fingerprint=hashlib.sha256(b"observer").hexdigest(),
)
class Authenticator:
    def authenticate(self, credential):
        if credential != "observer-test-cert":
            raise ValueError("unknown test credential")
        return identity
class Signer:
    def sign(self, issuer_id, message):
        return "integration-test-signature"

runtime = E09AuthorityRuntime(
    database_path=database_path,
    socket_path=socket_path,
    authenticator=Authenticator(),
    signer=Signer(),
    domain_registry=StaticE09DomainRegistry({
        scope: E09DomainBinding("domain:integration", "family:integration",
                                "registry:integration", "v1"),
    }),
    uid_to_credential={int(observer_uid): "observer-test-cert"},
    socket_gid=int(socket_gid),
    socket_parent_mode=0o2710,
    native_ipc=True,
)
try:
    runtime.start()
    print("READY " + str(os.geteuid()), flush=True)
    sys.stdin.readline()
    runtime.close()
    print("STOPPED", flush=True)
except BaseException:
    traceback.print_exc()
    raise
'''
        client_script = r'''
import json
import sys
repo_root, socket_path, scope, episode, event_id = sys.argv[1:]
sys.path.insert(0, repo_root)
from prototype.e09_authority_ipc import E09AuthorityIPCClient
client = E09AuthorityIPCClient(socket_path, timeout=5)
receipt = client.append_observation(
    episode_id=episode,
    event_id=event_id,
    idempotency_key=event_id,
    payload={
        "observation_id": "observation:service-owner",
        "query_id": "query:service-owner",
        "scope": scope,
        "split": "SUPPORT",
    },
)
print(json.dumps({
    "episode_id": receipt.episode_id,
    "event_id": receipt.event_id,
    "sequence_no": receipt.sequence_no,
    "payload_digest": receipt.payload_digest,
    "replayed": receipt.replayed,
}, separators=(",", ":")))
'''
        database_probe = "import sys; open(sys.argv[1], 'rb').read(1)"
        def start_service():
            process = subprocess.Popen(
                [
                    sudo, "-n", "-u", service_user.pw_name, "--",
                    sys.executable, "-c", service_script,
                    str(staging_root), str(database_path), str(socket_path),
                    str(client_user.pw_uid), str(socket_group.gr_gid), scope,
                ],
                cwd=str(staging_root), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True,
            )
            ready, _, _ = select.select([process.stdout], [], [], 15)
            if not ready:
                process.kill()
                out, err = process.communicate()
                self.fail(f"Authority service process did not become ready; stdout={out!r}; stderr={err!r}")
            line = process.stdout.readline().strip()
            if line != f"READY {service_user.pw_uid}":
                if process.poll() is None:
                    process.kill()
                out, err = process.communicate()
                self.fail(
                    "Authority service must run as its own UID; "
                    f"got line={line!r}, stdout={out!r}, stderr={err!r}"
                )
            return process

        def stop_service(process):
            out, err = process.communicate(input="\n", timeout=15)
            self.assertEqual(process.returncode, 0, err)
            self.assertIn("STOPPED", out)
            return out, err

        def run_client():
            result = subprocess.run(
                [
                    sudo, "-n", "-u", client_user.pw_name, "--",
                    sys.executable, "-c", client_script,
                    str(staging_root), str(socket_path), scope, "episode:service-owner",
                    "episode:service-owner:observation:1",
                ],
                cwd=str(staging_root), capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        process = None
        try:
            process = start_service()
            first = run_client()
            self.assertEqual(first["event_id"], "episode:service-owner:observation:1")
            self.assertEqual(first["sequence_no"], 1)
            self.assertFalse(first["replayed"])

            # The service owns a private 0700 directory and 0600 DB. Even a
            # valid IPC client cannot bypass that boundary with a direct open.
            probe = subprocess.run(
                [
                    sudo, "-n", "-u", client_user.pw_name, "--",
                    sys.executable, "-c", database_probe, str(database_path),
                ],
                capture_output=True, text=True, timeout=5,
            )
            self.assertNotEqual(probe.returncode, 0)
            self.assertIn("PermissionError", probe.stderr)

            socket_meta = subprocess.run(
                [sudo, "-n", "stat", "-c", "%u %g %a", str(socket_path)],
                capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(socket_meta.returncode, 0, socket_meta.stderr)
            owner_uid, owner_gid, mode = map(int, socket_meta.stdout.split())
            self.assertEqual(owner_uid, service_user.pw_uid)
            self.assertEqual(owner_gid, socket_group.gr_gid)
            self.assertEqual(mode, 660)

            stop_service(process)
            process = None
            gone = subprocess.run(
                [sudo, "-n", "test", "!", "-S", str(socket_path)],
                capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(gone.returncode, 0, "Authority shutdown must remove its socket")

            # Restart the actual service owner against the same private DB.
            # The stable event identity must replay instead of appending twice.
            process = start_service()
            replay = run_client()
            self.assertEqual(replay["sequence_no"], 1)
            self.assertEqual(replay["payload_digest"], first["payload_digest"])
            self.assertTrue(replay["replayed"])
            stop_service(process)
            process = None
        finally:
            if process is not None and process.poll() is None:
                try:
                    process.communicate(input="\n", timeout=10)
                except Exception:
                    process.kill()
                    process.wait(timeout=5)
 
    def test_client_cannot_share_database_owner_uid_in_production_mode(self):
        with self.assertRaisesRegex(E09AuthorityRuntimeError, "client UIDs must be distinct"):
            E09AuthorityRuntime(
                database_path=self.db_path, socket_path=self.socket_path,
                authenticator=self.authenticator, signer=Signer(),
                domain_registry=self.registry,
                uid_to_credential={os.getuid(): "observer-cert"},
                socket_gid=os.getgid(),
            )

    def test_database_directory_with_group_or_world_access_is_rejected(self):
        os.chmod(self.db_dir, 0o755)
        with self.assertRaisesRegex(E09AuthorityRuntimeError, "mode 0700"):
            self.runtime().start()


if __name__ == "__main__":
    unittest.main()
