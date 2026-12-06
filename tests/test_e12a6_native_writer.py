import base64
import hashlib
import json
import os
import pwd
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from prototype.e09_ed25519_keyring import E09Ed25519IssuerKeyring
from prototype.e09_native_prediction_receipt import (
    NATIVE_RECEIPT_SCHEMA,
    native_prediction_receipt_signing_bytes,
)
from prototype.e12a6_lifecycle_contract import Candidate, CandidateState, Evidence, SplitRole
from prototype.e12a6_uds_writer_application import (
    E12A6PeerWorkloadBinding,
    E12A6UDSWriterApplication,
    E12A6UDSWriterClient,
)
from prototype.e12a6_writer_service import (
    E12A6AuthenticatedWorkload,
    E12A6AuthorizationError,
    E12A6WriterService,
)
from prototype.e12a6_zpcm_persistence import PersistentLifecycleLedger
from prototype.shared_evidence_protocol import canonical_json
from prototype.zpcm_memory import ZPCMMemory


class _Clock:
    def __init__(self, value):
        self.value = value

    def now(self):
        return self.value


class _Authenticator:
    def __init__(self, identities):
        self.identities = identities

    def authenticate(self, credential):
        if credential not in self.identities:
            raise ValueError("unknown credential")
        return self.identities[credential]


def _public_bytes(private_key):
    return private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


class _ReceiptIssuer:
    def __init__(self, receipt):
        self.receipt = receipt
        self.calls = []

    def issue_native_prediction_receipt(self, **request):
        self.calls.append(request)
        return self.receipt


class E12A6NativePredictionWriterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.now = datetime(2026, 12, 4, 16, 0, tzinfo=timezone.utc)
        self.clock = _Clock(self.now)
        self.scope = "world/native-writer"
        self.episode = "episode-native-writer"
        self.learner_track = "classiang-native-learner"
        self.track_id = "classiang-native-operator"
        self.model_version = "classiang-native@sha256:model-v1"
        self.input_digest = hashlib.sha256(b"native-input").hexdigest()
        self.interop_digest = hashlib.sha256(b"interop-commit").hexdigest()
        self.reveal_id = f"{self.episode}:reveal:prediction-1"
        self.reveal_digest = hashlib.sha256(b"immutable-reveal-event").hexdigest()
        self.source_refs = ["source-evidence-a", "source-evidence-b"]
        self.candidate_id = "cpg-ei-native-prediction:writer-test"
        self.candidate_version = 1

        self.private_key = Ed25519PrivateKey.generate()
        self.verifier_id = "native-writer-verifier"
        self.keyring = E09Ed25519IssuerKeyring({
            self.verifier_id: _public_bytes(self.private_key),
        })
        self.definition = {
            "schema": "cpg-ei-native-prediction@1",
            "semantic_status": "HYPOTHESIS_ONLY",
            "candidate_ref": "native-candidate-ref",
            "track_id": self.track_id,
            "scope": self.scope,
            "grammar_version": "classiang-native-v1",
            "definition_digest": "d" * 64,
            "input_digest": self.input_digest,
            "interop_commit_digest": self.interop_digest,
            "inference_status": "completed",
            "prediction": {"relation": "supports"},
            "abstention_reason": None,
            "source_evidence_refs": self.source_refs,
            "reveal_event_ids": [self.reveal_id],
        }
        self.expression = canonical_json(self.definition)
        self.candidate = Candidate(
            candidate_id=self.candidate_id,
            version=self.candidate_version,
            canonical_expression=self.expression,
            proposer_family=self.track_id,
            supporting_families=(self.track_id,),
            input_types=("native_composition_query",),
            operator="CPG_EI_NATIVE_PREDICTION",
            uncertainty=1.0,
            complexity=2,
            proposal_cost=0.5,
            evidence_ids=(self.reveal_id,),
            state=CandidateState.OBSERVED,
        )
        self.evidence = Evidence(
            evidence_id=self.reveal_id,
            episode_id=self.episode,
            world_family="native-world-family",
            split_role=SplitRole.TRAIN,
            observation_id="observation-native-writer",
            outcome=f"opaque-e09-evidence-ref:{self.reveal_id}",
            model_version=self.model_version,
            measurement_cost=0.0,
            prediction_commit_step=2,
            label_visibility_step=3,
            provenance=f"opaque-e09-event-digest:{self.reveal_digest}",
            domain_id="domain:native-writer",
            domain_registry_id="registry:native-writer",
            domain_registry_version="v1",
        )
        candidate_digest = hashlib.sha256(self.expression.encode("utf-8")).hexdigest()
        self.receipt = {
            "schema_version": NATIVE_RECEIPT_SCHEMA,
            "receipt_id": "native-writer-receipt-1",
            "nonce": "native-writer-nonce-1",
            "audience": "e12a6-native-prediction-writer",
            "verifier_id": self.verifier_id,
            "episode_id": self.episode,
            "scope": self.scope,
            "learner_track": self.learner_track,
            "split": "SUPPORT",
            "prediction_event_id": f"{self.episode}:prediction:prediction-1",
            "prediction_event_digest": hashlib.sha256(b"prediction-event").hexdigest(),
            "interop_commit_digest": self.interop_digest,
            "reveal_events": [{
                "event_id": self.reveal_id,
                "payload_digest": self.reveal_digest,
            }],
            "source_evidence_refs": self.source_refs,
            "candidate_id": self.candidate_id,
            "candidate_version": self.candidate_version,
            "candidate_digest": candidate_digest,
            "input_digest": self.input_digest,
            "model_version": self.model_version,
            "issuer_id": "e09-authority",
            "issued_at": "2026-12-04T15:59:00+00:00",
            "expires_at": "2026-12-04T16:01:00+00:00",
            "evidence": [{
                "evidence_id": self.reveal_id,
                "episode_id": self.episode,
                "world_family": "native-world-family",
                "split_role": SplitRole.TRAIN.value,
                "observation_id": "observation-native-writer",
                "outcome": f"opaque-e09-evidence-ref:{self.reveal_id}",
                "model_version": self.model_version,
                "measurement_cost": 0.0,
                "prediction_commit_step": 2,
                "label_visibility_step": 3,
                "provenance": f"opaque-e09-event-digest:{self.reveal_digest}",
                "domain_id": "domain:native-writer",
                "domain_registry_id": "registry:native-writer",
                "domain_registry_version": "v1",
            }],
            "signature_algorithm": "Ed25519",
            "signature": "",
        }
        self.receipt["signature"] = base64.b64encode(
            self.private_key.sign(native_prediction_receipt_signing_bytes(self.receipt))
        ).decode("ascii")
        self.identity = E12A6AuthenticatedWorkload(
            workload_id="spiffe://zhouyi/native-prediction-writer",
            roles=frozenset({"native_prediction_submitter"}),
            scopes=frozenset({self.scope}),
            identity_provider="test-spiffe",
            authentication_method="mTLS",
            credential_fingerprint="f" * 64,
        )
        self.authenticator = _Authenticator({"native-writer-cert": self.identity})

    def tearDown(self):
        self.tmp.cleanup()

    def _service(self, ledger, authenticator=None, native_receipt_issuer=None):
        return E12A6WriterService(
            ledger,
            authenticator=authenticator or self.authenticator,
            receipt_signature_verifier=self.keyring.verify,
            trusted_verifier_id=self.verifier_id,
            clock=self.clock,
            native_receipt_issuer=native_receipt_issuer,
        )

    def test_native_bundle_is_atomic_domain_separated_and_idempotent(self):
        memory = ZPCMMemory(Path(self.tmp.name) / "native-ledger.db")
        ledger = PersistentLifecycleLedger(memory, scope=self.scope)
        service = self._service(ledger)
        first = service.submit_native_prediction_bundle(
            "native-writer-cert", candidate=self.candidate,
            evidence=(self.evidence,), receipt=self.receipt, scope=self.scope,
        )
        second = service.submit_native_prediction_bundle(
            "native-writer-cert", candidate=self.candidate,
            evidence=(self.evidence,), receipt=self.receipt, scope=self.scope,
        )
        self.assertFalse(first.lifecycle_receipt.replayed)
        self.assertTrue(second.lifecycle_receipt.replayed)
        self.assertEqual(first.native_prediction_receipt_id, self.receipt["receipt_id"])
        self.assertEqual(first.submitter_workload_id, self.identity.workload_id)
        self.assertIsNotNone(first.lifecycle_receipt.native_prediction_receipt)
        self.assertIsNone(first.lifecycle_receipt.authorization)
        events = memory.replay_lifecycle_events(scope=self.scope)
        self.assertEqual(
            [event["payload"]["kind"] for event in events],
            ["evidence_registered", "candidate_registered", "native_prediction_receipt_consumed"],
        )
        self.assertEqual(
            memory.db.execute("SELECT COUNT(*) FROM e12a6_native_prediction_receipt_consumptions").fetchone()[0],
            1,
        )
        self.assertEqual(
            memory.db.execute("SELECT COUNT(*) FROM e12a6_authorization_consumptions").fetchone()[0],
            0,
        )
        ledger.close()
        memory.close()

        reopened = ZPCMMemory(Path(self.tmp.name) / "native-ledger.db")
        reopened_ledger = PersistentLifecycleLedger(reopened, scope=self.scope)
        recovered = self._service(reopened_ledger).submit_native_prediction_bundle(
            "native-writer-cert", candidate=self.candidate,
            evidence=(self.evidence,), receipt=self.receipt, scope=self.scope,
        )
        self.assertTrue(recovered.lifecycle_receipt.replayed)
        self.assertEqual(len(reopened.replay_lifecycle_events(scope=self.scope)), 3)
        reopened_ledger.close()
        reopened.close()

    def test_auto_issued_receipt_retry_after_lost_ack_replays_same_bundle(self):
        memory = ZPCMMemory(Path(self.tmp.name) / "native-retry.db")
        ledger = PersistentLifecycleLedger(memory, scope=self.scope)

        class ReissuingReceiptIssuer:
            def __init__(inner_self):
                inner_self.calls = []

            def issue_native_prediction_receipt(inner_self, **request):
                inner_self.calls.append(request)
                receipt = dict(self.receipt)
                if len(inner_self.calls) > 1:
                    receipt["issued_at"] = "2026-12-04T16:00:30+00:00"
                    receipt["expires_at"] = "2026-12-04T16:01:30+00:00"
                    receipt["signature"] = base64.b64encode(
                        self.private_key.sign(native_prediction_receipt_signing_bytes(receipt))
                    ).decode("ascii")
                return receipt

        issuer = ReissuingReceiptIssuer()
        service = self._service(ledger, native_receipt_issuer=issuer)
        request = {
            "candidate": self.candidate,
            "evidence": (self.evidence,),
            "scope": self.scope,
            "prediction_event_id": self.receipt["prediction_event_id"],
            "learner_track": self.learner_track,
        }
        first = service.submit_native_prediction_bundle(
            "native-writer-cert", **request,
        )
        # Model a lost response/ACK: the caller resubmits the same logical
        # request and E09 signs a fresh time window for the same stable binding.
        self.clock.value = datetime(2026, 12, 4, 16, 0, 30, tzinfo=timezone.utc)
        second = service.submit_native_prediction_bundle(
            "native-writer-cert", **request,
        )

        self.assertEqual(len(issuer.calls), 2)
        self.assertEqual(issuer.calls[0], issuer.calls[1])
        self.assertEqual(first.native_prediction_receipt_id, second.native_prediction_receipt_id)
        self.assertTrue(second.lifecycle_receipt.replayed)
        events = memory.replay_lifecycle_events(scope=self.scope)
        self.assertEqual(
            [event["payload"]["kind"] for event in events],
            ["evidence_registered", "candidate_registered", "native_prediction_receipt_consumed"],
        )
        self.assertEqual(
            memory.db.execute(
                "SELECT COUNT(*) FROM e12a6_native_prediction_receipt_consumptions"
            ).fetchone()[0],
            1,
        )
        ledger.close()
        memory.close()

    def test_writer_rejects_role_evidence_or_candidate_tampering_before_write(self):
        memory = ZPCMMemory(Path(self.tmp.name) / "native-reject.db")
        ledger = PersistentLifecycleLedger(memory, scope=self.scope)
        service = self._service(ledger)
        reader = E12A6AuthenticatedWorkload(
            workload_id="spiffe://zhouyi/reader",
            roles=frozenset({"candidate_reader"}),
            scopes=frozenset({self.scope}),
            identity_provider="test-spiffe",
            authentication_method="mTLS",
            credential_fingerprint="a" * 64,
        )
        with self.assertRaises(E12A6AuthorizationError):
            self._service(ledger, _Authenticator({"reader-cert": reader})).submit_native_prediction_bundle(
                "reader-cert", candidate=self.candidate,
                evidence=(self.evidence,), receipt=self.receipt, scope=self.scope,
            )
        altered = dict(self.definition)
        altered["input_digest"] = "e" * 64
        altered_candidate = Candidate(
            candidate_id=self.candidate_id, version=self.candidate_version,
            canonical_expression=canonical_json(altered), proposer_family=self.track_id,
            supporting_families=(self.track_id,), input_types=("native_composition_query",),
            operator="CPG_EI_NATIVE_PREDICTION", uncertainty=1.0, complexity=2,
            proposal_cost=0.5, evidence_ids=(self.reveal_id,), state=CandidateState.OBSERVED,
        )
        with self.assertRaises(E12A6AuthorizationError):
            service.submit_native_prediction_bundle(
                "native-writer-cert", candidate=altered_candidate,
                evidence=(self.evidence,), receipt=self.receipt, scope=self.scope,
            )
        altered_evidence = Evidence(
            evidence_id=self.evidence.evidence_id, episode_id=self.evidence.episode_id,
            world_family=self.evidence.world_family, split_role=self.evidence.split_role,
            observation_id=self.evidence.observation_id, outcome="altered",
            model_version=self.evidence.model_version, measurement_cost=self.evidence.measurement_cost,
            prediction_commit_step=self.evidence.prediction_commit_step,
            label_visibility_step=self.evidence.label_visibility_step,
            provenance=self.evidence.provenance, domain_id=self.evidence.domain_id,
            domain_registry_id=self.evidence.domain_registry_id,
            domain_registry_version=self.evidence.domain_registry_version,
        )
        with self.assertRaises(E12A6AuthorizationError):
            service.submit_native_prediction_bundle(
                "native-writer-cert", candidate=self.candidate,
                evidence=(altered_evidence,), receipt=self.receipt, scope=self.scope,
            )
        self.assertEqual(memory.replay_lifecycle_events(scope=self.scope), [])
        ledger.close()
        memory.close()


    def test_native_bundle_uses_distinct_uid_socket_and_private_writer_database(self):
        sudo = shutil.which("sudo")
        if sudo is None:
            self.skipTest("sudo is unavailable; cross-UID native writer IPC is exercised on Linux CI")
        try:
            nobody = pwd.getpwnam("nobody")
        except KeyError:
            self.skipTest("the unprivileged nobody account is unavailable")

        root = Path(self.tmp.name)
        os.chmod(root, 0o711)
        private_state = root / "private-state"
        private_state.mkdir(mode=0o700)
        os.chmod(private_state, 0o700)
        socket_dir = root / "native-ipc"
        socket_dir.mkdir(mode=0o700)
        os.chmod(socket_dir, 0o710)
        socket_gid = os.getgid()
        database_path = private_state / "writer.db"
        socket_path = socket_dir / "writer.sock"
        request_path = socket_dir / "native-request.json"
        from prototype.e12a6_zpcm_persistence import _candidate_to_dict, _evidence_to_dict
        payload = {
            "version": 1,
            "operation": "submit_native_prediction_bundle",
            "scope": self.scope,
            "episode_id": self.episode,
            "candidate": _candidate_to_dict(self.candidate),
            "prediction_event_id": f"{self.episode}:prediction:prediction-1",
            "learner_track": self.learner_track,
        }
        request_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        os.chmod(request_path, 0o644)

        def application():
            return E12A6UDSWriterApplication(
                database_path, socket_path, scope=self.scope,
                peer_bindings=(
                    E12A6PeerWorkloadBinding(nobody.pw_uid, nobody.pw_gid, "native-writer-cert"),
                ),
                authenticator=self.authenticator,
                receipt_signature_verifier=self.keyring.verify,
                trusted_verifier_id=self.verifier_id,
                allowed_uids={nobody.pw_uid},
                clock=self.clock,
                socket_parent_mode=0o710,
                socket_mode=0o660,
                socket_gid=socket_gid,
                native_receipt_issuer=_ReceiptIssuer(self.receipt),
            )

        probe = (
            "import json,os,socket,sys\n"
            "raw=open(sys.argv[2],'rb').read()+b'\\n'\n"
            "s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM); s.settimeout(5); "
            "s.connect(sys.argv[1]); s.sendall(raw)\n"
            "data=bytearray()\n"
            "while b'\\n' not in data:\n"
            " chunk=s.recv(4096)\n"
            " if not chunk: break\n"
            " data.extend(chunk)\n"
            "s.close()\n"
            "print(json.dumps({'uid':os.getuid(),'response':json.loads(bytes(data).split(b'\\n',1)[0])}))\n"
        )

        def send_as_nobody():
            return subprocess.run(
                [sudo, "-n", "-u", "nobody", "--", sys.executable,
                 "-c", probe, str(socket_path), str(request_path)],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True, text=True, check=False, timeout=10,
            )

        def set_nobody_socket_access():
            commands = (
                [sudo, "-n", "chgrp", str(nobody.pw_gid), str(socket_dir)],
                [sudo, "-n", "chmod", "0710", str(socket_dir)],
                [sudo, "-n", "chgrp", str(nobody.pw_gid), str(socket_path)],
                [sudo, "-n", "chmod", "0660", str(socket_path)],
            )
            for command in commands:
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)

        def restore_service_socket_directory_group():
            result = subprocess.run(
                [sudo, "-n", "chgrp", str(socket_gid), str(socket_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

        app = application().start()
        try:
            set_nobody_socket_access()
            self.assertEqual(stat.S_IMODE(socket_dir.stat().st_mode), 0o710)
            self.assertEqual(stat.S_IMODE(socket_path.stat().st_mode), 0o660)
            self.assertEqual(socket_path.stat().st_gid, nobody.pw_gid)
            first = send_as_nobody()
            self.assertEqual(first.returncode, 0, first.stderr)
            first_payload = json.loads(first.stdout)
            self.assertEqual(first_payload["uid"], nobody.pw_uid)
            self.assertTrue(first_payload["response"]["ok"], first_payload)
            first_result = first_payload["response"]["result"]
            self.assertFalse(first_result["replayed"])
            self.assertEqual(first_result["candidate_id"], self.candidate_id)

            denied = subprocess.run(
                [sudo, "-n", "-u", "nobody", "--", sys.executable, "-c",
                 "from pathlib import Path; import sys\n"
                 "try: Path(sys.argv[1]).read_bytes()\n"
                 "except PermissionError: raise SystemExit(0)\n"
                 "raise SystemExit(17)\n",
                 str(database_path)],
                capture_output=True, text=True, check=False, timeout=10,
            )
            self.assertEqual(denied.returncode, 0, "a different UID read the private writer database")
        finally:
            app.close()

        restore_service_socket_directory_group()
        restarted = application().start()
        try:
            set_nobody_socket_access()
            replay = send_as_nobody()
            self.assertEqual(replay.returncode, 0, replay.stderr)
            replay_payload = json.loads(replay.stdout)
            self.assertEqual(replay_payload["uid"], nobody.pw_uid)
            self.assertTrue(replay_payload["response"]["ok"], replay_payload)
            self.assertTrue(replay_payload["response"]["result"]["replayed"])
        finally:
            restarted.close()

        memory = ZPCMMemory(database_path)
        try:
            events = memory.replay_lifecycle_events(scope=self.scope)
            self.assertEqual(
                [event["payload"]["kind"] for event in events],
                ["evidence_registered", "candidate_registered", "native_prediction_receipt_consumed"],
            )
        finally:
            memory.close()

    def test_native_bundle_uses_real_uds_writer_and_survives_restart(self):
        root = Path(self.tmp.name) / "uds"
        root.mkdir(mode=0o700)
        os.chmod(root, 0o700)
        database_path = root / "writer.db"
        socket_path = root / "writer.sock"
        uid, gid = os.getuid(), os.getgid()

        def application():
            return E12A6UDSWriterApplication(
                database_path, socket_path, scope=self.scope,
                peer_bindings=(E12A6PeerWorkloadBinding(uid, gid, "native-writer-cert"),),
                authenticator=self.authenticator,
                receipt_signature_verifier=self.keyring.verify,
                trusted_verifier_id=self.verifier_id,
                allowed_uids={uid}, clock=self.clock,
                native_receipt_issuer=_ReceiptIssuer(self.receipt),
            )

        client = E12A6UDSWriterClient(socket_path)
        app = application().start()
        try:
            first = client.submit_native_prediction_bundle(
                scope=self.scope, episode_id=self.episode, candidate=self.candidate,
                prediction_event_id=f"{self.episode}:prediction:prediction-1",
                learner_track=self.learner_track,
            )
            second = client.submit_native_prediction_bundle(
                scope=self.scope, episode_id=self.episode, candidate=self.candidate,
                prediction_event_id=f"{self.episode}:prediction:prediction-1",
                learner_track=self.learner_track,
            )
            self.assertFalse(first.replayed)
            self.assertTrue(second.replayed)
            self.assertEqual(first.native_prediction_receipt_id, self.receipt["receipt_id"])
            self.assertFalse(hasattr(client, "ledger"))
            self.assertFalse(hasattr(client, "_runtime"))
        finally:
            app.close()

        restarted = application().start()
        try:
            replay = client.submit_native_prediction_bundle(
                scope=self.scope, episode_id=self.episode, candidate=self.candidate,
                prediction_event_id=f"{self.episode}:prediction:prediction-1",
                learner_track=self.learner_track,
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.candidate_id, self.candidate_id)
        finally:
            restarted.close()


if __name__ == "__main__":
    unittest.main()
