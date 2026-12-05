import base64
import hashlib
import unittest
from datetime import datetime, timezone

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from prototype.e09_ed25519_keyring import E09Ed25519IssuerKeyring
from prototype.e09_native_prediction_receipt import (
    NATIVE_RECEIPT_SCHEMA,
    NativePredictionReceiptError,
    native_prediction_receipt_signing_bytes,
    verify_native_prediction_receipt,
)
from prototype.e12a6_lifecycle_contract import SplitRole
from prototype.shared_evidence_protocol import canonical_json


class E09NativePredictionReceiptTests(unittest.TestCase):
    def setUp(self):
        self.private = Ed25519PrivateKey.generate()
        public = self.private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        self.verifier_id = "native-verifier-v1"
        self.keyring = E09Ed25519IssuerKeyring({self.verifier_id: public})
        self.now = datetime(2026, 12, 4, 16, 0, tzinfo=timezone.utc)
        self.episode = "episode-native-1"
        self.scope = "world/native-receipt"
        self.track = "classiang-native"
        self.split = "SUPPORT"
        self.candidate_id = "cpg-ei-native-prediction:abc"
        self.candidate_version = 1
        self.input_digest = hashlib.sha256(b"native-input").hexdigest()
        self.model_version = "classiang-native@sha256:model"
        self.prediction_event_id = f"{self.episode}:prediction:prediction-1"
        self.reveal_event_id = f"{self.episode}:reveal:prediction-1"
        self.reveal_digest = hashlib.sha256(b"reveal-event").hexdigest()
        self.source_refs = ["source-evidence-a", "source-evidence-b"]
        self.definition = {
            "schema": "cpg-ei-native-prediction@1",
            "semantic_status": "HYPOTHESIS_ONLY",
            "candidate_ref": "candidate-ref",
            "track_id": self.track,
            "scope": self.scope,
            "grammar_version": "native-v1",
            "definition_digest": "d" * 64,
            "input_digest": self.input_digest,
            "interop_commit_digest": "c" * 64,
            "inference_status": "completed",
            "prediction": {"relation": "supports"},
            "abstention_reason": None,
            "source_evidence_refs": self.source_refs,
            "reveal_event_ids": [self.reveal_event_id],
        }
        self.candidate_expression = canonical_json(self.definition)
        candidate_digest = hashlib.sha256(self.candidate_expression.encode()).hexdigest()
        self.receipt = {
            "schema_version": NATIVE_RECEIPT_SCHEMA,
            "receipt_id": "native-receipt-001",
            "nonce": "nonce-native-001",
            "audience": "e12a6-native-prediction-writer",
            "verifier_id": self.verifier_id,
            "episode_id": self.episode,
            "scope": self.scope,
            "learner_track": self.track,
            "split": self.split,
            "prediction_event_id": self.prediction_event_id,
            "prediction_event_digest": hashlib.sha256(b"prediction-event").hexdigest(),
            "interop_commit_digest": "c" * 64,
            "reveal_events": [{
                "event_id": self.reveal_event_id,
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
                "evidence_id": self.reveal_event_id,
                "episode_id": self.episode,
                "world_family": "native-family",
                "split_role": SplitRole.TRAIN.value,
                "observation_id": "observation-native-1",
                "outcome": f"opaque-e09-evidence-ref:{self.reveal_event_id}",
                "model_version": self.model_version,
                "measurement_cost": 0.0,
                "prediction_commit_step": 2,
                "label_visibility_step": 3,
                "provenance": f"opaque-e09-event-digest:{self.reveal_digest}",
                "domain_id": "domain:native",
                "domain_registry_id": "registry:native",
                "domain_registry_version": "v1",
            }],
            "signature_algorithm": "Ed25519",
            "signature": "",
        }
        self._sign(self.receipt)

    def _sign(self, receipt):
        receipt["signature"] = base64.b64encode(
            self.private.sign(native_prediction_receipt_signing_bytes(receipt))
        ).decode("ascii")

    def _verify(self, receipt=None, **overrides):
        args = {
            "signature_verifier": self.keyring.verify,
            "trusted_verifier_id": self.verifier_id,
            "now": self.now,
            "expected_episode_id": self.episode,
            "expected_scope": self.scope,
            "expected_learner_track": self.track,
            "expected_split": self.split,
            "expected_candidate_id": self.candidate_id,
            "expected_candidate_version": self.candidate_version,
            "candidate_canonical_expression": self.candidate_expression,
            "expected_input_digest": self.input_digest,
            "expected_model_version": self.model_version,
            "expected_source_evidence_refs": self.source_refs,
        }
        args.update(overrides)
        return verify_native_prediction_receipt(
            self.receipt if receipt is None else receipt, **args,
        )

    def test_valid_native_receipt_binds_candidate_and_redacted_reveal(self):
        verified = self._verify()
        self.assertEqual(verified.candidate_id, self.candidate_id)
        self.assertEqual(verified.prediction_event_id, self.prediction_event_id)
        self.assertEqual(verified.reveal_events[0][0], self.reveal_event_id)
        self.assertEqual(verified.evidence[0].split_role, SplitRole.TRAIN)

    def test_native_receipt_uses_separate_domain_and_audience(self):
        signed = native_prediction_receipt_signing_bytes(self.receipt)
        self.assertIn(b"zhouyi:e09:native-prediction-receipt:v1", signed)
        altered = dict(self.receipt)
        altered["audience"] = "e12a6-lifecycle-writer"
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)

    def test_wrong_candidate_digest_is_rejected(self):
        altered = dict(self.receipt)
        altered["candidate_digest"] = "f" * 64
        self._sign(altered)
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)

    def test_raw_evaluator_label_is_rejected_even_when_resigned(self):
        altered = dict(self.receipt)
        altered["evidence"] = [dict(self.receipt["evidence"][0])]
        altered["evidence"][0]["outcome"] = "secret-label"
        self._sign(altered)
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)

    def test_wrong_reveal_digest_provenance_is_rejected(self):
        altered = dict(self.receipt)
        altered["evidence"] = [dict(self.receipt["evidence"][0])]
        altered["evidence"][0]["provenance"] = "opaque-e09-event-digest:" + "e" * 64
        self._sign(altered)
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)

    def test_locked_test_role_cannot_be_relabelled_as_support(self):
        altered = dict(self.receipt)
        altered["split"] = "LOCKED_TEST"
        altered["evidence"] = [dict(self.receipt["evidence"][0])]
        self._sign(altered)
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)

    def test_candidate_cannot_be_promoted_from_hypothesis_only(self):
        definition = dict(self.definition)
        definition["semantic_status"] = "PROVEN"
        expression = canonical_json(definition)
        altered = dict(self.receipt)
        altered["candidate_digest"] = hashlib.sha256(expression.encode()).hexdigest()
        self._sign(altered)
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered, candidate_canonical_expression=expression)

    def test_expired_receipt_is_rejected(self):
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(now=datetime(2026, 12, 4, 16, 1, tzinfo=timezone.utc))

    def test_unknown_fields_fail_closed(self):
        altered = dict(self.receipt)
        altered["untrusted_role"] = "writer"
        with self.assertRaises(NativePredictionReceiptError):
            self._verify(altered)


if __name__ == "__main__":
    unittest.main()
