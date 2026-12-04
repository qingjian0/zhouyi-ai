from types import SimpleNamespace
import unittest

from prototype.m19_m2_candidate_import import M19M2ImportError, _assessment_to_json, _matching_rights_receipt, build_candidate
from prototype.observation_contract import (
    EpistemicStatus,
    EvidenceRef,
    GroundingStatus,
    TruthStatus,
    UnitKind,
)


class M19M2CandidateImportTests(unittest.TestCase):
    def test_assessment_serialization_matches_m19_executor_snapshot(self):
        assessment = SimpleNamespace(
            status=SimpleNamespace(value="source_unverified"),
            reviewer_ids=("ai:reviewer-a", "ai:reviewer-b"),
            disagreement_fields=("claim", "text_layer"),
            blockers=("source_not_verified",),
            gold_eligible=False,
        )
        self.assertEqual(_assessment_to_json(assessment), {
            "status": "source_unverified",
            "reviewer_ids": ["ai:reviewer-a", "ai:reviewer-b"],
            "disagreement_fields": ["claim", "text_layer"],
            "blockers": ["source_not_verified"],
            "gold_eligible": False,
        })

    def test_rights_receipt_binding_requires_exact_m1_version_and_upstream_lineage(self):
        upstream_commit = "9" * 40
        source_version = "manifest-sha256:" + "a" * 64
        receipt = SimpleNamespace(
            document_id="upstream-candidate:gujilab:zhouyi_jing:doc1",
            source_version=source_version,
            source_lineage=(
                "zhouyi_jing",
                f"pending-edition:zhouyi_jing:{upstream_commit}",
                ".cache/upstream-classical-gold/upstream_raw/gujilab/zhouyi.json",
            ),
            decision="approved",
            allowed_uses=("classiang_text_span_training", "native_language_model_training"),
        )
        input_row = {
            "case_id": "classical16:zhouyi_jing:zhouyi#1",
            "work_id": "zhouyi_jing",
            "upstream_commit": upstream_commit,
            "m1_record_span": {"document_id": receipt.document_id},
        }
        self.assertIs(
            _matching_rights_receipt({receipt.document_id: receipt}, input_row, source_version),
            receipt,
        )
        self.assertIsNone(_matching_rights_receipt({}, input_row, source_version))
        with self.assertRaises(M19M2ImportError):
            _matching_rights_receipt({receipt.document_id: receipt}, input_row, "manifest-sha256:" + "b" * 64)
        mismatched_lineage = SimpleNamespace(
            **{
                **vars(receipt),
                "source_lineage": ("zhouyi_jing", "pending-edition:wrong-work:" + upstream_commit, "path"),
            }
        )
        with self.assertRaises(M19M2ImportError):
            _matching_rights_receipt({receipt.document_id: mismatched_lineage}, input_row, source_version)

    def test_scoped_rights_receipt_only_authorizes_exact_m1_record_range(self):
        upstream_commit = "9" * 40
        source_version = "manifest-sha256:" + "a" * 64
        receipt = SimpleNamespace(
            document_id="upstream-candidate:gujilab:zhouyi_jing:doc1",
            source_version=source_version,
            source_lineage=(
                "zhouyi_jing",
                f"pending-edition:zhouyi_jing:{upstream_commit}",
                ".cache/upstream-classical-gold/upstream_raw/gujilab/zhouyi.json",
            ),
            decision="approved",
            allowed_uses=("classiang_text_span_training",),
            authorized_spans=(SimpleNamespace(
                byte_start=100, byte_end=200, span_sha256="b" * 64,
            ),),
        )
        input_row = {
            "case_id": "classical16:zhouyi_jing:zhouyi#1",
            "work_id": "zhouyi_jing",
            "upstream_commit": upstream_commit,
            "m1_record_span": {
                "document_id": receipt.document_id,
                "byte_start": 100,
                "byte_end": 200,
                "span_sha256": "b" * 64,
            },
        }
        self.assertIs(
            _matching_rights_receipt({receipt.document_id: receipt}, input_row, source_version),
            receipt,
        )
        out_of_scope = {
            **input_row,
            "m1_record_span": {
                **input_row["m1_record_span"],
                "byte_start": 200,
                "byte_end": 300,
                "span_sha256": "c" * 64,
            },
        }
        with self.assertRaisesRegex(M19M2ImportError, "does not authorize this exact M1 record"):
            _matching_rights_receipt({receipt.document_id: receipt}, out_of_scope, source_version)
        wrong_hash = {
            **input_row,
            "m1_record_span": {
                **input_row["m1_record_span"],
                "span_sha256": "c" * 64,
            },
        }
        with self.assertRaisesRegex(M19M2ImportError, "does not authorize this exact M1 record"):
            _matching_rights_receipt({receipt.document_id: receipt}, wrong_hash, source_version)

    def test_build_candidate_persists_only_unresolved_non_gold_semantic_candidate(self):
        source_ref = EvidenceRef(
            document_id="doc:zhouyi",
            chunk_id="chunk-001",
            content_sha256="a" * 64,
            byte_start=0,
            byte_end=128,
            source_version="manifest-sha256:" + "b" * 64,
        )
        reference_id = "m1:" + "c" * 64
        adjudication = SimpleNamespace(
            decision="conditional",
            claim="The passage associates the named textual elements as a relation.",
            evidence_refs=(reference_id,),
            scope_conditions=("Limit the claim to this received-text passage.",),
            reviewed_at="2026-12-03T00:00:00Z",
        )
        packet = SimpleNamespace(
            adjudication=adjudication,
            source=SimpleNamespace(
                source_status="unverified_transcription",
                edition_id=None,
                witness_id=None,
                verification_note=None,
                verification_refs=(),
            ),
        )
        execution = {
            "queue_manifest_sha256": "d" * 64,
            "m19_packet_sha256": "e" * 64,
            "primary_reviews": [
                {
                    "invocation_id": "reviewer-a-invocation",
                    "prompt_sha256": "f" * 64,
                    "input_sha256": "1" * 64,
                    "output_sha256": "2" * 64,
                },
                {
                    "invocation_id": "reviewer-b-invocation",
                    "prompt_sha256": "3" * 64,
                    "input_sha256": "4" * 64,
                    "output_sha256": "5" * 64,
                },
            ],
            "adjudicator": {
                "invocation_id": "adjudicator-invocation",
                "prompt_sha256": "6" * 64,
                "input_sha256": "7" * 64,
                "output_sha256": "8" * 64,
            },
        }
        input_row = {
            "case_id": "classical16:zhouyi_jing:zhouyi#1",
            "license_id": "CC0-1.0",
            "work_id": "zhouyi_jing",
            "upstream_record_id": "zhouyi#1",
            "source_family": "gujilab",
            "upstream_url": "https://example.invalid/zhouyi",
            "upstream_commit": "9" * 40,
            "textual_layer_candidate": "经",
            "text": "《乾》：元，亨，利，贞。",
            "m1_record_span": {
                "document_id": "doc:zhouyi",
                "byte_start": 0,
                "byte_end": len("《乾》：元，亨，利，贞。".encode("utf-8")),
                "span_sha256": "a" * 64,
            },
        }
        output_row = {
            "case_id": input_row["case_id"],
            "queue_task_sha256": "9" * 64,
            "m19_assessment": {"status": "source_unverified", "gold_eligible": False},
        }

        candidate, sidecar = build_candidate(
            output_row=output_row,
            input_row=input_row,
            packet=packet,
            execution=execution,
            reference_objects={reference_id: source_ref},
            run_id=47083048126,
            request_id="20261203-cc0-batch-05",
        )

        self.assertEqual(candidate.envelope.record_id, "classical-m19:" + input_row["case_id"])
        self.assertEqual(candidate.envelope.scope, "classical-m19-candidates")
        self.assertEqual(candidate.surface_forms, (input_row["text"],))
        self.assertEqual(candidate.kind, UnitKind.UNKNOWN)
        self.assertEqual(candidate.grounding_status, GroundingStatus.UNRESOLVED)
        self.assertEqual(candidate.epistemic_status, EpistemicStatus.UNKNOWN)
        self.assertEqual(candidate.truth_status, TruthStatus.UNKNOWN)
        self.assertEqual(
            candidate.typed_attributes[0].value,
            adjudication.claim,
        )
        self.assertEqual(candidate.typed_attributes[0].source_refs, (source_ref,))
        self.assertFalse(sidecar["claim_level_quote_span_verified"])
        self.assertEqual(sidecar["gold_unit_evidence_span_count"], 0)
        self.assertFalse(sidecar["gold_admitted"])
        self.assertFalse(sidecar["training_eligible"])
        self.assertFalse(sidecar["rights_receipt_present"])
        self.assertFalse(sidecar["witness_verified"])

        rights_receipt = SimpleNamespace(
            receipt_id="ai-rights-g1-test",
            source_version="manifest-sha256:" + "a" * 64,
            license_id="CC0-1.0",
            review_tier="G1",
            allowed_uses=("classiang_text_span_training",),
        )
        bound_candidate, bound_sidecar = build_candidate(
            output_row=output_row,
            input_row=input_row,
            packet=packet,
            execution=execution,
            reference_objects={reference_id: source_ref},
            run_id=47083048126,
            request_id="20261203-cc0-batch-05",
            rights_receipt=rights_receipt,
            rights_receipt_file_sha256="b" * 64,
        )
        self.assertTrue(bound_sidecar["rights_receipt_present"])
        self.assertEqual(bound_sidecar["rights_receipt_id"], "ai-rights-g1-test")
        self.assertIn("m1-rights-receipt:ai-rights-g1-test", bound_candidate.envelope.derivation_refs)
        self.assertIn("m1-rights-receipt-file-sha256:" + "b" * 64, bound_candidate.envelope.derivation_refs)


if __name__ == "__main__":
    unittest.main()
