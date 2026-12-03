from __future__ import annotations

import unittest

from prototype.classical_g1_m2_candidate_import import build_candidate
from prototype.observation_contract import (
    EpistemicStatus,
    EvidenceRef,
    GroundingStatus,
    TruthStatus,
    UnitKind,
    canonical_json,
    record_digest,
)


class ClassicalG1M2CandidateImportTests(unittest.TestCase):
    def setUp(self):
        self.reference = EvidenceRef(
            document_id="doc-1",
            chunk_id="chunk-1",
            content_sha256="a" * 64,
            byte_start=0,
            byte_end=24,
            source_version="manifest-sha256:" + "b" * 64,
        )
        self.result = {
            "case_id": "classical-g1:fixture",
            "group_id": "fixture",
            "g1_request_sha256": "c" * 64,
            "candidate_suggestion_ids": ["claim-1", "claim-2"],
            "claim": "只在原文语境中成立的条件性命题",
            "quote_spans": [{"text": "原文引句"}],
        }
        self.attestation = {
            "invocation_id": "invocation-1",
            "reviewed_at": "2026-12-03T00:00:00Z",
            "prompt_sha256": "d" * 64,
            "input_sha256": "e" * 64,
            "output_sha256": "f" * 64,
        }

    def test_builds_unresolved_typed_candidate_with_exact_m1_references(self):
        candidate = build_candidate(
            result=self.result,
            attestation=self.attestation,
            evidence_refs=(self.reference,),
        )
        self.assertEqual(candidate.envelope.record_id, "classical-g1:fixture")
        self.assertEqual(candidate.envelope.source_refs, (self.reference,))
        self.assertEqual(candidate.kind, UnitKind.UNKNOWN)
        self.assertEqual(candidate.grounding_status, GroundingStatus.UNRESOLVED)
        self.assertEqual(candidate.epistemic_status, EpistemicStatus.UNKNOWN)
        self.assertEqual(candidate.truth_status, TruthStatus.UNKNOWN)
        self.assertEqual(candidate.surface_forms, ("原文引句",))
        self.assertEqual(candidate.typed_attributes[0].value, self.result["claim"])
        self.assertEqual(candidate.typed_attributes[0].source_refs, (self.reference,))
        self.assertEqual(candidate.canonical_key, None)
        self.assertEqual(record_digest(candidate), record_digest(candidate))
        self.assertIn("g1-invocation:invocation-1", candidate.envelope.derivation_refs)

    def test_refuses_unreferenced_candidate(self):
        with self.assertRaisesRegex(ValueError, "missing M1 evidence references"):
            build_candidate(
                result=self.result,
                attestation=self.attestation,
                evidence_refs=(),
            )

    def test_refuses_empty_claim(self):
        bad = dict(self.result)
        bad["claim"] = " "
        with self.assertRaisesRegex(ValueError, "empty reviewed claim"):
            build_candidate(
                result=bad,
                attestation=self.attestation,
                evidence_refs=(self.reference,),
            )


if __name__ == "__main__":
    unittest.main()
