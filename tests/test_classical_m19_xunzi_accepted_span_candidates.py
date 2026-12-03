"""Contract tests for the eight Xunzi exact-span candidate records."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import unittest

ARTIFACT = Path(__file__).resolve().parents[1] / "data" / "classical_m19_xunzi_accepted_exact_span_candidates_2026-12-04.json"

class XunziAcceptedSpanCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))

    def test_eight_accepted_records_are_candidates_not_formal_gold(self):
        a = self.artifact
        self.assertEqual(a["summary"]["accepted_records"], 8)
        self.assertEqual(a["summary"]["exact_quote_spans"], 8)
        self.assertEqual(a["summary"]["formal_gold_unit_evidence_spans"], 0)
        self.assertEqual(a["summary"]["gold_admitted"], 0)
        self.assertEqual(a["summary"]["training_eligible"], 0)
        self.assertFalse(a["summary"]["physical_witness_verified"])
        self.assertEqual({r["decision"] for r in a["records"]}, {"accept"})
        self.assertEqual(len({r["case_id"] for r in a["records"]}), 8)

    def test_spans_fit_pinned_evidence_refs(self):
        for r in self.artifact["records"]:
            ref = r["evidence_ref"]
            start, end = r["absolute_byte_start"], r["absolute_byte_end"]
            self.assertEqual(ref["source_version"], self.artifact["source_version"])
            self.assertEqual(ref["document_id"], self.artifact["source_document_id"])
            self.assertEqual(start, ref["byte_start"] + r["chunk_byte_start"])
            self.assertEqual(end, ref["byte_start"] + r["chunk_byte_end"])
            self.assertLessEqual(ref["byte_start"], start)
            self.assertGreaterEqual(ref["byte_end"], end)
            raw = r["exact_quote"].encode("utf-8")
            self.assertEqual(len(raw), end - start)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), r["span_sha256"])
            self.assertTrue(r["queue_task_sha256"])
            self.assertTrue(r["m19_packet_sha256"])
            self.assertTrue(r["source_record_sha256"])
            self.assertEqual(r["rights_receipt_id"], self.artifact["rights_receipt_id"])

    def test_two_corrected_references_match_correction_audit(self):
        rows = {r["case_id"]: r for r in self.artifact["records"]}
        self.assertEqual(rows["classical16:xunzi:KR3a0002_005"]["evidence_ref"]["reference_id"], "m1:8459c2224df6b99ca788151aba28b4570b3e9aa7718b9618dc97317b01628fb6")
        self.assertEqual(rows["classical16:xunzi:KR3a0002_007"]["evidence_ref"]["reference_id"], "m1:864fab0742618ee8d43bdbf28d21178b7d95ff43c9e757c8d0ff31e2af660695")

if __name__ == "__main__":
    unittest.main()
