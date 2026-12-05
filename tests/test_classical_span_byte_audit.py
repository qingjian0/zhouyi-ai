from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class ClassicalSpanByteAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads((DATA / "classical_span_byte_audit_v1.json").read_text(encoding="utf-8"))
        cls.spans = [
            json.loads(line)
            for line in (DATA / "classical_text_span_pilot_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_audit_records_exact_utf8_half_open_ranges(self) -> None:
        summary = self.audit["summary"]
        self.assertEqual(summary["records_checked"], 29)
        self.assertEqual(summary["exact_slice_matches"], 29)
        self.assertEqual(summary["blob_sha_matches"], 29)
        self.assertEqual(self.audit["method"]["encoding"], "UTF-8")
        self.assertEqual(self.audit["method"]["range_convention"], "zero-based half-open [byte_start, byte_end)")
        for record in self.audit["records"]:
            self.assertTrue(record["exact_slice_match"])
            self.assertTrue(record["blob_sha_match"])
            self.assertLess(record["byte_start"], record["byte_end"])

    def test_span_records_declare_offset_semantics(self) -> None:
        self.assertEqual(len(self.spans), 29)
        record_ids = [span["record_id"] for span in self.spans]
        self.assertEqual(len(record_ids), len(set(record_ids)))
        audit_ids = {record["record_id"] for record in self.audit["records"]}
        self.assertEqual(audit_ids, set(record_ids))
        for span in self.spans:
            source = span["source"]
            self.assertEqual(source["byte_offset_encoding"], "UTF-8")
            self.assertEqual(source["byte_range_convention"], "half_open")
            self.assertGreater(source["byte_end"], source["byte_start"])
            self.assertFalse(span["admission"]["training_eligible"])
            self.assertEqual(span["admission"]["gold_status"], "not_reviewed")

    def test_byte_audit_does_not_grant_gold_or_training_admission(self) -> None:
        summary = self.audit["summary"]
        self.assertEqual(summary["facsimile_verified"], 0)
        self.assertEqual(summary["rights_verified"], 0)
        self.assertEqual(summary["gold_admitted"], 0)
        self.assertEqual(summary["training_eligible"], 0)


if __name__ == "__main__":
    unittest.main()
