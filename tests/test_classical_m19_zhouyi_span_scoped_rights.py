"""Regression tests for the scoped Gujilab Zhouyi rights decision."""
from __future__ import annotations
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "data" / "classical_m1_ai_rights_receipts_g1_2026-12-03.jsonl"
AUDIT = ROOT / "data" / "classical_m19_zhouyi_span_scoped_rights_decision_2026-12-04.json"

class ZhouyiScopedRightsTests(unittest.TestCase):
    def test_receipt_is_scoped_to_exactly_twelve_verified_records(self):
        receipt_rows = [json.loads(line) for line in RECEIPTS.read_text(encoding="utf-8").splitlines() if line.strip()]
        receipt = next(row for row in receipt_rows if row["document_id"] == "upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578")
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["receipt_id"], audit["receipt_id"])
        self.assertEqual(receipt["schema_version"], 2)
        self.assertEqual(receipt["review_tier"], "G1")
        self.assertEqual(len(receipt["reviewer_ids"]), 1)
        self.assertIsNone(receipt["adjudicator_id"])
        self.assertEqual(receipt["authorized_spans"], [
            {"byte_start": row["byte_start"], "byte_end": row["byte_end"], "span_sha256": row["span_sha256"]}
            for row in audit["authorized_records"]
        ])
        self.assertEqual(len(audit["authorized_records"]), 12)
        self.assertFalse(audit["scope"]["whole_document_authorized"])
        self.assertEqual(audit["previous_rights_status"], "hold_mixed_m1_document_contains_ctext_records")
        self.assertEqual(audit["current_rights_status"], "ai_authorized_g1_span_scoped_receipt_issued")
        self.assertEqual(audit["scope"]["excluded_record_ids"], ["zhouyi#68", "zhouyi#69"])
        self.assertIn("supersedes", receipt["rights_basis"])
        self.assertIn("zhouyi#68", receipt["rights_basis"])
        self.assertIn("zhouyi#69", receipt["rights_basis"])

    def test_no_unlisted_or_ctext_record_is_authorized(self):
        audit = json.loads(AUDIT.read_text(encoding="utf-8"))
        ids = {row["upstream_record_id"] for row in audit["authorized_records"]}
        self.assertEqual(ids, {"zhouyi#1","zhouyi#2","zhouyi#3","zhouyi#4","zhouyi#5","zhouyi#6","zhouyi#7","zhouyi#9","zhouyi#10","zhouyi#11","zhouyi#12","zhouyi#14"})
        self.assertFalse({"zhouyi#68", "zhouyi#69"} & ids)

if __name__ == "__main__":
    unittest.main()
