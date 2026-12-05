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
        self.assertEqual(summary["records_checked"], 107)
        self.assertEqual(summary["exact_slice_matches"], 107)
        self.assertEqual(summary["blob_sha_matches"], 107)
        self.assertEqual(self.audit["method"]["encoding"], "UTF-8")
        self.assertEqual(self.audit["method"]["range_convention"], "zero-based half-open [byte_start, byte_end)")
        for record in self.audit["records"]:
            self.assertTrue(record["exact_slice_match"])
            self.assertTrue(record["blob_sha_match"])
            self.assertLess(record["byte_start"], record["byte_end"])

    def test_span_records_declare_offset_semantics(self) -> None:
        self.assertEqual(len(self.spans), 107)
        record_ids = [span["record_id"] for span in self.spans]
        self.assertEqual(len(record_ids), len(set(record_ids)))
        audit_ids = {record["record_id"] for record in self.audit["records"]}
        self.assertEqual(audit_ids, set(record_ids))
        audit_by_id = {record["record_id"]: record for record in self.audit["records"]}
        grouped_ranges = {}
        for span in self.spans:
            source = span["source"]
            audit_record = audit_by_id[span["record_id"]]
            for key in ("repository", "commit", "path", "blob_sha", "byte_start", "byte_end"):
                self.assertEqual(audit_record[key], source[key])
            group_key = (source["repository"], source["path"], source["commit"])
            grouped_ranges.setdefault(group_key, []).append((source["byte_start"], source["byte_end"]))
            self.assertEqual(source["byte_offset_encoding"], "UTF-8")
            self.assertEqual(source["byte_range_convention"], "half_open")
            self.assertGreater(source["byte_end"], source["byte_start"])
            self.assertFalse(span["admission"]["training_eligible"])
            self.assertEqual(span["admission"]["gold_status"], "not_reviewed")
        for ranges in grouped_ranges.values():
            ranges.sort()
            for previous, current in zip(ranges, ranges[1:]):
                self.assertGreaterEqual(current[0], previous[1])

    def test_byte_audit_does_not_grant_gold_or_training_admission(self) -> None:
        summary = self.audit["summary"]
        self.assertEqual(summary["facsimile_verified"], 0)
        self.assertEqual(summary["rights_verified"], 0)
        self.assertEqual(summary["gold_admitted"], 0)
        self.assertEqual(summary["training_eligible"], 0)

    def test_song_lu_note_attribution_is_explicitly_evidence_bound(self) -> None:
        attributed = [span for span in self.spans if span["attribution"]["commentator"] == "宋衷、陆绩（合称宋陆二家）"]
        self.assertEqual(len(attributed), 1)
        self.assertEqual(attributed[0]["attribution"]["certainty"], "attested")
        self.assertTrue(any("此是宋陆二家所注" in item.get("note", "") for item in attributed[0]["evidence"]))
        self.assertFalse(attributed[0]["admission"]["training_eligible"])

if __name__ == "__main__":
    unittest.main()
