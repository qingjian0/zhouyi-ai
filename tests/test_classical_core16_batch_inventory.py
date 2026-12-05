from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class ClassicalCore16BatchInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [json.loads(x) for x in (DATA / "classical_core16_batch_inventory_v1.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        cls.report = json.loads((DATA / "classical_core16_batch_inventory_report_v1.json").read_text(encoding="utf-8"))

    def test_batch_inventory_indexes_all_non_siku_candidate_records(self):
        self.assertEqual(len(self.records), 645)
        self.assertEqual(self.report["scope"]["core16_works"], 16)
        self.assertEqual(self.report["scope"]["non_excluded_source_candidate_works_indexed"], 11)
        self.assertEqual(self.report["provenance_status_counts"]["non_siku_source_identified"], 4)
        self.assertEqual(self.report["provenance_status_counts"]["non_siku_lineage_candidate_unverified"], 1)
        self.assertEqual(self.report["provenance_status_counts"]["edition_or_source_unresolved"], 6)
        self.assertEqual(self.report["scope"]["excluded_siku_works_not_ingested"], 5)
        self.assertEqual(self.report["scope"]["source_records_indexed"], 645)
        self.assertEqual(len({x["inventory_id"] for x in self.records}), len(self.records))

    def test_inventory_pins_source_and_record_locator(self):
        by_work = {x["work_id"]: x for x in self.report["works"]}
        for record in self.records:
            source = record["source"]
            work = by_work[record["work_id"]]
            self.assertEqual(source["blob_sha"], work["blob_sha"])
            self.assertEqual(source["commit"], work["commit"])
            self.assertEqual(source["path"], work["path"])
            self.assertTrue(source["locator"].get("line") or source["locator"].get("pointer") is not None)
            self.assertGreater(record["record_ordinal"], 0)
            self.assertGreaterEqual(record["text_codepoint_count"], 0)

    def test_excluded_siku_works_are_not_in_record_inventory(self):
        excluded = {x["work_id"] for x in self.report["excluded_works"]}
        self.assertEqual(len(excluded), 5)
        self.assertFalse(any(x["work_id"] in excluded for x in self.records))
        self.assertTrue(self.report["policy"]["no_siku_quanshu_ingestion"])

    def test_index_never_grants_gold_or_training_admission(self):
        self.assertEqual(self.report["summary"]["gold_admitted"], 0)
        self.assertEqual(self.report["summary"]["training_eligible"], 0)
        for record in self.records:
            self.assertEqual(record["admission"]["gold_status"], "not_reviewed")
            self.assertFalse(record["admission"]["training_eligible"])


if __name__ == "__main__":
    unittest.main()
