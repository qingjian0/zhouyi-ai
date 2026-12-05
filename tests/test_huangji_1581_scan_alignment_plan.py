from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "data" / "huangji_1581_scan_alignment_plan_v1.json"


class Huangji1581ScanAlignmentPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))

    def test_primary_06424_scan_totals_and_fascicle_slots_remain_unmapped(self) -> None:
        plan = self.plan
        self.assertEqual(plan["witness_id"], "NCL-06424-1581-LIU")
        self.assertEqual(len(plan["scan_parts"]), 2)
        self.assertEqual(
            sum(part["pdf_page_count"] for part in plan["scan_parts"]), 1457
        )
        self.assertEqual(len(plan["physical_fascicle_slots"]), 25)
        guardrails = plan["validation_guardrails"]
        self.assertEqual(guardrails["total_pdf_pages"], 1457)
        self.assertEqual(guardrails["physical_fascicle_count"], 25)
        self.assertEqual(guardrails["juan_count"], 16)
        self.assertEqual(guardrails["mapped_pages"], 0)
        self.assertEqual(guardrails["verified_fascicle_boundaries"], 0)
        self.assertEqual(guardrails["verified_printed_folio_ranges"], 0)
        self.assertTrue(
            all(slot["status"] == "not_examined"
                for slot in plan["physical_fascicle_slots"])
        )

    def test_parallel_13799_fragment_is_distinct_and_complete_as_metadata(self) -> None:
        candidates = plan = self.plan["related_parallel_witnesses"]
        self.assertEqual(len(candidates), 1)
        fragment = candidates[0]
        self.assertEqual(fragment["witness_id"], "NLC-13799-MING-WANLI-FRAGMENT")
        self.assertTrue(fragment["do_not_conflate_with_primary_scan"])
        self.assertEqual(fragment["total_pdf_files"], 20)
        self.assertEqual(fragment["total_pdf_pages"], 1125)
        self.assertEqual(len(fragment["files"]), 20)
        self.assertEqual(
            sum(item["pdf_pages"] for item in fragment["files"]), 1125
        )
        self.assertTrue(
            all(item["alignment_status"] == "not_examined"
                for item in fragment["files"])
        )
        self.assertEqual(fragment["metadata_summary"]["dimensions_checked"], 20)
        self.assertEqual(fragment["metadata_summary"]["exact_sha1_checked"], 2)
        self.assertEqual(fragment["metadata_summary"]["exact_size_bytes_checked"], 2)

    def test_indexed_page_hints_are_not_promoted_to_manual_alignment(self) -> None:
        fragment = self.plan["related_parallel_witnesses"][0]
        observations = fragment["indexed_page_observations"]
        self.assertEqual(len(observations), 2)
        self.assertEqual(
            {item["fascicle_label"] for item in observations},
            {"第13冊", "第15冊"},
        )
        for item in observations:
            self.assertEqual(item["evidence_type"], "search_indexed_visual_extraction")
            self.assertFalse(item["manual_image_inspection"])
            self.assertEqual(item["alignment_status"], "discovery_only")
            self.assertIsNone(item["printed_folio"])
            self.assertIsNone(item["juan_number"])

    def test_rights_and_admission_are_not_inferred_from_commons_scan_labels(self) -> None:
        rights = self.plan["rights_and_admission"]
        self.assertFalse(rights["rights_receipt"])
        self.assertFalse(rights["gold_admitted"])
        self.assertFalse(rights["training_eligible"])
        self.assertEqual(rights["project_level_training_rights"], "not_reviewed")


if __name__ == "__main__":
    unittest.main()
