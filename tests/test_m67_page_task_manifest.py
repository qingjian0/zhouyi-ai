import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "m67" / "zhouyi_sibu_congkan_page_tasks_v1.json"


class M67PageTaskManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_manifest_is_a_bounded_two_page_four_layer_workload(self):
        manifest = self.manifest
        self.assertEqual(manifest["status"], "pre_transcription_human_workload_only")
        self.assertEqual(manifest["first_tranche"]["digital_page_numbers"], [9, 10])
        tasks = manifest["tasks"]
        self.assertEqual(len(tasks), 4)
        self.assertEqual({task["digital_page_number"] for task in tasks}, {9, 10})
        self.assertEqual(
            {task["layer_type"] for task in tasks},
            {"received_base_text", "commentary"},
        )
        self.assertEqual(len({task["task_id"] for task in tasks}), 4)

    def test_every_task_points_to_the_same_pinned_scan_and_own_page_locator(self):
        witness = self.manifest["witness_chain"]["digital_witness"]
        self.assertEqual(
            witness["sha1"], "fc08090cca7b480ca657a82c6697ce7cd1f055f0",
        )
        self.assertEqual(witness["page_count"], 146)
        self.assertEqual(witness["mime_type"], "image/vnd.djvu")
        for task in self.manifest["tasks"]:
            page = task["digital_page_number"]
            self.assertIn(f"/{page}", task["page_url"])
            self.assertIn(f"page{page}-1920px-", task["page_image_uri"])
            self.assertIn("Sibu_Congkan0001", task["page_image_uri"])
            self.assertIsNone(task["facsimile_leaf_locator"])
            self.assertIsNone(task["djvu_zero_based_page_index"])
            self.assertIsNone(task["page_image_sha256"])
            self.assertEqual(task["page_image_digest_status"], "not_downloaded_or_hashed_for_this_task")
            self.assertEqual(
                task["page_image_access_status"],
                "remote_image_opened_and_visually_inspected_not_downloaded",
            )
            self.assertEqual(task["column_locator_status"], "not_mapped")

    def test_no_wikisource_transcription_or_synthetic_text_is_preloaded(self):
        for task in self.manifest["tasks"]:
            self.assertIsNone(task["transcription_utf8"])
            self.assertIsNone(task["transcription_sha256"])
            self.assertEqual(task["source_status"], "unverified_transcription")
            self.assertEqual(task["transcription_status"], "not_started")

    def test_no_m1_m2_or_human_review_evidence_is_fabricated(self):
        for task in self.manifest["tasks"]:
            self.assertIsNone(task["reviewer_1"])
            self.assertIsNone(task["reviewer_2"])
            self.assertIsNone(task["adjudicator"])
            self.assertEqual(task["verification_refs"], [])
            self.assertIsNone(task["m1_document_id"])
            self.assertEqual(task["m1_evidence_refs"], [])
            self.assertEqual(task["m2_gold_evidence_spans"], [])
            self.assertEqual(task["transcription_rights_status"], "not_yet_reviewed")
            self.assertFalse(task["gold_admitted"])
            self.assertFalse(task["training_eligible"])

    def test_scan_pd_mark_does_not_clear_text_transcription(self):
        manifest = self.manifest
        self.assertTrue(manifest["policy"]["scan_pd_mark_does_not_clear_transcription_rights"])
        self.assertFalse(manifest["policy"]["wikisource_transcription_reused"])
        self.assertFalse(manifest["policy"]["images_are_model_inputs"])
        self.assertEqual(
            manifest["completion_gate"]["current_state"],
            "metadata_only_page_task_manifest",
        )
        self.assertEqual(manifest["completion_gate"]["independent_reviews_completed"], 0)
        self.assertEqual(manifest["completion_gate"]["adjudicated_tasks"], 0)
        self.assertEqual(manifest["completion_gate"]["gold_admitted"], 0)
        self.assertEqual(manifest["completion_gate"]["training_eligible"], 0)


if __name__ == "__main__":
    unittest.main()
