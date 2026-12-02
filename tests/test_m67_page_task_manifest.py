import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "m67" / "zhouyi_sibu_congkan_page_tasks_v1.json"
ACQUISITION_MANIFEST = ROOT / "data" / "m67" / "scan_page_acquisition_manifest_v1.json"


class M67PageTaskManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.acquisition = json.loads(ACQUISITION_MANIFEST.read_text(encoding="utf-8"))

    def test_manifest_is_a_bounded_two_page_four_layer_workload(self):
        manifest = self.manifest
        self.assertEqual(manifest["status"], "pre_transcription_ai_review_workload_only")
        self.assertEqual(manifest["first_tranche"]["digital_page_numbers"], [9, 10])
        tasks = manifest["tasks"]
        self.assertEqual(len(tasks), 4)
        self.assertEqual({task["digital_page_number"] for task in tasks}, {9, 10})
        self.assertEqual(
            {task["layer_type"] for task in tasks},
            {"received_base_text", "commentary"},
        )
        self.assertEqual(len({task["task_id"] for task in tasks}), 4)
        self.assertEqual(manifest["policy"]["review_protocol"], "two_distinct_blind_ai_transcription_reviewers_plus_separate_ai_adjudicator")
        self.assertFalse(manifest["policy"]["human_content_review_required"])
        self.assertTrue(manifest["policy"]["rights_authorization_unchanged"])
        self.assertTrue(manifest["policy"]["ai_review_must_preserve_unreadable_characters_as_unresolved"])

    def test_every_task_points_to_the_pinned_scan_and_acquired_page_image(self):
        witness = self.manifest["witness_chain"]["digital_witness"]
        self.assertEqual(
            witness["sha1"], "fc08090cca7b480ca657a82c6697ce7cd1f055f0",
        )
        self.assertEqual(witness["page_count"], 146)
        self.assertEqual(witness["mime_type"], "image/vnd.djvu")
        acquired = {
            row["digital_page_number"]: row for row in self.acquisition["pages"]
        }
        expected = {
            9: ("81971df166ab20ae54fabde0f40e0403b5b36ea72f7697a201607932bbba905c",
                "m67-sibu-congkan-djvu-page-9-1920px.jpg", 1054342),
            10: ("69f7ea672af9d46aedb027cbe50f6e0f17fd212db48873f076346e1794d8891b",
                 "m67-sibu-congkan-djvu-page-10-1920px.jpg", 1043948),
        }
        for task in self.manifest["tasks"]:
            page = task["digital_page_number"]
            self.assertIn(f"/{page}", task["page_url"])
            self.assertIn(f"page{page}-1920px-", task["page_image_uri"])
            self.assertIn("Sibu_Congkan0001", task["page_image_uri"])
            self.assertIsNone(task["facsimile_leaf_locator"])
            self.assertIsNone(task["djvu_zero_based_page_index"])
            self.assertEqual(task["page_image_sha256"], expected[page][0])
            self.assertEqual(task["page_image_local_file"], expected[page][1])
            self.assertEqual(task["page_image_size_bytes"], expected[page][2])
            self.assertEqual(task["page_image_sha256"], acquired[page]["sha256"])
            self.assertEqual(task["page_image_digest_status"], "downloaded_sha256_verified")
            self.assertEqual(task["page_image_access_status"], "downloaded_and_sha256_verified")
            self.assertEqual(task["column_locator_status"], "not_mapped")

    def test_acquisition_manifest_is_pinned_and_does_not_claim_text_or_gold(self):
        acquisition = self.acquisition
        self.assertEqual(
            acquisition["manifest_id"],
            "zhouyi-ai.m67.sibu-congkan.page-9-10.acquisition.v1",
        )
        self.assertFalse(acquisition["model_input"])
        self.assertFalse(acquisition["training_input"])
        self.assertTrue(acquisition["ai_review_input_allowed"])
        self.assertFalse(acquisition["ocr_performed"])
        self.assertFalse(acquisition["wikisource_transcription_reused"])
        record = acquisition["acquisition_record"]
        self.assertEqual(record["workflow_run_id"], 46525623239)
        self.assertEqual(record["artifact_id"], 15430260786)
        self.assertEqual(
            record["artifact_archive_sha256"],
            "8cc7b9c245dcbd76110317a214979adb445f0fd9f0392b478f9c433f84e79ac4",
        )
        self.assertRegex(record["artifact_archive_sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(record["artifact_archive_sha256_matches_github_digest"])
        self.assertEqual(len({page["sha256"] for page in acquisition["pages"]}), 2)
        for page in acquisition["pages"]:
            self.assertRegex(page["sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(len(page["parent_djvu_commons_sha1_metadata_only"]), 40)
            self.assertNotEqual(
                page["sha256"],
                page["parent_djvu_commons_sha1_metadata_only"],
            )
            self.assertEqual(page["dimensions_px"], [1920, 2721])
            self.assertEqual(page["content_type"], "image/jpeg")
            self.assertFalse(page["original_leaf_locator_verified"])
            self.assertFalse(page["djvu_zero_based_page_index_verified"])
            self.assertEqual(page["transcription_status"], "not_started")
            self.assertEqual(page["ai_review_status"], "not_reviewed")
            self.assertEqual(page["m1_ingestion_status"], "not_ingested")
            self.assertEqual(page["m2_gold_spans"], 0)
            self.assertFalse(page["gold_admitted"])
            self.assertFalse(page["training_eligible"])

    def test_no_wikisource_transcription_or_synthetic_text_is_preloaded(self):
        for task in self.manifest["tasks"]:
            self.assertIsNone(task["transcription_utf8"])
            self.assertIsNone(task["transcription_sha256"])
            self.assertEqual(task["source_status"], "unverified_transcription")
            self.assertEqual(task["transcription_status"], "not_started")

    def test_no_m1_m2_or_ai_review_evidence_is_fabricated(self):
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
        self.assertTrue(manifest["policy"]["images_are_ai_review_model_inputs"])
        self.assertFalse(manifest["policy"]["images_are_training_inputs"])
        self.assertEqual(
            manifest["completion_gate"]["current_state"],
            "page_images_acquired_sha256_verified_pre_transcription",
        )
        self.assertEqual(manifest["completion_gate"]["independent_reviews_completed"], 0)
        self.assertEqual(manifest["completion_gate"]["adjudicated_tasks"], 0)
        self.assertEqual(manifest["completion_gate"]["gold_admitted"], 0)
        self.assertEqual(manifest["completion_gate"]["training_eligible"], 0)


if __name__ == "__main__":
    unittest.main()
