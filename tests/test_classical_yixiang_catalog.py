import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ClassicalYixiangCatalogTests(unittest.TestCase):
    def test_catalog_is_valid_json_with_unique_canonical_ids(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        works = catalog["works"]
        ids = [work["work_id"] for work in works]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(re.fullmatch(r"[a-z0-9_]+", item) for item in ids))

    def test_schema_is_valid_json_and_documents_canonical_ids(self):
        schema = json.loads(
            (ROOT / "schemas" / "classical-yixiang-source-catalog.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(
            schema["properties"]["works"]["items"]["properties"]["work_id"]["pattern"],
            "^[a-z0-9_]+$",
        )

    def test_laozi_and_daodejing_share_one_canonical_work_and_keep_witness_layers(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        works = catalog["works"]
        ids = {work["work_id"] for work in works}
        self.assertIn("laozi", ids)
        self.assertNotIn("daodejing", ids)
        alias = catalog["work_aliases"]["daodejing"]
        self.assertEqual(alias["canonical_work_id"], "laozi")
        self.assertFalse(alias["independent_work"])
        laozi = next(work for work in works if work["work_id"] == "laozi")
        self.assertEqual(set(laozi["title_aliases"]), {"老子", "道德经", "老子道德经"})
        witnesses = {item["witness_id"]: item for item in laozi["textual_witnesses"]}
        self.assertEqual(witnesses["received_ect_krp_kr5c0057"]["license"], "CC BY-SA 4.0")
        self.assertEqual(witnesses["mawangdui_laozi_a_2014_plate_scan"]["status"], "bibliographic_metadata_verified_first_plate_page_visually_inspected")
        self.assertEqual(witnesses["mawangdui_laozi_b_2014_plate_scan"]["status"], "bibliographic_metadata_verified_first_plate_page_visually_inspected")
        self.assertEqual(witnesses["laozi_sibu_congkan_0532_heshanggong_song_print"]["tls_component"], "B")
        self.assertFalse(witnesses["laozi_tls_interpretative_composite_kr5c0057"]["independent_witness"])
        self.assertFalse(witnesses["mawangdui_laozi_a_2014_plate_scan"]["training_eligible"])
        self.assertFalse(witnesses["mawangdui_laozi_b_2014_plate_scan"]["training_eligible"])
        self.assertEqual(witnesses["guodian_chu_slips"]["status"], "discovery_only_not_yet_acquired")
        self.assertIn("Thesaurus Linguae Sericae", laozi["edition"])
        self.assertIn("80/81", laozi["edition"])
        self.assertNotIn("TLS 来源名称仍未解析", laozi["edition"])
        self.assertEqual({item["layer_id"] for item in laozi["commentary_layers"]},
                         {"heshanggong_commentary", "wangbi_commentary"})

    def test_catalog_preserves_pre_qing_primary_policy(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        self.assertEqual(catalog["policy"]["primary_period"], "pre-Qing")
        self.assertTrue(catalog["policy"]["do_not_back_project_later_interpretations"])
        self.assertTrue(catalog["policy"]["textual_claims_require_exact_edition_and_locator"])

    def test_catalog_covers_classical_and_excavated_source_families(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        self.assertGreaterEqual(len(catalog["works"]), 140)
        ids = {work["work_id"] for work in catalog["works"]}
        self.assertTrue({"jiagu_jinwen", "jiandu_boshu", "dunhuang_tushu", "chuci", "wenxin_diaolong"}.issubset(ids))

    def test_candidate_sources_are_not_misrepresented_as_ingested(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        for work in catalog["works"]:
            if work["edition"] is None:
                self.assertEqual(work["ingestion_status"], "candidate_not_ingested")

    def test_zhouyi_scan_metadata_separates_scan_rights_from_transcription(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        work = next(item for item in catalog["works"] if item["work_id"] == "zhouyi_jing")
        self.assertEqual(work["ingestion_status"], "metadata_reviewed")
        self.assertIsNotNone(work["edition"])
        rights = work["edition_metadata"]["rights_review"]
        self.assertTrue(rights["scan_use_allowed_for_human_verification"])
        self.assertFalse(rights["scan_use_allowed_as_model_input"])
        self.assertFalse(rights["transcription_source_reused"])
        self.assertEqual(rights["transcription_rights_status"], "not_yet_reviewed")
        self.assertIn("PD-scan", rights["scan_license"])
        self.assertIn("CC BY-SA", rights["wikisource_transcription_license"])
        self.assertEqual(work["edition_metadata"]["digital_witness"]["page_count"], 146)
        self.assertEqual(work["edition_metadata"]["digital_witness"]["inspected_page_indices"], [9, 10])

    def test_readme_reports_catalog_count(self):
        catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(encoding="utf-8")
        )
        readme = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"共 {len(catalog['works'])} 个规范作品条目", readme)


if __name__ == "__main__":
    unittest.main()
