import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LaoziTlsSourceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads(
            (ROOT / "data" / "laozi_tls_source_audit_v1.json").read_text(encoding="utf-8")
        )

    def test_tls_identity_and_source_snapshot_are_pinned(self):
        project = self.audit["project"]
        self.assertEqual(project["name"], "Thesaurus Linguae Sericae (TLS) / Han xue wen dian")
        self.assertEqual(project["source_repository"], "https://github.com/tls-kr/tls-texts")
        self.assertEqual(project["source_repository_commit"], "98f1486497029b79b6407294b7165b6e3851d52c")
        manifest = self.audit["pinned_files"]["laozi_manifest"]
        self.assertEqual(manifest["blob_sha1"], "f96d01e21bc8ad3569f28aad1781de24cc376561")
        self.assertEqual(manifest["relevant_metadata"]["base_edition_id"], "KR5c0057_tls")
        self.assertEqual(manifest["relevant_metadata"]["edition_type"], "interpretative")
        self.assertEqual(manifest["relevant_metadata"]["role"], "base")

    def test_tls_source_is_explicitly_a_composite_not_one_witness(self):
        components = self.audit["composite_source_components"]
        self.assertEqual([item["component"] for item in components], ["A", "B", "C"])
        reference = self.audit["pinned_files"]["source_reference_registry"]
        self.assertEqual(reference["record_id"], "KR5c0057")
        self.assertIn("正統《道藏》", reference["source_description"])
        self.assertIn("四部叢刊", reference["source_description"])
        self.assertIn("河上公", reference["source_description"])
        self.assertIn("Not authenticated", self.audit["limitations"]["exact_physical_copy_for_component_a"])
        self.assertEqual(
            self.audit["status"],
            "tls_digital_lineage_identified_composite_print_witness_not_singlely_authenticated",
        )

    def test_tls_tei_is_an_edited_digital_layer_and_rights_remain_scoped(self):
        tei = self.audit["pinned_files"]["tls_tei_text"]
        self.assertEqual(tei["extent_characters"], 5941)
        self.assertEqual(tei["extent_segments"], 1328)
        self.assertIn("resp=", tei["editorial_change_markers"])
        self.assertEqual(
            self.audit["pinned_files"]["license_file"]["declared_license"], "CC BY-SA 4.0"
        )
        self.assertEqual(
            self.audit["pinned_files"]["other_repo_license_statements"]["readme"]["declared_license"],
            "CC BY 4.0",
        )
        self.assertIn("file-specific rights", self.audit["limitations"]["source_rights"])

    def test_tls_audit_does_not_admit_gold_or_training_data(self):
        admission = self.audit["admission"]
        self.assertFalse(admission["gold_admitted"])
        self.assertFalse(admission["training_eligible"])
        self.assertEqual(admission["m19_independent_reviews"], 0)
        self.assertEqual(admission["m19_adjudications"], 0)
        self.assertEqual(admission["m2_gold_spans"], 0)
        self.assertEqual(admission["source_specific_training_rights_receipts"], 0)


if __name__ == "__main__":
    unittest.main()


    def test_cross_corpus_comparison_retains_the_single_tls_editorial_difference(self):
        comparison = self.audit["cross_corpus_text_comparison"]
        self.assertEqual(comparison["counts"]["ect_records"], 81)
        self.assertEqual(comparison["counts"]["tls_chapter_divisions"], 81)
        self.assertEqual(comparison["counts"]["identical_chapters"], 80)
        self.assertEqual(comparison["counts"]["different_chapters"], 1)
        difference = comparison["only_difference"]
        self.assertEqual(difference["chapter"], 39)
        self.assertEqual(difference["ect_krp_text_fragment"], "其致之也")
        self.assertEqual(difference["kanripo_text_fragment"], "其致之也")
        self.assertEqual(difference["tls_tei_text_fragment"], "其致之（一）也")
        self.assertEqual(difference["tls_tei_segment_attributes"]["resp"], "#CH")
        self.assertEqual(
            difference["tls_tei_segment_attributes"]["modified"],
            "2024-01-04T21:57:55.606+09:00",
        )
        self.assertIn("editorial intervention", difference["interpretation"])
        self.assertIn("Preserve the ECT-KRP/Kanripo source text unchanged", difference["action"])
