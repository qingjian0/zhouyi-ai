import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class LaoziEctKrpSourceAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads(
            (ROOT / "data" / "laozi_ect_krp_source_audit_v1.json").read_text(
                encoding="utf-8"
            )
        )
        cls.catalog = json.loads(
            (ROOT / "data" / "classical_yixiang_source_catalog.json").read_text(
                encoding="utf-8"
            )
        )
        cls.reuse = json.loads(
            (ROOT / "data" / "upstream_classical_gold_reuse_v1.json").read_text(
                encoding="utf-8"
            )
        )

    def test_audit_is_candidate_only_and_never_claims_gold(self):
        self.assertEqual(
            self.audit["status"],
            "transmitted_candidate_and_multiple_witness_candidates_identified_not_gold",
        )
        self.assertFalse(self.audit["decision"]["gold_admitted"])
        self.assertFalse(self.audit["decision"]["training_eligible"])
        self.assertTrue(self.audit["current_project_mapping"]["m1_m19_review_queue_included"])
        self.assertEqual(
            self.audit["current_project_mapping"]["m1_candidate_records_in_existing_review_queue"],
            81,
        )
        self.assertTrue(
            self.audit["current_project_mapping"]["m1_utf8_chunk_integrity_verified"]
        )
        self.assertFalse(
            self.audit["current_project_mapping"]["m1_document_id_resolved_in_this_audit"]
        )
        self.assertEqual(
            self.audit["current_project_mapping"]["m2_gold_evidence_spans_verified"], 0
        )
        self.assertEqual(self.audit["current_project_mapping"]["m19_status"], "source_unverified")
        self.assertEqual(self.audit["current_project_mapping"]["m19_independent_annotations"], 0)
        self.assertFalse(self.audit["current_project_mapping"]["m19_adjudicated"])

    def test_fixed_ect_krp_source_and_record_shape_are_pinned(self):
        source = self.audit["upstream"]
        records = self.audit["record_audit"]
        self.assertEqual(source["corpus_repository"], "https://github.com/direct-phonology/ect-krp")
        self.assertEqual(source["corpus_commit"], "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f")
        self.assertEqual(source["file_path"], "jsonl/KR5c0057.jsonl")
        self.assertEqual(source["git_blob_sha1"], "14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5")
        self.assertEqual(records["record_count"], 81)
        self.assertEqual(records["first_record_id"], "KR5c0057_001")
        self.assertEqual(records["last_record_id"], "KR5c0057_081")
        self.assertTrue(records["ids_contiguous"])
        self.assertEqual(records["duplicate_record_ids"], 0)
        self.assertEqual(records["missing_required_fields"], 0)
        self.assertEqual(records["empty_text_records"], 0)
        self.assertEqual(records["total_text_codepoints"], 5572)

    def test_edition_identifier_is_explicitly_unresolved(self):
        metadata = self.audit["upstream"]["sampled_source_metadata"]
        self.assertEqual(metadata["baseedition"], "tls")
        self.assertFalse(metadata["baseedition_resolved"])
        catalog = self.audit["upstream"]["kanripo_catalog"]
        self.assertEqual(catalog["catalog_baseedition"], "ZHW")
        self.assertIn("王弼", catalog["entry_source_description"])
        unresolved = self.audit["unresolved"]["exact_printed_edition_or_witness"]
        self.assertIn("exact physical source", unresolved.lower())
        self.assertIn("remains unresolved", unresolved.lower())
        self.assertIn("tls component a", unresolved.lower())
        self.assertIn("zhengtong daozang", unresolved.lower())

    def test_cross_corpus_packaging_is_same_source_not_an_independent_witness(self):
        cross = self.audit["upstream"]["cross_corpus_check"]
        self.assertEqual(
            cross["master_source_commit"],
            self.audit["upstream"]["source_series_commit"],
        )
        self.assertEqual(cross["declared_license"], "CC BY-SA 4.0")
        self.assertIn("independent witness", cross["provenance_decision"])
        self.assertEqual(cross["chapter_comparison"]["matched_chapters"], 81)
        self.assertEqual(cross["chapter_comparison"]["mismatched_chapters"], 0)

    def test_b_outline_is_kept_separate(self):
        structure = self.audit["source_structure"]
        self.assertEqual(structure["main_outline_chapters"], 81)
        self.assertEqual(structure["separate_b_outline_entries"], 81)
        self.assertFalse(structure["b_outline_in_ect_jsonl"])
        self.assertIn("do not merge", structure["b_outline_identity_and_relation_to_main_text"])

    def test_second_pass_review_quotes_match_pinned_laozi_source_and_offsets(self):
        source_payload = json.loads(
            (ROOT / "data" / "laozi_ai_candidate_claims_v1.json").read_text(
                encoding="utf-8"
            )
        )
        source_records = {
            (row["work_id"], row["source_record_id"]): row
            for row in source_payload["entries"]
            if "source_record_text" in row
        }
        review = json.loads(
            (ROOT / "data" / "laozi_ai_second_pass_review_v1.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(review["reviews"]), 15)
        for item in review["reviews"]:
            key = (item["work_id"], item["source_record_id"])
            self.assertIn(key, source_records)
            source = source_records[key]["source_record_text"]
            start, end = item["quote_codepoint_range"]
            self.assertEqual(source[start:end], item["quote_text"])
            self.assertEqual(
                len(source[:start].encode("utf-8")),
                item["quote_utf8_byte_range"][0],
            )
            self.assertEqual(
                len(source[:end].encode("utf-8")),
                item["quote_utf8_byte_range"][1],
            )

    def test_catalog_and_reuse_manifest_share_one_laozi_identity(self):
        works = self.catalog["works"]
        laozi = [work for work in works if work.get("work_id") == "laozi"]
        aliases = self.catalog["work_aliases"]["daodejing"]
        reuse = [work for work in self.reuse["works"] if work.get("work_id") == "laozi"]
        self.assertEqual(len(laozi), 1)
        self.assertEqual(laozi[0]["canonical_work_id"], "laozi")
        self.assertIn("道德经", laozi[0]["title_aliases"])
        self.assertEqual(aliases["canonical_work_id"], "laozi")
        self.assertFalse(aliases["independent_work"])
        self.assertEqual(laozi[0]["ingestion_status"], "metadata_reviewed")
        candidate_ingestion = laozi[0]["candidate_ingestion"]
        self.assertEqual(candidate_ingestion["status"], "m1_candidate_ingested")
        self.assertEqual(candidate_ingestion["m1_candidate_records"], 81)
        self.assertTrue(candidate_ingestion["m1_utf8_chunk_integrity_verified"])
        self.assertEqual(candidate_ingestion["m19_status"], "source_unverified")
        self.assertEqual(candidate_ingestion["independent_annotations"], 0)
        self.assertEqual(candidate_ingestion["m2_gold_evidence_spans"], 0)
        self.assertFalse(candidate_ingestion["gold_admitted"])
        self.assertFalse(candidate_ingestion["training_eligible"])
        self.assertEqual(len(reuse), 1)
        self.assertEqual(
            reuse[0]["upstream_file"], "ect_krp:jsonl/KR5c0057.jsonl"
        )
        self.assertFalse(reuse[0]["gold_admitted"])
        self.assertFalse(reuse[0]["training_eligible"])


if __name__ == "__main__":
    unittest.main()
