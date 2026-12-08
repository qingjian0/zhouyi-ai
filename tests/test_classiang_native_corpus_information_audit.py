import unittest
from prototype.classiang_native_corpus_information_audit import audit_cohort,audit_split

class NativeCorpusInformationAuditTests(unittest.TestCase):
    def setUp(self):
        self.snapshot={"manifest_sha256":"a"*64,"manifest":{"upstream_commit":"fixture"}}
    def test_duplicate_and_normalization_accounting(self):
        rows=[{"text":"甲乙丙丁甲乙","source_family_id":"a"},
              {"text":" 甲乙丙丁甲乙 ","source_family_id":"b"},
              {"text":"天地玄黄","source_family_id":"b"}]
        r=audit_split(rows,"train")
        self.assertEqual(r["exact_duplicate_record_count"],0)
        self.assertEqual(r["normalized_duplicate_record_count"],1)
        self.assertEqual(r["unique_normalized_record_count"],2)
        self.assertLess(r["normalized_unique_content_byte_fraction"],1)
    def test_cross_split_duplicates_are_reported(self):
        tr=[{"text":"甲乙丙丁","source_family_id":"tr"},{"text":"天地玄黄","source_family_id":"tr"}]
        dv=[{"text":"甲乙丙丁","source_family_id":"dv"},{"text":" 甲乙丙丁 ","source_family_id":"dv2"},
            {"text":"日月盈昃","source_family_id":"dv3"}]
        r=audit_cohort(self.snapshot,tr,dv,"CC0-1.0")["split_integrity"]
        self.assertTrue(r["source_family_disjoint"])
        self.assertEqual(r["dev_records_exactly_matching_train"],1)
        self.assertEqual(r["dev_records_normalized_matching_train"],2)
        self.assertFalse(r["locked_test_loaded"])
    def test_family_overlap_is_exposed(self):
        r=audit_cohort(self.snapshot,[{"text":"甲乙丙","source_family_id":"x"}],
          [{"text":"天地玄","source_family_id":"x"}],"CC0-1.0")
        self.assertFalse(r["split_integrity"]["source_family_disjoint"])
        self.assertEqual(r["split_integrity"]["source_family_overlap"],["x"])
    def test_malformed_or_empty_split_fails_closed(self):
        for rows in ([],[{"text":"甲乙"}],[{"text":" ","source_family_id":"x"}]):
            with self.assertRaises(ValueError): audit_split(rows,"train")
    def test_work_and_record_boundary_concentration_are_reported(self):
        rows=[
            {"text":"甲","source_family_id":"short-entry","work_id":"dictionary"},
            {"text":"乙","source_family_id":"short-entry","work_id":"dictionary"},
            {"text":"天地玄黄宇宙洪荒","source_family_id":"long-work","work_id":"chronicle"},
        ]
        report=audit_split(rows,"train")
        work=report["work_concentration"]
        self.assertEqual(work["work_count"],2)
        self.assertGreater(work["record_weighted_hhi"],0.5)
        families={row["source_family_id"]:row
                  for row in report["source_family_concentration"]["families"]}
        self.assertEqual(families["short-entry"]["record_count"],2)
        self.assertGreater(
            families["short-entry"]["bos_eos_tokens_per_1k_utf8_bytes"],
            families["long-work"]["bos_eos_tokens_per_1k_utf8_bytes"],
        )
    def test_report_disclaims_semantic_measurement(self):
        r=audit_cohort(self.snapshot,[{"text":"甲乙丙丁戊","source_family_id":"a"}],
          [{"text":"己庚辛壬","source_family_id":"b"}],"CC0-1.0")
        self.assertIn("not semantic information measures",r["interpretation_limits"][0])
if __name__=="__main__": unittest.main()
