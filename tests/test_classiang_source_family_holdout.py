import unittest

from prototype.classiang_unicode_full_sequence_gru import partition_source_family_holdout


class SourceFamilyHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.train = [
            {"source_family_id": "liji", "text": "甲乙"},
            {"source_family_id": "shijing", "text": "丙丁"},
        ]
        self.dev = [{"source_family_id": "zuozhuan", "text": "戊己"}]

    def test_default_split_preserves_original_rows(self):
        train, dev = partition_source_family_holdout(self.train, self.dev, None)
        self.assertEqual(train, self.train)
        self.assertEqual(dev, self.dev)

    def test_holdout_rotates_selected_family_across_all_admitted_rows(self):
        train, dev = partition_source_family_holdout(self.train, self.dev, "shijing")
        self.assertEqual([row["source_family_id"] for row in train], ["liji", "zuozhuan"])
        self.assertEqual([row["source_family_id"] for row in dev], ["shijing"])
        self.assertFalse(
            {row["source_family_id"] for row in train}
            & {row["source_family_id"] for row in dev}
        )

    def test_rejects_unknown_or_blank_family(self):
        for family in ("", "missing"):
            with self.subTest(family=family), self.assertRaises(ValueError):
                partition_source_family_holdout(self.train, self.dev, family)

    def test_rejects_rows_without_family_identity(self):
        with self.assertRaisesRegex(ValueError, "source_family_id"):
            partition_source_family_holdout([{"text": "甲"}], self.dev, "zuozhuan")


if __name__ == "__main__":
    unittest.main()
