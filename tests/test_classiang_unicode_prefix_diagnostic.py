import unittest

from prototype.classiang_unicode_prefix_diagnostic import longest_known_span
from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary


class UnicodePrefixDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = UnicodeCharacterVocabulary(("甲", "乙", "丙", "丁"))

    def test_longest_known_span_returns_earliest_longest_contiguous_run(self):
        self.assertEqual(
            longest_known_span("甲乙未知丙丁", self.vocabulary, max_chars=8),
            "甲乙",
        )
        self.assertEqual(
            longest_known_span("未知甲乙丙丁未知", self.vocabulary, max_chars=8),
            "甲乙丙丁",
        )

    def test_unknown_characters_are_never_in_known_only_prompt(self):
        result = longest_known_span("甲未知乙丙丁", self.vocabulary, max_chars=8)
        self.assertTrue(result)
        self.assertTrue(all(char in self.vocabulary.char_to_id for char in result))

    def test_short_or_missing_known_runs_are_rejected(self):
        self.assertIsNone(
            longest_known_span("未知", self.vocabulary, max_chars=8, min_chars=2),
        )
        with self.assertRaises(ValueError):
            longest_known_span("甲", self.vocabulary, max_chars=0)


if __name__ == "__main__":
    unittest.main()
