import unittest

from controlled_narrative_parser import (
    NarrativeParseError,
    parse_controlled_narrative,
)
from narrative_dataset import generate_cases, generate_diagnostic_triad


class ControlledNarrativeParserTests(unittest.TestCase):
    def test_parses_paired_rule_narratives_and_matches_oracle(self):
        for case in generate_cases(1234, 100):
            parsed = parse_controlled_narrative(case["narrative_representation"])
            self.assertEqual(parsed.result.status, case["oracle"]["status"])
            self.assertEqual(
                parsed.result.positive_worlds, case["oracle"]["positive_worlds"]
            )
            self.assertEqual(
                parsed.result.negative_worlds, case["oracle"]["negative_worlds"]
            )
            self.assertEqual(
                parsed.result.compatible_worlds, case["oracle"]["compatible_worlds"]
            )

    def test_parses_same_mechanism_yes_no_unknown_triads(self):
        for triad in (
            generate_diagnostic_triad(4321, index)
            for index in range(100)
        ):
            for variant in triad["variants"].values():
                parsed = parse_controlled_narrative(
                    variant["narrative_representation"]
                )
                oracle = variant["oracle"]
                self.assertEqual(parsed.result.status, oracle["status"])
                self.assertEqual(parsed.result.positive_worlds, oracle["positive_worlds"])
                self.assertEqual(parsed.result.negative_worlds, oracle["negative_worlds"])
                self.assertEqual(parsed.result.compatible_worlds, oracle["compatible_worlds"])

    def test_unsupported_language_fails_closed(self):
        case = generate_cases(77, 1)[0]
        unsupported = case["narrative_representation"].replace(
            "is true exactly when", "might be true when", 1
        )
        with self.assertRaises(NarrativeParseError):
            parse_controlled_narrative(unsupported)

    def test_missing_evidence_or_action_sections_fail_closed(self):
        case = generate_cases(77, 1)[0]
        text = case["narrative_representation"]
        with self.assertRaises(NarrativeParseError):
            parse_controlled_narrative(text.replace("The observed facts were:", "Facts:", 1))
        with self.assertRaises(NarrativeParseError):
            parse_controlled_narrative(text.replace("Suppose an intervention had set", "Maybe set", 1))


if __name__ == "__main__":
    unittest.main()
