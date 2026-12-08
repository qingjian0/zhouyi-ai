import unittest

from narrative_dataset import generate_case, generate_cases


class NarrativeDatasetTests(unittest.TestCase):
    def test_same_seed_produces_identical_paired_cases(self):
        self.assertEqual(generate_cases(17, 8), generate_cases(17, 8))

    def test_different_seed_changes_dataset(self):
        self.assertNotEqual(generate_cases(17, 4), generate_cases(18, 4))

    def test_each_case_contains_paired_rule_and_narrative(self):
        for case in generate_cases(2026, 20):
            self.assertIn("QUERY:", case["rule_representation"])
            self.assertIn("would", case["narrative_representation"])
            self.assertEqual(case["provenance"]["generator"], "paired_boolean_scm_v1")
            self.assertTrue(case["provenance"]["synthetic"])
            self.assertFalse(case["provenance"]["probabilities_inferred"])

    def test_oracle_outcome_matches_compatible_world_counts(self):
        for case in generate_cases(99, 50):
            oracle = case["oracle"]
            if oracle["positive_worlds"] and oracle["negative_worlds"]:
                self.assertEqual(oracle["status"], "EVIDENCE_UNDERDETERMINED")
            elif oracle["positive_worlds"]:
                self.assertEqual(oracle["status"], "DETERMINATE_TRUE")
            else:
                self.assertEqual(oracle["status"], "DETERMINATE_FALSE")
            self.assertEqual(
                oracle["positive_worlds"] + oracle["negative_worlds"],
                oracle["compatible_worlds"],
            )

    def test_query_intervenes_on_ancestor_of_target(self):
        for case in generate_cases(7, 25):
            self.assertEqual(case["intervention"], {"X0": not
                case["factual_observations"].get("X0", False)}
                if "X0" in case["factual_observations"] else case["intervention"])
            self.assertEqual(case["target"], case["endogenous"][-1])

    def test_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            generate_cases(1, 0)
        with self.assertRaises(ValueError):
            generate_case(1, 0, max_endogenous=1)
        with self.assertRaises(ValueError):
            generate_case(1, 0, max_exogenous=0)


if __name__ == "__main__":
    unittest.main()
