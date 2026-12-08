import unittest

from finite_scm import Equation, FiniteBooleanSCM
from narrative_dataset import generate_diagnostic_triad


class DiagnosticTriadTests(unittest.TestCase):
    def test_same_mechanism_produces_yes_no_unknown(self):
        for triad in (
            generate_diagnostic_triad(41, index)
            for index in range(100)
        ):
            variants = triad["variants"]
            self.assertEqual(set(variants), {"yes", "no", "unknown"})
            self.assertEqual(variants["yes"]["oracle"]["status"], "DETERMINATE_TRUE")
            self.assertEqual(variants["no"]["oracle"]["status"], "DETERMINATE_FALSE")
            self.assertEqual(
                variants["unknown"]["oracle"]["status"],
                "EVIDENCE_UNDERDETERMINED",
            )
            self.assertEqual(
                variants["yes"]["factual_observations"],
                variants["no"]["factual_observations"],
            )
            self.assertNotEqual(
                variants["yes"]["intervention"],
                variants["no"]["intervention"],
            )
            self.assertEqual(
                variants["yes"]["intervention"],
                variants["unknown"]["intervention"],
            )
            target = variants["yes"]["target"]
            self.assertIn(target, variants["yes"]["factual_observations"])
            self.assertNotIn(target, variants["unknown"]["factual_observations"])
            self.assertTrue(triad["provenance"]["same_mechanism"])
            self.assertTrue(
                triad["provenance"]["unknown_created_by_critical_evidence_removal"]
            )
            self.assertFalse(triad["provenance"]["probabilities_inferred"])

    def test_serialized_mechanism_reproduces_all_three_oracles(self):
        for triad in (
            generate_diagnostic_triad(2026, index)
            for index in range(40)
        ):
            equations = {}
            for record in triad["equations"]:
                inputs = record["parents"] + record["noise"]
                outputs = tuple(
                    bool((index.bit_count() % 2) ^ int(record["invert"]))
                    for index in range(2 ** len(inputs))
                )
                equations[record["target"]] = Equation(
                    tuple(record["parents"]), tuple(record["noise"]), outputs
                )
            scm = FiniteBooleanSCM(tuple(triad["exogenous"]), equations)
            for variant in triad["variants"].values():
                result = scm.counterfactual(
                    variant["factual_observations"],
                    variant["intervention"],
                    variant["target"],
                )
                oracle = variant["oracle"]
                self.assertEqual(result.status, oracle["status"])
                self.assertEqual(result.positive_worlds, oracle["positive_worlds"])
                self.assertEqual(result.negative_worlds, oracle["negative_worlds"])
                self.assertEqual(result.compatible_worlds, oracle["compatible_worlds"])

    def test_generation_is_deterministic_and_limits_are_checked(self):
        self.assertEqual(
            generate_diagnostic_triad(8, 3),
            generate_diagnostic_triad(8, 3),
        )
        self.assertNotEqual(
            generate_diagnostic_triad(8, 3),
            generate_diagnostic_triad(9, 3),
        )
        with self.assertRaises(ValueError):
            generate_diagnostic_triad(1, 0, max_exogenous=1)
        with self.assertRaises(ValueError):
            generate_diagnostic_triad(1, 0, max_endogenous=9)


if __name__ == "__main__":
    unittest.main()
