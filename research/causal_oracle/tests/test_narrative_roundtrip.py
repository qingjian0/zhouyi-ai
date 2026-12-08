import re
import unittest
from itertools import product

from finite_scm import Equation, FiniteBooleanSCM
from narrative_dataset import generate_cases


def evaluate_rule(expression, assignment):
    expression = expression.strip()
    inverted = expression.startswith("NOT(") and expression.endswith(")")
    if inverted:
        expression = expression[4:-1]
    inputs = [part.strip() for part in expression.split(" XOR ")]
    value = sum(bool(assignment[name]) for name in inputs) % 2 == 1
    return not value if inverted else value


def evaluate_narrative(sentence, assignment):
    one_input = re.fullmatch(
        r"(X\d+) is true exactly when (U\d+) is (true|false)\.",
        sentence,
    )
    if one_input:
        _, variable, truth = one_input.groups()
        return bool(assignment[variable]) == (truth == "true")

    two_inputs = re.fullmatch(
        r"(X\d+) is true exactly when an (odd|even) number of "
        r"(X\d+) and (U\d+) are true\.",
        sentence,
    )
    if two_inputs:
        _, parity, left, right = two_inputs.groups()
        odd = (bool(assignment[left]) + bool(assignment[right])) % 2 == 1
        return odd if parity == "odd" else not odd

    raise AssertionError(f"Unrecognized controlled narrative: {sentence}")


class NarrativeRoundTripTests(unittest.TestCase):
    def test_rule_and_narrative_encode_identical_truth_tables(self):
        for case in generate_cases(314159, 100):
            rule_lines = case["rule_representation"].splitlines()
            narrative_lines = [
                line.rstrip(".") + "."
                for line in case["narrative_representation"].split(
                    " The observed facts were:"
                )[0].split(". ")
            ]
            for index, record in enumerate(case["equations"]):
                rule_target, expression = rule_lines[index].split(" := ", 1)
                self.assertEqual(rule_target, record["target"])
                narrative = narrative_lines[index]
                inputs = record["parents"] + record["noise"]
                for bits in product((False, True), repeat=len(inputs)):
                    assignment = dict(zip(inputs, bits))
                    self.assertEqual(
                        evaluate_rule(expression, assignment),
                        evaluate_narrative(narrative, assignment),
                    )

    def test_serialized_mechanism_reproduces_oracle_answer(self):
        for case in generate_cases(271828, 100):
            equations = {}
            for record in case["equations"]:
                inputs = record["parents"] + record["noise"]
                outputs = tuple(
                    bool((index.bit_count() % 2) ^ int(record["invert"]))
                    for index in range(2 ** len(inputs))
                )
                equations[record["target"]] = Equation(
                    tuple(record["parents"]), tuple(record["noise"]), outputs
                )
            scm = FiniteBooleanSCM(tuple(case["exogenous"]), equations)
            result = scm.counterfactual(
                case["factual_observations"],
                case["intervention"],
                case["target"],
            )
            self.assertEqual(result.status, case["oracle"]["status"])
            self.assertEqual(result.positive_worlds, case["oracle"]["positive_worlds"])
            self.assertEqual(result.negative_worlds, case["oracle"]["negative_worlds"])
            self.assertEqual(result.compatible_worlds, case["oracle"]["compatible_worlds"])


if __name__ == "__main__":
    unittest.main()
