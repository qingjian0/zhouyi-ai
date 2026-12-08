import unittest

from finite_scm import Equation, FiniteBooleanSCM
from active_experiment import Experiment, diagnose_experiment_set


def direct():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, True)),
    })


def constant_false():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, False)),
    })


class ExperimentDecisionContractTests(unittest.TestCase):
    def test_robust_discrimination_is_reported_separately(self):
        diagnosis = diagnose_experiment_set(
            {"direct": direct(), "constant": constant_false()},
            [Experiment.create({"X": True}, "Y")],
        )
        self.assertEqual(diagnosis.status, "ROBUST_DISCRIMINATION_AVAILABLE")
        self.assertEqual(diagnosis.feasible_count, 1)
        self.assertEqual(diagnosis.recommended.worst_case_eliminated, 1)

    def test_outcome_conditional_information_is_not_called_robust(self):
        uncertain = FiniteBooleanSCM(("U",), {
            "X": Equation((), (), (False,)),
            "Y": Equation(("X", "U"), (), (False, True, True, False)),
        })
        diagnosis = diagnose_experiment_set(
            {"uncertain": uncertain, "direct": direct()},
            [Experiment.create({"X": True}, "Y")],
        )
        self.assertEqual(diagnosis.status, "OUTCOME_CONDITIONAL_INFORMATION")
        self.assertFalse(diagnosis.recommended.is_robustly_discriminating)
        self.assertTrue(diagnosis.recommended.is_potentially_discriminating)

    def test_no_information_is_scoped_to_the_supplied_action_set(self):
        diagnosis = diagnose_experiment_set(
            {"direct": direct(), "constant": constant_false()},
            [Experiment.create({"X": False}, "Y")],
        )
        self.assertEqual(diagnosis.status, "NO_DISCRIMINATING_EXPERIMENT")
        self.assertIsNone(diagnosis.recommended)

    def test_budget_exhaustion_is_not_non_identifiability(self):
        diagnosis = diagnose_experiment_set(
            {"direct": direct(), "constant": constant_false()},
            [Experiment.create({"X": True}, "Y", cost=2)],
            budget=1,
        )
        self.assertEqual(diagnosis.status, "NO_FEASIBLE_EXPERIMENT")
        self.assertIsNone(diagnosis.recommended)


if __name__ == "__main__":
    unittest.main()
