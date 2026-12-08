import unittest

from finite_scm import Equation, FiniteBooleanSCM, SCMError
from active_experiment import (\n    Experiment, choose_experiment, diagnose_experiment_set, score_experiment\n)


def direct():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, True)),
    })


def flat():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, False)),
    })


class ActiveExperimentTests(unittest.TestCase):
    def setUp(self):
        self.models = {"direct": direct(), "flat": flat()}

    def test_intervention_separates_competing_mechanisms(self):
        experiment = Experiment.create({"X": True}, "Y")
        score = score_experiment(self.models, experiment)
        self.assertEqual(score.worst_case_remaining, 1)
        self.assertEqual(score.worst_case_eliminated, 1)
        self.assertEqual(score.pairwise_survivors, 0)
        self.assertEqual(dict(score.outcome_support), {
            False: ("flat",), True: ("direct",)
        })

    def test_minimax_selector_prefers_informative_experiment(self):
        uninformative = Experiment.create({"X": False}, "Y")
        informative = Experiment.create({"X": True}, "Y")
        result = choose_experiment(self.models, [uninformative, informative])
        self.assertEqual(result.experiment, informative)

    def test_cost_efficiency_breaks_equal_information_tie(self):
        expensive = Experiment.create({"X": True}, "Y", cost=5)
        cheap = Experiment.create({"X": True}, "Y", cost=1)
        result = choose_experiment(self.models, [expensive, cheap])
        self.assertEqual(result.experiment, cheap)
        self.assertEqual(result.elimination_per_cost, 1.0)

    def test_hard_budget_filters_unaffordable_experiments(self):
        expensive = Experiment.create({"X": True}, "Y", cost=5)
        cheap = Experiment.create({"X": True}, "Y", cost=1)
        result = choose_experiment(self.models, [expensive, cheap], budget=1)
        self.assertEqual(result.experiment, cheap)
        with self.assertRaises(SCMError):
            choose_experiment(self.models, [expensive], budget=1)

    def test_unknown_exogenous_state_remains_set_valued(self):
        uncertain = FiniteBooleanSCM(("U",), {
            "X": Equation((), (), (False,)),
            "Y": Equation(("X", "U"), (), (False, True, True, False)),
        })
        result = score_experiment(
            {"uncertain": uncertain, "direct": direct()},
            Experiment.create({"X": True}, "Y"),
        )
        self.assertEqual(result.worst_case_remaining, 2)
        self.assertEqual(result.best_case_remaining, 1)
        self.assertEqual(result.worst_case_eliminated, 0)
        self.assertEqual(result.best_case_eliminated, 1)
        self.assertTrue(result.is_potentially_discriminating)
        self.assertFalse(result.is_robustly_discriminating)
        self.assertEqual(result.outcome_support, (
            (False, ("uncertain",)),
            (True, ("direct", "uncertain")),
        ))

    def test_rejects_invalid_candidate_intervention(self):
        with self.assertRaises(SCMError):
            score_experiment(
                self.models, Experiment.create({"MISSING": True}, "Y")
            )

    def test_rejects_invalid_cost_and_budget(self):
        for cost in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(SCMError):
                Experiment.create({"X": True}, "Y", cost=cost)
        with self.assertRaises(SCMError):
            choose_experiment(
                self.models, [Experiment.create({"X": True}, "Y")], budget=0
            )

    def test_experiment_set_diagnosis_distinguishes_robust_and_conditional_value(self):
        robust = diagnose_experiment_set(
            self.models, [Experiment.create({"X": True}, "Y")]
        )
        self.assertEqual(robust.status, "ROBUST_DISCRIMINATION_AVAILABLE")
        self.assertEqual(robust.robustly_discriminating_count, 1)

        uncertain = FiniteBooleanSCM(("U",), {
            "X": Equation((), (), (False,)),
            "Y": Equation(("X", "U"), (), (False, True, True, False)),
        })
        conditional = diagnose_experiment_set(
            {"uncertain": uncertain, "direct": direct()},
            [Experiment.create({"X": True}, "Y")],
        )
        self.assertEqual(conditional.status, "OUTCOME_CONDITIONAL_INFORMATION")
        self.assertEqual(conditional.recommended.worst_case_eliminated, 0)
        self.assertEqual(conditional.recommended.best_case_eliminated, 1)

    def test_experiment_set_diagnosis_does_not_overclaim_equivalence(self):
        no_information = diagnose_experiment_set(
            self.models, [Experiment.create({"X": False}, "Y")]
        )
        self.assertEqual(no_information.status, "NO_DISCRIMINATING_EXPERIMENT")
        self.assertIsNone(no_information.recommended)

        no_budget = diagnose_experiment_set(
            self.models, [Experiment.create({"X": True}, "Y", cost=2)], budget=1
        )
        self.assertEqual(no_budget.status, "NO_FEASIBLE_EXPERIMENT")

    def test_requires_multiple_models_and_nonempty_experiments(self):
        with self.assertRaises(SCMError):
            choose_experiment(
                {"only": direct()}, [Experiment.create({"X": True}, "Y")]
            )
        with self.assertRaises(SCMError):
            choose_experiment(self.models, [])


if __name__ == "__main__":
    unittest.main()
