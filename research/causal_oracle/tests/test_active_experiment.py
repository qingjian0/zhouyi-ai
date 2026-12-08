import unittest

from finite_scm import Equation, FiniteBooleanSCM, SCMError
from active_experiment import Experiment, choose_experiment, score_experiment


def direct():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, True)),
    })


def inverted():
    return FiniteBooleanSCM((), {
        "X": Equation((), (), (False,)),
        "Y": Equation(("X",), (), (False, False)),
    })


class ActiveExperimentTests(unittest.TestCase):
    def test_intervention_separates_competing_mechanisms(self):
        models = {"direct": direct(), "inverted": inverted()}
        experiment = Experiment.create({"X": True}, "Y")
        score = score_experiment(models, experiment)
        self.assertEqual(score.worst_case_remaining, 1)
        self.assertEqual(score.pairwise_survivors, 0)
        self.assertEqual(dict(score.outcome_support), {
            False: ("inverted",), True: ("direct",)
        })

    def test_minimax_selector_prefers_informative_experiment(self):
        models = {"direct": direct(), "inverted": inverted()}
        uninformative = Experiment.create({"X": False}, "Y")
        informative = Experiment.create({"X": True}, "Y")
        result = choose_experiment(models, [uninformative, informative])
        self.assertEqual(result.experiment, informative)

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
        self.assertEqual(result.outcome_support, (
            (False, ("uncertain",)),
            (True, ("direct", "uncertain")),
        ))

    def test_rejects_invalid_candidate_intervention(self):
        with self.assertRaises(SCMError):
            score_experiment(
                {"a": direct(), "b": inverted()},
                Experiment.create({"MISSING": True}, "Y"),
            )

    def test_requires_multiple_models_and_nonempty_experiments(self):
        with self.assertRaises(SCMError):
            choose_experiment({"only": direct()}, [Experiment.create({"X": True}, "Y")])
        with self.assertRaises(SCMError):
            choose_experiment({"a": direct(), "b": inverted()}, [])


if __name__ == "__main__":
    unittest.main()
