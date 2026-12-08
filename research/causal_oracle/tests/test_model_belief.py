import unittest

from finite_scm import Equation, FiniteBooleanSCM
from active_experiment import Experiment
from model_belief import ModelBelief, NoCompatibleModels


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


class ModelBeliefTests(unittest.TestCase):
    def test_observation_eliminates_incompatible_mechanism(self):
        belief = ModelBelief.from_models({"direct": direct(), "flat": flat()})
        updated = belief.update(Experiment.create({"X": True}, "Y"), True)
        self.assertEqual(updated.model_names, ("direct",))
        self.assertEqual(updated.eliminated, ("flat",))
        self.assertEqual(len(updated.history), 1)
        self.assertEqual(belief.model_names, ("direct", "flat"))

    def test_ambiguous_model_is_retained_when_outcome_is_possible(self):
        uncertain = FiniteBooleanSCM(("U",), {
            "X": Equation((), (), (False,)),
            "Y": Equation(("X", "U"), (), (False, True, True, False)),
        })
        belief = ModelBelief.from_models({"uncertain": uncertain, "direct": direct()})
        updated = belief.update(Experiment.create({"X": True}, "Y"), True)
        self.assertEqual(updated.model_names, ("direct", "uncertain"))

    def test_contradictory_evidence_fails_closed(self):
        belief = ModelBelief.from_models({"direct": direct(), "flat": flat()})
        with self.assertRaises(NoCompatibleModels):
            belief.update(Experiment.create({"X": True}, "Y"), False)

    def test_invalid_observation_type_rejected(self):
        belief = ModelBelief.from_models({"direct": direct()})
        with self.assertRaises(ValueError):
            belief.update(Experiment.create({"X": True}, "Y"), 1)


if __name__ == "__main__":
    unittest.main()
