import unittest

from finite_scm import (
    Equation,
    FiniteBooleanSCM,
    NoCompatibleWorlds,
    SCMError,
)


class FiniteSCMTests(unittest.TestCase):
    def test_intervention_replaces_equation_not_observation(self):
        # X := U; Y := X. Observing X=0 does not imply do(X=1) is impossible.
        scm = FiniteBooleanSCM(
            exogenous=("U",),
            equations={
                "X": Equation((), ("U",), (False, True)),
                "Y": Equation(("X",), (), (False, True)),
            },
        )
        factual = scm.evaluate({"U": False})
        intervened = scm.evaluate({"U": False}, {"X": True})
        self.assertEqual(factual["Y"], False)
        self.assertEqual(intervened["Y"], True)

    def test_counterfactual_preserves_same_exogenous_state(self):
        # X := U; Y := X XOR U. Given X=1, U must be 1.
        # Under do(X=0), keep U=1, so Y_cf=1.
        scm = FiniteBooleanSCM(
            exogenous=("U",),
            equations={
                "X": Equation((), ("U",), (False, True)),
                # Y := X XOR U, table ordered 00, 01, 10, 11.
                "Y": Equation(("X", "U"), (), (False, True, True, False)),
            },
        )
        result = scm.counterfactual({"X": True}, {"X": False}, "Y")
        self.assertEqual(result.status, "DETERMINATE_TRUE")
        self.assertEqual(result.positive_worlds, 1)
        self.assertEqual(result.negative_worlds, 0)

    def test_unknown_means_multiple_compatible_counterfactual_outcomes(self):
        # X := U1; Y := X XOR U2. Observing X=0 leaves U2 unconstrained.
        scm = FiniteBooleanSCM(
            exogenous=("U1", "U2"),
            equations={
                "X": Equation((), ("U1",), (False, True)),
                "Y": Equation(("X", "U2"), (), (False, True, True, False)),
            },
        )
        result = scm.counterfactual({"X": False}, {"X": True}, "Y")
        self.assertEqual(result.status, "EVIDENCE_UNDERDETERMINED")
        self.assertEqual(result.compatible_worlds, 2)
        self.assertEqual(result.positive_worlds, 1)
        self.assertEqual(result.negative_worlds, 1)

    def test_critical_evidence_can_turn_determinate_into_unknown(self):
        # Y := X XOR U. With X=0 and Y=0, U=0 is identified.
        # Removing Y leaves U unconstrained, so do(X=1) has mixed outcomes.
        scm = FiniteBooleanSCM(
            exogenous=("U",),
            equations={
                "X": Equation((), (), (False,)),
                "Y": Equation(("X", "U"), (), (False, True, True, False)),
            },
        )
        full = scm.counterfactual({"X": False, "Y": False}, {"X": True}, "Y")
        partial = scm.counterfactual({"X": False}, {"X": True}, "Y")
        self.assertEqual(full.status, "DETERMINATE_TRUE")
        self.assertEqual(partial.status, "EVIDENCE_UNDERDETERMINED")

    def test_inconsistent_factual_evidence_is_not_unknown(self):
        scm = FiniteBooleanSCM(
            exogenous=(),
            equations={"X": Equation((), (), (False,))},
        )
        with self.assertRaises(NoCompatibleWorlds):
            scm.abduct({"X": True})

    def test_endogenous_noise_dependency_is_rejected(self):
        # A noise input is an exogenous disturbance, not a hidden endogenous edge.
        # Any endogenous dependency must be declared in parents for DAG ordering.
        with self.assertRaisesRegex(SCMError, "Noise variables must be exogenous"):
            FiniteBooleanSCM(
                exogenous=("U",),
                equations={
                    "A": Equation((), ("B",), (False, True)),
                    "B": Equation((), ("U",), (False, True)),
                },
            )

    def test_cycle_is_rejected(self):
        with self.assertRaises(SCMError):
            FiniteBooleanSCM(
                exogenous=(),
                equations={
                    "A": Equation(("B",), (), (False, True)),
                    "B": Equation(("A",), (), (False, True)),
                },
            )

    def test_unsupported_intervention_is_rejected(self):
        scm = FiniteBooleanSCM(
            exogenous=(),
            equations={"X": Equation((), (), (False,))},
        )
        with self.assertRaises(SCMError):
            scm.evaluate({}, {"MISSING": True})


if __name__ == "__main__":
    unittest.main()
