import unittest
import torch

from prototype.anc_latent_control import ANCLatentOptimalController


class ANCLatentOptimalControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)

    def test_contractively_normalized_dynamics_and_bounded_actions(self):
        model = ANCLatentOptimalController(8, horizon=6, max_action=0.7)
        result = model(torch.randn(3, 8) * 3, torch.zeros(3, 8))
        self.assertTrue(result["certificate"]["stability_certified"])
        self.assertLessEqual(float(torch.linalg.matrix_norm(model._matrices()[0], ord=2)), 0.95001)
        self.assertLessEqual(float(result["actions"].abs().max()), 0.70001)

    def test_planning_reduces_error_on_controlled_fixture(self):
        model = ANCLatentOptimalController(4, horizon=10, max_action=1.0)
        state, goal = torch.full((2, 4), 2.0), torch.zeros(2, 4)
        result = model(state, goal)
        self.assertLess(float(result["terminal_error"]), float(torch.linalg.vector_norm(state-goal, dim=-1).mean()))

    def test_zero_error_has_zero_control(self):
        model = ANCLatentOptimalController(5, horizon=4)
        zero = torch.zeros(2, 5)
        result = model(zero, zero)
        self.assertLess(float(result["actions"].abs().max()), 1e-7)
        self.assertLess(float(result["terminal_error"]), 1e-7)

    def test_gradient_flows_through_planner(self):
        model = ANCLatentOptimalController(6, horizon=4)
        state = torch.randn(2, 6, requires_grad=True)
        goal = torch.randn(2, 6)
        result = model(state, goal)
        (result["planning_cost"] + result["terminal_error"]).backward()
        self.assertIsNotNone(state.grad)
        self.assertIsNotNone(model.raw_transition.grad)
        self.assertTrue(torch.isfinite(model.raw_transition.grad).all())

    def test_invalid_inputs_rejected(self):
        with self.assertRaisesRegex(ValueError, "horizon"):
            ANCLatentOptimalController(4, horizon=0)
        model = ANCLatentOptimalController(4)
        with self.assertRaisesRegex(ValueError, "finite"):
            model(torch.full((1, 4), float("nan")), torch.zeros(1, 4))


if __name__ == "__main__":
    unittest.main()
