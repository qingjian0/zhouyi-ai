import unittest
try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.anc_omega_adjoint import AdjointConfig, solve_contractive_adjoint


@unittest.skipIf(torch is None, "install the optional model extra to run ANC-Ω tests")
class ContractiveAdjointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)

    def test_residual_bound_covers_exact_linear_adjoint(self):
        matrix = torch.tensor([[0.20, 0.10], [-0.05, 0.25]], dtype=torch.float64)
        q = float(torch.linalg.matrix_norm(matrix, ord=2)) + 1e-12
        rhs = torch.tensor([1.0, -0.5], dtype=torch.float64)
        result = solve_contractive_adjoint(
            lambda value: matrix.T @ value, rhs, contraction_upper_bound=q,
            config=AdjointConfig(max_iterations=256, tolerance=1e-10))
        exact = torch.linalg.solve(torch.eye(2, dtype=torch.float64) - matrix.T, rhs)
        actual_error = torch.linalg.vector_norm(result["adjoint"] - exact).item()
        report = result["report"]
        self.assertTrue(report["certified"])
        self.assertLessEqual(actual_error, report["adjoint_error_bound_l2"] + 1e-12)
        self.assertLessEqual(report["adjoint_error_bound_l2"], 1e-10)
        self.assertFalse(report["parameter_gradient_error_certified"])

    def test_noncontractive_bound_is_not_certified(self):
        rhs = torch.ones(3)
        result = solve_contractive_adjoint(lambda value: value, rhs, contraction_upper_bound=1.0)
        self.assertFalse(result["report"]["certified"])
        self.assertEqual(result["report"]["reason"], "noncontractive_bound")
        self.assertTrue(torch.equal(result["adjoint"], rhs))

    def test_iteration_budget_exhaustion_is_explicit(self):
        matrix = torch.tensor([[0.85]], dtype=torch.float64)
        rhs = torch.ones(1, dtype=torch.float64)
        result = solve_contractive_adjoint(
            lambda value: matrix.T @ value, rhs, contraction_upper_bound=0.85,
            config=AdjointConfig(max_iterations=1, tolerance=1e-12))
        self.assertFalse(result["report"]["certified"])
        self.assertEqual(result["report"]["reason"], "iteration_budget_exhausted")
        self.assertGreater(result["report"]["adjoint_error_bound_l2"], 1e-12)

    def test_rejects_nonfinite_rhs_and_invalid_bound(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            solve_contractive_adjoint(lambda value: value * 0, torch.tensor([float("nan")]), contraction_upper_bound=0.5)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            solve_contractive_adjoint(lambda value: value * 0, torch.ones(1), contraction_upper_bound=-0.1)

    def test_rejects_bad_vjp_shape(self):
        with self.assertRaisesRegex(ValueError, "matching grad_output"):
            solve_contractive_adjoint(lambda value: torch.zeros(2), torch.ones(3), contraction_upper_bound=0.5)


if __name__ == "__main__":
    unittest.main()
