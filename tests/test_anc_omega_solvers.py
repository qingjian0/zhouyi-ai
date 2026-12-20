import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.anc_omega_solvers import solve_fixed_point


@unittest.skipIf(torch is None, "install the optional model extra to run ANC-Ω tests")
class SafeguardedFixedPointSolverTests(unittest.TestCase):
    def test_newton_accelerates_contractive_picard_and_certifies(self):
        alpha = 0.6
        weight = torch.tensor(0.7, dtype=torch.float64)

        def fixed_map(z):
            return 0.2 + alpha * torch.tanh(weight * z)

        initial = torch.zeros((), dtype=torch.float64)
        picard, p_report = solve_fixed_point(
            fixed_map, initial, method="picard", tolerance=1e-10,
            max_iterations=256, contraction_upper_bound=alpha * float(weight),
        )
        newton, n_report = solve_fixed_point(
            fixed_map, initial, method="newton", tolerance=1e-10,
            max_iterations=32, contraction_upper_bound=alpha * float(weight),
        )
        self.assertTrue(p_report.certified)
        self.assertTrue(n_report.certified)
        self.assertTrue(n_report.converged)
        self.assertLess(n_report.iterations, p_report.iterations)
        self.assertLessEqual(n_report.forward_error_bound_l2, 1e-10)
        self.assertLessEqual(float(torch.abs(newton - picard)), 2e-10)

    def test_uncertified_solver_reports_no_certificate(self):
        def fixed_map(z):
            return 1.2 * torch.tanh(z) + 0.1

        _, report = solve_fixed_point(
            fixed_map, torch.zeros(2, dtype=torch.float64),
            method="newton", tolerance=1e-8, max_iterations=20,
        )
        self.assertIsNone(report.contraction_upper_bound)
        self.assertFalse(report.certified)

    def test_rejects_invalid_method(self):
        with self.assertRaisesRegex(ValueError, "method"):
            solve_fixed_point(lambda z: z, torch.zeros(()), method="broyden")


if __name__ == "__main__":
    unittest.main()
