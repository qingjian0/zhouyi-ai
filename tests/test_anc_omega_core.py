import unittest

from prototype.anc_omega_core import (
    ANCError,
    solve_broyden,
    solve_contractive_fixed_point,
    solve_implicit_adjoint,
    solve_newton,
    unrolled_reverse_gradient,
)


class ANCOmegaCoreTests(unittest.TestCase):
    def test_contraction_certificate_bounds_scalar_error(self):
        result = solve_contractive_fixed_point(
            lambda h: (0.5 * h[0] + 1.0,), (0.0,),
            contraction_bound=0.5, tolerance=1e-9,
        )
        self.assertTrue(result.certified)
        self.assertLessEqual(result.error_bound, 1e-9)
        self.assertLessEqual(abs(result.state[0] - 2.0), result.error_bound + 1e-12)

    def test_contraction_certificate_vector(self):
        result = solve_contractive_fixed_point(
            lambda h: (0.2 * h[0] + 0.1, 0.3 * h[1] - 0.2),
            (0.0, 0.0), contraction_bound=0.3, tolerance=1e-8,
        )
        self.assertTrue(result.certified)
        self.assertLessEqual(result.error_bound, 1e-8)

    def test_bad_contraction_bound_rejected(self):
        with self.assertRaises(ANCError):
            solve_contractive_fixed_point(lambda h: h, (1.0,), contraction_bound=1.0)

    def test_iteration_limit_does_not_claim_certificate(self):
        result = solve_contractive_fixed_point(
            lambda h: (0.9 * h[0] + 1.0,), (0.0,),
            contraction_bound=0.9, tolerance=1e-12, max_iterations=1,
        )
        self.assertFalse(result.certified)

    def test_implicit_adjoint_matches_scalar_closed_form(self):
        result = solve_implicit_adjoint(
            ((0.5,),), ((2.0,),), (1.0,), contraction_bound=0.5,
        )
        self.assertTrue(result.certified)
        self.assertAlmostEqual(result.adjoint[0], 2.0)
        self.assertAlmostEqual(result.gradient[0], 4.0)
        self.assertLessEqual(result.gradient_error_bound, 1e-10)

    def test_unrolled_reverse_gradient_exact_for_finite_chain(self):
        grad = unrolled_reverse_gradient(
            [((0.5,),), ((0.5,),)], [((2.0,),), ((2.0,),)], (1.0,),
        )
        self.assertAlmostEqual(grad[0], 3.0)

    def test_newton_solves_quadratic_root(self):
        result = solve_newton(
            lambda x: (x[0] * x[0] - 2.0,),
            lambda x: ((2.0 * x[0],),), (1.0,),
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.state[0], 2 ** 0.5, places=7)

    def test_broyden_solves_linear_system(self):
        result = solve_broyden(
            lambda x: (2.0 * x[0] + x[1] - 5.0, x[0] + 3.0 * x[1] - 6.0),
            ((2.0, 0.0), (0.0, 3.0)), (0.0, 0.0),
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.state[0], 1.8, places=7)
        self.assertAlmostEqual(result.state[1], 1.4, places=7)


if __name__ == "__main__":
    unittest.main()
