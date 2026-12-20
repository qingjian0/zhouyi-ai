import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.anc_omega_gradients import certified_implicit_vjp


@unittest.skipIf(torch is None, "install the optional model extra to run ANC-Ω tests")
class CertifiedImplicitVJPTests(unittest.TestCase):
    def test_adjoint_and_parameter_vjps_match_closed_form(self):
        alpha = 0.35
        a = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
        params = {"a": a, "b": b}

        def fixed_map(z, p):
            return 0.1 + alpha * torch.tanh(p["a"] * z + p["b"])

        with torch.no_grad():
            equilibrium = torch.tensor(0.1, dtype=torch.float64)
            for _ in range(2000):
                equilibrium = fixed_map(equilibrium, params)

        grads, adjoint, cert = certified_implicit_vjp(
            fixed_map, equilibrium, params, torch.ones_like(equilibrium),
            contraction_upper_bound=alpha * abs(float(a.detach())),
            tolerance=1e-11, max_iterations=512,
        )
        preactivation = a.detach() * equilibrium + b.detach()
        local = alpha * (1.0 - torch.tanh(preactivation).square())
        jacobian = local * a.detach()
        expected_adjoint = 1.0 / (1.0 - jacobian)
        expected_a = expected_adjoint * local * equilibrium
        expected_b = expected_adjoint * local

        self.assertTrue(cert.certified)
        self.assertLessEqual(cert.adjoint_error_bound_l2, 1e-11)
        self.assertAlmostEqual(float(adjoint), float(expected_adjoint), delta=2e-11)
        self.assertAlmostEqual(float(grads["a"]), float(expected_a), delta=2e-11)
        self.assertAlmostEqual(float(grads["b"]), float(expected_b), delta=2e-11)
        self.assertGreater(cert.parameter_gradient_error_bounds["a"], 0.0)
        self.assertGreater(cert.parameter_gradient_error_bounds["b"], 0.0)

    def test_parameter_vjp_error_bounds_cover_truncated_adjoint(self):
        alpha = 0.35
        a = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
        params = {"a": a, "b": b}

        def fixed_map(z, p):
            return 0.1 + alpha * torch.tanh(p["a"] * z + p["b"])

        with torch.no_grad():
            equilibrium = torch.tensor(0.1, dtype=torch.float64)
            for _ in range(2000):
                equilibrium = fixed_map(equilibrium, params)

        grads, _, cert = certified_implicit_vjp(
            fixed_map, equilibrium, params, torch.ones_like(equilibrium),
            contraction_upper_bound=alpha * abs(float(a.detach())),
            tolerance=10.0, max_iterations=1,
        )
        preactivation = a.detach() * equilibrium + b.detach()
        local = alpha * (1.0 - torch.tanh(preactivation).square())
        jacobian = local * a.detach()
        exact_adjoint = 1.0 / (1.0 - jacobian)
        exact_a = exact_adjoint * local * equilibrium
        exact_b = exact_adjoint * local

        self.assertTrue(cert.certified)
        self.assertLessEqual(
            abs(float(grads["a"] - exact_a)),
            cert.parameter_gradient_error_bounds["a"] + 1e-12,
        )
        self.assertLessEqual(
            abs(float(grads["b"] - exact_b)),
            cert.parameter_gradient_error_bounds["b"] + 1e-12,
        )

    def test_rejects_nonfinite_tolerance_and_noninteger_budget(self):
        p = torch.tensor(0.1, requires_grad=True)

        def fixed_map(z, params):
            return params["p"] * torch.tanh(z)

        for tolerance in (float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "tolerance"):
                certified_implicit_vjp(
                    fixed_map, torch.zeros(()), {"p": p}, torch.ones(()),
                    contraction_upper_bound=0.1, tolerance=tolerance,
                )
        with self.assertRaisesRegex(ValueError, "max_iterations"):
            certified_implicit_vjp(
                fixed_map, torch.zeros(()), {"p": p}, torch.ones(()),
                contraction_upper_bound=0.1, max_iterations=1.5,
            )

    def test_rejects_invalid_contraction_bound(self):
        p = torch.tensor(0.1, requires_grad=True)

        def fixed_map(z, params):
            return params["p"] * torch.tanh(z)

        with self.assertRaisesRegex(ValueError, "contraction_upper_bound"):
            certified_implicit_vjp(
                fixed_map, torch.zeros(()), {"p": p}, torch.ones(()),
                contraction_upper_bound=1.0,
            )


if __name__ == "__main__":
    unittest.main()
