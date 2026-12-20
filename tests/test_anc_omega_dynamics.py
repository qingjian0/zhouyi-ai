import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.anc_omega_dynamics import ANCConfig, ANCImplicitCell


@unittest.skipIf(torch is None, "install the optional model extra to run ANC-Ω tests")
class ANCImplicitDynamicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)

    def test_contracting_cell_returns_forward_certificate(self):
        cell = ANCImplicitCell(ANCConfig(width=8, alpha=0.5, max_iterations=160, tolerance=1e-4))
        state = torch.randn(3, 8)
        x = torch.randn(3, 8)
        result = cell(state, x)
        self.assertTrue(result["report"]["certified"])
        self.assertLess(result["report"]["contraction_upper_bound"], 1.0)
        self.assertLessEqual(result["report"]["forward_error_bound_l2_max"], 1e-4)
        self.assertFalse(result["report"]["fallback_used"])
        self.assertTrue(result["report"]["adaptive_early_stop"])
        self.assertLess(result["report"]["iterations"], 160)

    def test_forward_error_bound_covers_reference_solution(self):
        cell = ANCImplicitCell(ANCConfig(width=5, alpha=0.5, max_iterations=160, tolerance=1e-4))
        state = torch.randn(2, 5)
        x = torch.randn(2, 5)
        result = cell(state, x)
        self.assertTrue(result["report"]["certified"])
        with torch.no_grad():
            drive = cell.input_map(x) + cell.context_map(torch.zeros_like(state))
            z_ref = state.clone()
            for _ in range(2000):
                z_ref = state + cell.config.alpha * torch.tanh(cell.state_map(z_ref) + drive)
            actual = torch.linalg.vector_norm(result["state"] - z_ref, dim=-1).max().item()
        self.assertLessEqual(actual, result["report"]["forward_error_bound_l2_max"] + 2e-6)

    def test_noncontractive_cell_uses_exact_explicit_fallback(self):
        cell = ANCImplicitCell(ANCConfig(width=4, alpha=1.0, max_iterations=4))
        with torch.no_grad():
            cell.state_map.weight.copy_(torch.eye(4) * 2.0)
        state = torch.randn(2, 4, requires_grad=True)
        x = torch.randn(2, 4, requires_grad=True)
        result = cell(state, x)
        self.assertTrue(result["report"]["fallback_used"])
        self.assertFalse(result["report"]["certified"])
        self.assertEqual(result["report"]["execution"], "explicit_fallback")
        result["state"].sum().backward()
        self.assertIsNotNone(state.grad)
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(state.grad).all())

    def test_gradient_matches_finite_difference_for_executed_solver(self):
        cell = ANCImplicitCell(ANCConfig(width=3, alpha=0.4, max_iterations=100, tolerance=1e-4))
        state = torch.randn(1, 3)
        x = torch.randn(1, 3, requires_grad=True)
        output = cell(state, x)["state"].sum()
        grad = torch.autograd.grad(output, x)[0][0, 0].item()
        eps = 1e-3
        with torch.no_grad():
            plus = x.detach().clone(); plus[0, 0] += eps
            minus = x.detach().clone(); minus[0, 0] -= eps
            fp = cell(state, plus)["state"].sum().item()
            fm = cell(state, minus)["state"].sum().item()
        numeric = (fp - fm) / (2 * eps)
        self.assertAlmostEqual(grad, numeric, delta=2e-3)

    def test_rejects_shape_mismatch_and_nonfinite_inputs(self):
        cell = ANCImplicitCell(ANCConfig(width=4))
        state = torch.zeros(2, 4)
        with self.assertRaisesRegex(ValueError, "shape"):
            cell(state, torch.zeros(2, 3))
        bad = torch.zeros(2, 4); bad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            cell(state, bad)


if __name__ == "__main__":
    unittest.main()
