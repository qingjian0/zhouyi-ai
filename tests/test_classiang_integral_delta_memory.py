import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_integral_delta_memory import (
        CausalIntegralDeltaMemory,
        IntegralDeltaMemoryState,
        causal_integral_delta_scan,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class IntegralDeltaMemoryTests(unittest.TestCase):
    def _inputs(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]]])
        value = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.5, 0.5]]]])
        decay = torch.ones(1, 3, 1)
        write = torch.ones(1, 3, 1)
        integration = torch.full((1, 3, 1, 2), 0.5)
        read = torch.full((1, 3, 1, 2), 0.5)
        return query, key, value, decay, write, integration, read

    def test_integral_state_tracks_updated_fast_state(self):
        q, k, v, d, w, lam, gamma = self._inputs()
        _, state = causal_integral_delta_scan(q, k, v, d, w, lam, gamma)
        torch.testing.assert_close(state.fast[0, 0, 0], torch.tensor([0.0, 1.0]))
        # At the second write, the fast state has overwritten the first value;
        # the integral state retains a weighted trace of both fast states.
        expected_first_key = torch.tensor([0.125, 0.75])
        torch.testing.assert_close(state.integral[0, 0, 0], expected_first_key)

    def test_read_only_position_preserves_both_states(self):
        q, k, v, d, w, lam, gamma = self._inputs()
        mask = torch.tensor([[True, True, False]])
        _, state = causal_integral_delta_scan(q, k, v, d, w, lam, gamma, write_mask=mask)
        _, prefix = causal_integral_delta_scan(q[:, :2], k[:, :2], v[:, :2], d[:, :2],
                                               w[:, :2], lam[:, :2], gamma[:, :2])
        torch.testing.assert_close(state.fast, prefix.fast)
        torch.testing.assert_close(state.integral, prefix.integral)

    def test_chunked_execution_matches_one_shot(self):
        torch.manual_seed(97)
        model = CausalIntegralDeltaMemory(12, heads=2, key_dim=3, value_dim=4)
        model.eval()
        inputs = torch.randn(2, 9, 12)
        with torch.no_grad():
            whole, whole_state = model(inputs)
            first, state = model(inputs[:, :4])
            second, chunk_state = model(inputs[:, 4:], state)
        torch.testing.assert_close(torch.cat((first, second), dim=1), whole, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(chunk_state.fast, whole_state.fast, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(chunk_state.integral, whole_state.integral, atol=3e-6, rtol=3e-6)

    def test_gate_initialization_favors_fast_state_and_long_integration(self):
        model = CausalIntegralDeltaMemory(10, heads=2, key_dim=3, value_dim=4)
        inputs = torch.randn(2, 4, 10)
        integration_logits = model.integration_projection(inputs)
        read_logits = model.read_projection(inputs)
        integration = 1.0 - torch.exp(-torch.nn.functional.softplus(integration_logits))
        read = torch.exp(-torch.nn.functional.softplus(read_logits))
        self.assertAlmostEqual(float(integration.mean()), 1.0 / 1024.0, delta=1e-6)
        self.assertAlmostEqual(float(read.mean()), 1.0 - 1.0 / 1024.0, delta=1e-6)


    def test_trainable_projection_has_finite_gradients(self):
        torch.manual_seed(101)
        model = CausalIntegralDeltaMemory(10, heads=2, key_dim=3, value_dim=4)
        inputs = torch.randn(2, 6, 10, requires_grad=True)
        output, state = model(inputs)
        loss = output.square().mean() + state.integral.square().mean() * 1e-3
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
