import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_delta_rule_memory import causal_delta_rule_scan
    from prototype.classiang_gdn2_memory import (
        CausalGDN2Memory,
        CausalIntegralGDN2Memory,
        IntegralGDN2MemoryState,
        causal_gdn2_scan,
        causal_integral_gdn2_scan,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class GDN2MemoryTests(unittest.TestCase):
    def _inputs(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]]])
        value = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.5, 0.5]]]])
        decay = torch.ones(1, 3, 1, 2)
        erase = torch.ones_like(decay)
        write = torch.ones(1, 3, 1, 2)
        return query, key, value, decay, erase, write

    def test_scalar_gdn2_gates_recover_normalized_delta_rule(self):
        torch.manual_seed(229)
        query = torch.rand(2, 7, 2, 5)
        key = torch.nn.functional.normalize(torch.rand_like(query), dim=-1)
        query = torch.nn.functional.normalize(query, dim=-1)
        value = torch.randn(2, 7, 2, 3)
        decay = torch.ones(2, 7, 2, 5)
        beta = torch.rand(2, 7, 2)
        delta, delta_state = causal_delta_rule_scan(
            query, key, value, torch.ones_like(beta), beta,
        )
        gdn2, gdn2_state = causal_gdn2_scan(
            query, key, value, decay,
            beta.unsqueeze(-1).expand_as(key),
            beta.unsqueeze(-1).expand(2, 7, 2, 3),
        )
        torch.testing.assert_close(gdn2, delta, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(gdn2_state.memory, delta_state.memory, atol=2e-6, rtol=2e-6)

    def test_channelwise_gdn2_overwrite(self):
        q, k, v, decay, erase, write = self._inputs()
        _, state = causal_gdn2_scan(q, k, v, decay, erase, write)
        torch.testing.assert_close(state.memory[0, 0, 0], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(state.memory[0, 0, 1], torch.tensor([0.5, 0.5]))

    def test_read_only_mask_preserves_state_and_disables_decay(self):
        q, k, v, decay, erase, write = self._inputs()
        decay[:, 2] = 0.1
        mask = torch.tensor([[True, True, False]])
        _, state = causal_gdn2_scan(
            q, k, v, decay, erase, write, write_mask=mask,
        )
        _, prefix = causal_gdn2_scan(
            q[:, :2], k[:, :2], v[:, :2], decay[:, :2], erase[:, :2], write[:, :2],
        )
        torch.testing.assert_close(state.memory, prefix.memory)

    def test_chunked_scan_matches_one_shot(self):
        torch.manual_seed(211)
        q = torch.randn(2, 9, 2, 4)
        k = torch.randn_like(q)
        v = torch.randn(2, 9, 2, 3)
        decay = torch.rand(2, 9, 2, 4) * 0.1 + 0.9
        erase = torch.sigmoid(torch.randn_like(decay))
        write = torch.sigmoid(torch.randn(2, 9, 2, 3))
        with torch.no_grad():
            whole, whole_state = causal_gdn2_scan(q, k, v, decay, erase, write)
            first, state = causal_gdn2_scan(
                q[:, :4], k[:, :4], v[:, :4], decay[:, :4], erase[:, :4], write[:, :4],
            )
            second, chunk_state = causal_gdn2_scan(
                q[:, 4:], k[:, 4:], v[:, 4:], decay[:, 4:], erase[:, 4:], write[:, 4:],
                state=state,
            )
        torch.testing.assert_close(torch.cat((first, second), dim=1), whole)
        torch.testing.assert_close(chunk_state.memory, whole_state.memory)

    def test_integral_gdn2_tracks_updated_fast_state(self):
        q, k, v, decay, erase, write = self._inputs()
        integration = torch.full_like(decay, 0.5)
        read = torch.full_like(decay, 0.5)
        _, state = causal_integral_gdn2_scan(
            q, k, v, decay, erase, write, integration, read,
        )
        torch.testing.assert_close(state.fast[0, 0, 0], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(state.integral[0, 0, 0], torch.tensor([0.125, 0.75]))

    def test_integral_read_only_and_chunked_continuation(self):
        torch.manual_seed(223)
        q = torch.randn(2, 8, 1, 4)
        k = torch.randn_like(q)
        v = torch.randn(2, 8, 1, 3)
        decay = torch.rand(2, 8, 1, 4) * 0.1 + 0.9
        erase = torch.sigmoid(torch.randn_like(decay))
        write = torch.sigmoid(torch.randn(2, 8, 1, 3))
        integration = torch.full_like(decay, 0.1)
        read = torch.full_like(decay, 0.8)
        mask = torch.tensor([[True, True, True, False, True, True, True, True]]).expand(2, -1)
        whole, whole_state = causal_integral_gdn2_scan(
            q, k, v, decay, erase, write, integration, read, write_mask=mask,
        )
        first, state = causal_integral_gdn2_scan(
            q[:, :4], k[:, :4], v[:, :4], decay[:, :4], erase[:, :4], write[:, :4],
            integration[:, :4], read[:, :4], write_mask=mask[:, :4],
        )
        second, chunk_state = causal_integral_gdn2_scan(
            q[:, 4:], k[:, 4:], v[:, 4:], decay[:, 4:], erase[:, 4:], write[:, 4:],
            integration[:, 4:], read[:, 4:], state=state, write_mask=mask[:, 4:],
        )
        torch.testing.assert_close(torch.cat((first, second), dim=1), whole)
        torch.testing.assert_close(chunk_state.fast, whole_state.fast)
        torch.testing.assert_close(chunk_state.integral, whole_state.integral)
        _, read_only_state = causal_integral_gdn2_scan(
            q[:, 3:4], k[:, 3:4], v[:, 3:4], decay[:, 3:4],
            erase[:, 3:4], write[:, 3:4], integration[:, 3:4], read[:, 3:4],
            state=state, write_mask=torch.zeros(2, 1, dtype=torch.bool),
        )
        torch.testing.assert_close(read_only_state.fast, state.fast)
        torch.testing.assert_close(read_only_state.integral, state.integral)

    def test_projection_modules_have_finite_gradients_and_paper_gates(self):
        torch.manual_seed(227)
        for model_type in (CausalGDN2Memory, CausalIntegralGDN2Memory):
            for decay_style in ("uniform", "fla_lowrank"):
                model = model_type(
                    12, heads=2, key_dim=3, value_dim=4, decay_style=decay_style,
                )
                inputs = torch.randn(2, 6, 12, requires_grad=True)
                output, state = model(inputs)
                loss = output.square().mean()
                if isinstance(state, IntegralGDN2MemoryState):
                    loss = loss + state.integral.square().mean() * 1e-3
                    raw = model.integration_projection(inputs)
                    lam = 1.0 - torch.exp(-torch.nn.functional.softplus(raw))
                    gamma_raw = model.read_projection(inputs)
                    gamma = torch.exp(-torch.nn.functional.softplus(gamma_raw))
                    self.assertAlmostEqual(float(lam.mean()), 1.0 / 1024.0, delta=1e-6)
                    self.assertAlmostEqual(float(gamma.mean()), 1.0 - 1.0 / 1024.0, delta=1e-6)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(inputs.grad).all())
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_fla_lowrank_decay_parameterization_is_channelwise_and_bounded(self):
        torch.manual_seed(231)
        model = CausalGDN2Memory(
            12, heads=2, key_dim=4, value_dim=3, decay_style="fla_lowrank",
        )
        self.assertEqual(tuple(model.A_log.shape), (2,))
        self.assertEqual(tuple(model.dt_bias.shape), (2, 4))
        rate = torch.nn.functional.softplus(model.dt_bias.detach())
        self.assertTrue(bool(torch.all(rate >= 0.001 - 1e-6)))
        self.assertTrue(bool(torch.all(rate <= 0.1 + 1e-6)))
        head_rate = torch.exp(model.A_log.detach())
        self.assertTrue(bool(torch.all(head_rate >= 1.0)))
        self.assertTrue(bool(torch.all(head_rate <= 16.0)))
        inputs = torch.randn(2, 5, 12)
        projected = model._project_inputs(inputs)
        decay = projected[3]
        self.assertEqual(tuple(decay.shape), (2, 5, 2, 4))
        self.assertTrue(bool(torch.isfinite(decay).all()))
        self.assertGreater(float(decay.amax() - decay.amin()), 1e-6)

    def test_unknown_decay_style_rejected(self):
        with self.assertRaisesRegex(ValueError, "decay_style"):
            CausalGDN2Memory(12, decay_style="unknown")


if __name__ == "__main__":
    unittest.main()
