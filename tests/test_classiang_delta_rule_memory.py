import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_delta_rule_memory import (
        CausalDeltaRuleMemory,
        DeltaRuleMemoryState,
        causal_delta_rule_scan,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class CausalDeltaRuleMemoryTests(unittest.TestCase):
    def test_repeated_one_hot_key_overwrites_previous_value(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        value = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]])
        decay = torch.ones(1, 3, 1)
        write_gate = torch.tensor([[[1.0], [1.0], [0.0]]])

        retrieved, _ = causal_delta_rule_scan(
            query, key, value, decay, write_gate,
        )

        torch.testing.assert_close(
            retrieved[0, 2, 0], torch.tensor([0.0, 1.0]), atol=1e-6, rtol=1e-6,
        )

    def test_read_only_position_does_not_decay_or_write_memory(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]])
        value = torch.tensor([[[[0.25, 0.75]], [[0.9, 0.1]]]])
        decay = torch.full((1, 2, 1), 0.5)
        write_gate = torch.ones(1, 2, 1)

        retrieved, state = causal_delta_rule_scan(
            query, key, value, decay, write_gate,
            write_mask=torch.tensor([[True, False]]),
        )

        torch.testing.assert_close(retrieved[0, 1, 0], value[0, 0, 0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(state.memory[0, 0, 0], torch.tensor([0.25, 0.75]))

    def test_write_mask_broadcasts_across_multiple_heads_and_batches(self):
        query = torch.tensor([
            [[[1.0, 0.0]], [[1.0, 0.0]]],
            [[[0.0, 1.0]], [[0.0, 1.0]]],
        ]).expand(2, 2, 2, 2).clone()
        key = query.clone()
        value = torch.tensor([
            [[[0.2, 0.8], [0.4, 0.6]], [[0.9, 0.1], [0.7, 0.3]]],
            [[[0.3, 0.7], [0.1, 0.9]], [[0.8, 0.2], [0.6, 0.4]]],
        ])
        decay = torch.full((2, 2, 2), 0.5)
        write_gate = torch.ones(2, 2, 2)
        mask = torch.tensor([[True, False], [True, False]])

        retrieved, state = causal_delta_rule_scan(
            query, key, value, decay, write_gate, write_mask=mask,
        )

        torch.testing.assert_close(retrieved[:, 1], value[:, 0], atol=1e-6, rtol=1e-6)
        for batch_index in range(2):
            expected = torch.einsum(
                "hk,hv->hkv", key[batch_index, 0], value[batch_index, 0],
            )
            torch.testing.assert_close(state.memory[batch_index], expected, atol=1e-6, rtol=1e-6)

    def test_future_perturbation_cannot_change_earlier_outputs(self):
        torch.manual_seed(47)
        model = CausalDeltaRuleMemory(16, heads=2, key_dim=4, value_dim=5)
        model.eval()
        inputs = torch.randn(2, 10, 16)
        changed = inputs.clone()
        changed[:, 5:, :] = torch.randn_like(changed[:, 5:, :]) * 4.0

        with torch.no_grad():
            before, _ = model(inputs)
            after, _ = model(changed)

        torch.testing.assert_close(before[:, :5], after[:, :5], atol=1e-6, rtol=1e-6)

    def test_chunked_execution_matches_one_shot_execution(self):
        torch.manual_seed(53)
        model = CausalDeltaRuleMemory(12, heads=2, key_dim=3, value_dim=4)
        model.eval()
        inputs = torch.randn(2, 9, 12)

        with torch.no_grad():
            whole, whole_state = model(inputs)
            first, state = model(inputs[:, :4])
            second, chunked_state = model(inputs[:, 4:], state)

        torch.testing.assert_close(torch.cat((first, second), dim=1), whole, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(chunked_state.memory, whole_state.memory, atol=2e-6, rtol=2e-6)

    def test_trainable_projection_receives_finite_gradients(self):
        torch.manual_seed(59)
        model = CausalDeltaRuleMemory(10, heads=2, key_dim=3, value_dim=4)
        inputs = torch.randn(3, 6, 10, requires_grad=True)
        output, state = model(inputs)
        loss = output.square().mean() + state.memory.square().mean() * 1e-3
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_state_shape_mismatch_is_rejected(self):
        query = torch.ones(1, 1, 1, 2)
        key = torch.ones_like(query)
        value = torch.ones(1, 1, 1, 3)
        gate = torch.ones(1, 1, 1)
        state = DeltaRuleMemoryState(memory=torch.zeros(1, 1, 3, 3))
        with self.assertRaisesRegex(ValueError, "memory state shape"):
            causal_delta_rule_scan(query, key, value, gate, gate, state=state)


if __name__ == "__main__":
    unittest.main()
