import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_content_addressable_memory import (
        AssociativeMemoryState,
        CausalContentAddressableMemory,
        CausalDeltaRuleMemory,
        causal_content_addressed_scan,
        causal_delta_rule_scan,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class CausalContentAddressableMemoryTests(unittest.TestCase):
    def test_query_retrieves_matching_past_key_not_distractor(self):
        query = torch.tensor([[[[0.0, 1.0]], [[0.0, 1.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 1.0]]]])
        value = torch.tensor(
            [[[[0.1, 0.8, 0.1]], [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]]]]
        )
        decay = torch.ones((1, 3, 1))
        write_gate = torch.tensor([[[1.0], [1.0], [0.0]]])

        retrieved, state = causal_content_addressed_scan(
            query, key, value, decay, write_gate,
        )

        torch.testing.assert_close(
            retrieved[0, 2, 0],
            torch.tensor([0.1, 0.8, 0.1]),
            atol=1e-6,
            rtol=1e-6,
        )
        self.assertEqual(tuple(state.memory.shape), (1, 1, 2, 3))
        self.assertEqual(tuple(state.normalizer.shape), (1, 1, 2))

    def test_future_perturbation_cannot_change_earlier_outputs(self):
        torch.manual_seed(17)
        model = CausalContentAddressableMemory(16, heads=2, key_dim=4, value_dim=5)
        model.eval()
        inputs = torch.randn(2, 12, 16)
        changed = inputs.clone()
        changed[:, 6:, :] = torch.randn_like(changed[:, 6:, :]) * 5.0

        with torch.no_grad():
            before, _ = model(inputs)
            after, _ = model(changed)

        torch.testing.assert_close(before[:, :6], after[:, :6], atol=1e-6, rtol=1e-6)

    def test_chunked_execution_matches_one_shot_execution(self):
        torch.manual_seed(23)
        model = CausalContentAddressableMemory(12, heads=2, key_dim=3, value_dim=4)
        model.eval()
        inputs = torch.randn(2, 11, 12)

        with torch.no_grad():
            whole, whole_state = model(inputs)
            first, state = model(inputs[:, :4])
            second, chunked_state = model(inputs[:, 4:], state)

        torch.testing.assert_close(torch.cat((first, second), dim=1), whole, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(chunked_state.memory, whole_state.memory, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(
            chunked_state.normalizer, whole_state.normalizer, atol=2e-6, rtol=2e-6,
        )

    def test_trainable_projection_receives_finite_gradients(self):
        torch.manual_seed(31)
        model = CausalContentAddressableMemory(10, heads=2, key_dim=3, value_dim=4)
        inputs = torch.randn(3, 7, 10, requires_grad=True)
        output, state = model(inputs)
        loss = output.square().mean() + state.memory.square().mean() * 1e-3
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_state_shape_mismatch_is_rejected(self):
        inputs = torch.randn(1, 3, 8)
        model = CausalContentAddressableMemory(8, heads=2, key_dim=3, value_dim=4)
        invalid_state = AssociativeMemoryState(
            memory=torch.zeros(1, 2, 2, 4),
            normalizer=torch.zeros(1, 2, 3),
        )
        with self.assertRaisesRegex(ValueError, "memory state shape"):
            model(inputs, invalid_state)

    def test_repeated_key_writes_accumulate_instead_of_overwriting(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        value = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]])
        decay = torch.ones(1, 3, 1)
        write_gate = torch.tensor([[[1.0], [1.0], [0.0]]])

        retrieved, _ = causal_content_addressed_scan(
            query, key, value, decay, write_gate,
        )

        # The current additive fast-weight rule averages two equal-key writes;
        # it does not implement a key-selective overwrite/erase operation.
        torch.testing.assert_close(
            retrieved[0, 2, 0], torch.tensor([0.5, 0.5]), atol=1e-6, rtol=1e-6,
        )

    def test_negative_normalizer_state_is_rejected(self):
        query = torch.ones(1, 1, 1, 2)
        key = torch.ones_like(query)
        value = torch.ones(1, 1, 1, 3)
        decay = torch.ones(1, 1, 1)
        write_gate = torch.ones_like(decay)
        invalid_state = AssociativeMemoryState(
            memory=torch.zeros(1, 1, 2, 3),
            normalizer=torch.tensor([[[1.0, -0.1]]]),
        )
        with self.assertRaisesRegex(ValueError, "normalizer state must be non-negative"):
            causal_content_addressed_scan(
                query, key, value, decay, write_gate, state=invalid_state,
            )

    def test_delta_rule_repeated_key_overwrites_previous_value(self):
        query = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        key = torch.tensor([[[[1.0, 0.0]], [[1.0, 0.0]], [[1.0, 0.0]]]])
        value = torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]]])
        decay = torch.ones(1, 3, 1)
        write_gate = torch.tensor([[[1.0], [1.0], [0.0]]])

        retrieved, state = causal_delta_rule_scan(
            query, key, value, decay, write_gate,
        )

        torch.testing.assert_close(
            retrieved[0, 2, 0], torch.tensor([0.0, 1.0]), atol=1e-6, rtol=1e-6,
        )
        torch.testing.assert_close(
            state.memory[0, 0, 0], torch.tensor([0.0, 1.0]), atol=1e-6, rtol=1e-6,
        )

    def test_delta_rule_chunked_execution_matches_one_shot(self):
        torch.manual_seed(37)
        query = torch.softmax(torch.randn(2, 9, 2, 4), dim=-1)
        key = torch.softmax(torch.randn(2, 9, 2, 4), dim=-1)
        value = torch.randn(2, 9, 2, 3)
        decay = torch.full((2, 9, 2), 0.97)
        beta = torch.full((2, 9, 2), 0.4)

        whole, whole_state = causal_delta_rule_scan(query, key, value, decay, beta)
        first, state = causal_delta_rule_scan(
            query[:, :4], key[:, :4], value[:, :4], decay[:, :4], beta[:, :4],
        )
        second, chunked_state = causal_delta_rule_scan(
            query[:, 4:], key[:, 4:], value[:, 4:], decay[:, 4:], beta[:, 4:],
            state=state,
        )

        torch.testing.assert_close(torch.cat((first, second), dim=1), whole, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(chunked_state.memory, whole_state.memory, atol=2e-6, rtol=2e-6)

    def test_delta_rule_module_receives_finite_gradients(self):
        torch.manual_seed(41)
        model = CausalDeltaRuleMemory(10, heads=2, key_dim=3, value_dim=4)
        inputs = torch.randn(2, 6, 10, requires_grad=True)
        output, state = model(inputs)
        loss = output.square().mean() + state.memory.square().mean() * 1e-3
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_non_finite_memory_input_is_rejected(self):
        query = torch.ones(1, 2, 1, 2)
        key = torch.ones_like(query)
        value = torch.ones(1, 2, 1, 3)
        decay = torch.ones(1, 2, 1)
        write_gate = torch.ones_like(decay)
        query[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            causal_content_addressed_scan(query, key, value, decay, write_gate)


if __name__ == "__main__":
    unittest.main()
