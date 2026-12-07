import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_content_addressable_memory import AssociativeMemoryState
    from prototype.classiang_delta_rule_memory import DeltaRuleMemoryState
    from prototype.classiang_dual_timescale_memory import (
        CausalDualTimescaleMemory,
        DualTimescaleMemoryState,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class CausalDualTimescaleMemoryTests(unittest.TestCase):
    def test_fast_and_slow_retention_are_distinct_at_initialization(self):
        model = CausalDualTimescaleMemory(12)
        fast_decay = model.fast_decay_min + (
            model.fast_decay_max - model.fast_decay_min
        ) * torch.sigmoid(model.fast_decay_projection.bias)
        slow_decay = model.slow_decay_min + (
            model.slow_decay_max - model.slow_decay_min
        ) * torch.sigmoid(model.slow_decay_projection.bias)

        torch.testing.assert_close(
            fast_decay, torch.full_like(fast_decay, 0.90), atol=1e-6, rtol=1e-6,
        )
        torch.testing.assert_close(
            slow_decay, torch.full_like(slow_decay, 0.99), atol=1e-6, rtol=1e-6,
        )
        self.assertGreater(float((slow_decay - fast_decay).min()), 0.08)

    def test_future_perturbation_cannot_change_earlier_outputs(self):
        torch.manual_seed(61)
        model = CausalDualTimescaleMemory(12)
        model.eval()
        inputs = torch.randn(2, 9, 12)
        changed = inputs.clone()
        changed[:, 5:] = torch.randn_like(changed[:, 5:]) * 3.0

        with torch.no_grad():
            before, _ = model(inputs)
            after, _ = model(changed)

        torch.testing.assert_close(before[:, :5], after[:, :5], atol=2e-6, rtol=2e-6)

    def test_chunked_execution_matches_one_shot_execution(self):
        torch.manual_seed(67)
        model = CausalDualTimescaleMemory(10)
        model.eval()
        inputs = torch.randn(2, 8, 10)

        with torch.no_grad():
            whole, whole_state = model(inputs)
            first, state = model(inputs[:, :3])
            second, chunked_state = model(inputs[:, 3:], state)

        torch.testing.assert_close(torch.cat((first, second), dim=1), whole, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(
            chunked_state.fast.memory, whole_state.fast.memory, atol=3e-6, rtol=3e-6,
        )
        torch.testing.assert_close(
            chunked_state.slow.memory, whole_state.slow.memory, atol=3e-6, rtol=3e-6,
        )
        torch.testing.assert_close(
            chunked_state.slow.normalizer, whole_state.slow.normalizer, atol=3e-6, rtol=3e-6,
        )

    def test_read_only_position_preserves_both_memory_states(self):
        torch.manual_seed(73)
        model = CausalDualTimescaleMemory(10)
        model.eval()
        inputs = torch.randn(2, 4, 10)
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])

        with torch.no_grad():
            _output, state = model(inputs, write_mask=mask)
            _prefix, prefix_state = model(inputs[:, :3])
            _row2, row2_state = model(inputs[1:2, :2])

        torch.testing.assert_close(state.fast.memory[0], prefix_state.fast.memory[0], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(state.slow.memory[0], prefix_state.slow.memory[0], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(state.slow.normalizer[0], prefix_state.slow.normalizer[0], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(state.fast.memory[1], row2_state.fast.memory[0], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(state.slow.memory[1], row2_state.slow.memory[0], atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(state.slow.normalizer[1], row2_state.slow.normalizer[0], atol=3e-6, rtol=3e-6)

    def test_both_memory_paths_and_read_gate_receive_finite_gradients(self):
        torch.manual_seed(71)
        model = CausalDualTimescaleMemory(8)
        inputs = torch.randn(2, 5, 8, requires_grad=True)
        output, state = model(inputs)
        loss = output.square().mean()
        loss = loss + state.fast.memory.square().mean() * 1e-3
        loss = loss + state.slow.memory.square().mean() * 1e-3
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_invalid_fast_state_shape_is_rejected(self):
        model = CausalDualTimescaleMemory(8)
        invalid = DualTimescaleMemoryState(
            fast=DeltaRuleMemoryState(memory=torch.zeros(1, 1, 7, 4)),
            slow=AssociativeMemoryState(
                memory=torch.zeros(1, 1, 8, 4),
                normalizer=torch.zeros(1, 1, 8),
            ),
        )
        with self.assertRaisesRegex(ValueError, "memory state shape"):
            model(torch.randn(1, 2, 8), invalid)

    def test_invalid_state_type_is_rejected(self):
        model = CausalDualTimescaleMemory(8)
        with self.assertRaisesRegex(TypeError, "DualTimescaleMemoryState"):
            model(torch.randn(1, 2, 8), object())


if __name__ == "__main__":
    unittest.main()
