import unittest

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
    F = None

if torch is not None:
    from prototype.classiang_native_language import BOS_ID, EOS_ID, PAD_ID
    from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
    from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary
    from prototype.classiang_unicode_prefix_next_token import (
        _bounded_examples, _examples, _make_batch,
        _mask_non_target_logits, _weighted_target_cross_entropy,
    )
    from prototype.classiang_unicode_wavefront import UNICODE_UNK_ID


@unittest.skipIf(torch is None, "PyTorch is installed by the focused Unicode model workflow")
class UnicodePrefixNextTokenTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = UnicodeCharacterVocabulary(("甲", "乙"))
        self.windows = [
            [BOS_ID, 4, 5, 4, EOS_ID],
            [BOS_ID, 5, 4, 5, EOS_ID],
        ]

    def test_vocabulary_fit_respects_max_character_budget(self):
        vocabulary = UnicodeCharacterVocabulary.fit(["甲甲甲乙乙丙丁"], max_chars=2)
        self.assertEqual(len(vocabulary.characters), 2)
        self.assertEqual(set(vocabulary.characters), {"甲", "乙"})

    def test_examples_predict_only_real_codepoints_not_eos(self):
        examples = _examples(self.windows, seed=7, all_positions=True)
        self.assertEqual(len(examples), 6)
        self.assertTrue(all(target != EOS_ID for _, target in examples))
        self.assertTrue(all(prefix[0] == BOS_ID for prefix, _ in examples))

    def test_bounded_sampling_is_deterministic_and_without_replacement(self):
        source = [(list(range(i + 1)), i) for i in range(100)]
        first = _bounded_examples(source, max_examples=17, seed=42)
        second = _bounded_examples(source, max_examples=17, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 17)
        self.assertEqual(len({target for _, target in first}), 17)
        self.assertTrue(all(row in source for row in first))

    def test_zero_budget_preserves_all_examples_and_negative_is_rejected(self):
        source = [([1], 2), ([1, 2], 3)]
        self.assertEqual(_bounded_examples(source, max_examples=0, seed=1), source)
        with self.assertRaises(ValueError):
            _bounded_examples(source, max_examples=-1, seed=1)

    def test_structural_special_tokens_are_excluded_from_output_distribution(self):
        logits = torch.tensor([[100.0, 90.0, 80.0, 0.0, 2.0, 1.0]])
        masked = _mask_non_target_logits(logits)
        self.assertTrue(torch.isneginf(masked[0, PAD_ID]))
        self.assertTrue(torch.isneginf(masked[0, BOS_ID]))
        self.assertTrue(torch.isneginf(masked[0, EOS_ID]))
        self.assertEqual(int(masked.argmax(dim=-1).item()), 4)
        self.assertEqual(float(torch.softmax(masked, dim=-1)[0, 4].item()),
                         float(torch.softmax(torch.tensor([[0.0, 2.0, 1.0]]), dim=-1)[0, 1].item()))

    def test_unk_target_weight_one_matches_unweighted_cross_entropy(self):
        logits = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4, 1.2, -0.2],
             [0.1, 0.2, 0.3, 0.4, -0.1, 1.1]],
            dtype=torch.float32,
            requires_grad=True,
        )
        targets = torch.tensor([4, 5], dtype=torch.long)
        actual = _weighted_target_cross_entropy(
            logits, targets, unk_target_weight=1.0,
        )
        expected = F.cross_entropy(_mask_non_target_logits(logits), targets)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=1e-7))

    def test_zero_unk_target_weight_suppresses_only_unk_example_gradient(self):
        logits = torch.tensor(
            [[0.1, 0.2, 0.3, 1.4, -0.2, 0.4],
             [0.1, 0.2, 0.3, 0.4, 1.2, -0.2]],
            dtype=torch.float32,
            requires_grad=True,
        )
        targets = torch.tensor([UNICODE_UNK_ID, 4], dtype=torch.long)
        loss = _weighted_target_cross_entropy(
            logits, targets, unk_target_weight=0.0,
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(logits.grad[0], torch.zeros_like(logits.grad[0])))
        self.assertGreater(float(logits.grad[1].abs().sum()), 0.0)

    def test_zero_weight_all_unk_batch_is_differentiable_finite_zero(self):
        logits = torch.randn(3, 8, dtype=torch.float32, requires_grad=True)
        targets = torch.full((3,), UNICODE_UNK_ID, dtype=torch.long)
        loss = _weighted_target_cross_entropy(
            logits, targets, unk_target_weight=0.0,
        )
        self.assertEqual(float(loss.item()), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits.grad)))

    def test_invalid_unk_target_weights_are_rejected(self):
        logits = torch.randn(2, 8)
        targets = torch.tensor([UNICODE_UNK_ID, 4])
        for weight in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                _weighted_target_cross_entropy(logits, targets, unk_target_weight=weight)

    def test_batch_has_exactly_one_terminal_mask_and_no_future_tokens(self):
        examples = [([BOS_ID, 4], 5), ([BOS_ID, 5, 4], 5)]
        inputs, noise, targets, positions = _make_batch(
            examples, start=0, batch_size=2, max_seq_len=8,
            mask_token_id=self.vocabulary.mask_token_id, noise_level=0.575,
        )
        for row, position in enumerate(positions.tolist()):
            self.assertEqual(int(inputs[row, position]), self.vocabulary.mask_token_id)
            self.assertTrue(torch.all(inputs[row, position + 1:] == PAD_ID))
            self.assertAlmostEqual(float(noise[row, position]), 0.575, places=6)
            self.assertTrue(torch.all(noise[row, :position] == 0))
        self.assertEqual(targets.tolist(), [5, 5])

    def test_prefix_objective_backpropagates_at_final_mask(self):
        model = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=8, max_depth=2, local_kernel_size=3,
        )
        examples = _examples(self.windows, seed=11, all_positions=True)
        inputs, noise, targets, positions = _make_batch(
            examples, start=0, batch_size=len(examples), max_seq_len=8,
            mask_token_id=model.mask_token_id, noise_level=0.575,
        )
        output = model(inputs, mask_ratio=noise, depths=(1, 2))
        rows = torch.arange(len(targets))
        losses = [
            F.cross_entropy(logits[rows, positions].float(), targets)
            for logits in output["logits_by_depth"]
        ]
        loss = torch.stack(losses).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ))


if __name__ == "__main__":
    unittest.main()
