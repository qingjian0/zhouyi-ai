import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated Transformer workflow") from exc

from prototype.classiang_unicode_transformer_baseline import (
    ParameterMatchedCausalTransformer,
    estimate_transformer_compute,
)
from prototype.classiang_native_language import BOS_ID, PAD_ID
from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary


class ParameterMatchedCausalTransformerTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = UnicodeCharacterVocabulary(tuple(chr(0x1000 + i) for i in range(8)))
        self.model = ParameterMatchedCausalTransformer(self.vocabulary)
        self.model.eval()

    def test_reference_configuration_is_within_two_percent_parameter_budget(self):
        vocabulary = UnicodeCharacterVocabulary(tuple(chr(0x2000 + i) for i in range(1024)))
        model = ParameterMatchedCausalTransformer(vocabulary)
        self.assertEqual(model.parameter_count(), 63716)
        self.assertLess(abs(model.parameter_count() - 62692) / 62692, 0.02)

    def test_tied_embedding_initialization_is_small_and_padding_row_is_zero(self):
        self.assertLess(float(self.model.token_embedding.weight.std()), 0.1)
        self.assertLess(float(self.model.position_embedding.weight.std()), 0.1)
        torch.testing.assert_close(
            self.model.token_embedding.weight[PAD_ID],
            torch.zeros_like(self.model.token_embedding.weight[PAD_ID]),
        )

    def test_future_token_mutation_cannot_change_earlier_logits(self):
        inputs = torch.tensor([[BOS_ID, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        changed = inputs.clone()
        changed[0, 4:] = torch.tensor([10, 9, 8, 7])
        with torch.no_grad():
            before = self.model(inputs, depths=(1, 2, 3))["logits_by_depth"]
            after = self.model(changed, depths=(1, 2, 3))["logits_by_depth"]
        for left, right in zip(before, after):
            torch.testing.assert_close(left[:, :4], right[:, :4], rtol=1e-5, atol=1e-6)

    def test_right_padding_does_not_change_valid_position_logits(self):
        short = torch.tensor([[BOS_ID, 4, 5]], dtype=torch.long)
        padded = torch.tensor([[BOS_ID, 4, 5, PAD_ID, PAD_ID]], dtype=torch.long)
        with torch.no_grad():
            left = self.model(short, depths=(3,))["logits_by_depth"][-1]
            right = self.model(padded, depths=(3,))["logits_by_depth"][-1]
        torch.testing.assert_close(left, right[:, :3], rtol=1e-5, atol=1e-6)

    def test_forward_rejects_future_leakage_inputs_and_nonzero_noise(self):
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[BOS_ID, PAD_ID, 4]], dtype=torch.long))
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[BOS_ID, 4]], dtype=torch.long), mask_ratio=0.5)

    def test_gradients_are_finite(self):
        self.model.train()
        inputs = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 5, 6, PAD_ID]], dtype=torch.long)
        output = self.model(inputs, depths=(1, 2, 3))
        loss = sum(logits.float().square().mean() for logits in output["logits_by_depth"])
        loss.backward()
        gradients = [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))

    def test_compute_estimate_separates_padding_and_attention_cost(self):
        result = estimate_transformer_compute(
            padded_positions=100,
            nonpadding_positions=75,
            padded_attention_pairs=400,
            nonpadding_attention_pairs=250,
            dimension=32,
            feedforward=64,
            vocab_size=1028,
        )
        self.assertGreater(
            result["padded"]["approx_training_flops"],
            result["nonpadding_lower_bound"]["approx_training_flops"],
        )
        self.assertEqual(result["padded_attention_pairs"], 400)
        self.assertEqual(result["nonpadding_attention_pairs"], 250)


if __name__ == "__main__":
    unittest.main()
