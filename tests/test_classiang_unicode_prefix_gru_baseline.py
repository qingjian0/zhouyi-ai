import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated GRU prefix workflow") from exc

from prototype.classiang_unicode_prefix_gru_baseline import (
    CLASSIANG_REFERENCE_PARAMETERS,
    ParameterMatchedGRUPrefixModel,
)
from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary
from prototype.classiang_native_language import BOS_ID, PAD_ID


class ParameterMatchedGRUPrefixTests(unittest.TestCase):
    def vocabulary(self):
        return UnicodeCharacterVocabulary.fit(
            ["天地玄黄宇宙洪荒日月盈昃", "寒来暑往秋收冬藏"], max_chars=32,
        )

    def test_parameter_count_is_within_one_percent_of_classiang_reference(self):
        # The production prefix experiment uses a 1,024-codepoint train-only
        # vocabulary. Match that embedding/output-head size in this parameter
        # accounting test rather than using the tiny functional-test vocabulary.
        vocabulary = UnicodeCharacterVocabulary(
            tuple(chr(0x1000 + index) for index in range(1024))
        )
        model = ParameterMatchedGRUPrefixModel(
            vocabulary, dimension=32, hidden_size=36,
            max_seq_len=128, max_depth=3,
        )
        count = model.parameter_count()
        self.assertLess(
            abs(count - CLASSIANG_REFERENCE_PARAMETERS) / CLASSIANG_REFERENCE_PARAMETERS,
            0.01,
        )

    def test_causal_future_perturbation_does_not_change_prefix_logits(self):
        torch.manual_seed(17)
        vocabulary = self.vocabulary()
        model = ParameterMatchedGRUPrefixModel(
            vocabulary, dimension=32, hidden_size=36,
            max_seq_len=16, max_depth=3,
        ).eval()
        a, _ = vocabulary.encode("天", add_special_tokens=False)
        b, _ = vocabulary.encode("地", add_special_tokens=False)
        left = torch.tensor([[BOS_ID, *a, vocabulary.mask_token_id, PAD_ID, PAD_ID]])
        right = torch.tensor([[BOS_ID, *a, vocabulary.mask_token_id, *b, *b]])
        noise_left = torch.zeros_like(left, dtype=torch.float32)
        noise_right = torch.zeros_like(right, dtype=torch.float32)
        noise_left[:, 2] = 1.0
        noise_right[:, 2] = 1.0
        with torch.no_grad():
            left_logits = model(left, mask_ratio=noise_left)["logits_by_depth"]
            right_logits = model(right, mask_ratio=noise_right)["logits_by_depth"]
        for lhs, rhs in zip(left_logits, right_logits):
            torch.testing.assert_close(lhs[:, :3], rhs[:, :3], atol=1e-6, rtol=1e-6)

    def test_multidepth_shapes_gradients_and_mask_inputs(self):
        torch.manual_seed(23)
        vocabulary = self.vocabulary()
        model = ParameterMatchedGRUPrefixModel(
            vocabulary, dimension=32, hidden_size=36,
            max_seq_len=16, max_depth=3,
        )
        a, _ = vocabulary.encode("天地", add_special_tokens=False)
        ids = torch.tensor([[BOS_ID, *a, vocabulary.mask_token_id, PAD_ID]])
        noise = torch.zeros_like(ids, dtype=torch.float32)
        noise[:, -2] = 1.0
        output = model(ids, mask_ratio=noise, depths=(1, 2, 3))
        self.assertEqual(len(output["logits_by_depth"]), 3)
        for logits in output["logits_by_depth"]:
            self.assertEqual(tuple(logits.shape), (1, ids.shape[1], vocabulary.vocab_size))
            self.assertTrue(bool(torch.isfinite(logits).all()))
        loss = sum(logits[:, 1:-1].square().mean() for logits in output["logits_by_depth"])
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))


if __name__ == "__main__":
    unittest.main()
