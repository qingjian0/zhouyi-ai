import unittest

import torch

from prototype.classiang_unicode_transformer_baseline import ParameterMatchedCausalTransformer
from prototype.classiang_unicode_wavefront import BOS_ID, PAD_ID, UnicodeCharacterVocabulary


class FullWidthTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        chars = tuple(chr(0x4E00 + index) for index in range(4096))
        cls.vocabulary = UnicodeCharacterVocabulary(chars)
        torch.manual_seed(17)
        cls.model = ParameterMatchedCausalTransformer(
            cls.vocabulary,
            dimension=32,
            heads=4,
            feedforward=64,
            max_seq_len=128,
            num_layers=3,
        )

    def test_4096_character_configuration_matches_full_width_gru_budget(self):
        self.assertEqual(self.vocabulary.vocab_size, 4100)
        self.assertEqual(self.model.parameter_count(), 165092)
        self.assertLess(abs(self.model.parameter_count() - 164404) / 164404, 0.02)

    def test_tied_embedding_initialization_and_padding_row(self):
        self.assertLess(float(self.model.token_embedding.weight.std()), 0.1)
        self.assertLess(float(self.model.position_embedding.weight.std()), 0.1)
        torch.testing.assert_close(
            self.model.token_embedding.weight[PAD_ID],
            torch.zeros_like(self.model.token_embedding.weight[PAD_ID]),
        )

    def test_future_token_mutation_cannot_change_earlier_logits(self):
        inputs = torch.tensor([[BOS_ID, 4, 5, 6, 7, 8, 9, 10]], dtype=torch.long)
        changed = inputs.clone()
        changed[0, 7] = 11
        with torch.no_grad():
            before = self.model(inputs)["logits_by_depth"][-1]
            after = self.model(changed)["logits_by_depth"][-1]
        torch.testing.assert_close(before[:, :7], after[:, :7])


if __name__ == "__main__":
    unittest.main()
