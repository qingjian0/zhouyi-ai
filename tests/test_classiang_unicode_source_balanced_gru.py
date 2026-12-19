import unittest

import torch

from prototype.classiang_unicode_prefix_gru_baseline import ParameterMatchedGRUPrefixModel
from prototype.classiang_unicode_source_balanced_gru import initialize_gru_embeddings_transformer_scale
from prototype.classiang_unicode_transformer_fullwidth import select_source_family_exposures
from prototype.classiang_unicode_wavefront import BOS_ID, UnicodeCharacterVocabulary


class SourceBalancedGRUControlTests(unittest.TestCase):
    def test_shared_source_sampler_is_exact_and_deterministic(self):
        family_windows = {}
        for family_index, family in enumerate(("liji", "lunyu", "mengzi", "shijing")):
            count = 3 + family_index
            family_windows[family] = [
                [BOS_ID] + [3 + ((family_index * 11 + row + col) % 80) for col in range(15)]
                for row in range(count)
            ]

        first, quotas = select_source_family_exposures(
            family_windows,
            target_budget=120,
            vocab_size=128,
            seed=17,
            policy="sqrt",
        )
        second, repeated_quotas = select_source_family_exposures(
            family_windows,
            target_budget=120,
            vocab_size=128,
            seed=17,
            policy="sqrt",
        )
        self.assertEqual(first, second)
        self.assertEqual(quotas, repeated_quotas)
        self.assertEqual(len(first), 120)
        self.assertEqual(sum(quotas.values()), 120)
        self.assertEqual(set(quotas), set(family_windows))

    def test_transformer_scale_embedding_initialization(self):
        characters = tuple(chr(0x4E00 + index) for index in range(4096))
        vocabulary = UnicodeCharacterVocabulary(characters)
        torch.manual_seed(17)
        model = ParameterMatchedGRUPrefixModel(
            vocabulary, dimension=32, hidden_size=36, max_seq_len=128, max_depth=3,
        )
        for std in (0.01, 0.02, 0.04):
            torch.manual_seed(17)
            metadata = initialize_gru_embeddings_transformer_scale(model, std=std)
            self.assertEqual(metadata["std"], std)
            self.assertTrue(metadata["pad_embedding_row_zeroed"])
            self.assertEqual(float(model.token_embedding.weight[0].abs().max()), 0.0)
            self.assertAlmostEqual(float(model.token_embedding.weight.std()), std, delta=std * 0.06)
            self.assertAlmostEqual(float(model.position_embedding.weight.std()), std, delta=std * 0.12)

    def test_fullwidth_gru_matches_reference_parameter_budget_and_is_causal(self):
        characters = tuple(chr(0x4E00 + index) for index in range(4096))
        vocabulary = UnicodeCharacterVocabulary(characters)
        torch.manual_seed(17)
        model = ParameterMatchedGRUPrefixModel(
            vocabulary,
            dimension=32,
            hidden_size=36,
            max_seq_len=128,
            max_depth=3,
        )
        self.assertEqual(vocabulary.vocab_size, 4100)
        self.assertEqual(model.parameter_count(), 164404)

        inputs = torch.tensor([[BOS_ID, 4, 5, 6, 7]], dtype=torch.long)
        changed = inputs.clone()
        changed[0, 4] = 8
        with torch.no_grad():
            before = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
            after = model(changed, mask_ratio=0.0, depths=(1, 2, 3))
        for before_logits, after_logits in zip(
            before["logits_by_depth"], after["logits_by_depth"],
        ):
            torch.testing.assert_close(before_logits[:, :4], after_logits[:, :4])


if __name__ == "__main__":
    unittest.main()
