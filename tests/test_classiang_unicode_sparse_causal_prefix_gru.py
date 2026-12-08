import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated GRU workflow") from exc

from prototype.classiang_unicode_sparse_causal_prefix_gru import (
    _collate_sparse_prefixes,
    estimate_gru_compute,
)
from prototype.classiang_unicode_full_sequence_gru import select_full_sequence_windows
from prototype.classiang_unicode_wavefront import BOS_ID, UNICODE_UNK_ID


class SparseCausalPrefixGRUTests(unittest.TestCase):
    def test_collation_uses_real_prefix_and_last_context_position(self):
        rows = [([1, 4, 5], 6), ([1, 7], 8)]
        inputs, positions, targets = _collate_sparse_prefixes(rows, max_seq_len=8)
        self.assertEqual(inputs.tolist(), [[1, 4, 5], [1, 7, 0]])
        self.assertEqual(positions.tolist(), [2, 1])
        self.assertEqual(targets.tolist(), [6, 8])
        self.assertFalse(bool(inputs.eq(-1).any()))

    def test_collation_rejects_empty_or_oversized_prefix(self):
        with self.assertRaises(ValueError):
            _collate_sparse_prefixes([([], 4)], max_seq_len=8)
        with self.assertRaises(ValueError):
            _collate_sparse_prefixes([([1, 2, 3], 4)], max_seq_len=2)

    def test_sparse_arm_can_reuse_exact_dense_arm_prefix_target_pairs(self):
        windows = [
            [BOS_ID, 4, 5, 6, 7, 2],
            [BOS_ID, 5, 6, 7, 4, 2],
        ]
        _, dense_exposures = select_full_sequence_windows(
            windows, target_budget=5, vocab_size=16, seed=17,
        )
        sparse_examples = [(list(prefix), target) for prefix, target in dense_exposures]
        self.assertEqual(
            [(tuple(prefix), target) for prefix, target in sparse_examples],
            dense_exposures,
        )
        self.assertEqual(len(sparse_examples), 5)
        self.assertTrue(all(target >= UNICODE_UNK_ID for _, target in sparse_examples))

    def test_compute_estimate_exposes_padding_overhead(self):
        result = estimate_gru_compute(
            padded_positions=100, nonpadding_positions=75,
            dimension=32, hidden_size=36, vocab_size=1027,
        )
        self.assertEqual(result["padding_position_overhead"], 25)
        self.assertGreater(
            result["padded_positions"]["approx_training_flops"],
            result["nonpadding_positions"]["approx_training_flops"],
        )
        self.assertEqual(result["macs_per_input_position"] * 75,
                         result["nonpadding_positions"]["forward_macs"])


if __name__ == "__main__":
    unittest.main()
