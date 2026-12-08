import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated full-sequence GRU workflow") from exc

from prototype.classiang_unicode_prefix_gru_baseline import ParameterMatchedGRUPrefixModel
from prototype.classiang_unicode_wavefront import BOS_ID, UNICODE_UNK_ID, UnicodeCharacterVocabulary
from prototype.classiang_unicode_full_sequence_gru import (
    collate_full_sequences,
    chunk_full_sequence_rows,
    select_full_sequence_windows,
    evaluate_causal,
    estimate_gru_compute,
)


class FullSequenceCausalGRUTests(unittest.TestCase):
    def setUp(self):
        self.vocab = UnicodeCharacterVocabulary(("甲", "乙", "丙", "丁"))

    def test_target_budget_is_exact_and_all_positions_are_exposed(self):
        windows = [
            [BOS_ID, 4, 5, 6, 7, 2],
            [BOS_ID, 5, 6, 7, 4, 2],
        ]
        rows, exposures = select_full_sequence_windows(
            windows, target_budget=6, vocab_size=self.vocab.vocab_size, seed=3,
        )
        self.assertEqual(len(exposures), 6)
        self.assertEqual(sum(len(target) for _, target in rows), 6)
        self.assertTrue(all(len(inputs) == len(targets) for inputs, targets in rows))
        self.assertTrue(all(target >= UNICODE_UNK_ID for _, target in exposures))

    def test_budget_fails_closed_when_not_enough_targets(self):
        with self.assertRaises(ValueError):
            select_full_sequence_windows(
                [[BOS_ID, 4, 2]], target_budget=2,
                vocab_size=self.vocab.vocab_size, seed=1,
            )

    def test_chunking_preserves_context_and_supervises_each_target_once(self):
        chunks = chunk_full_sequence_rows(
            [([BOS_ID, 4, 5, 6, 7], [4, 5, 6, 7, 8])],
            max_targets_per_chunk=2,
        )
        self.assertEqual(len(chunks), 3)
        supervised = [token for _, targets in chunks for token in targets if token >= UNICODE_UNK_ID]
        self.assertEqual(supervised, [4, 5, 6, 7, 8])
        self.assertEqual(chunks[1][0], [BOS_ID, 4, 5, 6])
        self.assertEqual(chunks[1][1], [0, 0, 6, 7])
        self.assertEqual(chunks[2][0], [BOS_ID, 4, 5, 6, 7])
        self.assertEqual(chunks[2][1], [0, 0, 0, 0, 8])

    def test_collation_right_pads_inputs_and_targets(self):
        inputs, targets = collate_full_sequences(
            [([BOS_ID, 4], [4, 5]), ([BOS_ID], [5])], max_seq_len=4,
        )
        self.assertEqual(inputs.tolist(), [[BOS_ID, 4], [BOS_ID, 0]])
        self.assertEqual(targets.tolist(), [[4, 5], [5, 0]])

    def test_future_token_mutation_cannot_change_earlier_logits(self):
        model = ParameterMatchedGRUPrefixModel(
            self.vocab, dimension=8, hidden_size=8, max_seq_len=8,
        ).eval()
        left = torch.tensor([[BOS_ID, 4, 5, 6]], dtype=torch.long)
        right = torch.tensor([[BOS_ID, 4, 7, 6]], dtype=torch.long)
        with torch.no_grad():
            a = model(left, mask_ratio=0.0, depths=(3,))["logits_by_depth"][0]
            b = model(right, mask_ratio=0.0, depths=(3,))["logits_by_depth"][0]
        self.assertTrue(torch.equal(a[:, :2], b[:, :2]))


    def test_causal_evaluation_reads_real_prefix_and_returns_metrics(self):
        model = ParameterMatchedGRUPrefixModel(
            self.vocab, dimension=8, hidden_size=8, max_seq_len=8,
        )
        result = evaluate_causal(
            model, [([BOS_ID, 4, 5], 6), ([BOS_ID, 5], 4)], batch_size=2,
        )
        self.assertEqual(set(result), {"1", "2", "3"})
        self.assertGreaterEqual(result["3"]["nll_bits_per_codepoint"], 0.0)
        self.assertGreaterEqual(result["3"]["top1_accuracy"], 0.0)

    def test_compute_accounting_includes_repeated_prefix_positions(self):
        result = estimate_gru_compute(
            padded_positions=500, nonpadding_positions=500,
            dimension=32, hidden_size=36, vocab_size=1027,
        )
        self.assertEqual(result["padding_position_overhead"], 0)
        self.assertGreater(result["nonpadding_positions"]["approx_training_flops"], 0)
        self.assertEqual(
            result["macs_per_input_position"] * 500,
            result["nonpadding_positions"]["forward_macs"],
        )

    def test_full_sequence_loss_has_finite_gradients(self):
        model = ParameterMatchedGRUPrefixModel(
            self.vocab, dimension=8, hidden_size=8, max_seq_len=8,
        )
        inputs = torch.tensor([[BOS_ID, 4, 5]], dtype=torch.long)
        targets = torch.tensor([[4, 5, 6]], dtype=torch.long)
        output = model(inputs, mask_ratio=0.0, depths=(1, 2, 3))
        losses = [torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                  for logits in output["logits_by_depth"]]
        loss = torch.stack(losses).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
