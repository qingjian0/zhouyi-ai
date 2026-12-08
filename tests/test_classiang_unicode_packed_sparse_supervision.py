import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated GRU workflow") from exc

from prototype.classiang_unicode_full_sequence_gru import select_full_sequence_windows
from prototype.classiang_unicode_packed_sparse_supervision import (
    collate_packed_sparse_windows, packed_sparse_loss,
)
from prototype.classiang_unicode_wavefront import BOS_ID


class PackedSparseSupervisionTests(unittest.TestCase):
    def test_exact_selected_exposures_map_to_one_packed_window_pass(self):
        windows = [
            [BOS_ID, 4, 5, 6, 7, 2],
            [BOS_ID, 5, 6, 7, 4, 2],
        ]
        rows, exposures = select_full_sequence_windows(
            windows, target_budget=5, vocab_size=16, seed=17,
        )
        inputs, targets, mask = collate_packed_sparse_windows(
            rows, exposures, max_seq_len=8,
        )
        self.assertEqual(int(mask.sum()), len(exposures))
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(mask.shape, targets.shape)
        self.assertEqual(inputs.shape[0], len(rows))
        self.assertLessEqual(inputs.shape[0], len(exposures))

    def test_unselected_positions_do_not_contribute_to_loss_gradient(self):
        targets = torch.tensor([[4, 5, 6]])
        selected = torch.tensor([[True, False, True]])
        logits = torch.randn(1, 3, 10, requires_grad=True)
        loss = packed_sparse_loss([logits], targets, selected)
        loss.backward()
        self.assertGreater(float(logits.grad[0, 0].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 1].abs().sum()), 0.0)
        self.assertGreater(float(logits.grad[0, 2].abs().sum()), 0.0)

    def test_rejects_unmatched_exposure(self):
        with self.assertRaises(ValueError):
            collate_packed_sparse_windows(
                [([BOS_ID, 4], [4, 5])], [((BOS_ID, 4), 9)],
                max_seq_len=8,
            )

    def test_rejects_empty_exposures(self):
        with self.assertRaises(ValueError):
            collate_packed_sparse_windows(
                [([BOS_ID, 4], [4, 5])], [], max_seq_len=8,
            )

    def test_rejects_empty_depth_list(self):
        with self.assertRaises(ValueError):
            packed_sparse_loss([], torch.tensor([[4]]), torch.tensor([[True]]))


if __name__ == "__main__":
    unittest.main()
