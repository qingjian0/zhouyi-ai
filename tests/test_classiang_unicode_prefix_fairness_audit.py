import unittest

from prototype.classiang_unicode_prefix_fairness_audit import (
    _matched_counts_from_examples,
    _reconstruct_exposures,
)


class PrefixTrainingExposureFairnessTests(unittest.TestCase):
    def test_matched_counts_use_only_observed_training_targets(self):
        examples = [
            ((1, 4), 5),
            ((1, 4), 6),
            ((1, 5), 6),
            ((1, 4), 5),
        ]
        unigram, bigram, context = _matched_counts_from_examples(examples)
        self.assertEqual(unigram[5], 2)
        self.assertEqual(unigram[6], 2)
        self.assertEqual(bigram[(4, 5)], 2)
        self.assertEqual(bigram[(4, 6)], 1)
        self.assertEqual(bigram[(5, 6)], 1)
        self.assertEqual(context[4], 3)
        self.assertEqual(context[5], 1)

    def test_reconstruction_is_deterministic_and_epoch_bounded(self):
        windows = [
            [1, 4, 5, 6, 7, 8, 2],
            [1, 5, 6, 7, 8, 9, 2],
        ]
        first, counts = _reconstruct_exposures(
            windows, seed=17, epochs=3, max_examples=4,
        )
        second, second_counts = _reconstruct_exposures(
            windows, seed=17, epochs=3, max_examples=4,
        )
        self.assertEqual(first, second)
        self.assertEqual(counts, [4, 4, 4])
        self.assertEqual(counts, second_counts)
        self.assertEqual(len(first), 12)

    def test_zero_budget_preserves_all_four_per_window_samples(self):
        windows = [
            [1, 4, 5, 6, 7, 8, 2],
            [1, 5, 6, 7, 8, 9, 2],
        ]
        examples, counts = _reconstruct_exposures(
            windows, seed=17, epochs=2, max_examples=0,
        )
        self.assertEqual(counts, [8, 8])
        self.assertEqual(len(examples), 16)


if __name__ == "__main__":
    unittest.main()
