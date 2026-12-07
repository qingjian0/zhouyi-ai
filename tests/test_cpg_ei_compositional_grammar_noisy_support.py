import copy
import unittest

from prototype.cpg_ei_compositional_grammar import (
    _truth_mask,
    enumerate_compositional_candidates,
    evaluate_protocol_views,
)
from prototype.cpg_ei_compositional_ood import generate_compositional_corpus
from prototype.cpg_ei_heldout_family_protocol import build_heldout_family_protocol
from prototype.cpg_ei_compositional_grammar_noisy_support import (
    apply_support_label_noise,
)


class NoisySupportCompositionalGrammarTests(unittest.TestCase):
    def _corpus(self):
        return generate_compositional_corpus(
            family_count=20, input_dim=6, output_dim=3, seed=20261207,
        )

    def test_noise_changes_support_only_and_is_reproducible(self):
        corpus = self._corpus()
        protocol = build_heldout_family_protocol(corpus, support_size=16, seed=20261208)
        first, first_summary = apply_support_label_noise(
            protocol, noise_rate=0.2, seed=20261209,
        )
        second, second_summary = apply_support_label_noise(
            protocol, noise_rate=0.2, seed=20261209,
        )
        self.assertEqual(first, second)
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(protocol["evaluator_view"], first["evaluator_view"])
        for split in ("meta_train", "validation", "test"):
            self.assertGreater(first_summary["support_label_flips"][split]["bits"], 0)
        self.assertFalse(first_summary["query_labels_mutated"])

    def test_noise_masks_are_nested_with_support_sizes(self):
        corpus = self._corpus()
        small = build_heldout_family_protocol(corpus, support_size=8, seed=20261210)
        large = build_heldout_family_protocol(corpus, support_size=16, seed=20261210)
        small_noisy, _ = apply_support_label_noise(small, noise_rate=0.25, seed=20261211)
        large_noisy, _ = apply_support_label_noise(large, noise_rate=0.25, seed=20261211)
        left = small_noisy["learner_view"]["test_episodes"]
        right = large_noisy["learner_view"]["test_episodes"]
        self.assertEqual(len(left), len(right))
        for episode_small, episode_large in zip(left, right):
            self.assertEqual(episode_small["support"], episode_large["support"][:8])

    def test_zero_noise_is_identity_and_one_noise_flips_every_support_bit(self):
        corpus = self._corpus()
        protocol = build_heldout_family_protocol(corpus, support_size=8, seed=20261212)
        clean, clean_summary = apply_support_label_noise(protocol, noise_rate=0.0, seed=20261213)
        inverted, inverted_summary = apply_support_label_noise(protocol, noise_rate=1.0, seed=20261213)
        self.assertEqual(clean, protocol)
        self.assertEqual(clean_summary["support_label_flips"]["test"]["flips"], 0)
        for before, after in zip(
            protocol["learner_view"]["test_episodes"],
            inverted["learner_view"]["test_episodes"],
        ):
            for row_before, row_after in zip(before["support"], after["support"]):
                self.assertEqual(row_after["target"], [1 - bit for bit in row_before["target"]])
        self.assertEqual(
            inverted_summary["support_label_flips"]["test"]["flips"],
            inverted_summary["support_label_flips"]["test"]["bits"],
        )

    def test_evaluator_query_label_mutation_does_not_change_rule_selection(self):
        corpus = self._corpus()
        protocol = build_heldout_family_protocol(corpus, support_size=16, seed=20261214)
        noisy, _ = apply_support_label_noise(protocol, noise_rate=0.1, seed=20261215)
        changed = copy.deepcopy(noisy)
        for query_record in changed["evaluator_view"]["test_query_targets"]:
            query_record["query_targets"] = [
                [1 - bit for bit in target_vector]
                for target_vector in query_record["query_targets"]
            ]
        candidates = enumerate_compositional_candidates(6)
        masks = tuple(_truth_mask(rule, 6) for rule in candidates)
        left = evaluate_protocol_views(corpus, noisy, candidates, masks, 6)
        right = evaluate_protocol_views(corpus, changed, candidates, masks, 6)
        self.assertEqual(left["test"]["selection_digest"], right["test"]["selection_digest"])

    def test_invalid_noise_rates_are_rejected(self):
        protocol = build_heldout_family_protocol(self._corpus(), support_size=8, seed=20261216)
        for rate in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                apply_support_label_noise(protocol, noise_rate=rate, seed=1)


if __name__ == "__main__":
    unittest.main()
