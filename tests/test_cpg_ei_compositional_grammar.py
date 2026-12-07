import copy
import unittest

from prototype.cpg_ei_compositional_grammar import (
    enumerate_compositional_candidates,
    evaluate_protocol_views,
    run_fewshot_composition_benchmark,
)
from prototype.cpg_ei_compositional_ood import generate_compositional_corpus
from prototype.cpg_ei_heldout_family_protocol import build_heldout_family_protocol
from prototype.cpg_ei_compositional_grammar import _teacher_rule_map, _truth_mask


class HeldoutCompositionalGrammarTests(unittest.TestCase):
    def test_six_bit_grammar_has_45_unique_truth_functions(self):
        candidates = enumerate_compositional_candidates(6)
        self.assertEqual(len(candidates), 45)
        self.assertEqual(len({_truth_mask(rule, 6) for rule in candidates}), 45)

    def test_generated_teacher_rules_are_inside_candidate_grammar(self):
        corpus = generate_compositional_corpus(
            family_count=20, input_dim=6, output_dim=3, seed=1711,
        )
        candidates = set(enumerate_compositional_candidates(6))
        for rules in _teacher_rule_map(corpus).values():
            self.assertTrue(all(rule in candidates for rule in rules))

    def test_fewshot_views_are_nested_and_query_labels_are_separate(self):
        corpus = generate_compositional_corpus(
            family_count=20, input_dim=6, output_dim=3, seed=1712,
        )
        small = build_heldout_family_protocol(corpus, support_size=8, seed=1713)
        large = build_heldout_family_protocol(corpus, support_size=16, seed=1713)
        self.assertEqual(
            small["learner_view"]["test_episodes"][0]["support"],
            large["learner_view"]["test_episodes"][0]["support"][:8],
        )
        self.assertNotIn("query_targets", small["learner_view"]["test_episodes"][0])
        self.assertEqual(len(small["evaluator_view"]["test_query_targets"]), 4)

    def test_locked_query_label_mutation_does_not_change_selected_rules(self):
        corpus = generate_compositional_corpus(
            family_count=20, input_dim=6, output_dim=3, seed=1714,
        )
        changed = copy.deepcopy(corpus)
        for row in changed["rows"]:
            if row["family_split"] == "locked" and row["state_split"] == "locked":
                row["target"] = [1 - bit for bit in row["target"]]
        candidates = enumerate_compositional_candidates(6)
        masks = tuple(_truth_mask(rule, 6) for rule in candidates)
        protocol_a = build_heldout_family_protocol(corpus, support_size=16, seed=1715)
        protocol_b = build_heldout_family_protocol(changed, support_size=16, seed=1715)
        a = evaluate_protocol_views(corpus, protocol_a, candidates, masks, 6)
        b = evaluate_protocol_views(changed, protocol_b, candidates, masks, 6)
        self.assertEqual(a["test"]["selection_digest"], b["test"]["selection_digest"])

    def test_small_benchmark_reports_validation_and_unseen_test_families(self):
        report = run_fewshot_composition_benchmark(
            family_count=20, input_dim=6, output_dim=2,
            seeds=(1716,), support_sizes=(8, 16, 32),
        )
        self.assertEqual(len(report["results"]), 3)
        self.assertEqual(len(report["aggregate_results"]), 6)
        for row in report["results"]:
            self.assertEqual(row["family_split_counts"]["locked"], 4)
            self.assertEqual(row["test"]["summary"]["families"], 4)
            self.assertEqual(row["candidate_count"], 45)


if __name__ == "__main__":
    unittest.main()
