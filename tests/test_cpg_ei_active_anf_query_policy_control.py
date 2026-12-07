import copy
import unittest

from prototype.cpg_ei_active_anf_query_policy_control import (
    run_query_policy_control,
)
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


class ActiveAnfQueryPolicyControlTests(unittest.TestCase):
    def _corpus(self):
        return generate_mixed_corpus(
            family_count=5, input_dim=10, output_dim=2, seed=20261207,
        )

    def test_rank_first_and_random_controls_use_matched_protocol(self):
        report = run_query_policy_control(
            self._corpus(), degree=5, query_order_seeds=(11, 23),
        )
        self.assertFalse(report["protocol"]["locked_labels_read"])
        self.assertEqual(report["protocol"]["query_budgets"], [32, 64, 128, 192, 256])
        self.assertEqual(
            report["policy_summaries"]["rank_first"]["systems"], 10,
        )
        self.assertEqual(
            report["policy_summaries"]["random_all_replicates"]["systems"], 20,
        )
        for row in report["results"]:
            self.assertLessEqual(row["queries"], 256)
            self.assertLessEqual(row["final_rank"], 638)
            self.assertEqual(
                row["independent_queries"],
                row["final_rank"] - row["initial_rank"],
            )

    def test_random_query_order_is_reproducible(self):
        first = run_query_policy_control(
            self._corpus(), degree=5, query_order_seeds=(11, 23),
        )
        second = run_query_policy_control(
            self._corpus(), degree=5, query_order_seeds=(11, 23),
        )
        self.assertEqual(first["results"], second["results"])
        self.assertEqual(first["policy_summaries"], second["policy_summaries"])

    def test_locked_label_mutations_do_not_change_results(self):
        corpus = self._corpus()
        changed = copy.deepcopy(corpus)
        for row in changed["rows"]:
            if row["state_split"] == "locked":
                row["target"] = [1 - bit for bit in row["target"]]
        left = run_query_policy_control(
            corpus, degree=5, query_order_seeds=(11, 23),
        )
        right = run_query_policy_control(
            changed, degree=5, query_order_seeds=(11, 23),
        )
        self.assertEqual(left["results"], right["results"])
        self.assertEqual(left["policy_summaries"], right["policy_summaries"])
        self.assertFalse(right["protocol"]["locked_labels_read"])


if __name__ == "__main__":
    unittest.main()
