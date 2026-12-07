import copy
import unittest

from prototype.cpg_ei_active_anf import (
    _AffineGF2Space, identify_one_output, run_active_anf_identification,
)
from prototype.cpg_ei_degree_bounded_anf import degree_bounded_basis
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


class ActiveAnfIdentificationTests(unittest.TestCase):
    def test_independent_query_reduces_nullity_by_one(self):
        basis = degree_bounded_basis(2, 2)
        space = _AffineGF2Space(4, [((0, 0), 0), ((0, 1), 1), ((1, 0), 1)], basis)
        before = space.nullity
        self.assertTrue(space.add(0b1111, 0))
        self.assertEqual(space.nullity, before - 1)

    def test_dev_query_rejects_uniquely_fitted_wrong_degree_class(self):
        basis = degree_bounded_basis(2, 1)
        train = [
            {"state": [0, 0], "target": 0},
            {"state": [0, 1], "target": 0},
            {"state": [1, 0], "target": 0},
        ]
        development = [{"state": [1, 1], "target": 1}]
        result = identify_one_output(train, development, basis)
        self.assertEqual(result["status"], "model_class_rejected_on_development")
        self.assertEqual(result["queries"], 1)

    def test_degree_two_truth_is_identified_and_development_validated(self):
        basis = degree_bounded_basis(2, 2)
        train = [
            {"state": [0, 0], "target": 0},
            {"state": [0, 1], "target": 0},
            {"state": [1, 0], "target": 0},
        ]
        development = [{"state": [1, 1], "target": 1}]
        result = identify_one_output(train, development, basis)
        self.assertEqual(result["status"], "identified_and_development_validated")
        self.assertEqual(result["final_nullity"], 0)

    def test_locked_labels_do_not_change_active_results(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=4, output_dim=2, seed=20261207
        )
        changed = copy.deepcopy(corpus)
        for row in changed["rows"]:
            if row["state_split"] == "locked":
                row["target"] = [1 - bit for bit in row["target"]]
        left = run_active_anf_identification(corpus, degrees=(1, 2))
        right = run_active_anf_identification(changed, degrees=(1, 2))
        self.assertEqual(left["degree_summaries"], right["degree_summaries"])
        self.assertEqual(left["results"], right["results"])
        self.assertFalse(left["protocol"]["locked_labels_read"])

    def test_query_budget_is_explicit(self):
        basis = degree_bounded_basis(2, 2)
        train = [{"state": [0, 0], "target": 0}]
        development = [
            {"state": [0, 1], "target": 1},
            {"state": [1, 0], "target": 1},
            {"state": [1, 1], "target": 0},
        ]
        result = identify_one_output(train, development, basis, max_queries=1)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["queries"], 1)


if __name__ == "__main__":
    unittest.main()
