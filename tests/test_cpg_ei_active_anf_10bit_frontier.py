import copy
import unittest

from prototype.cpg_ei_active_anf import run_active_anf_identification
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


class ActiveAnfTenBitFrontierTests(unittest.TestCase):
    def test_ten_bit_protocol_has_512_256_256_split(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=10, output_dim=2, seed=20261207,
        )
        self.assertEqual(corpus["manifest"]["states_per_family"], 1024)
        self.assertEqual(corpus["manifest"]["state_split_per_family"], {
            "train": 512, "development": 256, "locked": 256,
        })

    def test_locked_targets_do_not_change_active_frontier_results(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=10, output_dim=2, seed=20261207,
        )
        changed = copy.deepcopy(corpus)
        for row in changed["rows"]:
            if row["state_split"] == "locked":
                row["target"] = [1 - bit for bit in row["target"]]
        left = run_active_anf_identification(corpus, degrees=(5,))
        right = run_active_anf_identification(changed, degrees=(5,))
        self.assertEqual(left["results"], right["results"])
        self.assertEqual(left["degree_summaries"], right["degree_summaries"])
        self.assertFalse(left["protocol"]["locked_labels_read"])

    def test_degree_five_basis_has_638_terms(self):
        from prototype.cpg_ei_degree_bounded_anf import degree_bounded_basis
        self.assertEqual(len(degree_bounded_basis(10, 5)), 638)


if __name__ == "__main__":
    unittest.main()
