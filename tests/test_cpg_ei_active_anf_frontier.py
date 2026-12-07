import copy
import unittest

from prototype.cpg_ei_active_anf_frontier import run_frontier
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


class ActiveAnfNineBitFrontierTests(unittest.TestCase):
    def test_nine_bit_protocol_has_256_128_128_split(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=9, output_dim=2, seed=20261207,
        )
        self.assertEqual(corpus["manifest"]["states_per_family"], 512)
        self.assertEqual(corpus["manifest"]["state_split_per_family"], {
            "train": 256, "development": 128, "locked": 128,
        })

    def test_locked_targets_do_not_change_frontier_results(self):
        # Keep this regression small while exercising the same 9-bit protocol.
        from prototype.cpg_ei_active_anf import run_active_anf_identification
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=9, output_dim=2, seed=20261207,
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

    def test_frontier_metadata_is_explicit(self):
        report = run_frontier(
            families=5, input_dim=9, output_dim=2,
            seed=20261207, degrees=(5,),
        )
        design = report["protocol"]["frontier_design"]
        self.assertEqual(design["degree_5_basis_size"], 382)
        self.assertEqual(design["development_queries_per_family"], 128)
        self.assertEqual(design["locked_states_per_family"], 128)
        self.assertFalse(design["locked_labels_read"])


if __name__ == "__main__":
    unittest.main()
