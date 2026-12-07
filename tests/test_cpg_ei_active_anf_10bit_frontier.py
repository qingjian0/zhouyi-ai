import unittest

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

    def test_degree_five_basis_has_638_terms(self):
        from prototype.cpg_ei_degree_bounded_anf import degree_bounded_basis
        self.assertEqual(len(degree_bounded_basis(10, 5)), 638)


if __name__ == "__main__":
    unittest.main()
