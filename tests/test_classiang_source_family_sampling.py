import unittest

from prototype.classiang_unicode_transformer_fullwidth import allocate_family_target_budget


class SourceFamilyBudgetTests(unittest.TestCase):
    def test_each_policy_allocates_exact_budget(self):
        capacities = {"liji": 1000, "lunyu": 2000, "mengzi": 3000, "shijing": 4000, "zuozhuan": 5000}
        for policy in ("natural", "equal", "sqrt"):
            with self.subTest(policy=policy):
                quotas = allocate_family_target_budget(capacities, 8062, policy)
                self.assertEqual(sum(quotas.values()), 8062)
                self.assertTrue(all(0 <= quotas[k] <= capacities[k] for k in capacities))

    def test_equal_policy_is_equal_when_capacity_allows(self):
        quotas = allocate_family_target_budget(
            {"a": 1000, "b": 1000, "c": 1000, "d": 1000}, 800, "equal"
        )
        self.assertEqual(set(quotas.values()), {200})

    def test_capacity_saturation_redistributes_remaining_budget(self):
        quotas = allocate_family_target_budget(
            {"small": 10, "large_a": 1000, "large_b": 1000}, 510, "equal"
        )
        self.assertEqual(quotas["small"], 10)
        self.assertEqual(sum(quotas.values()), 510)
        self.assertGreater(quotas["large_a"], 10)
        self.assertEqual(quotas["large_a"], quotas["large_b"])

    def test_rejects_insufficient_capacity_and_unknown_policy(self):
        with self.assertRaises(ValueError):
            allocate_family_target_budget({"a": 10, "b": 20}, 31, "natural")
        with self.assertRaises(ValueError):
            allocate_family_target_budget({"a": 10}, 5, "mystery")


if __name__ == "__main__":
    unittest.main()
