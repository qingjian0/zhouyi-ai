import unittest

import torch

from prototype.anc_role_memory import ANCRoleMemoryPolicy


class ANCRoleMemoryPolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        self.model = ANCRoleMemoryPolicy(width=16, num_roles=4, max_slots=8)

    def test_role_conditioned_retrieval_and_gated_write(self):
        query = torch.randn(2, 16, requires_grad=True)
        memory = torch.randn(2, 5, 16, requires_grad=True)
        roles = torch.tensor([0, 2])
        result = self.model(query, roles, memory)
        self.assertEqual(tuple(result["retrieved"].shape), (2, 16))
        self.assertEqual(tuple(result["next_memory"].shape), (2, 5, 16))
        self.assertEqual(tuple(result["retrieval_weights"].shape), (2, 5))
        self.assertTrue(torch.allclose(
            result["retrieval_weights"].sum(-1), torch.ones(2), atol=1e-6
        ))
        self.assertTrue(((result["write_gate"] >= 0) & (result["write_gate"] <= 1)).all())
        loss = result["retrieved"].square().mean() + result["next_memory"].square().mean()
        loss.backward()
        self.assertIsNotNone(query.grad)
        self.assertIsNotNone(memory.grad)
        self.assertIsNotNone(self.model.role_embedding.weight.grad)

    def test_role_identity_changes_policy_state(self):
        query = torch.randn(1, 16)
        memory = torch.randn(1, 4, 16)
        a = self.model(query, torch.tensor([0]), memory)
        b = self.model(query, torch.tensor([1]), memory)
        self.assertFalse(torch.allclose(a["retrieved"], b["retrieved"]))

    def test_masked_slots_are_never_retrieved_or_written(self):
        query = torch.randn(1, 16)
        memory = torch.randn(1, 4, 16)
        mask = torch.tensor([[True, False, True, False]])
        result = self.model(query, torch.tensor([1]), memory, memory_mask=mask)
        self.assertEqual(float(result["retrieval_weights"][0, 1]), 0.0)
        self.assertEqual(float(result["retrieval_weights"][0, 3]), 0.0)
        self.assertIn(int(result["write_index"][0]), (0, 2))
        self.assertTrue(torch.equal(result["next_memory"][0, 1], memory[0, 1]))
        self.assertTrue(torch.equal(result["next_memory"][0, 3], memory[0, 3]))

    def test_halt_signal_is_bounded(self):
        result = self.model(
            torch.randn(3, 16), torch.tensor([0, 1, 2]), torch.randn(3, 2, 16)
        )
        self.assertTrue(((result["halt_probability"] >= 0)
                         & (result["halt_probability"] <= 1)).all())

    def test_rejects_invalid_roles_masks_and_nonfinite_values(self):
        query = torch.randn(1, 16)
        memory = torch.randn(1, 2, 16)
        with self.assertRaisesRegex(ValueError, "unknown role"):
            self.model(query, torch.tensor([9]), memory)
        with self.assertRaisesRegex(ValueError, "readable memory"):
            self.model(query, torch.tensor([0]), memory,
                       memory_mask=torch.zeros(1, 2, dtype=torch.bool))
        query[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.model(query, torch.tensor([0]), memory)


if __name__ == "__main__":
    unittest.main()
