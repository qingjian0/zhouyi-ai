import unittest

import torch

from prototype.anc_latent_workspace import ANCLatentWorkspace


class ANCLatentWorkspaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        self.module = ANCLatentWorkspace(width=16, slots=3, rounds=2)

    def test_workspace_shapes_and_gradients(self):
        states = torch.randn(2, 4, 16, requires_grad=True)
        result = self.module(states)
        self.assertEqual(tuple(result["workspace"].shape), (2, 3, 16))
        self.assertEqual(tuple(result["agents"].shape), (2, 4, 16))
        self.assertEqual(tuple(result["attention"].shape), (2, 3, 4))
        result["workspace"].square().mean().backward()
        self.assertIsNotNone(states.grad)
        self.assertTrue(torch.isfinite(states.grad).all())

    def test_agent_permutation_equivariance(self):
        states = torch.randn(1, 4, 16)
        permutation = torch.tensor([2, 0, 3, 1])
        left = self.module(states)
        right = self.module(states[:, permutation])
        self.assertTrue(torch.allclose(left["workspace"], right["workspace"], atol=1e-6))
        self.assertTrue(torch.allclose(
            left["agents"][:, permutation], right["agents"], atol=1e-6
        ))

    def test_masked_agent_has_no_workspace_attention_or_output(self):
        states = torch.randn(1, 3, 16)
        mask = torch.tensor([[True, False, True]])
        result = self.module(states, mask)
        self.assertEqual(float(result["attention"][..., 1].abs().max()), 0.0)
        self.assertEqual(float(result["agents"][:, 1].abs().max()), 0.0)
        self.assertEqual(int(result["active_agents"][0]), 2)

    def test_invalid_empty_active_set_and_nonfinite_inputs(self):
        states = torch.randn(1, 2, 16)
        with self.assertRaisesRegex(ValueError, "at least one active"):
            self.module(states, torch.zeros(1, 2, dtype=torch.bool))
        states[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.module(states)

    def test_constructor_validation(self):
        with self.assertRaisesRegex(ValueError, "width"):
            ANCLatentWorkspace(width=4)
        with self.assertRaisesRegex(ValueError, "slots"):
            ANCLatentWorkspace(width=16, slots=0)


if __name__ == "__main__":
    unittest.main()
