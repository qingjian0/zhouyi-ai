import unittest

import torch

from prototype.anc_role_memory import ANCRoleMemoryPolicy
from prototype.anc_memory_feedback import (
    apply_memory_actions,
    memory_policy_gradient_loss,
    sample_memory_actions,
    train_memory_policy_step,
)


class ANCMemoryFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)

    def test_sample_is_reproducible_and_deterministic_mode(self):
        p = torch.tensor([0.1, 0.9])
        g1 = torch.Generator().manual_seed(77)
        g2 = torch.Generator().manual_seed(77)
        a = sample_memory_actions(p, p, generator=g1)
        b = sample_memory_actions(p, p, generator=g2)
        self.assertTrue(torch.equal(a["write_action"], b["write_action"]))
        d = sample_memory_actions(p, p, deterministic=True)
        self.assertEqual(d["write_action"].tolist(), [False, True])

    def test_memory_commit_is_per_example(self):
        old = torch.zeros(2, 3, 4)
        proposed = torch.ones_like(old)
        result = apply_memory_actions(old, proposed, torch.tensor([True, False]))
        self.assertTrue(torch.equal(result[0], proposed[0]))
        self.assertTrue(torch.equal(result[1], old[1]))

    def test_delayed_reward_gradient_and_advantage_direction(self):
        wp = torch.tensor([0.8, 0.2], requires_grad=True)
        hp = torch.tensor([0.7, 0.3], requires_grad=True)
        write = torch.tensor([True, False])
        halt = torch.tensor([True, False])
        reward = torch.tensor([1.0, 1.0])
        loss, metrics = memory_policy_gradient_loss(
            wp, hp, write, halt, reward, baseline=0.5,
            entropy_coefficient=0.0,
        )
        loss.backward()
        # Minimize -advantage * log_prob: gradient descent raises the
        # probability of the rewarded sampled action (true -> negative grad)
        # and lowers the probability of the rewarded unselected action (false -> positive grad).
        self.assertLess(float(wp.grad[0]), 0.0)
        self.assertGreater(float(wp.grad[1]), 0.0)
        self.assertLess(float(hp.grad[0]), 0.0)
        self.assertGreater(float(hp.grad[1]), 0.0)
        self.assertAlmostEqual(float(metrics["mean_reward"]), 1.0)

    def test_full_policy_step_updates_parameters_and_commits_selected_memory(self):
        policy = ANCRoleMemoryPolicy(width=16, num_roles=3, max_slots=4)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        query = torch.randn(4, 16)
        roles = torch.tensor([0, 1, 2, 1])
        memory = torch.randn(4, 3, 16)
        before = policy.role_embedding.weight.detach().clone()
        result = train_memory_policy_step(
            policy, optimizer, query, roles, memory,
            episode_reward=torch.tensor([1.0, 0.0, 1.0, 0.0]),
            baseline=0.5,
            generator=torch.Generator().manual_seed(777),
        )
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertGreater(float(result["grad_norm"]), 0.0)
        self.assertFalse(torch.equal(before, policy.role_embedding.weight))
        self.assertEqual(tuple(result["next_memory"].shape), tuple(memory.shape))

    def test_invalid_reward_and_probability_rejected(self):
        p = torch.tensor([0.5, 0.5])
        action = torch.tensor([True, False])
        with self.assertRaisesRegex(ValueError, "finite"):
            memory_policy_gradient_loss(
                p, p, action, action, torch.tensor([1.0, float("nan")]), 0.0
            )
        with self.assertRaisesRegex(ValueError, "in \\[0, 1\\]"):
            sample_memory_actions(torch.tensor([1.2]), torch.tensor([0.5]))


if __name__ == "__main__":
    unittest.main()
