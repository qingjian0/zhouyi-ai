import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.benchmark_classiang_memory_collision import make_keys, run_episode, run_gate_sweep


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class MemoryCollisionBenchmarkTests(unittest.TestCase):
    def test_keys_have_requested_pairwise_cosine(self):
        keys = make_keys(8, 0.25)
        gram = keys @ keys.T
        off_diagonal = gram[~torch.eye(8, dtype=torch.bool)]
        torch.testing.assert_close(off_diagonal, torch.full_like(off_diagonal, 0.25))

    def test_orthogonal_and_dense_keys_are_finite(self):
        for cosine in (0.0, 0.1, 0.5, 0.75):
            keys = make_keys(16, cosine)
            self.assertTrue(bool(torch.isfinite(keys).all()))
            torch.testing.assert_close(keys.norm(dim=-1), torch.ones(16, dtype=keys.dtype))

    def test_gate_sweep_records_both_integral_mechanisms(self):
        result = run_gate_sweep((8,), (0.25,), (17,), (0.05, 0.1), (0.5, 0.8), (0.0, 1.0))
        self.assertEqual(len(result["runs"]), 16)
        self.assertEqual({row["model"] for row in result["runs"]}, {"integral_delta", "integral_gdn2"})
        for row in result["runs"]:
            self.assertTrue(all(math.isfinite(row[key]) for key in (
                "pre_overwrite_mse", "post_overwrite_target_mse", "collateral_drift_mse",
            )))

    def test_gdn2_channel_profile_exercises_independent_gates(self):
        uniform = run_episode(8, 0.25, 17, channel_gate_strength=0.0)
        torch.testing.assert_close(
            torch.tensor(uniform["gdn2"]["pre_overwrite_mse"]),
            torch.tensor(uniform["delta"]["pre_overwrite_mse"]),
            atol=1e-10, rtol=1e-10,
        )
        profiled = run_episode(8, 0.25, 17, channel_gate_strength=1.0)
        self.assertGreater(
            abs(profiled["gdn2"]["pre_overwrite_mse"] - profiled["delta"]["pre_overwrite_mse"]),
            1e-6,
        )

    def test_episode_compares_all_four_memory_mechanisms(self):
        result = run_episode(8, 0.25, 17)
        self.assertEqual(set(result), {"additive", "delta", "dual_fixed_0_5", "integral_delta", "gdn2", "integral_gdn2"})
        for metrics in result.values():
            self.assertEqual(set(metrics), {"pre_overwrite_mse", "post_overwrite_target_mse", "collateral_drift_mse"})
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()
