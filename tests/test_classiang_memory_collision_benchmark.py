import math
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.benchmark_classiang_memory_collision import (
        MATCHED_CHANNEL_BETA,
        make_keys,
        run_episode,
        run_gate_sweep,
    )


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

    def test_gate_sweep_records_mean_matched_integral_mechanisms(self):
        result = run_gate_sweep(
            (8,), (0.25,), (17,), (0.05, 0.1), (0.5, 0.8), (0.0, 1.0),
        )
        self.assertEqual(len(result["runs"]), 32)
        self.assertEqual(
            {row["model"] for row in result["runs"]},
            {"delta_beta_0_75", "gdn2", "integral_delta_beta_0_75", "integral_gdn2"},
        )
        self.assertEqual(result["mean_scalar_beta"], MATCHED_CHANNEL_BETA)
        for row in result["runs"]:
            self.assertTrue(all(math.isfinite(row[key]) for key in (
                "pre_overwrite_mse", "post_overwrite_target_mse", "collateral_drift_mse",
            )))

    def test_zero_dispersion_matches_scalar_beta_controls(self):
        uniform = run_episode(8, 0.25, 17, channel_gate_strength=0.0)
        for channel_model, scalar_model in (
            ("gdn2", "delta_beta_0_75"),
            ("integral_gdn2", "integral_delta_beta_0_75"),
        ):
            for metric in (
                "pre_overwrite_mse",
                "post_overwrite_target_mse",
                "collateral_drift_mse",
            ):
                self.assertAlmostEqual(
                    uniform[channel_model][metric],
                    uniform[scalar_model][metric],
                    delta=1e-10,
                )

    def test_channel_dispersion_changes_update_allocation(self):
        uniform = run_episode(8, 0.25, 17, channel_gate_strength=0.0)
        profiled = run_episode(8, 0.25, 17, channel_gate_strength=1.0)
        self.assertGreater(
            abs(profiled["gdn2"]["pre_overwrite_mse"] - uniform["gdn2"]["pre_overwrite_mse"]),
            1e-6,
        )
        self.assertGreater(
            abs(profiled["integral_gdn2"]["post_overwrite_target_mse"]
                - uniform["integral_gdn2"]["post_overwrite_target_mse"]),
            1e-6,
        )

    def test_episode_compares_eight_memory_controls(self):
        result = run_episode(8, 0.25, 17)
        self.assertEqual(
            set(result),
            {
                "additive", "delta", "delta_beta_0_75", "dual_fixed_0_5",
                "integral_delta", "integral_delta_beta_0_75", "gdn2", "integral_gdn2",
            },
        )
        for metrics in result.values():
            self.assertEqual(
                set(metrics),
                {"pre_overwrite_mse", "post_overwrite_target_mse", "collateral_drift_mse"},
            )
            self.assertTrue(all(math.isfinite(value) and value >= 0 for value in metrics.values()))


if __name__ == "__main__":
    unittest.main()
