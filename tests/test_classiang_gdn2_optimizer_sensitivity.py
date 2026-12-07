import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.benchmark_classiang_gdn2_optimizer_sensitivity import (
        SensitivityConfig, run_optimizer_sensitivity,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class GDN2OptimizerSensitivityTests(unittest.TestCase):
    def test_tiny_sweep_reports_both_models_and_scenarios(self):
        report = run_optimizer_sensitivity(SensitivityConfig(
            steps=2, batch_size=4, eval_examples_per_length=8,
            eval_batch_size=4, seeds=(17,), learning_rates=(0.003,),
        ))
        self.assertEqual(report["schema"], "zhouyi-ai.classiang-gdn2-optimizer-sensitivity-v1")
        self.assertTrue(report["same_seed_initialization_across_learning_rates"])
        self.assertEqual(len(report["runs"]), 4)
        self.assertEqual({x["model"] for x in report["runs"]}, {"gdn2", "integral_gdn2"})
        self.assertEqual({x["scenario"] for x in report["runs"]}, {"unique_keys", "repeated_keys"})
        for row in report["runs"]:
            self.assertTrue(torch.isfinite(torch.tensor(row["last_40_step_mean_loss_nats"])))
            self.assertTrue(torch.isfinite(torch.tensor(row["mean_accuracy_all_lengths"])))

    def test_rejects_duplicate_or_nonpositive_learning_rates(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            run_optimizer_sensitivity(SensitivityConfig(
                steps=1, batch_size=2, eval_examples_per_length=2, eval_batch_size=2,
                seeds=(17,), learning_rates=(0.001, 0.001),
            ))
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            run_optimizer_sensitivity(SensitivityConfig(
                steps=1, batch_size=2, eval_examples_per_length=2, eval_batch_size=2,
                seeds=(17,), learning_rates=(0.0,),
            ))


if __name__ == "__main__":
    unittest.main()
