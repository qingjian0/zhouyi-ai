import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.benchmark_classiang_gdn2_decay_initialization import (
        ProjectionAblationConfig, run_projection_ablation,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class GDN2DecayInitializationAblationTests(unittest.TestCase):
    def test_tiny_ablation_reports_both_styles_models_and_scenarios(self):
        report = run_projection_ablation(ProjectionAblationConfig(
            steps=2, batch_size=4, eval_examples_per_length=8,
            eval_batch_size=4, seeds=(17,),
        ))
        self.assertEqual(
            report["schema"], "zhouyi-ai.classiang-gdn2-decay-initialization-ablation-v1",
        )
        self.assertTrue(report["same_seed_initialization_and_batches_across_decay_styles"])
        self.assertEqual(len(report["runs"]), 8)
        self.assertEqual(
            {row["decay_style"] for row in report["runs"]}, {"uniform", "fla_lowrank"},
        )
        self.assertEqual(
            {row["model"] for row in report["runs"]}, {"gdn2", "integral_gdn2"},
        )
        self.assertEqual(
            {row["scenario"] for row in report["runs"]}, {"unique_keys", "repeated_keys"},
        )
        for row in report["runs"]:
            self.assertTrue(torch.isfinite(torch.tensor(row["last_40_step_mean_loss_nats"])))
            self.assertTrue(torch.isfinite(torch.tensor(row["mean_accuracy_all_lengths"])))


if __name__ == "__main__":
    unittest.main()
