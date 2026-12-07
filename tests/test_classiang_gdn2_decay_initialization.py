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
        _GDN2DecayRecallModel, _capture_common_initialization,
        _apply_common_initialization, _COMMON_MEMORY_MODULES,
    )


@unittest.skipIf(torch is None, "PyTorch is installed by the focused model workflow")
class GDN2DecayInitializationAblationTests(unittest.TestCase):

    def test_copy_control_matches_all_non_decay_modules_exactly(self):
        from prototype.benchmark_classiang_gdn2_decay_initialization import (
            _assert_common_initialization_equal,
        )
        for integral in (False, True):
            torch.manual_seed(991)
            uniform = _GDN2DecayRecallModel("uniform", integral=integral)
            torch.manual_seed(991)
            fla = _GDN2DecayRecallModel("fla_lowrank", integral=integral)
            _assert_common_initialization_equal(uniform, fla)
            captured = _capture_common_initialization(uniform)
            self.assertEqual(
                set(captured["memory"]),
                set(_COMMON_MEMORY_MODULES) | (
                    {"integration_projection", "read_projection"} if integral else set()
                ),
            )
            self.assertEqual(
                uniform.memory.decay_style, "uniform",
            )
            self.assertEqual(
                fla.memory.decay_style, "fla_lowrank",
            )

    def test_tiny_ablation_reports_both_styles_models_and_scenarios(self):
        report = run_projection_ablation(ProjectionAblationConfig(
            steps=2, batch_size=4, eval_examples_per_length=8,
            eval_batch_size=4, seeds=(17,),
        ))
        self.assertEqual(
            report["schema"], "zhouyi-ai.classiang-gdn2-decay-initialization-ablation-v1",
        )
        self.assertTrue(report["shared_non_decay_parameters_identical_across_styles"])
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
