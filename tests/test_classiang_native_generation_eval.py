"""Tests for canonical native Classiang generation evaluation."""
from pathlib import Path
import importlib.util
import tempfile
import unittest

from prototype.classiang_native_generation_eval import (
    DEFAULT_PROMPTS,
    _pairwise_common_span_metrics,
    _repeat_rate,
    evaluate_checkpoint,
)


class NativeGenerationEvaluationTests(unittest.TestCase):
    def test_repeat_rate_handles_short_and_repetitive_text(self):
        self.assertEqual(_repeat_rate("", 2), 0.0)
        self.assertEqual(_repeat_rate("a", 2), 0.0)
        self.assertEqual(_repeat_rate("aaaaa", 2), 0.75)

    def test_pairwise_common_span_metrics_detect_shared_generation_collapse(self):
        metrics = _pairwise_common_span_metrics([
            "prompt-one-shared-suffix",
            "prompt-two-shared-suffix",
            "prompt-three-shared-suffix",
        ])
        self.assertGreater(metrics["mean_pairwise_common_span_ratio"], 0.0)
        self.assertGreaterEqual(metrics["max_pairwise_common_span_ratio"],
                                metrics["mean_pairwise_common_span_ratio"])
        identical = _pairwise_common_span_metrics(["same-output", "same-output"])
        self.assertEqual(identical["mean_pairwise_common_span_ratio"], 1.0)
        self.assertEqual(identical["max_pairwise_common_span_ratio"], 1.0)
        self.assertEqual(_pairwise_common_span_metrics(["only-one-output"]),
                         {"mean_pairwise_common_span_ratio": 0.0,
                          "max_pairwise_common_span_ratio": 0.0})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch model extra is not installed")
    def test_checkpoint_evaluation_uses_all_fixed_prompts_and_reports_diagnostics(self):
        from prototype.classiang_native_language import (
            NativeClassiangLanguageModel, NativeLanguageConfig, save_native_language_checkpoint,
        )
        model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=16, parallel_prediction_horizon=2,
            )
        )
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "tiny-native.pt"
            save_native_language_checkpoint(model, checkpoint)
            report = evaluate_checkpoint(checkpoint, max_new_tokens=4)

        self.assertEqual(report["prompt_count"], len(DEFAULT_PROMPTS))
        self.assertEqual(len(report["rows"]), len(DEFAULT_PROMPTS))
        self.assertGreaterEqual(report["distinct_output_count"], 1)
        self.assertLessEqual(report["distinct_output_count"], len(DEFAULT_PROMPTS))
        self.assertEqual(report["max_new_tokens"], 4)
        self.assertEqual(report["parameter_count"], model.parameter_count())
        self.assertEqual(report["decode"], "greedy")
        self.assertEqual(report["schema_version"], 2)
        self.assertIn("not a semantic Gold evaluation", report["claim_boundary"])
        self.assertGreaterEqual(report["mean_pairwise_common_span_ratio"], 0.0)
        self.assertLessEqual(report["mean_pairwise_common_span_ratio"], 1.0)
        self.assertGreaterEqual(report["max_pairwise_common_span_ratio"], 0.0)
        self.assertLessEqual(report["max_pairwise_common_span_ratio"], 1.0)
        for row in report["rows"]:
            self.assertLessEqual(row["generated_token_count"], 4)
            self.assertGreaterEqual(row["unique_character_ratio"], 0.0)
            self.assertLessEqual(row["unique_character_ratio"], 1.0)
            self.assertGreaterEqual(row["bigram_repeat_rate"], 0.0)
            self.assertLessEqual(row["bigram_repeat_rate"], 1.0)
            self.assertGreaterEqual(row["trigram_repeat_rate"], 0.0)
            self.assertLessEqual(row["trigram_repeat_rate"], 1.0)
            self.assertIn("utf8_valid", row)
            self.assertIsInstance(row["utf8_valid"], bool)
        self.assertEqual(
            report["utf8_valid_output_count"],
            sum(1 for row in report["rows"] if row["utf8_valid"]),
        )

    def test_evaluation_rejects_non_positive_generation_length(self):
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            evaluate_checkpoint("unused.pt", max_new_tokens=0)


if __name__ == "__main__":
    unittest.main()
