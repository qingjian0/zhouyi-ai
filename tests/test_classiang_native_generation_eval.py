"""Tests for canonical native Classiang generation evaluation."""
from pathlib import Path
import importlib.util
import tempfile
import unittest

from prototype.classiang_native_generation_eval import (
    DEFAULT_PROMPTS,
    _common_prefix_ratio,
    _pairwise_common_span_metrics,
    _repeat_rate,
    _anti_collapse_diagnostics,
    _first_token_alignment,
    evaluate_checkpoint,
    main,
)


class NativeGenerationEvaluationTests(unittest.TestCase):
    def test_repeat_rate_handles_short_and_repetitive_text(self):
        self.assertEqual(_repeat_rate("", 2), 0.0)
        self.assertEqual(_repeat_rate("a", 2), 0.0)
        self.assertEqual(_repeat_rate("aaaaa", 2), 0.75)

    def test_common_prefix_ratio_measures_serial_parallel_agreement(self):
        self.assertEqual(_common_prefix_ratio("", ""), 1.0)
        self.assertEqual(_common_prefix_ratio("abc", "abc"), 1.0)
        self.assertEqual(_common_prefix_ratio("abcdef", "abcxyz"), 0.5)
        self.assertEqual(_common_prefix_ratio("abc", "xyz"), 0.0)
        self.assertEqual(_common_prefix_ratio("abc", "abcd"), 0.75)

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
    def test_checkpoint_evaluation_uses_serial_and_parallel_generation(self):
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
        self.assertEqual(report["parallel_decode"], "parallel_greedy")
        self.assertEqual(report["parallel_block_size"], 2)
        self.assertEqual(report["schema_version"], 5)
        self.assertIn("not a", report["claim_boundary"])
        self.assertGreaterEqual(report["mean_pairwise_common_span_ratio"], 0.0)
        self.assertLessEqual(report["mean_pairwise_common_span_ratio"], 1.0)
        self.assertGreaterEqual(report["parallel_greedy"]["mean_pairwise_common_span_ratio"], 0.0)
        self.assertLessEqual(report["parallel_greedy"]["mean_pairwise_common_span_ratio"], 1.0)
        for row in report["rows"]:
            self.assertLessEqual(row["generated_token_count"], 4)
            self.assertLessEqual(row["parallel_generated_token_count"], 4)
            self.assertIn("utf8_valid", row)
            self.assertIsInstance(row["utf8_valid"], bool)
            self.assertIn("parallel_utf8_valid", row)
            self.assertIsInstance(row["parallel_utf8_valid"], bool)
        self.assertEqual(
            report["utf8_valid_output_count"],
            sum(1 for row in report["rows"] if row["utf8_valid"]),
        )
        self.assertEqual(
            report["parallel_greedy"]["utf8_valid_output_count"],
            sum(1 for row in report["rows"] if row["parallel_utf8_valid"]),
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch model extra is not installed")
    def test_checkpoint_evaluation_reports_seeded_sampling_sweep(self):
        from prototype.classiang_native_language import (
            NativeClassiangLanguageModel, NativeLanguageConfig, save_native_language_checkpoint,
        )
        model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=16, parallel_prediction_horizon=2,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "sampling-native.pt"
            save_native_language_checkpoint(model, checkpoint)
            report = evaluate_checkpoint(
                checkpoint, max_new_tokens=4,
                sampling_temperatures=(0.8, 1.1), sampling_seeds=(3, 5),
            )
        sweep = report["sampling_diagnostics"]
        self.assertEqual(sweep["temperatures"], [0.8, 1.1])
        self.assertEqual(sweep["seeds"], [3, 5])
        self.assertEqual(len(sweep["results"]), 2)
        self.assertEqual(len(sweep["rows"]), 2 * 2 * len(DEFAULT_PROMPTS))
        for result in sweep["results"]:
            self.assertEqual(result["seed_count"], 2)
            self.assertGreaterEqual(result["mean_bigram_repeat_rate"], 0.0)
            self.assertLessEqual(result["mean_bigram_repeat_rate"], 1.0)
        self.assertIn("not evidence", sweep["claim_boundary"])

    def test_anti_collapse_gate_rejects_repetitive_and_prompt_collapsed_outputs(self):
        report = _anti_collapse_diagnostics(["aaaaaaaaaa"] * 5)
        self.assertFalse(report["passed"])
        self.assertIn("too_few_distinct_outputs", report["violations"])
        self.assertIn("high_bigram_repeat_rate", report["violations"])
        self.assertIn("near_duplicate_outputs", report["violations"])
        self.assertIn("not establish semantic correctness", report["claim_boundary"])

    def test_anti_collapse_gate_accepts_non_repetitive_distinct_diagnostic_outputs(self):
        report = _anti_collapse_diagnostics([
            "abcdefghij", "klmnopqrst", "uvwxyz1234", "ABCDEFGHIJ", "KLMNOPQRST",
        ])
        self.assertTrue(report["passed"])
        self.assertEqual(report["violations"], [])

    def test_first_token_alignment_does_not_require_full_sequence_equality(self):
        result = _first_token_alignment(
            [[10, 11, 12], [20, 21], []],
            [[10, 30, 31], [22, 21], [40]],
        )
        self.assertEqual(result["comparable_prompt_count"], 2)
        self.assertEqual(result["match_count"], 1)
        self.assertEqual(result["match_rate"], 0.5)
        self.assertIn("Later parallel offsets", result["interpretation"])

    def test_fail_on_degenerate_writes_report_before_returning_nonzero(self):
        from unittest.mock import patch
        report = {
            "anti_collapse_gate": {
                "passed": False,
                "violations": ["high_trigram_repeat_rate"],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            with patch("prototype.classiang_native_generation_eval.evaluate_checkpoint", return_value=report):
                status = main(["--checkpoint", "unused.pt", "--report", str(output), "--fail-on-degenerate"])
            self.assertEqual(status, 1)
            self.assertTrue(output.is_file())

    def test_evaluation_rejects_non_positive_generation_length(self):
        with self.assertRaisesRegex(ValueError, "max_new_tokens"):
            evaluate_checkpoint("unused.pt", max_new_tokens=0)


if __name__ == "__main__":
    unittest.main()
