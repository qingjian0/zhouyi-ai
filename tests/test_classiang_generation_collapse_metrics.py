import unittest

from prototype.classiang_generation_collapse_metrics import (
    continuation_metrics,
    distribution_metrics,
    stratified_generation_report,
)


class GenerationCollapseMetricTests(unittest.TestCase):
    def test_distribution_metrics_separate_entropy_and_prompt_conditioning(self):
        collapsed = [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0]]
        report = distribution_metrics(collapsed)
        self.assertEqual(report["distinct_top1_count"], 1)
        self.assertEqual(report["mean_pairwise_jsd_nats"], 0.0)
        self.assertLess(report["mean_normalized_entropy"], 1.0)
        conditioned = [[0.9, 0.1, 0.0], [0.1, 0.9, 0.0]]
        report = distribution_metrics(conditioned)
        self.assertEqual(report["distinct_top1_count"], 2)
        self.assertGreater(report["mean_pairwise_jsd_nats"], 0.0)

    def test_continuation_metrics_detect_repetition(self):
        report = continuation_metrics(
            [[1, 2, 1, 2, 1, 2], [3, 4, 5, 6]],
            ["天地天地天地", "玄黄宇宙"],
            unk_token_id=99, eos_token_id=2,
        )
        self.assertGreater(report["ngram_repeat_excess_rate"]["2"], 0.0)
        self.assertEqual(report["longest_repeated_span_tokens"], 3)
        self.assertEqual(report["eos_generation_rate"], 0.5)
        self.assertEqual(report["unk_token_rate"], 0.0)

    def test_repetition_is_measured_inside_each_suffix(self):
        report = continuation_metrics(
            [[1, 2, 3], [1, 2, 3]],
            ["天地玄", "天地玄"],
        )
        self.assertEqual(report["ngram_repeat_excess_rate"]["2"], 0.0)
        self.assertEqual(report["longest_repeated_span_tokens"], 0)

    def test_stratified_report_includes_target_quality_and_provenance(self):
        rows = [
            {"stratum":"in_domain","prompt_id":"p1","source_family_id":"book-a",
             "probabilities":[0.8,0.2],"target_id":0,"generated_token_ids":[0,1,0],"generated_text":"天地天"},
            {"stratum":"in_domain","prompt_id":"p2","source_family_id":"book-b",
             "probabilities":[0.2,0.8],"target_id":1,"generated_token_ids":[1,1,1],"generated_text":"地地地"},
        ]
        group = stratified_generation_report(rows, unk_token_id=99, eos_token_id=2)["strata"]["in_domain"]
        self.assertEqual(group["distribution"]["target_top1_accuracy"], 1.0)
        self.assertEqual(group["distribution"]["target_count"], 2)
        self.assertEqual(group["source_families"], ["book-a", "book-b"])
        self.assertEqual(group["prompt_ids"], ["p1", "p2"])

    def test_calibration_and_class_collapse_are_reported(self):
        rows = [
            {"stratum":"test","prompt_id":"a","source_family_id":"book-a",
             "probabilities":[0.8,0.2],"target_id":0,"generated_token_ids":[0],"generated_text":"甲"},
            {"stratum":"test","prompt_id":"b","source_family_id":"book-b",
             "probabilities":[0.2,0.8],"target_id":0,"generated_token_ids":[1],"generated_text":"乙"},
        ]
        report = stratified_generation_report(rows)["strata"]["test"]["distribution"]
        self.assertAlmostEqual(report["mean_top1_confidence"], 0.8)
        self.assertAlmostEqual(report["target_top1_accuracy"], 0.5)
        self.assertAlmostEqual(report["top1_calibration_ece_10bin"], 0.3)
        self.assertAlmostEqual(report["multiclass_brier_score"], 0.68)
        self.assertEqual(report["predicted_top1_class_histogram"], {"0": 1, "1": 1})
        self.assertEqual(report["target_class_histogram"], {"0": 2})
        self.assertGreater(report["predicted_top1_class_entropy_normalized"], 0.0)
        self.assertEqual(report["target_class_entropy_normalized"], 0.0)

    def test_rejects_invalid_probability_distribution(self):
        with self.assertRaises(ValueError):
            distribution_metrics([[0.0, 0.0]])

    def test_rejects_missing_stratum_fields(self):
        with self.assertRaises(ValueError):
            stratified_generation_report([{"stratum":"x"}])


if __name__ == "__main__":
    unittest.main()
