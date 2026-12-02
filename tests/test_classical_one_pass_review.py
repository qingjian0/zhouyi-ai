import unittest

from prototype.classical_one_pass_review import (
    INPUT_RATE, OUTPUT_RATE, SYSTEM_PROMPT, cost, digest, payload_for, estimate, failed_attempt_row,
)


class ClassicalOnePassReviewTests(unittest.TestCase):
    def test_cost_uses_conservative_peak_rate_card(self):
        self.assertEqual(INPUT_RATE, 2.0)
        self.assertEqual(OUTPUT_RATE, 8.0)
        self.assertAlmostEqual(cost(1_000_000, 1_000_000), 10.0)

    def test_long_text_preserves_opening_and_closing_context(self):
        row = {
            "work_id": "zhouyi_jing", "text": "开头" + "中" * 5000 + "结尾",
        }
        payload, truncated = payload_for(row, 1000)
        self.assertTrue(truncated)
        self.assertTrue(payload["text"].startswith("开头"))
        self.assertTrue(payload["text"].endswith("结尾"))
        self.assertLessEqual(len(payload["text"]), 1000)

    def test_budget_estimate_includes_output_cap(self):
        row = {"work_id": "laozi", "text": "道可道，非常道。"}
        value = estimate(row, 4500, 160)
        self.assertGreater(value, cost(0, 160))

    def test_task_digest_ignores_review_output_metadata(self):
        source = {"case_id": "x", "text": "原文", "gold_admitted": False}
        reviewed = dict(source, single_pass_review={"decision": "pass"},
                        queue_manifest_sha256="a" * 64, queue_task_sha256="b" * 64)
        self.assertEqual(digest(source), digest(reviewed))

    def test_failed_prior_attempt_is_recorded_as_non_gold_abstention(self):
        source = {
            "case_id": "classical16:zhouyi_jing:zhouyi#12",
            "work_id": "zhouyi_jing",
            "text": "周易文本",
            "gold_admitted": False,
            "training_eligible": False,
        }
        recorded, charge = failed_attempt_row(source, "a" * 64, "deepseek-flash", 4000, 160)
        review = recorded["single_pass_review"]
        self.assertEqual(review["decision"], "abstain")
        self.assertIsNone(review["invocation_id"])
        self.assertEqual(review["usage_source"], "conservative_estimate")
        self.assertIn("provider_response_unusable", review["flags"])
        self.assertFalse(recorded["gold_admitted"])
        self.assertFalse(recorded["training_eligible"])
        self.assertEqual(recorded["queue_task_sha256"], digest(source))
        self.assertGreater(charge, 0)

    def test_prompt_keeps_layer_and_gold_boundaries(self):
        self.assertIn("不是版本认证", SYSTEM_PROMPT)
        self.assertIn("Gold准入", SYSTEM_PROMPT)
        self.assertIn("彖", SYSTEM_PROMPT)
        self.assertIn("文言", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
