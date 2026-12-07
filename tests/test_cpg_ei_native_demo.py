import json
import subprocess
import sys
import unittest

from prototype.cpg_ei_native_demo import build_demo_result


class CpgEiNativeDemoTests(unittest.TestCase):
    def test_module_cli_emits_stable_json_without_stderr(self):
        first = subprocess.run(
            [sys.executable, "-m", "prototype.cpg_ei_native_demo"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        second = subprocess.run(
            [sys.executable, "-m", "prototype.cpg_ei_native_demo"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stderr, "")
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(second.stderr, "")
        self.assertEqual(first.stdout, second.stdout)
        payload = json.loads(first.stdout)
        self.assertEqual(payload["demo"], "cpg-ei-native-cycle")
        self.assertEqual(payload["fixture"], "synthetic-only")
        self.assertEqual(payload["semantic_status"], "HYPOTHESIS_ONLY")
        self.assertEqual(payload["lifecycle_status"], "NOT_PERSISTED")
        self.assertGreaterEqual(payload["candidate_count"], 1)
        self.assertEqual(len(payload["candidates"]), payload["candidate_count"])
        for candidate in payload["candidates"]:
            self.assertEqual(candidate["semantic_status"], "HYPOTHESIS_ONLY")
            self.assertEqual(candidate["inference_status"], "abstained")
            self.assertTrue(candidate["abstention_reason"])
            self.assertTrue(candidate["evidence_refs"])
            self.assertTrue(candidate["commit_digest"])
            self.assertIn("yixiang:v1:transition", candidate["context"])
            self.assertEqual(candidate["prediction"]["gold_status"], "not_gold")

    def test_clean_demo_runs_full_native_cycle_and_is_reproducible(self):
        first = build_demo_result()
        second = build_demo_result()
        self.assertEqual(first, second)
        self.assertEqual(first["demo"], "cpg-ei-native-cycle")
        self.assertEqual(first["fixture"], "synthetic-only")
        self.assertGreaterEqual(first["candidate_count"], 1)
        self.assertEqual(first["semantic_status"], "HYPOTHESIS_ONLY")
        self.assertEqual(first["lifecycle_status"], "NOT_PERSISTED")
        self.assertEqual(first["coordination_status"], "COMPLETE")
        for candidate in first["candidates"]:
            self.assertEqual(candidate["semantic_status"], "HYPOTHESIS_ONLY")
            self.assertEqual(candidate["inference_status"], "abstained")
            self.assertTrue(candidate["abstention_reason"])
            self.assertEqual(candidate["budget_used"]["native_relation_count"], 2)
            self.assertGreaterEqual(candidate["budget_used"]["csg_gcr_expanded_states"], 1)
            self.assertTrue(candidate["evidence_refs"])
            self.assertTrue(candidate["commit_digest"])
            self.assertEqual(
                candidate["prediction"]["gold_status"], "not_gold",
            )
            self.assertIn(
                "yixiang:v1:transition",
                candidate["context"],
            )

    def test_demo_never_claims_gold_or_persistence(self):
        result = build_demo_result()
        self.assertEqual(result["lifecycle_status"], "NOT_PERSISTED")
        self.assertIn(
            "Synthetic fixture; not classical Gold or a semantic-quality result.",
            result["limitations"],
        )


if __name__ == "__main__":
    unittest.main()
