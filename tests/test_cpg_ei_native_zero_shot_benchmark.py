import unittest
from prototype.cpg_ei_native_zero_shot_benchmark import LOCKED_TEST_TRIPLES, VALIDATION_TRIPLES, run_benchmark

class NativeZeroShotCompositionBenchmarkTests(unittest.TestCase):
    def test_split_integrity_and_pair_coverage(self):
        report=run_benchmark(seeds=(7,),epochs=1); p=report["protocol"]
        self.assertFalse(p["gold_data_used"])
        self.assertFalse(p["test_labels_used_for_training_or_selection"])
        self.assertFalse(p["source_family_overlap"])
        self.assertFalse(p["locked_test_compositions_seen_during_training"])
        self.assertTrue(p["all_primitive_pairs_seen_during_training"])
        self.assertEqual(tuple(map(tuple,p["validation_held_out_compositions"])),VALIDATION_TRIPLES)
        self.assertEqual(tuple(map(tuple,p["locked_test_held_out_compositions"])),LOCKED_TEST_TRIPLES)
        self.assertEqual((p["train_examples"],p["validation_examples"],p["locked_test_examples"]),(588,18,24))
    def test_validation_only_selection_and_locked_metrics(self):
        report=run_benchmark(seeds=(11,),epochs=2); run=report["runs"][0]; result=run["locked_test"]
        self.assertIn(run["selection"]["native_learning_rate"],(0.025,0.05,0.1,0.2))
        self.assertIn(run["selection"]["mlp_learning_rate"],(0.02,0.035,0.05))
        for name in ("native_classiang","ordinary_mlp","symbolic_rule_oracle"):
            self.assertEqual(result[name]["count"],24)
            self.assertGreaterEqual(result[name]["accuracy"],0.)
            self.assertLessEqual(result[name]["accuracy"],1.)
            self.assertEqual(len(result[name]["confusion_matrix"]),3)
        self.assertEqual(result["symbolic_rule_oracle"]["accuracy"],1.)
    def test_multiseed_report_is_claim_bounded(self):
        report=run_benchmark(seeds=(17,29),epochs=1)
        self.assertEqual([x["seed"] for x in report["runs"]],[17,29])
        self.assertIn("not ancient-text semantics",report["protocol"]["claim_boundary"])
        self.assertIn("native_validation_candidates",report["runs"][0]["selection"])

if __name__=="__main__": unittest.main()
