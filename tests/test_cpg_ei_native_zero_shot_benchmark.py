import unittest
from prototype.cpg_ei_native_zero_shot_benchmark import (
    LEGACY_V1_V2_HELD_OUT_TRIPLES, LOCKED_TEST_TRIPLES, VALIDATION_TRIPLES, PositionMLP, run_benchmark,
)

class NativeZeroShotCompositionBenchmarkV3Tests(unittest.TestCase):
    def test_fresh_balanced_split_and_pair_coverage(self):
        report=run_benchmark(seeds=(7,),epochs=1); p=report["protocol"]
        self.assertFalse(p["gold_data_used"])
        self.assertFalse(p["test_labels_used_for_training_or_selection"])
        self.assertFalse(p["source_family_overlap"])
        self.assertTrue(p["held_out_family_feature_pairs_unseen"])
        self.assertTrue(p["locked_test_compositions_seen_during_training"] is False)
        self.assertTrue(p["all_primitive_pairs_seen_during_training"])
        self.assertEqual(tuple(map(tuple,p["legacy_v1_v2_held_out_compositions_excluded_from_v3"])),LEGACY_V1_V2_HELD_OUT_TRIPLES)
        self.assertEqual(tuple(map(tuple,p["validation_held_out_compositions"])),VALIDATION_TRIPLES)
        self.assertEqual(tuple(map(tuple,p["locked_test_held_out_compositions"])),LOCKED_TEST_TRIPLES)
        self.assertEqual((p["training_triple_count"],p["train_examples"],p["validation_examples"],p["locked_test_examples"]),(31,372,36,72))
        self.assertEqual(p["validation_class_counts"],{"0":12,"1":12,"2":12})
        self.assertEqual(p["locked_test_class_counts"],{"0":24,"1":24,"2":24})
    def test_mlp_receives_same_family_factors(self):
        c=PositionMLP.encode((0,1,2),"source-C")
        d=PositionMLP.encode((0,1,2),"source-D")
        self.assertEqual(len(c),28)
        self.assertEqual(len(d),28)
        self.assertNotEqual(c[-4:],d[-4:])
    def test_validation_only_selection_and_per_composition_reporting(self):
        report=run_benchmark(seeds=(11,),epochs=2); run=report["runs"][0]; result=run["locked_test"]
        self.assertIn(run["selection"]["native_learning_rate"],(0.025,0.05,0.1,0.2))
        self.assertIn(run["selection"]["mlp_learning_rate"],(0.02,0.035,0.05))
        for name in ("native_classiang","ordinary_mlp","symbolic_rule_oracle"):
            self.assertEqual(result[name]["count"],72)
            self.assertGreaterEqual(result[name]["accuracy"],0.)
            self.assertLessEqual(result[name]["accuracy"],1.)
            self.assertEqual(len(result[name]["confusion_matrix"]),3)
        self.assertEqual(result["symbolic_rule_oracle"]["accuracy"],1.)
        self.assertEqual(run["rule_recovery"]["status"],"unique_exact_fit")
        self.assertEqual(run["rule_recovery"]["solution_count"],1)
        self.assertEqual(run["rule_recovery"]["coefficients"],[1,2,1,2,1,1,0])
        self.assertEqual(run["validation"]["train_only_mod3_polynomial_rule_recovery"]["accuracy"],1.)
        self.assertEqual(result["train_only_mod3_polynomial_rule_recovery"]["accuracy"],1.)
        self.assertEqual(len(result["native_per_composition"]),12)
        self.assertTrue(all(x["count"]==6 for x in result["native_per_composition"].values()))
    def test_multiseed_report_is_claim_bounded(self):
        report=run_benchmark(seeds=(17,29),epochs=1)
        self.assertEqual([x["seed"] for x in report["runs"]],[17,29])
        self.assertIn("held-out domain-attribute pairings",report["protocol"]["claim_boundary"])
        self.assertIn("native_validation_candidates",report["runs"][0]["selection"])

if __name__=="__main__": unittest.main()
