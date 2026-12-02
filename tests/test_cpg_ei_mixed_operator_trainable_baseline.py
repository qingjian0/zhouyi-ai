import json
import tempfile
import unittest
from pathlib import Path

from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus
from prototype.cpg_ei_mixed_operator_trainable_baseline import (
    load_model_bundle, load_model_from_bundle, run_trainable_baseline,
)


class TestTrainablePolynomialBaseline(unittest.TestCase):
    def test_small_mixed_corpus_trains_and_reports_locked_metrics(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=4, output_dim=7, seed=211
        )
        report = run_trainable_baseline(corpus, epochs=12, learning_rate=0.1)
        self.assertEqual(report["development_summary"]["families"], 5)
        self.assertEqual(report["locked_summary"]["families"], 5)
        self.assertEqual(len(report["family_results"]), 5)
        for split in ("development_summary", "locked_summary"):
            metrics = report[split]
            self.assertTrue(0.0 <= metrics["mean_bit_accuracy"] <= 1.0)
            self.assertTrue(0.0 <= metrics["mean_exact_state_accuracy"] <= 1.0)
        self.assertIn("not cross-family meta-learning", report["evaluation_protocol"])
        self.assertIn("fixed exhaustive Boolean monomial basis", report["claim_boundary"])

    def test_serialized_model_bundle_round_trips_and_checks_digest(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=4, output_dim=7, seed=211
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model-bundle.json"
            report = run_trainable_baseline(
                corpus, epochs=12, learning_rate=0.1,
                checkpoint_path=checkpoint,
            )
            bundle = load_model_bundle(checkpoint)
            self.assertEqual(bundle["trained_family_count"], 5)
            self.assertEqual(bundle["corpus_sha256"], corpus["manifest"]["corpus_sha256"])
            self.assertEqual(report["checkpoint"]["bundle_sha256"], bundle["bundle_sha256"])
            family_id = bundle["models"][0]["family_id"]
            model = load_model_from_bundle(checkpoint, family_id)
            first = next(row for row in corpus["rows"] if row["family_id"] == family_id)
            prediction = model.predict(tuple(first["state"]))
            self.assertEqual(len(prediction), 7)
            self.assertTrue(all(value in (0, 1) for value in prediction))
            bundle["models"][0]["weights"][0][0] += 1.0
            checkpoint.write_text(json.dumps(bundle), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_model_bundle(checkpoint)

    def test_empty_training_family_is_not_silently_accepted(self):
        corpus = generate_mixed_corpus(
            family_count=5, input_dim=3, output_dim=2, seed=19
        )
        for row in corpus["rows"]:
            row["state_split"] = "locked"
        with self.assertRaises(ValueError):
            run_trainable_baseline(corpus, epochs=2)


if __name__ == "__main__":
    unittest.main()
