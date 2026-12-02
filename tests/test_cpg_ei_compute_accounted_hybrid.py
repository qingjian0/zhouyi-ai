import builtins
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prototype.cpg_ei_compute_accounted_hybrid import (
    derive_train_only_support_features,
    load_hybrid_family_models,
    load_hybrid_model_bundle,
    predict_hybrid_family,
    run_compute_accounted_comparison,
    run_support_constrained_hybrid,
    write_json_report,
)
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


class TestComputeAccountedSupportHybrid(unittest.TestCase):
    def setUp(self):
        self.corpus = generate_mixed_corpus(
            family_count=5, input_dim=4, output_dim=7, seed=711
        )

    def test_support_features_use_training_labels_only(self):
        changed = copy.deepcopy(self.corpus)
        for row in changed["rows"]:
            if row["state_split"] != "train":
                row["target"] = [1 - bit for bit in row["target"]]
        original = derive_train_only_support_features(self.corpus)
        mutated = derive_train_only_support_features(changed)
        self.assertEqual(
            original["family_features"],
            mutated["family_features"],
        )
        self.assertEqual(
            original["candidate_output_train_score_evaluations"],
            mutated["candidate_output_train_score_evaluations"],
        )

    def test_locked_labels_do_not_change_selected_hybrid_weights(self):
        changed = copy.deepcopy(self.corpus)
        for row in changed["rows"]:
            if row["state_split"] == "locked":
                row["target"] = [1 - bit for bit in row["target"]]
        original = run_support_constrained_hybrid(
            self.corpus, max_epochs=10, patience=3
        )
        mutated = run_support_constrained_hybrid(
            changed, max_epochs=10, patience=3
        )
        self.assertEqual(
            original["candidate_accounting"],
            mutated["candidate_accounting"],
        )
        for left_family, right_family in zip(
            original["family_results"], mutated["family_results"]
        ):
            for left, right in zip(
                left_family["output_fits"], right_family["output_fits"]
            ):
                self.assertEqual(left["best_epoch"], right["best_epoch"])
                self.assertEqual(
                    left["selected_weights_sha256"],
                    right["selected_weights_sha256"],
                )
                self.assertEqual(
                    left["best_development_log_loss"],
                    right["best_development_log_loss"],
                )

    def test_matched_compute_report_accounts_for_same_corpus(self):
        report = run_compute_accounted_comparison(
            self.corpus, max_epochs=8, patience=3
        )
        self.assertEqual(
            report["corpus_sha256"],
            self.corpus["manifest"]["corpus_sha256"],
        )
        methods = report["methods"]
        self.assertGreater(
            methods["exhaustive_symbolic"]["candidate_output_train_score_evaluations"],
            0,
        )
        self.assertEqual(
            methods["full_polynomial_early_stopping"]["feature_accounting"][
                "feature_count_excluding_bias_per_output"
            ],
            15,
        )
        hybrid_features = methods["symbolic_support_constrained_hybrid"][
            "feature_accounting"
        ]["feature_count_excluding_bias"]
        self.assertGreaterEqual(hybrid_features["min"], 1)
        self.assertLessEqual(hybrid_features["max"], 15)
        self.assertGreaterEqual(
            methods["symbolic_support_constrained_hybrid"]["wall_seconds"], 0
        )
        self.assertGreaterEqual(
            methods["symbolic_support_constrained_hybrid"][
                "peak_traced_allocation_delta_bytes"
            ],
            0,
        )
        if report["optimizer_config"]["optimizer_backend"] == "numpy-vectorized-float64":
            full_accounting = methods["full_polynomial_early_stopping"]["feature_accounting"]
            self.assertEqual(full_accounting["training_feature_encodings"], 5 * 8 * 16)
            self.assertEqual(
                full_accounting["development_feature_encodings_for_checkpoint_selection"],
                5 * 4 * 16,
            )
            hybrid_compute = methods["symbolic_support_constrained_hybrid"]["compute_accounting"]
            self.assertLess(
                hybrid_compute["training_feature_encodings"],
                hybrid_compute["gradient_feature_contributions"],
            )
            self.assertLess(
                hybrid_compute["development_feature_encodings_for_checkpoint_selection"],
                hybrid_compute["gradient_feature_contributions"],
            )


    def test_scalar_fallback_accounting_counts_preencoded_rows_once(self):
        original_import = builtins.__import__

        def without_numpy(name, *args, **kwargs):
            if name == "numpy":
                raise ImportError("simulated minimal installation")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_numpy):
            report = run_compute_accounted_comparison(
                self.corpus, max_epochs=3, patience=2
            )

        self.assertEqual(
            report["optimizer_config"]["optimizer_backend"],
            "stdlib-scalar-reference",
        )
        methods = report["methods"]
        full = methods["full_polynomial_early_stopping"]["feature_accounting"]
        self.assertEqual(full["training_feature_encodings"], 5 * 8 * 16)
        self.assertEqual(
            full["development_feature_encodings_for_checkpoint_selection"],
            5 * 4 * 16,
        )
        hybrid = methods["symbolic_support_constrained_hybrid"]["compute_accounting"]
        self.assertLess(
            hybrid["training_feature_encodings"],
            hybrid["gradient_feature_contributions"],
        )
        self.assertLess(
            hybrid["development_feature_encodings_for_checkpoint_selection"],
            hybrid["gradient_feature_contributions"],
        )

    def test_empty_training_split_is_rejected(self):
        changed = copy.deepcopy(self.corpus)
        for row in changed["rows"]:
            row["state_split"] = "locked"
        with self.assertRaises(ValueError):
            run_support_constrained_hybrid(
                changed, max_epochs=2, patience=1
            )

    def test_hybrid_checkpoint_round_trips_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hybrid-model.json"
            report = run_support_constrained_hybrid(
                self.corpus, max_epochs=10, patience=3,
                optimizer_backend="numpy", checkpoint_path=path,
            )
            bundle = load_hybrid_model_bundle(path)
            self.assertEqual(bundle["trained_family_count"], 5)
            self.assertEqual(bundle["corpus_sha256"], self.corpus["manifest"]["corpus_sha256"])
            self.assertEqual(report["checkpoint"]["bundle_sha256"], bundle["bundle_sha256"])
            family_id = bundle["models"][0]["family_id"]
            models = load_hybrid_family_models(path, family_id)
            self.assertEqual(len(models), 7)
            prediction = predict_hybrid_family(path, family_id, (0, 0, 0, 0))
            self.assertEqual(len(prediction), 7)
            self.assertTrue(all(value in (0, 1) for value in prediction))
            bundle["models"][0]["weights_by_output"][0][0][0] += 0.1
            path.write_text(json.dumps(bundle), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_hybrid_model_bundle(path)

    def test_report_writer_emits_parseable_json_with_newline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            write_json_report({"ok": True}, path)
            raw = path.read_text(encoding="utf-8")
            self.assertTrue(raw.endswith("\n"))
            self.assertEqual(json.loads(raw), {"ok": True})


if __name__ == "__main__":
    unittest.main()
