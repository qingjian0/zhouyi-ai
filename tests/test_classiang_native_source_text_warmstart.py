"""Tests for hash- and license-bound source-text language warm-start."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        NativeClassiangLanguageModel, NativeLanguageConfig,
        save_native_language_checkpoint,
    )
    from prototype.classiang_native_joint import _load_cc0_source_text_initialization


@unittest.skipIf(torch is None, "install the optional model extra")
class SourceTextWarmStartTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = NativeLanguageConfig(
            d_model=8, n_layers=1, num_classiang_slots=2, max_seq_len=16,
        )
        model = NativeClassiangLanguageModel(self.config)
        self.checkpoint = self.root / "source.pt"
        save_native_language_checkpoint(model, self.checkpoint)
        self.report_path = self.root / "source-report.json"
        self.report = {
            "format": "zhouyi-ai.native-classiang-source-text-pretraining-report",
            "schema_version": 1,
            "model_type": model.model_type,
            "license_cohort": "CC0-1.0",
            "config": {
                "dimension": 8, "layers": 1, "slots": 2,
                "max_seq_len_bytes": 16, "parallel_prediction_horizon": 4,
                "stateful_stream_training": True,
                "training_objective": "next_byte_ce+0.25*parallel_span_ce",
            },
            "checkpoint_sha256": hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            "corpus_manifest_sha256": "a" * 64,
            "source_repository": "gujilab/chinese-classical-corpus",
            "source_commit": "pinned-test-commit",
            "semantic_gold_used": False,
            "locked_test_loaded": False,
            "cc_by_sa_cohort_loaded": False,
            "attribution_required": False,
            "share_alike_required": False,
        }
        self.write_report()

    def tearDown(self):
        self.temp.cleanup()

    def write_report(self):
        self.report_path.write_text(json.dumps(self.report, sort_keys=True), encoding="utf-8")

    def load_model(self):
        return _load_cc0_source_text_initialization(
            checkpoint_path=self.checkpoint, report_path=self.report_path,
            config=self.config, device="cpu",
        )

    def test_loads_hash_bound_cc0_checkpoint(self):
        restored, provenance = self.load_model()
        self.assertEqual(restored.config, self.config)
        self.assertTrue(provenance["enabled"])
        self.assertEqual(provenance["license_cohort"], "CC0-1.0")
        self.assertFalse(provenance["semantic_gold_used"])

    def test_rejects_cc_by_sa_checkpoint_to_prevent_license_mixing(self):
        self.report["license_cohort"] = "CC-BY-SA-4.0"
        self.write_report()
        with self.assertRaisesRegex(ValueError, "only an isolated CC0"):
            self.load_model()

    def test_rejects_checkpoint_hash_mismatch(self):
        self.report["checkpoint_sha256"] = "0" * 64
        self.write_report()
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load_model()

    def test_rejects_dimension_mismatch(self):
        self.report["config"]["dimension"] = 16
        self.write_report()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.load_model()

    def test_rejects_missing_source_commit(self):
        self.report.pop("source_commit")
        self.write_report()
        with self.assertRaisesRegex(ValueError, "pinned corpus provenance"):
            self.load_model()

    def test_rejects_non_stateful_pretraining_objective(self):
        self.report["config"]["stateful_stream_training"] = False
        self.write_report()
        with self.assertRaisesRegex(ValueError, "stateful parallel objective"):
            self.load_model()

    def test_rejects_gold_or_locked_test_claims(self):
        self.report["semantic_gold_used"] = True
        self.write_report()
        with self.assertRaisesRegex(ValueError, "non-Gold"):
            self.load_model()


if __name__ == "__main__":
    unittest.main()
