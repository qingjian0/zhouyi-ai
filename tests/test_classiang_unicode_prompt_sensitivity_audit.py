import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_unicode_prompt_sensitivity_audit import _jsd, audit
    from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
    from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary


@unittest.skipIf(torch is None, "PyTorch is installed by the focused Unicode model workflow")
class UnicodePromptSensitivityAuditTests(unittest.TestCase):
    def test_jsd_is_zero_for_identical_distributions(self):
        distribution = torch.tensor([0.1, 0.2, 0.7])
        self.assertAlmostEqual(_jsd(distribution, distribution), 0.0, places=7)

    def test_jsd_is_symmetric_and_positive_for_distinct_distributions(self):
        left = torch.tensor([0.9, 0.1, 0.0])
        right = torch.tensor([0.0, 0.2, 0.8])
        forward = _jsd(left, right)
        reverse = _jsd(right, left)
        self.assertGreater(forward, 0.0)
        self.assertAlmostEqual(forward, reverse, places=7)

    def test_jsd_handles_unnormalized_nonnegative_inputs(self):
        self.assertAlmostEqual(
            _jsd(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 6.0])),
            0.0, places=7,
        )

    def test_audit_runs_end_to_end_on_a_tiny_synthetic_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocabulary = UnicodeCharacterVocabulary(("a", "b", "c", "d"))
            config = {
                "dimension": 8,
                "slots": 2,
                "max_seq_len": 12,
                "max_depth": 1,
                "local_kernel_size": 3,
            }
            model = NativeUnicodeLocalContextDenoiser(vocabulary, **config)
            checkpoint_path = root / "tiny.pt"
            torch.save({
                "format": "zhouyi-ai.unicode-prefix-next-token-checkpoint",
                "schema_version": 1,
                "vocabulary": list(vocabulary.characters),
                "model_config": config,
                "state_dict": model.state_dict(),
            }, checkpoint_path)
            training_report_path = root / "training-report.json"
            training_report_path.write_text(json.dumps({
                "benchmark_id": "synthetic-test",
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "source_seed_manifest_sha256": "synthetic",
                "protocol": {
                    "locked_test_opened": False,
                    "future_context_visible": False,
                    "noise_levels": [0.5, 1.0],
                },
                "generation": {
                    "rows": [
                        {"prompt": "ab"},
                        {"prompt": "cd"},
                    ],
                },
            }), encoding="utf-8")
            output_path = root / "audit.json"

            report = audit(
                checkpoint_path, training_report_path, output_path,
                generation_tokens=2,
            )

            self.assertTrue(output_path.is_file())
            self.assertEqual(report["source_checkpoint_sha256"], hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())
            self.assertEqual(set(report["results_by_noise"]), {"0.5", "1.0"})
            self.assertEqual(report["results_by_noise"]["1.0"]["prompt_count"], 2)
            self.assertFalse(report["protocol"]["training_performed"])


if __name__ == "__main__":
    unittest.main()
