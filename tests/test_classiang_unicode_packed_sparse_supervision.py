import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest("optional PyTorch dependency is installed by the dedicated GRU workflow") from exc

from prototype.classiang_unicode_full_sequence_gru import select_full_sequence_windows
from prototype.classiang_unicode_packed_sparse_supervision import (
    collate_packed_sparse_windows, packed_sparse_loss,
)
from prototype.classiang_unicode_wavefront import BOS_ID
from prototype.classiang_unicode_packed_sparse_train import (\n    group_exposures_by_row, train_experiment,\n)


class PackedSparseSupervisionTests(unittest.TestCase):
    def test_exact_selected_exposures_map_to_one_packed_window_pass(self):
        windows = [
            [BOS_ID, 4, 5, 6, 7, 2],
            [BOS_ID, 5, 6, 7, 4, 2],
        ]
        rows, exposures = select_full_sequence_windows(
            windows, target_budget=5, vocab_size=16, seed=17,
        )
        inputs, targets, mask = collate_packed_sparse_windows(
            rows, exposures, max_seq_len=8,
        )
        self.assertEqual(int(mask.sum()), len(exposures))
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(mask.shape, targets.shape)
        self.assertEqual(inputs.shape[0], len(rows))
        self.assertLessEqual(inputs.shape[0], len(exposures))

    def test_unselected_positions_do_not_contribute_to_loss_gradient(self):
        targets = torch.tensor([[4, 5, 6]])
        selected = torch.tensor([[True, False, True]])
        logits = torch.randn(1, 3, 10, requires_grad=True)
        loss = packed_sparse_loss([logits], targets, selected)
        loss.backward()
        self.assertGreater(float(logits.grad[0, 0].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 1].abs().sum()), 0.0)
        self.assertGreater(float(logits.grad[0, 2].abs().sum()), 0.0)

    def test_rejects_unmatched_exposure(self):
        with self.assertRaises(ValueError):
            collate_packed_sparse_windows(
                [([BOS_ID, 4], [4, 5])], [((BOS_ID, 4), 9)],
                max_seq_len=8,
            )


    def test_sampler_exposures_partition_exactly_by_source_row(self):
        rows = [([BOS_ID, 4, 5], [4, 5, 6]), ([BOS_ID, 7], [7, 8])]
        exposures = [
            ((BOS_ID,), 4), ((BOS_ID, 4), 5), ((BOS_ID, 4, 5), 6),
            ((BOS_ID,), 7), ((BOS_ID, 7), 8),
        ]
        grouped = group_exposures_by_row(rows, exposures, vocab_size=16)
        self.assertEqual(grouped, [exposures[:3], exposures[3:]])

    def test_rejects_exposure_stream_out_of_row_order(self):
        rows = [([BOS_ID, 4], [4, 5])]
        with self.assertRaises(ValueError):
            group_exposures_by_row(rows, [((BOS_ID, 4), 5), ((BOS_ID,), 4)], vocab_size=16)


    def test_one_epoch_synthetic_training_smoke(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "corpus"
            output = Path(temp) / "output"
            root.mkdir()
            split_specs = {}
            for split, text, family in (
                ("train", "天地玄黄宇宙洪荒", "train-family"),
                ("dev", "天地玄黄", "dev-family"),
            ):
                raw = text.encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()
                row = {
                    "text": text,
                    "text_sha256": digest,
                    "utf8_bytes": len(raw),
                    "license_id": "CC0-1.0",
                    "source_family_id": family,
                    "unsupervised_pretraining_permitted": True,
                    "unsupervised_pretraining_review_id": "test-fixture-only",
                    "source_uri": f"urn:zhouyi-ai:test-fixture:{split}",
                    "upstream_commit": "test-fixture",
                    "unsupervised_pretraining_review_source_text_sha256": digest,
                    "unsupervised_pretraining_review_license_id": "CC0-1.0",
                    "unsupervised_pretraining_review_source_uri": f"urn:zhouyi-ai:test-fixture:{split}",
                    "unsupervised_pretraining_review_upstream_commit": "test-fixture",
                    "unsupervised_pretraining_review_allowed_use": "unsupervised_byte_lm_pretraining",
                }
                payload = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                filename = f"{split}.jsonl"
                (root / filename).write_bytes(payload)
                split_specs[split] = {
                    "path": filename,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "record_count": 1,
                    "source_families": [family],
                }
            manifest = {
                "release_tier": "provisional_source_text_seed",
                "status": "candidate_source_text_package_ready",
                "source_license_declaration": "CC0-1.0 (primary cohort)",
                "upstream_source": "synthetic-test-fixture",
                "upstream_commit": "test-fixture",
                "splits": split_specs,
            }
            (root / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False), encoding="utf-8",
            )
            report = train_experiment(
                root, output, epochs=1, batch_size=1, seed=17,
                max_train_targets_per_epoch=4, max_dev_examples=16,
                max_vocab_chars=16, dimension=8, hidden_size=8,
                max_seq_len=16, generation_tokens=2,
            )
            self.assertEqual(report["protocol"]["total_training_target_exposures"], 4)
            self.assertEqual(report["protocol"]["optimizer_steps"], 1)
            self.assertIsNotNone(report["profiler_one_step"])
            self.assertEqual(len(report["checkpoint_sha256"]), 64)
            self.assertTrue((output / "packed-sparse-gru-seed-17.pt").exists())
\n    def test_rejects_empty_exposures(self):
        with self.assertRaises(ValueError):
            collate_packed_sparse_windows(
                [([BOS_ID, 4], [4, 5])], [], max_seq_len=8,
            )

    def test_rejects_empty_depth_list(self):
        with self.assertRaises(ValueError):
            packed_sparse_loss([], torch.tensor([[4]]), torch.tensor([[True]]))


if __name__ == "__main__":
    unittest.main()
