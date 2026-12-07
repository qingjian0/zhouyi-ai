import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        NativeClassiangLanguageModel,
        NativeLanguageConfig,
        load_native_language_checkpoint,
        save_native_language_checkpoint,
    )
    from prototype.classiang_native_parallel_distill import (
        _offset_pairs,
        _run_epoch,
        distill_parallel_heads,
        parallel_distribution_distillation_loss,
    )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class NativeParallelDistillationTests(unittest.TestCase):
    def model(self):
        return NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
                max_seq_len=8,
                dropout=0.0,
                parallel_prediction_horizon=3,
            )
        )

    def rows(self, prefix):
        return [
            {
                "source_text_id": f"{prefix}-a",
                "source_family_id": f"{prefix}-family-a",
                "text": "甲乙丙丁戊己庚辛壬癸",
            },
            {
                "source_text_id": f"{prefix}-b",
                "source_family_id": f"{prefix}-family-b",
                "text": "天地玄黄宇宙洪荒日月盈昃",
            },
        ]

    def test_parameter_count_includes_frozen_parameters(self):
        model = self.model()
        expected = sum(parameter.numel() for parameter in model.parameters())
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.assertEqual(model.parameter_count(), expected)

    def test_distribution_loss_is_zero_for_identical_logits_and_detaches_teacher(self):
        logits = torch.randn(5, 17, requires_grad=True)
        teacher = logits.detach().clone().requires_grad_(True)
        loss, metrics = parallel_distribution_distillation_loss(logits, teacher)
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertAlmostEqual(float(metrics["total_variation"]), 0.0, places=6)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNone(teacher.grad)

    def test_distribution_loss_moves_student_toward_teacher(self):
        student = torch.tensor([[5.0, -1.0, 0.0]], requires_grad=True)
        teacher = torch.tensor([[-1.0, 5.0, 0.0]])
        before = torch.softmax(student.detach(), dim=-1)
        loss, _ = parallel_distribution_distillation_loss(
            student, teacher, kl_weight=1.0, tv_weight=0.1,
        )
        loss.backward()
        with torch.no_grad():
            updated = student - 0.25 * student.grad
            after = torch.softmax(updated, dim=-1)
            target = torch.softmax(teacher, dim=-1)
        self.assertGreater(float(after[0, 1]), float(before[0, 1]))
        self.assertLess(float(torch.abs(after - target).sum()),
                        float(torch.abs(before - target).sum()))

    def test_forward_kl_and_teacher_top1_ce_move_proposals_toward_teacher(self):
        teacher = torch.tensor([[-1.0, 5.0, 0.0]])
        for objective in ("forward_kl", "teacher_top1_ce"):
            with self.subTest(objective=objective):
                student = torch.tensor([[5.0, -1.0, 0.0]], requires_grad=True)
                before = torch.softmax(student.detach(), dim=-1)
                loss, metrics = parallel_distribution_distillation_loss(
                    student, teacher, objective=objective,
                )
                self.assertEqual(metrics["teacher_top1_match_rate"].item(), 0.0)
                loss.backward()
                self.assertLess(float(student.grad[0, 1]), 0.0)
                self.assertGreater(float(student.grad[0, 0]), 0.0)
                with torch.no_grad():
                    after = torch.softmax(student - 0.1 * student.grad, dim=-1)
                self.assertGreater(float(after[0, 1]), float(before[0, 1]))

    def test_distillation_rejects_unknown_objective(self):
        with self.assertRaisesRegex(ValueError, "objective"):
            parallel_distribution_distillation_loss(
                torch.randn(2, 5), torch.randn(2, 5), objective="unknown",
            )

    def test_offset_pairs_align_parallel_heads_with_later_causal_positions(self):
        input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long)
        causal = torch.arange(1 * 6 * 11, dtype=torch.float32).reshape(1, 6, 11)
        parallel = torch.arange(1 * 6 * 3 * 11, dtype=torch.float32).reshape(1, 6, 3, 11)
        pairs = list(_offset_pairs(
            {"logits": causal, "parallel_logits": parallel},
            input_ids, horizon=3,
        ))
        self.assertEqual([item[0] for item in pairs], [1, 2, 3])
        for offset, student, teacher, count in pairs:
            usable = input_ids.shape[1] - offset
            self.assertEqual(count, usable)
            self.assertTrue(torch.equal(student, parallel[:, :usable, offset - 1, :].reshape(-1, 11)))
            self.assertTrue(torch.equal(teacher, causal[:, offset - 1:-1, :].reshape(-1, 11)))

    def test_distillation_updates_only_parallel_heads(self):
        model = self.model()
        causal_before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if not name.startswith("parallel_token_heads.")
        }
        head_before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if name.startswith("parallel_token_heads.")
        }
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("parallel_token_heads."))
        heads = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(heads, lr=2e-3)
        metrics = _run_epoch(
            model, self.rows("train"), max_seq_len=8, batch_size=2,
            seed=17, epoch=0, optimizer=optimizer, kl_weight=1.0, tv_weight=0.1,
        )
        self.assertGreater(metrics["future_offset_targets"], 0)
        self.assertGreaterEqual(metrics["mean_reverse_kl"], 0.0)
        self.assertGreaterEqual(metrics["mean_total_variation"], 0.0)
        self.assertGreaterEqual(metrics["teacher_top1_match_rate"], 0.0)
        self.assertLessEqual(metrics["teacher_top1_match_rate"], 1.0)
        for name, parameter in model.named_parameters():
            if name.startswith("parallel_token_heads."):
                self.assertFalse(torch.equal(parameter.detach(), head_before[name]))
            else:
                self.assertTrue(torch.equal(parameter.detach(), causal_before[name]))

    def test_checkpoint_distillation_preserves_base_weights_and_records_provenance(self):
        model = self.model()
        train_rows, dev_rows = self.rows("train"), self.rows("dev")
        snapshot = {
            "license": "CC0-1.0",
            "manifest": {
                "unsupervised_pretraining_admission": {
                    "source_seed_manifest_sha256": "seed-digest",
                    "admission_ledger_sha256": "ledger-digest",
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pt"
            target = root / "distilled.pt"
            report_path = root / "distilled-report.json"
            save_native_language_checkpoint(model, source)
            with patch(
                "prototype.classiang_native_parallel_distill.load_source_text_seed",
                return_value=(snapshot, train_rows, dev_rows),
            ):
                report = distill_parallel_heads(
                    source, root, target, report_path,
                    max_seq_len=8, batch_size=2, epochs=1,
                    learning_rate=2e-3, objective="teacher_top1_ce", seed=23,
                )
            self.assertTrue(target.is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(report["config"]["objective"], "teacher_top1_ce")
            restored = load_native_language_checkpoint(target)
            self.assertEqual(restored.parameter_count(), report["parameter_count"])
            self.assertEqual(
                report["parameter_count"],
                sum(parameter.numel() for parameter in restored.parameters()),
            )
            self.assertEqual(
                report["trainable_parameter_count"],
                sum(parameter.numel() for name, parameter in restored.named_parameters()
                    if name.startswith("parallel_token_heads.")),
            )
            self.assertEqual(
                report["causal_parameter_sha256_before"],
                report["causal_parameter_sha256_after"],
            )
            self.assertNotEqual(
                report["parallel_heads_sha256_before"],
                report["parallel_heads_sha256_after"],
            )
            self.assertEqual(report["license_cohort"], "CC0-1.0")
            self.assertEqual(report["source_seed_manifest_sha256"], "seed-digest")
            self.assertEqual(report["pretraining_admission_ledger_sha256"], "ledger-digest")
            self.assertFalse(report["locked_test_opened"])
            self.assertFalse(report["semantic_gold_used"])


if __name__ == "__main__":
    unittest.main()
