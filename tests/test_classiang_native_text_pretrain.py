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
    from prototype.classiang_native_text_pretrain import (
        load_source_text_seed, train_from_source_text_seed, _batches,
        _run_stateful_stream_epoch, _sample_source_family_rows,
    )
    from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig

def row(work, text, license_id="CC0-1.0"):
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    source_uri = f"https://example.invalid/{work}"
    upstream_commit = "test-pinned-commit"
    return {"source_text_id": f"{license_id}:{work}:1", "work_id": work,
            "work_title": work, "source_family_id": work, "text": text,
            "text_sha256": digest, "utf8_bytes": len(raw),
            "license_id": license_id, "semantic_gold_admitted": False,
            "training_eligible": False, "source_uri": source_uri,
            "upstream_commit": upstream_commit,
            "unsupervised_pretraining_permitted": True,
            "unsupervised_pretraining_review_id": f"test-fixture-review:{work}",
            "unsupervised_pretraining_review_source_text_sha256": digest,
            "unsupervised_pretraining_review_license_id": license_id,
            "unsupervised_pretraining_review_source_uri": source_uri,
            "unsupervised_pretraining_review_upstream_commit": upstream_commit,
            "unsupervised_pretraining_review_allowed_use": "unsupervised_byte_lm_pretraining"}

@unittest.skipIf(torch is None, "install the optional model extra")
class SourceTextPretrainingTests(unittest.TestCase):
    def fixture(self, root):
        rows = {
            "train": [row("train-a", "先天为本，后天为用。"),
                      row("train-b", "类象关系与状态变化。")],
            "dev": [row("dev-a", "阴阳消长，变化有序。")],
            "locked_test": [row("test-only", "训练进程不得读取。")],
        }
        splits = {}
        for split, values in rows.items():
            payload = "".join(json.dumps(x, ensure_ascii=False) + "\n"
                              for x in values).encode()
            (root / f"{split}.jsonl").write_bytes(payload)
            splits[split] = {"path": f"{split}.jsonl",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "record_count": len(values),
                "source_families": sorted({x["source_family_id"] for x in values})}
        cc_root = root / "cc_by_sa_4.0"
        cc_root.mkdir()
        cc_rows = {
            "train": [row("laozi", "道可道，非常道。", "CC-BY-SA-4.0")],
            "dev": [row("cc-dev", "上善若水。", "CC-BY-SA-4.0")],
            "locked_test": [row("cc-test", "锁定测试。", "CC-BY-SA-4.0")],
        }
        cc_splits = {}
        for split, values in cc_rows.items():
            payload = "".join(json.dumps(x, ensure_ascii=False) + "\n"
                              for x in values).encode()
            (cc_root / f"{split}.jsonl").write_bytes(payload)
            cc_splits[split] = {"path": f"{split}.jsonl",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "record_count": len(values),
                "source_families": sorted({x["source_family_id"] for x in values})}
        manifest = {"release_tier": "provisional_source_text_seed",
            "status": "candidate_source_text_package_ready",
            "source_license_declaration": "CC0-1.0 (primary cohort)",
            "upstream_commit": "test-pinned-commit", "splits": splits,
            "licensed_sets": {"CC-BY-SA-4.0": {
                "source_license": "CC BY-SA 4.0",
                "source_repository": "https://example.invalid/ect-krp",
                "source_commit": "cc-by-sa-pinned-commit",
                "attribution_required": True, "share_alike_required": True,
                "splits": cc_splits}}}
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


    def test_source_family_temperature_preserves_baseline_and_caps_repeats(self):
        rows = []
        for index in range(4):
            rows.append({
                "source_family_id": "history-major",
                "source_text_id": f"major-{index}",
                "text": "甲" * 2000,
            })
        for index in range(10):
            rows.append({
                "source_family_id": "classic-medium",
                "source_text_id": f"medium-{index}",
                "text": "乙" * 100,
            })
        rows.append({
            "source_family_id": "classic-small",
            "source_text_id": "small-0",
            "text": "丙" * 10,
        })

        baseline, baseline_report = _sample_source_family_rows(
            rows, temperature=1.0, max_repeat_factor=1.5, seed=17,
        )
        self.assertEqual(len(baseline), len(rows))
        self.assertEqual(baseline, rows)
        self.assertEqual(
            sorted(row["source_text_id"] for row in baseline),
            sorted(row["source_text_id"] for row in rows),
        )
        self.assertEqual(baseline_report["selected_utf8_bytes"],
                         baseline_report["original_utf8_bytes"])

        tempered, report = _sample_source_family_rows(
            rows, temperature=0.5, max_repeat_factor=1.5, seed=17,
        )
        tempered_again, _ = _sample_source_family_rows(
            rows, temperature=0.5, max_repeat_factor=1.5, seed=17,
        )
        ids = [row["source_text_id"] for row in tempered]
        self.assertEqual(ids, [row["source_text_id"] for row in tempered_again])
        counts = {}
        for row in tempered:
            counts[row["source_text_id"]] = counts.get(row["source_text_id"], 0) + 1
        self.assertLessEqual(max(counts.values()), 2)

        family_report = {
            item["source_family_id"]: item for item in report["families"]
        }
        major_original_share = next(
            item["original_byte_share"] for item in baseline_report["families"]
            if item["source_family_id"] == "history-major"
        )
        major_selected_share = family_report["history-major"]["selected_byte_share"]
        self.assertLess(major_selected_share, major_original_share)
        for item in report["families"]:
            self.assertLessEqual(item["repeat_factor"], 1.5)
            self.assertLessEqual(item["max_record_repeats"], 2)
            self.assertGreater(item["selected_records"], 0)

    def test_source_family_temperature_rejects_invalid_controls(self):
        rows = [{"source_family_id": "family-a", "text": "有道"}]
        for value in (-0.1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(temperature=value):
                with self.assertRaisesRegex(ValueError, "source_family_temperature"):
                    _sample_source_family_rows(rows, temperature=value)
        for value in (0.9, 2.1, float("nan"), True):
            with self.subTest(repeat_factor=value):
                with self.assertRaisesRegex(ValueError, "source_family_max_repeat_factor"):
                    _sample_source_family_rows(rows, max_repeat_factor=value)

    def test_scaled_native_model_configuration_has_greater_capacity(self):
        baseline = NativeClassiangLanguageModel(
            NativeLanguageConfig(d_model=32, n_layers=1, num_classiang_slots=8, max_seq_len=128)
        )
        candidate = NativeClassiangLanguageModel(
            NativeLanguageConfig(d_model=64, n_layers=2, num_classiang_slots=16, max_seq_len=128)
        )
        self.assertGreater(candidate.parameter_count(), baseline.parameter_count())

    def test_accepts_explicit_byte_pretraining_admission_without_gold_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            snapshot, train, dev = load_source_text_seed(root)
            self.assertEqual((len(train), len(dev)), (2, 1))
            self.assertFalse(train[0]["semantic_gold_admitted"])
            self.assertFalse(train[0]["training_eligible"])
            self.assertTrue(snapshot["manifest_sha256"])

    def test_rejects_source_rows_without_use_specific_pretraining_admission(self):
        for field, message in (
            ("unsupervised_pretraining_permitted", "explicit unsupervised_pretraining_permitted=true"),
            ("permission_false", "explicit unsupervised_pretraining_permitted=true"),
            ("unsupervised_pretraining_review_id", "unsupervised pretraining review reference"),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root)
                rows = [json.loads(x) for x in (root / "train.jsonl").read_text(encoding="utf-8").splitlines()]
                if field == "permission_false":
                    rows[0]["unsupervised_pretraining_permitted"] = False
                else:
                    rows[0].pop(field)
                payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
                (root / "train.jsonl").write_bytes(payload)
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                manifest["splits"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_source_text_seed(root)

    def test_rejects_pretraining_review_bound_to_different_source_snapshot(self):
        fields = (
            "unsupervised_pretraining_review_source_text_sha256",
            "unsupervised_pretraining_review_license_id",
            "unsupervised_pretraining_review_source_uri",
            "unsupervised_pretraining_review_upstream_commit",
            "unsupervised_pretraining_review_allowed_use",
        )
        for field in fields:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.fixture(root)
                rows = [json.loads(x) for x in (root / "train.jsonl").read_text(encoding="utf-8").splitlines()]
                rows[0][field] = "stale-or-mismatched-review-binding"
                payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
                (root / "train.jsonl").write_bytes(payload)
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                manifest["splits"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"review binding mismatch: {field}"):
                    load_source_text_seed(root)

    def test_loads_laozi_from_isolated_cc_by_sa_cohort_with_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            snapshot, train, dev = load_source_text_seed(root, license_cohort="CC-BY-SA-4.0")
            self.assertEqual(train[0]["work_id"], "laozi")
            self.assertEqual(train[0]["license_id"], "CC-BY-SA-4.0")
            self.assertEqual(snapshot["source_commit"], "cc-by-sa-pinned-commit")
            self.assertTrue(snapshot["attribution_required"])
            self.assertTrue(snapshot["share_alike_required"])
            self.assertEqual(len(dev), 1)

    def test_trains_and_does_not_load_locked_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            report = train_from_source_text_seed(
                corpus_dir=root, checkpoint_path=root / "model.pt",
                report_path=root / "report.json", dimension=8, layers=1,
                slots=2, max_seq_len=16, batch_size=2, epochs=1)
            self.assertTrue((root / "model.pt").is_file())
            self.assertFalse(report["locked_test_loaded"])
            self.assertFalse(report["semantic_gold_used"])
            self.assertEqual(
                report["unsupervised_pretraining_admission"]["policy"],
                "explicit_per_record_permission_and_review_reference",
            )
            self.assertEqual(report["unsupervised_pretraining_admission"]["train_rows_admitted"], 2)
            self.assertEqual(report["unsupervised_pretraining_admission"]["dev_rows_admitted"], 1)
            self.assertEqual(report["unsupervised_pretraining_admission"]["review_references"], [
                "test-fixture-review:dev-a", "test-fixture-review:train-a", "test-fixture-review:train-b"
            ])
            self.assertEqual(report["train_records"], 2)
            self.assertEqual(report["dev_records"], 1)
            self.assertTrue(report["config"]["stateful_stream_training"])
            self.assertGreaterEqual(report["epoch_metrics"][0]["stream_chunk_count"], 2)
            self.assertGreater(report["epoch_metrics"][0]["stream_final_position_offset"], 16)
            self.assertGreater(report["epoch_metrics"][0]["parallel_target_count"], 0)
            self.assertIn("parallel_span_ce", report["epoch_metrics"][0]["train_objective"])
            self.assertEqual(report["config"]["parallel_span_loss_weight"], 0.25)
            self.assertGreater(report["validation_metrics"]["target_byte_count"], 0)
            self.assertTrue(report["config"]["parallel_span_cross_document_masking"])
            self.assertEqual(report["config"]["parallel_span_boundary_policy"], "within_document_only")
            distribution = report["source_distribution"]
            self.assertEqual(distribution["train"]["record_count"], 2)
            self.assertEqual(distribution["train"]["source_family_count"], 2)
            self.assertEqual(distribution["train"]["utf8_byte_count"],
                             len("先天为本，后天为用。".encode("utf-8"))
                             + len("类象关系与状态变化。".encode("utf-8")))
            self.assertEqual(distribution["dev"]["source_families_by_bytes"][0]["source_family_id"],
                             "dev-a")
            self.assertEqual(distribution["train"]["top_characters"][0]["character"], "天")
            self.assertEqual(distribution["train"]["top_characters"][0]["count"], 2)

    def test_trains_laozi_from_isolated_cc_by_sa_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            report = train_from_source_text_seed(
                corpus_dir=root, license_cohort="CC-BY-SA-4.0", train_work="laozi",
                checkpoint_path=root / "laozi.pt", report_path=root / "laozi.json",
                dimension=8, layers=1, slots=2, max_seq_len=16, batch_size=2,
                epochs=1, max_dev_records=1)
            self.assertEqual(report["train_source_families"], ["laozi"])
            self.assertEqual(report["license_cohort"], "CC-BY-SA-4.0")
            self.assertTrue(report["attribution_required"])
            self.assertTrue(report["share_alike_required"])
            self.assertTrue(report["cc_by_sa_cohort_loaded"])

    def test_parallel_span_loss_weight_is_configurable_and_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            report = train_from_source_text_seed(
                corpus_dir=root, checkpoint_path=root / "weighted.pt",
                report_path=root / "weighted.json", dimension=8, layers=1,
                slots=2, max_seq_len=16, batch_size=2, epochs=1,
                parallel_span_weight=0.75)
            self.assertEqual(report["config"]["parallel_span_loss_weight"], 0.75)
            self.assertEqual(report["config"]["training_objective"],
                             "next_byte_ce+0.75*parallel_span_ce+within_document_eos_mask")
            self.assertEqual(report["epoch_metrics"][0]["train_objective"],
                             "next_byte_ce+0.75*parallel_span_ce+within_document_eos_mask")

    def test_legacy_window_batcher_remains_independent_of_stream_mask_option(self):
        rows = (
            {"text": "甲乙", "source_family_id": "family-a"},
            {"text": "丙丁", "source_family_id": "family-b"},
        )
        batches = list(_batches(
            rows, max_seq_len=16, batch_size=2, seed=1, epoch=0, shuffle=False,
        ))
        self.assertGreaterEqual(len(batches), 1)
        self.assertTrue(all(batch.ndim == 2 for batch in batches))

    def test_stateful_stream_mask_opt_in_excludes_cross_document_span_targets(self):
        model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=16, parallel_prediction_horizon=4,
            )
        )
        rows = (
            {"text": "甲", "source_family_id": "family-a"},
            {"text": "乙", "source_family_id": "family-b"},
        )
        with torch.no_grad():
            baseline = _run_stateful_stream_epoch(
                model, rows, max_seq_len=16, batch_size=1,
                mask_cross_document_parallel_spans=False,
            )
            masked = _run_stateful_stream_epoch(
                model, rows, max_seq_len=16, batch_size=1,
                mask_cross_document_parallel_spans=True,
            )
        self.assertEqual(baseline["target_byte_count"], masked["target_byte_count"])
        self.assertGreater(baseline["parallel_target_count"], masked["parallel_target_count"])
        self.assertEqual(masked["stream_final_position_offset"], baseline["stream_final_position_offset"])

    def test_rejects_license_cohort_mixing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            rows = [json.loads(x) for x in (root / "train.jsonl").read_text().splitlines()]
            rows[0]["license_id"] = "CC-BY-SA-4.0"
            payload = "".join(json.dumps(x, ensure_ascii=False) + "\n"
                              for x in rows).encode()
            (root / "train.jsonl").write_bytes(payload)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["splits"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside the requested license cohort"):
                load_source_text_seed(root)

    def test_rejects_changed_text_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            rows = [json.loads(x) for x in (root / "train.jsonl").read_text().splitlines()]
            rows[0]["text"] = "篡改"
            payload = "".join(json.dumps(x, ensure_ascii=False) + "\n"
                              for x in rows).encode()
            (root / "train.jsonl").write_bytes(payload)
            manifest = json.loads((root / "manifest.json").read_text())
            manifest["splits"]["train"]["sha256"] = hashlib.sha256(payload).hexdigest()
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "text digest mismatch"):
                load_source_text_seed(root)

if __name__ == "__main__":
    unittest.main()
