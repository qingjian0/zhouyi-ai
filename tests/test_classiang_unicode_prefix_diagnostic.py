import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_unicode_prefix_diagnostic import (
        _activation_flow_audit, _checkpoint_max_vocab_chars, _gate_intervention_audit,
        _nonlinearity_diagnostics, _representation_summary,
        longest_known_span, sample_known_prompts,
    )
    from prototype.classiang_native_language import BOS_ID
    from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser
    from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary


@unittest.skipIf(torch is None, "PyTorch is installed by the focused Unicode diagnostic workflow")
class UnicodePrefixDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary = UnicodeCharacterVocabulary(("甲", "乙", "丙", "丁"))

    def test_checkpoint_vocabulary_budget_is_reused_exactly(self):
        for budget in (1024, 2048, 4096):
            self.assertEqual(
                _checkpoint_max_vocab_chars({"training_config": {"max_vocab_chars": budget}}),
                budget,
            )

    def test_legacy_checkpoint_infers_exact_stored_vocabulary_length(self):
        self.assertEqual(
            _checkpoint_max_vocab_chars({"vocabulary": ["甲", "乙", "丙"]}),
            3,
        )
        self.assertEqual(
            _checkpoint_max_vocab_chars({
                "training_config": {},
                "vocabulary": ["甲", "乙"],
            }),
            2,
        )

    def test_checkpoint_vocabulary_budget_must_be_explicit_and_positive(self):
        for checkpoint in (
            {},
            {"training_config": {}},
            {"training_config": {"max_vocab_chars": 0}},
            {"training_config": {"max_vocab_chars": True}},
            {"training_config": {"max_vocab_chars": "2048"}},
        ):
            with self.subTest(checkpoint=checkpoint):
                with self.assertRaises(ValueError):
                    _checkpoint_max_vocab_chars(checkpoint)

    def test_longest_known_span_returns_earliest_longest_contiguous_run(self):
        self.assertEqual(
            longest_known_span("甲乙未知丙丁", self.vocabulary, max_chars=8),
            "甲乙",
        )
        self.assertEqual(
            longest_known_span("未知甲乙丙丁未知", self.vocabulary, max_chars=8),
            "甲乙丙丁",
        )

    def test_unknown_characters_are_never_in_known_only_prompt(self):
        result = longest_known_span("甲未知乙丙丁", self.vocabulary, max_chars=8)
        self.assertTrue(result)
        self.assertTrue(all(char in self.vocabulary.char_to_id for char in result))

    def test_known_prompts_are_deterministic_distinct_and_sampled_across_full_records(self):
        rows = [
            {"text": "未知未知甲乙丙丁甲乙丙丁未知"},
            {"text": "未知未知乙丙丁甲乙丙丁甲未知"},
        ]
        first = sample_known_prompts(rows, self.vocabulary, per_record=2, max_chars=4, seed=29)
        second = sample_known_prompts(rows, self.vocabulary, per_record=2, max_chars=4, seed=29)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(len({item["text"] for item in first}), 4)
        self.assertTrue(all(item["source_position"] >= 2 for item in first))
        self.assertTrue(all(all(char in self.vocabulary.char_to_id for char in item["text"]) for item in first))
        self.assertTrue(all(item["target_id"] >= 4 for item in first))
        self.assertTrue(all(item["stratum"] == "in_domain_known_only" for item in first))
        self.assertTrue(all(item["source_family_id"] == "unknown" for item in first))
        self.assertEqual(len({item["prompt_id"] for item in first}), len(first))

    def test_representation_summary_ignores_structural_special_logits(self):
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        logits = torch.tensor([[100.0, 90.0, 80.0, 0.0, 2.0, 1.0],
                               [100.0, 90.0, 80.0, 0.0, 2.0, 1.0]])
        summary = _representation_summary(hidden, logits, torch.tensor([2, 2]))
        self.assertEqual(summary["distinct_top1_count"], 1)
        self.assertLess(summary["mean_predictive_entropy_bits"], 2.0)

    def test_representation_summary_detects_same_position_collapse(self):
        hidden = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        logits = torch.tensor([
            [0.0, 0.0, 0.0, -1.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 3.0, 0.0],
        ])
        positions = torch.tensor([4, 4, 5])
        summary = _representation_summary(hidden, logits, positions)
        self.assertEqual(summary["same_position_pair_count"], 1)
        self.assertAlmostEqual(summary["same_position_mean_pairwise_cosine"], 1.0, places=6)
        self.assertEqual(summary["distinct_top1_count"], 2)
        self.assertGreater(summary["mean_predictive_entropy_bits"], 0.0)

    def test_centered_similarity_removes_common_representation_offset(self):
        hidden = torch.tensor([[10.0, 0.0], [10.0, 1.0], [10.0, -1.0]])
        logits = torch.zeros(3, 4)
        summary = _representation_summary(hidden, logits, torch.tensor([2, 2, 2]))
        self.assertGreater(summary["same_position_mean_pairwise_cosine"], 0.9)
        self.assertLess(summary["same_position_centered_mean_pairwise_cosine"], 0.0)
        self.assertGreater(summary["same_position_centered_mean_feature_std"], 0.0)

    def test_representation_summary_compares_adjacent_depths(self):
        hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        previous = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        logits = torch.zeros(2, 4)
        summary = _representation_summary(hidden, logits, torch.tensor([3, 3]), previous)
        self.assertAlmostEqual(summary["mean_cosine_to_previous_depth"], 0.5, places=6)
        self.assertGreater(summary["relative_update_rms"], 0.0)

    def test_candidate_saturation_diagnostics_detect_tanh_collapse(self):
        values = torch.tensor([[-8.0, 0.0], [8.0, 2.0]])
        result = _nonlinearity_diagnostics("relation_fusion", values)
        self.assertGreater(result["fraction_abs_preactivation_gt_3"], 0.0)
        self.assertLess(result["mean_tanh_derivative"], 1.0)
        self.assertGreaterEqual(result["activated_mean_feature_std"], 0.0)

    def test_relation_fusion_saturation_uses_scaled_pre_tanh_values(self):
        values = torch.tensor([[-8.0, 0.0], [8.0, 2.0]])
        baseline = _nonlinearity_diagnostics(
            "relation_fusion", values, preactivation_scale=1.0,
        )
        scaled = _nonlinearity_diagnostics(
            "relation_fusion", values, preactivation_scale=0.25,
        )
        self.assertEqual(scaled["input_preactivation_scale"], 0.25)
        self.assertEqual(
            scaled["raw_relation_fusion_linear_mean_abs"],
            baseline["raw_relation_fusion_linear_mean_abs"],
        )
        self.assertGreater(scaled["mean_tanh_derivative"], baseline["mean_tanh_derivative"])
        self.assertEqual(scaled["fraction_abs_preactivation_gt_3"], 0.0)
        self.assertGreater(baseline["fraction_abs_preactivation_gt_3"], 0.0)
        self.assertLessEqual(
            scaled["mean_abs_preactivation"],
            scaled["raw_relation_fusion_linear_mean_abs"],
        )

    def test_activation_flow_tanh_audit_respects_configured_fusion_scale(self):
        torch.manual_seed(101)
        baseline = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=16, max_depth=2, local_kernel_size=3,
            fusion_preactivation_scale=1.0,
        )
        torch.manual_seed(101)
        scaled = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=16, max_depth=2, local_kernel_size=3,
            fusion_preactivation_scale=0.25,
        )
        examples = [
            ([BOS_ID, 4], 5),
            ([BOS_ID, 5, 4], 6),
            ([BOS_ID, 4, 5], 6),
            ([BOS_ID, 5], 4),
        ]
        baseline_audit = _activation_flow_audit(
            baseline, examples, batch_size=4, noise_level=1.0,
        )
        scaled_audit = _activation_flow_audit(
            scaled, examples, batch_size=4, noise_level=1.0,
        )
        base_stats = baseline_audit["nonlinearity_diagnostics"]["relation_fusion"]["1"]
        scaled_stats = scaled_audit["nonlinearity_diagnostics"]["relation_fusion"]["1"]
        self.assertEqual(base_stats["input_preactivation_scale"], 1.0)
        self.assertEqual(scaled_stats["input_preactivation_scale"], 0.25)
        self.assertAlmostEqual(
            scaled_stats["raw_relation_fusion_linear_mean_abs"],
            base_stats["raw_relation_fusion_linear_mean_abs"], places=6,
        )
        self.assertGreater(scaled_stats["mean_tanh_derivative"], base_stats["mean_tanh_derivative"])
        self.assertTrue(baseline.training)
        self.assertTrue(scaled.training)

    def test_gate_saturation_diagnostics_measure_open_and_closed_gates(self):
        values = torch.tensor([[-8.0, 0.0], [8.0, 2.0]])
        result = _nonlinearity_diagnostics("depth_gate", values)
        self.assertGreater(result["fraction_gate_below_0_01"], 0.0)
        self.assertGreater(result["fraction_gate_above_0_99"], 0.0)
        self.assertGreater(result["mean_sigmoid_gate"], 0.0)
        self.assertLess(result["mean_sigmoid_gate"], 1.0)

    def test_activation_flow_audit_captures_each_context_stage_and_depth(self):
        model = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=8, max_depth=2, local_kernel_size=3,
        )
        examples = [
            ([BOS_ID, 4], 5),
            ([BOS_ID, 5, 4], 6),
            ([BOS_ID, 4, 5], 6),
            ([BOS_ID, 5], 4),
        ]
        audit = _activation_flow_audit(
            model, examples, batch_size=4, noise_level=1.0,
        )
        components = audit["components"]
        for name in (
            "forward_scan_output", "reverse_scan_output",
            "local_projection", "bidirectional_fusion",
            "slot_workspace", "relation_fusion", "depth_gate",
            "updated_latent",
        ):
            self.assertIn(name, components)
            self.assertEqual(set(components[name]), {"1", "2"})
            self.assertEqual(components[name]["1"]["examples"], 4)
        self.assertTrue(model.training)

    def test_activation_flow_audit_supports_open_gate_without_gate_module_hook(self):
        model = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=8, max_depth=2, local_kernel_size=3,
            depth_gate_mode="open",
        )
        examples = [
            ([BOS_ID, 4], 5),
            ([BOS_ID, 5, 4], 6),
            ([BOS_ID, 4, 5], 6),
            ([BOS_ID, 5], 4),
        ]
        audit = _activation_flow_audit(
            model, examples, batch_size=4, noise_level=1.0,
        )
        self.assertEqual(audit["configured_depth_gate_mode"], "open")
        self.assertEqual(audit["bypassed_components"], ["depth_gate"])
        self.assertEqual(audit["effective_open_gate_value"], 1.0)
        self.assertNotIn("depth_gate", audit["components"])
        self.assertIn("relation_fusion", audit["components"])
        self.assertEqual(set(audit["components"]["updated_latent"]), {"1", "2"})
        self.assertTrue(model.training)

    def test_gate_intervention_audit_reports_learned_and_forced_open_modes(self):
        model = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=8, max_depth=2, local_kernel_size=3,
        )
        examples = [
            ([BOS_ID, 4], 5),
            ([BOS_ID, 5, 4], 6),
            ([BOS_ID, 4, 5], 6),
            ([BOS_ID, 5], 4),
        ]
        audit = _gate_intervention_audit(
            model, examples, batch_size=4, noise_level=1.0,
        )
        self.assertEqual(
            set(audit["interventions"]),
            {"learned", "constant_logit_one", "forced_open"},
        )
        self.assertAlmostEqual(
            audit["intervention_gate_values"]["constant_logit_one"],
            0.7310586, places=6,
        )
        self.assertGreater(audit["intervention_gate_values"]["forced_open"], 0.999)
        for mode in ("learned", "constant_logit_one", "forced_open"):
            self.assertEqual(set(audit["interventions"][mode]), {"1", "2"})
            self.assertEqual(audit["interventions"][mode]["1"]["examples"], 4)
        self.assertTrue(model.training)

    def test_short_or_missing_known_runs_are_rejected(self):
        self.assertIsNone(
            longest_known_span("未知", self.vocabulary, max_chars=8, min_chars=2),
        )
        with self.assertRaises(ValueError):
            longest_known_span("甲", self.vocabulary, max_chars=0)


    def test_open_gate_variant_marks_learned_gate_intervention_not_applicable(self):
        model = NativeUnicodeLocalContextDenoiser(
            self.vocabulary, dimension=8, slots=2,
            max_seq_len=16, max_depth=2, depth_gate_mode="open",
        )
        report = _gate_intervention_audit(
            model, [], batch_size=2, noise_level=1.0,
        )
        self.assertEqual(report["configured_mode"], "open")
        self.assertEqual(report["interventions"], {})
        self.assertIn("not applicable", report["skipped_reason"])


if __name__ == "__main__":
    unittest.main()
