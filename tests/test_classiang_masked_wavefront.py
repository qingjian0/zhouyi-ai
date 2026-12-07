import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import NativeLanguageConfig
    from prototype.classiang_masked_wavefront import (
        NativeMaskedSuffixDenoiser,
        generate_masked_wavefront,
        mask_suffix_after_prefix,
        masked_suffix_denoising_loss,
    )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class NativeMaskedWavefrontTests(unittest.TestCase):
    def config(self):
        return NativeLanguageConfig(
            d_model=16, n_layers=1, num_classiang_slots=4, max_seq_len=32,
            dropout=0.0, parallel_prediction_horizon=2,
        )

    def test_denoiser_emits_each_shared_depth_and_base_vocab_logits(self):
        model = NativeMaskedSuffixDenoiser(self.config(), max_depth=3)
        ids = torch.tensor([[1, 3, 4, 259, 259, 5, 6]], dtype=torch.long)
        result = model(ids, mask_ratio=0.5, return_latents=True)
        self.assertEqual(result["depths"], (1, 2, 3))
        self.assertEqual(len(result["logits_by_depth"]), 3)
        for logits in result["logits_by_depth"]:
            self.assertEqual(tuple(logits.shape), (1, 7, 259))
            self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(model.mask_token_id, 259)

    def test_future_suffix_can_refine_earlier_masked_positions(self):
        torch.manual_seed(5)
        model = NativeMaskedSuffixDenoiser(self.config(), max_depth=2).eval()
        first = torch.tensor([[1, 3, 4, 259, 259, 259, 259]], dtype=torch.long)
        second = first.clone()
        second[0, -1] = 88
        with torch.no_grad():
            a = model(first, depths=(2,))["logits_by_depth"][0]
            b = model(second, depths=(2,))["logits_by_depth"][0]
        self.assertFalse(torch.allclose(a[:, 3:6], b[:, 3:6]))

    def test_masking_preserves_prefix_and_marks_only_suffix_targets(self):
        ids = torch.tensor([[1, 3, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12]], dtype=torch.long)
        prefix = torch.tensor([3, 4], dtype=torch.long)
        corrupted, selected = mask_suffix_after_prefix(
            ids, prefix_lengths=prefix, mask_ratio=0.3, mask_token_id=259,
            generator=torch.Generator().manual_seed(17),
        )
        self.assertTrue(torch.equal(corrupted[0, :3], ids[0, :3]))
        self.assertTrue(torch.equal(corrupted[1, :4], ids[1, :4]))
        self.assertTrue(torch.equal(corrupted.eq(259), selected))
        self.assertTrue(selected[0, 3:].any())
        self.assertTrue(selected[1, 4:].any())

        special_ids = torch.tensor([[1, 3, 4, 2]], dtype=torch.long)
        special_corrupted, special_mask = mask_suffix_after_prefix(
            special_ids,
            prefix_lengths=torch.tensor([1]),
            mask_ratio=1.0,
            mask_token_id=259,
            generator=torch.Generator().manual_seed(23),
        )
        self.assertFalse(bool(special_mask[0, 0]))  # BOS stays visible.
        self.assertFalse(bool(special_mask[0, 3]))  # EOS stays visible.
        self.assertEqual(int(special_corrupted[0, 3]), 2)

    def test_masked_suffix_loss_backpropagates_through_all_depths(self):
        torch.manual_seed(11)
        model = NativeMaskedSuffixDenoiser(self.config(), max_depth=3)
        targets = torch.tensor([[1, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
        corrupted, mask = mask_suffix_after_prefix(
            targets, prefix_lengths=torch.tensor([2]), mask_ratio=0.7,
            mask_token_id=model.mask_token_id, generator=torch.Generator().manual_seed(2),
        )
        result = model(corrupted)
        loss, metrics = masked_suffix_denoising_loss(
            result["logits_by_depth"], targets, mask,
        )
        loss.backward()
        self.assertGreater(metrics["masked_target_count"], 0)
        self.assertTrue(torch.isfinite(loss))
        for parameter in model.shared_update.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_wavefront_preserves_prefix_and_commits_every_suffix_position(self):
        torch.manual_seed(19)
        model = NativeMaskedSuffixDenoiser(self.config(), max_depth=3).train()
        prompt = torch.tensor([[1, 75, 76, 77]], dtype=torch.long)
        sequence, history = generate_masked_wavefront(
            model, prompt, max_new_tokens=8, denoising_steps=4, depth=2,
        )
        self.assertTrue(torch.equal(sequence[:, :prompt.shape[1]], prompt))
        self.assertFalse(bool(sequence.eq(model.mask_token_id).any()))
        suffix = sequence[0, prompt.shape[1]:]
        self.assertFalse(bool(suffix.eq(0).any()))  # PAD is excluded.
        self.assertFalse(bool(suffix.eq(1).any()))  # BOS is excluded.
        self.assertEqual(sum(row["committed_count"] for row in history), 8)
        self.assertEqual(history[-1]["remaining_count"], 0)
        self.assertTrue(model.training)

    def test_wavefront_is_deterministic_with_fixed_weights_and_greedy_confidence(self):
        torch.manual_seed(29)
        model = NativeMaskedSuffixDenoiser(self.config(), max_depth=2).eval()
        prompt = torch.tensor([[1, 21, 22]], dtype=torch.long)
        a, history_a = generate_masked_wavefront(
            model, prompt, max_new_tokens=6, denoising_steps=3, depth=2,
        )
        b, history_b = generate_masked_wavefront(
            model, prompt, max_new_tokens=6, denoising_steps=3, depth=2,
        )
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(history_a, history_b)


if __name__ == "__main__":
    unittest.main()
