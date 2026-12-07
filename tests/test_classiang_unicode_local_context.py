import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import BOS_ID, PAD_ID
    from prototype.classiang_unicode_wavefront import UnicodeCharacterVocabulary
    from prototype.classiang_unicode_local_context import NativeUnicodeLocalContextDenoiser


@unittest.skipIf(torch is None, "PyTorch is not installed")
class UnicodeLocalContextTests(unittest.TestCase):
    def vocabulary(self):
        return UnicodeCharacterVocabulary.fit(
            ["天地玄黄宇宙洪荒日月盈昃", "寒来暑往秋收冬藏"],
            max_chars=32,
        )

    def test_right_padding_is_an_identity_for_valid_prefix_logits(self):
        torch.manual_seed(17)
        vocabulary = self.vocabulary()
        for kernel in (0, 5):
            with self.subTest(kernel=kernel):
                model = NativeUnicodeLocalContextDenoiser(
                    vocabulary, dimension=16, slots=4, max_seq_len=32,
                    max_depth=3, local_kernel_size=kernel,
                ).eval()
                payload, _ = vocabulary.encode("天地玄黄", add_special_tokens=False)
                ids = torch.tensor([[BOS_ID, *payload, vocabulary.mask_token_id]], dtype=torch.long)
                padded = torch.cat((
                    ids,
                    torch.full((1, 32 - ids.shape[1]), PAD_ID, dtype=torch.long),
                ), dim=1)
                noise = torch.zeros_like(ids, dtype=torch.float32)
                noise[:, -1] = 1.0
                padded_noise = torch.zeros_like(padded, dtype=torch.float32)
                padded_noise[:, :ids.shape[1]] = noise
                with torch.no_grad():
                    short = model(ids, mask_ratio=noise)
                    long = model(padded, mask_ratio=padded_noise)
                for short_logits, long_logits in zip(short["logits_by_depth"], long["logits_by_depth"]):
                    self.assertTrue(torch.allclose(
                        short_logits,
                        long_logits[:, :ids.shape[1]],
                        atol=2e-6,
                        rtol=2e-6,
                    ))

    def test_local_kernel_adds_parameters_without_changing_shared_depth_contract(self):
        vocabulary = self.vocabulary()
        scan_only = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=0,
        )
        local = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
        )
        self.assertGreater(local.parameter_count(), scan_only.parameter_count())

        # Same seed must produce bit-identical shared scan/workspace/fusion
        # weights; only the local kernel/projection may differ or be absent.
        torch.manual_seed(41)
        seeded_scan = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=0,
        )
        torch.manual_seed(41)
        seeded_local = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
        )
        def shared_state(model):
            return {
                key: value for key, value in model.state_dict().items()
                if ".local_convolution." not in key and ".local_projection." not in key
            }
        left, right = shared_state(seeded_scan), shared_state(seeded_local)
        self.assertEqual(set(left), set(right))
        self.assertTrue(all(torch.equal(left[key], right[key]) for key in left))

        shallow = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
        )
        deep = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=6, local_kernel_size=5,
        )
        self.assertEqual(shallow.parameter_count(), deep.parameter_count())

    def test_mask_aware_update_has_finite_gradients_and_zero_pad_latents(self):
        torch.manual_seed(23)
        vocabulary = self.vocabulary()
        model = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=3, local_kernel_size=5,
        )
        payload, _ = vocabulary.encode("天地玄黄", add_special_tokens=False)
        ids = torch.tensor([[BOS_ID, *payload, vocabulary.mask_token_id, PAD_ID, PAD_ID]], dtype=torch.long)
        noise = torch.zeros_like(ids, dtype=torch.float32)
        noise[:, -3] = 1.0
        output = model(ids, mask_ratio=noise, return_latents=True)
        latent = output["latents_by_depth"][-1]
        self.assertTrue(torch.equal(latent[:, -2:, :], torch.zeros_like(latent[:, -2:, :])))
        loss = output["logits_by_depth"][-1][:, :-2, :].square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_only_supported_local_kernel_sizes_are_accepted(self):
        vocabulary = self.vocabulary()
        for size in (-1, 2, 4):
            with self.subTest(size=size), self.assertRaises(ValueError):
                NativeUnicodeLocalContextDenoiser(
                    vocabulary, dimension=16, slots=4, max_seq_len=32,
                    max_depth=2, local_kernel_size=size,
                )


    def test_context_path_ablation_options_preserve_default_state_dict(self):
        vocabulary = self.vocabulary()
        torch.manual_seed(73)
        default = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
        )
        torch.manual_seed(73)
        explicit_default = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
            fusion_preactivation_scale=1.0, depth_gate_mode="learned",
        )
        self.assertEqual(set(default.state_dict()), set(explicit_default.state_dict()))
        self.assertTrue(all(
            torch.equal(default.state_dict()[key], explicit_default.state_dict()[key])
            for key in default.state_dict()
        ))

    def test_fusion_scale_and_open_gate_change_only_the_selected_forward_path(self):
        vocabulary = self.vocabulary()
        torch.manual_seed(79)
        baseline = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
        ).eval()
        torch.manual_seed(79)
        scaled = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5,
            fusion_preactivation_scale=0.25,
        ).eval()
        torch.manual_seed(79)
        open_gate = NativeUnicodeLocalContextDenoiser(
            vocabulary, dimension=16, slots=4, max_seq_len=32,
            max_depth=2, local_kernel_size=5, depth_gate_mode="open",
        ).eval()
        payload, _ = vocabulary.encode("天地玄黄宇宙", add_special_tokens=False)
        inputs = torch.tensor([[BOS_ID, *payload, vocabulary.mask_token_id]], dtype=torch.long)
        with torch.no_grad():
            base_logits = baseline(inputs)["logits_by_depth"][-1]
            scaled_logits = scaled(inputs)["logits_by_depth"][-1]
            open_logits = open_gate(inputs)["logits_by_depth"][-1]
        self.assertFalse(torch.allclose(base_logits, scaled_logits))
        self.assertFalse(torch.allclose(base_logits, open_logits))
        self.assertEqual(set(baseline.state_dict()), set(scaled.state_dict()))
        self.assertEqual(set(baseline.state_dict()), set(open_gate.state_dict()))

    def test_context_path_ablation_options_reject_invalid_values(self):
        vocabulary = self.vocabulary()
        for scale in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                NativeUnicodeLocalContextDenoiser(
                    vocabulary, fusion_preactivation_scale=scale,
                )
        with self.assertRaises(ValueError):
            NativeUnicodeLocalContextDenoiser(vocabulary, depth_gate_mode="closed")


if __name__ == "__main__":
    unittest.main()
