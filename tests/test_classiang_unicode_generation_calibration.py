import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from prototype.classiang_native_language import BOS_ID
    from prototype.classiang_unicode_wavefront import (
        NativeUnicodeMaskedSuffixDenoiser, UnicodeCharacterVocabulary,
        generate_unicode_left_to_right_reference, generate_unicode_wavefront,
    )

    class SpyDenoiser(NativeUnicodeMaskedSuffixDenoiser):
        def __init__(self):
            super().__init__(
                UnicodeCharacterVocabulary(("甲", "乙")),
                dimension=8, slots=2, max_seq_len=8, max_depth=1,
            )
            self.seen_noise = []

        def forward(self, input_ids, *, mask_ratio=0.5, depths=None, return_latents=False):
            self.seen_noise.append(mask_ratio.detach().clone() if torch.is_tensor(mask_ratio) else mask_ratio)
            batch, time = input_ids.shape
            logits = torch.zeros(batch, time, self.vocab_size)
            logits[..., 4] = 1.0
            return {"logits_by_depth": (logits,)}


@unittest.skipIf(torch is None, "PyTorch is installed by the focused Unicode model workflow")
class GenerationNoiseCalibrationTests(unittest.TestCase):
    def test_wavefront_applies_noise_only_to_unresolved_suffix(self):
        model = SpyDenoiser()
        prefix = torch.tensor([[BOS_ID, 4]], dtype=torch.long)
        generate_unicode_wavefront(
            model, prefix, max_new_tokens=2, denoising_steps=2,
            depth=1, noise_level=0.6,
        )
        self.assertTrue(torch.equal(
            model.seen_noise[0],
            torch.tensor([[0.0, 0.0, 0.6, 0.6]]),
        ))
        self.assertEqual(float(model.seen_noise[1][0, 0]), 0.0)
        self.assertEqual(float(model.seen_noise[1][0, 1]), 0.0)

    def test_left_to_right_uses_configured_noise_level(self):
        model = SpyDenoiser()
        prefix = torch.tensor([[BOS_ID, 4]], dtype=torch.long)
        generate_unicode_left_to_right_reference(
            model, prefix, max_new_tokens=1, depth=1, noise_level=0.4125,
        )
        self.assertTrue(torch.equal(
            model.seen_noise[0],
            torch.tensor([[0.0, 0.0, 0.4125]]),
        ))

    def test_invalid_noise_level_is_rejected(self):
        model = SpyDenoiser()
        prefix = torch.tensor([[BOS_ID, 4]], dtype=torch.long)
        with self.assertRaises(ValueError):
            generate_unicode_wavefront(
                model, prefix, max_new_tokens=1, denoising_steps=1,
                depth=1, noise_level=1.1,
            )


if __name__ == "__main__":
    unittest.main()
