import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_parallel_scan import (
        CausalParallelScanMixer,
        causal_affine_parallel_scan,
        sequential_affine_reference,
    )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CausalParallelScanTests(unittest.TestCase):
    def test_parallel_scan_matches_sequential_reference_across_lengths(self):
        generator = torch.Generator().manual_seed(71)
        for batch, length, width in ((1, 1, 3), (2, 2, 5), (3, 7, 8), (2, 128, 16), (1, 257, 32)):
            with self.subTest(batch=batch, length=length, width=width):
                decay = 0.05 + 0.94 * torch.rand(batch, length, width, generator=generator)
                drive = torch.randn(batch, length, width, generator=generator)
                initial = torch.randn(batch, width, generator=generator)
                expected, expected_final = sequential_affine_reference(decay, drive, initial)
                actual, actual_final = causal_affine_parallel_scan(decay, drive, initial)
                self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=2e-6))
                self.assertTrue(torch.allclose(actual_final, expected_final, atol=2e-6, rtol=2e-6))

    def test_parallel_scan_matches_sequential_gradients(self):
        torch.manual_seed(11)
        decay_a = (0.2 + 0.7 * torch.rand(2, 9, 4)).requires_grad_()
        drive_a = torch.randn(2, 9, 4, requires_grad=True)
        initial_a = torch.randn(2, 4, requires_grad=True)
        decay_b = decay_a.detach().clone().requires_grad_()
        drive_b = drive_a.detach().clone().requires_grad_()
        initial_b = initial_a.detach().clone().requires_grad_()

        parallel, _ = causal_affine_parallel_scan(decay_a, drive_a, initial_a)
        sequential, _ = sequential_affine_reference(decay_b, drive_b, initial_b)
        weights = torch.randn_like(parallel)
        (parallel * weights).sum().backward()
        (sequential * weights).sum().backward()

        for actual, expected in (
            (decay_a.grad, decay_b.grad),
            (drive_a.grad, drive_b.grad),
            (initial_a.grad, initial_b.grad),
        ):
            self.assertTrue(torch.allclose(actual, expected, atol=2e-6, rtol=2e-6))

    def test_mixer_stream_chunks_match_one_shot_forward(self):
        torch.manual_seed(19)
        mixer = CausalParallelScanMixer(12).eval()
        inputs = torch.randn(3, 37, 12)
        with torch.no_grad():
            full, full_state = mixer(inputs)
            left, state = mixer(inputs[:, :13, :])
            right, state = mixer(inputs[:, 13:, :], state)
        streamed = torch.cat((left, right), dim=1)
        self.assertTrue(torch.allclose(streamed, full, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(state, full_state, atol=2e-6, rtol=2e-6))
        self.assertEqual(tuple(state.shape), (1, 3, 12))

    def test_mixer_supports_gradients_and_keeps_outputs_finite(self):
        torch.manual_seed(23)
        mixer = CausalParallelScanMixer(16)
        inputs = torch.randn(2, 17, 16, requires_grad=True)
        outputs, state = mixer(inputs)
        loss = outputs.square().mean() + state.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(outputs).all())
        self.assertTrue(torch.isfinite(state).all())
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for parameter in mixer.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_scan_rejects_invalid_shapes_and_decay(self):
        with self.assertRaisesRegex(ValueError, "shapes must match"):
            causal_affine_parallel_scan(torch.ones(1, 3, 2), torch.ones(1, 3, 3))
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            causal_affine_parallel_scan(torch.full((1, 3, 2), 1.1), torch.zeros(1, 3, 2))
        with self.assertRaisesRegex(ValueError, "initial_state"):
            causal_affine_parallel_scan(torch.ones(1, 3, 2) * 0.5, torch.zeros(1, 3, 2), torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "decay bounds"):
            CausalParallelScanMixer(8, decay_min=0.99, decay_max=0.90)


if __name__ == "__main__":
    unittest.main()
