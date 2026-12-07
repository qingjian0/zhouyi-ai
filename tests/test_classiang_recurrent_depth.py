import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import BYTE_OFFSET, NativeLanguageConfig
    from prototype.classiang_recurrent_depth import (
        NativeRecurrentDepthClassiangLM,
        generate_greedy_at_depth,
        multidepth_next_token_loss,
    )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class NativeRecurrentDepthTests(unittest.TestCase):
    def config(self):
        return NativeLanguageConfig(
            d_model=16,
            n_layers=1,
            num_classiang_slots=4,
            max_seq_len=32,
            dropout=0.0,
            parallel_prediction_horizon=2,
        )

    def test_all_intermediate_depths_emit_logits_and_latents(self):
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=4)
        tokens = torch.randint(3, 259, (2, 13))
        result = model(tokens, return_latents=True)
        self.assertEqual(result["depths"], (1, 2, 3, 4))
        self.assertEqual(len(result["logits_by_depth"]), 4)
        self.assertEqual(len(result["latents_by_depth"]), 4)
        for logits, latent in zip(result["logits_by_depth"], result["latents_by_depth"]):
            self.assertEqual(tuple(logits.shape), (2, 13, 259))
            self.assertEqual(tuple(latent.shape), (2, 13, 16))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue(torch.isfinite(latent).all())

    def test_shared_update_parameters_do_not_scale_with_max_depth(self):
        torch.manual_seed(19)
        shallow = NativeRecurrentDepthClassiangLM(self.config(), max_depth=2)
        deep = NativeRecurrentDepthClassiangLM(self.config(), max_depth=8)
        self.assertEqual(shallow.parameter_count(), deep.parameter_count())
        self.assertEqual(len(list(shallow.shared_update.parameters())),
                         len(list(deep.shared_update.parameters())))
        self.assertEqual(len(shallow.shared_update.workspace.slots),
                         len(deep.shared_update.workspace.slots))

    def test_future_tokens_cannot_change_earlier_logits_at_any_depth(self):
        torch.manual_seed(29)
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=3).eval()
        tokens = torch.randint(3, 259, (1, 12))
        changed = tokens.clone()
        changed[:, 8:] = torch.randint(3, 259, (1, 4))
        with torch.no_grad():
            before = model(tokens)["logits_by_depth"]
            after = model(changed)["logits_by_depth"]
        for left, right in zip(before, after):
            self.assertTrue(torch.allclose(left[:, :8], right[:, :8], atol=1e-6, rtol=1e-6))

    def test_multidepth_loss_backpropagates_through_shared_update(self):
        torch.manual_seed(31)
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=3)
        tokens = torch.randint(3, 259, (2, 18))
        outputs = model(tokens)
        targets = tokens[:, 1:]
        logits = tuple(item[:, :-1, :] for item in outputs["logits_by_depth"])
        loss, metrics = multidepth_next_token_loss(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["valid_target_count"], 0)
        grads = [parameter.grad for parameter in model.shared_update.parameters()]
        self.assertTrue(all(grad is not None for grad in grads))
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertTrue(all(metrics[f"depth_{index}_cross_entropy"] > 0 for index in (1, 2, 3)))

    def test_depth_curriculum_can_weight_intermediate_decoders(self):
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=3)
        tokens = torch.randint(3, 259, (2, 11))
        output = model(tokens)
        logits = tuple(item[:, :-1, :] for item in output["logits_by_depth"])
        loss, metrics = multidepth_next_token_loss(
            logits,
            tokens[:, 1:],
            depth_weights=(0.5, 1.0, 2.0),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["depth_1_cross_entropy"], 0)
        self.assertGreater(metrics["depth_2_cross_entropy"], 0)
        self.assertGreater(metrics["depth_3_cross_entropy"], 0)

    def test_greedy_at_depth_preserves_mode_and_appends_causally(self):
        torch.manual_seed(37)
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=3).train()
        prompt = torch.tensor([[1, 75, 76, 77]], dtype=torch.long)
        generated = generate_greedy_at_depth(
            model, prompt, max_new_tokens=3, depth=2,
        )
        self.assertEqual(generated.shape[1], prompt.shape[1] + 3)
        self.assertTrue(torch.equal(generated[:, :prompt.shape[1]], prompt))
        suffix = generated[0, prompt.shape[1]:].tolist()
        self.assertNotIn(0, suffix)  # PAD is never emitted by constrained generation.
        self.assertNotIn(1, suffix)  # BOS is never emitted after a prompt.
        raw = bytes(token - BYTE_OFFSET for token in suffix
                    if BYTE_OFFSET <= token < BYTE_OFFSET + 256)
        raw.decode("utf-8", errors="strict")
        self.assertTrue(model.training)

    def test_utf8_constrained_generation_completes_pending_codepoint(self):
        torch.manual_seed(41)
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=2).eval()
        # 0xE5 is the first byte of a three-byte UTF-8 codepoint. The DFA must
        # force two legal continuation bytes before any new character can begin.
        prompt = torch.tensor([[1, BYTE_OFFSET + 0xE5]], dtype=torch.long)
        generated = generate_greedy_at_depth(
            model, prompt, max_new_tokens=3, depth=1, constrain_utf8=True,
        )
        suffix = generated[0, prompt.shape[1]:].tolist()
        complete = generated[0, 1:].tolist()
        raw = bytes(token - BYTE_OFFSET for token in complete
                    if BYTE_OFFSET <= token < BYTE_OFFSET + 256)
        raw.decode("utf-8", errors="strict")
        self.assertGreaterEqual(len(suffix), 2)
        self.assertLessEqual(len(suffix), 3)

    def test_invalid_depths_and_loss_weights_are_rejected(self):
        model = NativeRecurrentDepthClassiangLM(self.config(), max_depth=3)
        tokens = torch.randint(3, 259, (1, 8))
        with self.assertRaisesRegex(ValueError, "increasing"):
            model(tokens, depths=(2, 1))
        with self.assertRaisesRegex(ValueError, "within"):
            model(tokens, depths=(4,))
        with self.assertRaisesRegex(ValueError, "depth weights"):
            multidepth_next_token_loss(
                (torch.randn(1, 5, 259),),
                torch.ones(1, 5, dtype=torch.long),
                depth_weights=(float("nan"),),
            )


if __name__ == "__main__":
    unittest.main()
