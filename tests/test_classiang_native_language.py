import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        NativeClassiangLanguageModel, NativeLanguageConfig, causal_language_loss,
        decode_utf8_bytes, encode_utf8_bytes, load_native_language_checkpoint,
        save_native_language_checkpoint, save_native_language_stream_state,
        load_native_language_stream_state,
    )


@unittest.skipIf(torch is None, "install the optional model extra to run native language tests")
class NativeClassiangLanguageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = NativeClassiangLanguageModel(
            NativeLanguageConfig(d_model=16, n_layers=1, num_classiang_slots=4,
                                 max_seq_len=16, dropout=0.0)
        )

    def test_utf8_byte_round_trip_preserves_chinese_text(self):
        text = "先天为本，后天为用。"
        self.assertEqual(decode_utf8_bytes(encode_utf8_bytes(text)), text)

    def test_forward_shapes_and_parameter_ownership(self):
        ids = torch.tensor([encode_utf8_bytes("类象认知")[:8]], dtype=torch.long)
        output = self.model(ids)
        self.assertEqual(tuple(output["logits"].shape), (1, 8, 259))
        self.assertGreater(self.model.parameter_count(), 0)
        self.assertEqual(self.model.architecture,
                         "utf8-byte-embedding+causal-gru+classiang-slot-workspace")

    def test_future_tokens_do_not_change_prior_logits(self):
        left = torch.tensor([[1, 20, 21, 22, 23]], dtype=torch.long)
        right = torch.tensor([[1, 20, 21, 90, 91]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            a = self.model(left)["logits"]
            b = self.model(right)["logits"]
        self.assertTrue(torch.allclose(a[:, :3], b[:, :3], atol=1e-6, rtol=1e-6))

    def test_language_and_alignment_objectives_backpropagate(self):
        ids = torch.tensor([
            encode_utf8_bytes("阴阳变化"),
            encode_utf8_bytes("象数义理"),
        ], dtype=torch.long)
        output = self.model(ids)
        lm_loss = causal_language_loss(output["logits"], ids)
        structure = torch.randn(2, 16, requires_grad=True)
        align_loss = self.model.structure_alignment_loss(output["pooled_text"], structure)
        (lm_loss + 0.1 * align_loss).backward()
        self.assertTrue(torch.isfinite(lm_loss))
        self.assertTrue(torch.isfinite(align_loss))
        self.assertIsNotNone(self.model.blocks[0].recurrent.weight_ih_l0.grad)
        self.assertIsNotNone(self.model.blocks[0].workspace.slots.grad)
        self.assertIsNotNone(self.model.structure_projection.weight.grad)
        self.assertIsNotNone(structure.grad)

    def test_pooled_text_is_invariant_to_right_padding(self):
        short = torch.tensor([[1, 20, 21, 2]], dtype=torch.long)
        padded = torch.tensor([[1, 20, 21, 2, 0, 0]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            a = self.model(short)["pooled_text"]
            b = self.model(padded)["pooled_text"]
        self.assertTrue(torch.allclose(a, b, atol=1e-6, rtol=1e-6))

    def test_padding_must_be_right_aligned_and_non_empty(self):
        with self.assertRaisesRegex(ValueError, "right-padded"):
            self.model(torch.tensor([[1, 0, 20]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.model(torch.tensor([[0, 0, 0]], dtype=torch.long))

    def test_generation_rejects_padded_prompts(self):
        padded = torch.tensor([[1, 20, 0]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "must not contain padding"):
            self.model.generate(padded, max_new_tokens=1)

    def test_generation_is_bounded_and_preserves_input(self):
        prefix = torch.tensor([[1, 20, 21]], dtype=torch.long)
        generated = self.model.generate(prefix, max_new_tokens=4)
        self.assertEqual(tuple(generated.shape), (1, 7))
        self.assertTrue(torch.equal(generated[:, :3], prefix))

    def test_streaming_step_matches_full_forward_logits(self):
        ids = torch.tensor([[1, 20, 21, 22, 23, 24]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            expected = self.model(ids)["logits"]
            states = None
            actual = []
            for position in range(ids.shape[1]):
                step = self.model.forward_step(ids[:, position], states, position=position)
                states = step["recurrent_states"]
                actual.append(step["logits"])
        self.assertTrue(torch.allclose(expected, torch.stack(actual, dim=1),
                                       atol=1e-5, rtol=1e-5))

    def test_stream_prefill_returns_resumable_state(self):
        ids = torch.tensor([[1, 20, 21, 22]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            prefilled = self.model.prefill_stream(ids)
            continued = self.model.forward_step(
                torch.tensor([23]), prefilled["recurrent_states"],
                position=prefilled["position"],
            )
            full = self.model(torch.tensor([[1, 20, 21, 22, 23]]))["logits"][:, -1]
        self.assertEqual(prefilled["position"], 4)
        self.assertTrue(torch.allclose(continued["logits"], full, atol=1e-5, rtol=1e-5))

    def test_stream_prefill_accepts_context_longer_than_position_table(self):
        ids = torch.tensor([[1] + [20 + (i % 30) for i in range(40)]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            prefilled = self.model.prefill_stream(ids)
            states = None
            for position in range(ids.shape[1]):
                step = self.model.forward_step(ids[:, position], states, position=position)
                states = step["recurrent_states"]
        self.assertEqual(prefilled["position"], 41)
        for actual, expected in zip(prefilled["recurrent_states"], states):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_stream_generation_preserves_prefix_and_bounds_output(self):
        prefix = torch.tensor([[1, 20, 21]], dtype=torch.long)
        result = self.model.stream_generate(prefix, max_new_tokens=4)
        self.assertEqual(tuple(result["sequences"].shape), (1, 7))
        self.assertTrue(torch.equal(result["sequences"][:, :3], prefix))
        self.assertEqual(result["position"], 7)

    def test_stream_position_wraps_without_growing_state(self):
        token = torch.tensor([20], dtype=torch.long)
        first = self.model.forward_step(token, position=0)
        wrapped = self.model.forward_step(token, position=16)
        self.assertTrue(torch.allclose(first["logits"], wrapped["logits"], atol=1e-6, rtol=1e-6))

    def test_stream_state_round_trip_resumes_identically(self):
        prefix = torch.tensor([[1, 20, 21, 22]], dtype=torch.long)
        token = torch.tensor([23], dtype=torch.long)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream-state.pt"
            state = self.model.prefill_stream(prefix)
            save_native_language_stream_state(self.model, state, path)
            restored = load_native_language_stream_state(self.model, path)
            expected = self.model.forward_step(
                token, state["recurrent_states"], position=state["position"]
            )
            actual = self.model.forward_step(
                token, restored["recurrent_states"], position=restored["position"]
            )
            self.assertTrue(torch.equal(expected["logits"], actual["logits"]))
            self.assertEqual(expected["position"], actual["position"])

    def test_stream_state_rejects_changed_model_weights(self):
        prefix = torch.tensor([[1, 20, 21]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream-state.pt"
            save_native_language_stream_state(self.model, self.model.prefill_stream(prefix), path)
            other = NativeClassiangLanguageModel(self.model.config)
            other.load_state_dict(self.model.state_dict())
            with torch.no_grad():
                other.token_embedding.weight[0, 0].add_(1.0)
            with self.assertRaisesRegex(ValueError, "weights fingerprint mismatch"):
                load_native_language_stream_state(other, path)

    def test_stream_state_rejects_model_configuration_mismatch(self):
        prefix = torch.tensor([[1, 20, 21]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream-state.pt"
            save_native_language_stream_state(self.model, self.model.prefill_stream(prefix), path)
            other = NativeClassiangLanguageModel(
                NativeLanguageConfig(d_model=24, n_layers=1, num_classiang_slots=4,
                                     max_seq_len=16, dropout=0.0)
            )
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                load_native_language_stream_state(other, path)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-language.pt"
            save_native_language_checkpoint(self.model, path)
            restored = load_native_language_checkpoint(path)
            self.assertEqual(restored.config, self.model.config)
            self.assertEqual(restored.parameter_count(), self.model.parameter_count())


if __name__ == "__main__":
    unittest.main()
