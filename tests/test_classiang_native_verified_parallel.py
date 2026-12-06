import hashlib
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        BOS_ID,
        EOS_ID,
        NativeClassiangLanguageModel,
        NativeLanguageConfig,
        NativeLanguageStreamState,
        encode_utf8_bytes,
        save_native_language_checkpoint,
    )
    from prototype.classiang_native_verified_parallel_benchmark import run_benchmark
    from prototype.classiang_native_verified_parallel import (
        generate_verified_parallel_stream,
    )


@unittest.skipIf(torch is None, "install the optional model extra to run native language tests")
class NativeVerifiedParallelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=16,
                n_layers=1,
                num_classiang_slots=4,
                max_seq_len=32,
                dropout=0.0,
                parallel_prediction_horizon=4,
            )
        )

    def prompt(self):
        return torch.tensor(
            [[BOS_ID, *encode_utf8_bytes("象数理与组合推演", add_special_tokens=False)]],
            dtype=torch.long,
        )

    def test_verified_parallel_greedy_exactly_matches_serial_greedy(self):
        prompt = self.prompt()
        self.model.eval()
        serial, _ = self.model.generate_stream(
            prompt, max_new_tokens=24, do_sample=False,
        )
        verified, state, metrics = generate_verified_parallel_stream(
            self.model, prompt, max_new_tokens=24, block_size=4,
        )
        self.assertTrue(torch.equal(verified, serial))
        self.assertEqual(metrics.committed_tokens, verified.shape[1])
        self.assertEqual(state.position_offset, prompt.shape[1] + verified.shape[1])
        self.assertEqual(metrics.correction_tokens + metrics.accepted_draft_tokens,
                         metrics.committed_tokens)

    def test_prefill_passes_count_bounded_prompt_chunks(self):
        model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
                max_seq_len=8,
                dropout=0.0,
                parallel_prediction_horizon=4,
            )
        )
        prompt = torch.tensor(
            [[BOS_ID, *encode_utf8_bytes("天地有道万物有序", add_special_tokens=False)]],
            dtype=torch.long,
        )
        _generated, _state, metrics = generate_verified_parallel_stream(
            model, prompt, max_new_tokens=8, block_size=4,
        )
        expected = (prompt.shape[1] + 7) // 8
        self.assertGreater(expected, 1)
        self.assertEqual(metrics.prefill_passes, expected)

    def test_default_block_size_respects_max_seq_len(self):
        model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
                max_seq_len=2,
                dropout=0.0,
                parallel_prediction_horizon=4,
            )
        )
        prompt = torch.tensor([[BOS_ID, *encode_utf8_bytes("A", add_special_tokens=False)]])
        serial, _ = model.generate_stream(prompt, max_new_tokens=8)
        verified, _state, _metrics = generate_verified_parallel_stream(
            model, prompt, max_new_tokens=8,
        )
        self.assertTrue(torch.equal(verified, serial))
        with self.assertRaisesRegex(ValueError, "min\\(parallel_prediction_horizon, max_seq_len\\)"):
            generate_verified_parallel_stream(
                model, prompt, max_new_tokens=8, block_size=3,
            )

    def test_block_sizes_all_preserve_serial_greedy_output(self):
        prompt = self.prompt()
        self.model.eval()
        serial, _ = self.model.generate_stream(prompt, max_new_tokens=19)
        for block_size in (1, 2, 3, 4):
            with self.subTest(block_size=block_size):
                verified, _state, metrics = generate_verified_parallel_stream(
                    self.model, prompt, max_new_tokens=19, block_size=block_size,
                )
                self.assertTrue(torch.equal(verified, serial))
                self.assertEqual(metrics.committed_tokens, verified.shape[1])

    def test_draft_mismatch_is_corrected_before_recurrent_state_commit(self):
        prompt = self.prompt()
        original_training = self.model.training
        with torch.no_grad():
            for head in self.model.parallel_token_heads:
                head.weight.zero_()
                head.bias.fill_(-100.0)
                head.bias[3 + ord("X")] = 100.0
        serial, _ = self.model.generate_stream(prompt, max_new_tokens=8)
        verified, _state, metrics = generate_verified_parallel_stream(
            self.model, prompt, max_new_tokens=8, block_size=4,
        )
        self.assertTrue(torch.equal(verified, serial))
        self.assertGreater(metrics.correction_tokens, 0)
        self.assertGreater(metrics.verified_tokens, 0)
        self.assertEqual(self.model.training, original_training)

    def test_resumes_from_a_serialized_stream_state(self):
        prompt = self.prompt()
        self.model.eval()
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
            payload = state.to_payload(self.model)
            restored = NativeLanguageStreamState.from_payload(
                payload, model=self.model,
            )
        serial, _ = self.model.generate_stream(
            torch.empty((1, 0), dtype=torch.long), state=restored,
            max_new_tokens=12,
        )
        verified, resumed, metrics = generate_verified_parallel_stream(
            self.model,
            torch.empty((1, 0), dtype=torch.long),
            state=restored,
            max_new_tokens=12,
        )
        self.assertTrue(torch.equal(verified, serial))
        self.assertEqual(resumed.position_offset, prompt.shape[1] + verified.shape[1])
        self.assertEqual(metrics.committed_tokens, verified.shape[1])

    def test_restores_model_training_mode_and_reports_zero_budget(self):
        prompt = self.prompt()
        self.model.train()
        generated, state, metrics = generate_verified_parallel_stream(
            self.model, prompt, max_new_tokens=0,
        )
        self.assertEqual(tuple(generated.shape), (1, 0))
        self.assertEqual(state.position_offset, prompt.shape[1])
        self.assertEqual(metrics.committed_tokens, 0)
        self.assertTrue(self.model.training)

    def test_rejects_sampling_and_batch_sizes_above_one(self):
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            generate_verified_parallel_stream(
                self.model, self.prompt().repeat(2, 1), max_new_tokens=2,
            )

    def test_acceptance_rate_is_bounded(self):
        prompt = self.prompt()
        _, _, metrics = generate_verified_parallel_stream(
            self.model, prompt, max_new_tokens=16,
        )
        self.assertGreaterEqual(metrics.draft_acceptance_rate, 0.0)
        self.assertLessEqual(metrics.draft_acceptance_rate, 1.0)
        self.assertGreaterEqual(metrics.proposed_tokens, metrics.verified_tokens)

    def test_benchmark_loads_and_identifies_a_trained_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "trained-native-model.pt"
            save_native_language_checkpoint(self.model, checkpoint)
            checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            report = run_benchmark(
                checkpoint=checkpoint,
                seeds=(17,),
                repeats=1,
                warmup=0,
                max_new_tokens=2,
                block_sizes=(1,),
                threads=1,
            )
        self.assertEqual(report["model"]["weight_source"], "trained_checkpoint")
        self.assertEqual(report["model"]["checkpoint_sha256"], checkpoint_sha256)
        self.assertEqual(report["model"]["parameter_count"], self.model.parameter_count())
        self.assertTrue(report["protocol"]["greedy_output_equivalence_required"])


if __name__ == "__main__":
    unittest.main()
