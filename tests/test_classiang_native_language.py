import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        BOS_ID, BYTE_OFFSET,
        NativeClassiangLanguageModel, NativeLanguageConfig, NativeLanguageStreamState,
        causal_language_loss, parallel_span_boundary_mask, parallel_span_loss, decode_utf8_bytes, encode_utf8_bytes,
        load_native_language_checkpoint, save_native_language_checkpoint,
        load_native_language_stream_state, save_native_language_stream_state,
        _UTF8_BOUNDARY_STATE, _utf8_advance_state, _select_generation_tokens,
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
                         "utf8-byte-embedding+causal-gru+shared-classiang-slot-hyperedge-workspace+multi-offset-parallel-span-head+structure-head")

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

    def test_stream_generation_validates_eos_and_sampling_options_before_loop(self):
        prefix = torch.tensor([[1, 20, 21]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "eos_token_id"):
            self.model.generate_stream(prefix, max_new_tokens=0, eos_token_id=True)
        with self.assertRaisesRegex(ValueError, "do_sample"):
            self.model.generate_stream(prefix, max_new_tokens=0, do_sample="yes")

    def test_streaming_chunks_match_single_pass_logits(self):
        ids = torch.tensor([encode_utf8_bytes("状态流")], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            full = self.model(ids)["logits"]
            first, state = self.model.forward_stream(ids[:, :7])
            second, state = self.model.forward_stream(ids[:, 7:], state)
        streamed = torch.cat((first["logits"], second["logits"]), dim=1)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5, rtol=1e-5))
        self.assertEqual(state.position_offset, ids.shape[1])
        self.assertEqual(state.batch_size, 1)

    def test_lazy_token_stream_chunks_match_single_tensor_prefill(self):
        prompt = torch.tensor([[1] + [20 + (i % 30) for i in range(47)]], dtype=torch.long)
        chunks_seen = []

        def source():
            for start, end in ((0, 8), (8, 24), (24, 40), (40, 48)):
                chunks_seen.append((start, end))
                yield prompt[:, start:end]

        self.model.eval()
        with torch.no_grad():
            streamed = self.model.prefill_token_stream(source())
            expected = self.model.prefill_stream(prompt)
        self.assertEqual(len(chunks_seen), 4)
        self.assertEqual(streamed.position_offset, prompt.shape[1])
        self.assertTrue(torch.allclose(
            streamed.next_token_logits, expected.next_token_logits, atol=1e-5, rtol=1e-5,
        ))

    def test_lazy_token_stream_consumes_one_million_byte_tokens_with_bounded_state(self):
        total_tokens = 1_048_576
        long_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
                max_seq_len=4096,
                dropout=0.0,
            )
        )
        consumed_chunks = 0
        consumed_tokens = 0

        def token_chunks():
            nonlocal consumed_chunks, consumed_tokens
            for start in range(0, total_tokens, long_model.config.max_seq_len):
                end = min(total_tokens, start + long_model.config.max_seq_len)
                values = (
                    torch.arange(start, end, dtype=torch.long).remainder(257) + 2
                )
                if start == 0:
                    values[0] = 1
                consumed_chunks += 1
                consumed_tokens += end - start
                yield values.unsqueeze(0)

        long_model.eval()
        with torch.no_grad():
            state = long_model.prefill_token_stream(token_chunks())

        self.assertEqual(consumed_chunks, total_tokens // long_model.config.max_seq_len)
        self.assertEqual(consumed_tokens, total_tokens)
        self.assertEqual(state.position_offset, total_tokens)
        self.assertEqual(state.batch_size, 1)
        self.assertEqual(tuple(state.next_token_logits.shape), (1, long_model.config.vocab_size))
        self.assertEqual(
            tuple(state.next_parallel_logits.shape),
            (1, long_model.config.parallel_prediction_horizon, long_model.config.vocab_size),
        )
        retained_state_elements = (
            sum(value.numel() for value in state.recurrent_states)
            + state.next_token_logits.numel()
            + state.next_parallel_logits.numel()
        )
        expected_state_elements = (
            long_model.config.n_layers * long_model.config.d_model
            + long_model.config.vocab_size
            + long_model.config.parallel_prediction_horizon * long_model.config.vocab_size
        )
        self.assertEqual(retained_state_elements, expected_state_elements)
        self.assertTrue(torch.isfinite(state.next_token_logits).all())
        self.assertTrue(torch.isfinite(state.next_parallel_logits).all())

    def test_lazy_token_stream_resumes_from_saved_state_and_skips_empty_chunks(self):
        first = torch.tensor([[1] + [21 + (i % 20) for i in range(10)]], dtype=torch.long)
        second = torch.tensor([[22 + (i % 20) for i in range(13)]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            initial = self.model.prefill_token_stream((first,))
            restored = NativeLanguageStreamState.from_payload(
                initial.to_payload(self.model), model=self.model,
            )
            resumed = self.model.prefill_token_stream(
                (second[:, :0], second[:, :7], second[:, 7:]), state=restored,
            )
            combined = self.model.prefill_stream(torch.cat((first, second), dim=1))
        self.assertEqual(resumed.position_offset, first.shape[1] + second.shape[1])
        self.assertTrue(torch.allclose(
            resumed.next_token_logits, combined.next_token_logits, atol=1e-5, rtol=1e-5,
        ))

    def test_lazy_token_stream_rejects_oversized_or_inconsistent_chunks(self):
        oversized = torch.ones((1, self.model.config.max_seq_len + 1), dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "exceeds max_seq_len"):
            self.model.prefill_token_stream((oversized,))
        first = torch.ones((1, 2), dtype=torch.long)
        changed_batch = torch.ones((2, 2), dtype=torch.long)
        state = self.model.prefill_stream(first)
        with self.assertRaisesRegex(ValueError, "batch size changed"):
            self.model.prefill_token_stream((changed_batch,), state=state)

    def test_prefill_stream_consumes_prompt_beyond_position_window_without_history_cache(self):
        prompt = torch.tensor([[1] + [20 + (i % 30) for i in range(73)]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
        self.assertEqual(state.position_offset, prompt.shape[1])
        self.assertEqual(tuple(state.next_token_logits.shape), (1, 259))
        self.assertEqual(len(state.recurrent_states), self.model.config.n_layers)
        retained = (
            sum(value.numel() for value in state.recurrent_states)
            + state.next_token_logits.numel()
            + state.next_parallel_logits.numel()
        )
        expected_retained = (
            self.model.config.n_layers * self.model.config.d_model
            + self.model.config.vocab_size
            + self.model.config.parallel_prediction_horizon * self.model.config.vocab_size
        )
        self.assertEqual(retained, expected_retained)
        self.assertTrue(torch.isfinite(state.next_token_logits).all())

    def test_prefill_stream_processes_long_prompts_in_bounded_chunks(self):
        prompt = torch.tensor([[1] + [20 + (i % 30) for i in range(73)]], dtype=torch.long)
        calls = [0]
        handle = self.model.blocks[0].recurrent.register_forward_hook(
            lambda _module, _inputs, _output: calls.__setitem__(0, calls[0] + 1)
        )
        try:
            self.model.eval()
            with torch.no_grad():
                state = self.model.prefill_stream(prompt)
        finally:
            handle.remove()
        expected_calls = (
            prompt.shape[1] + self.model.config.max_seq_len - 1
        ) // self.model.config.max_seq_len
        self.assertEqual(calls[0], expected_calls)
        self.assertEqual(state.position_offset, prompt.shape[1])
        self.assertEqual(tuple(state.next_token_logits.shape), (1, self.model.config.vocab_size))

    def test_lazy_token_stream_handles_16384_tokens_with_constant_retained_state(self):
        total_tokens = 16_384
        chunk_size = self.model.config.max_seq_len
        chunks_seen = []

        def token_chunks():
            for start in range(0, total_tokens, chunk_size):
                end = min(total_tokens, start + chunk_size)
                values = [
                    1 if position == 0 else 3 + ((position * 31 + 7) % 256)
                    for position in range(start, end)
                ]
                chunks_seen.append((start, end))
                yield torch.tensor([values], dtype=torch.long)

        self.model.eval()
        with torch.no_grad():
            state = self.model.prefill_token_stream(token_chunks())

        self.assertEqual(len(chunks_seen), total_tokens // chunk_size)
        self.assertEqual(state.position_offset, total_tokens)
        self.assertEqual(state.batch_size, 1)
        self.assertEqual(
            tuple(state.next_token_logits.shape),
            (1, self.model.config.vocab_size),
        )
        self.assertEqual(
            tuple(state.next_parallel_logits.shape),
            (1, self.model.config.parallel_prediction_horizon, self.model.config.vocab_size),
        )
        retained_state_elements = (
            sum(value.numel() for value in state.recurrent_states)
            + state.next_token_logits.numel()
            + state.next_parallel_logits.numel()
        )
        expected_state_elements = (
            self.model.config.n_layers * self.model.config.d_model
            + self.model.config.vocab_size
            + self.model.config.parallel_prediction_horizon * self.model.config.vocab_size
        )
        self.assertEqual(retained_state_elements, expected_state_elements)
        self.assertTrue(torch.isfinite(state.next_token_logits).all())
        self.assertTrue(torch.isfinite(state.next_parallel_logits).all())

    def test_prefill_stream_can_continue_from_a_saved_recurrent_state(self):
        first = torch.tensor([[1] + [21 + (i % 20) for i in range(25)]], dtype=torch.long)
        second = torch.tensor([[22 + (i % 20) for i in range(31)]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            state = self.model.prefill_stream(first)
            restored = NativeLanguageStreamState.from_payload(state.to_payload(self.model), model=self.model)
            continued = self.model.prefill_stream(second, state=restored)
            combined = self.model.prefill_stream(torch.cat((first, second), dim=1))
        self.assertEqual(continued.position_offset, first.shape[1] + second.shape[1])
        self.assertTrue(torch.allclose(
            continued.next_token_logits, combined.next_token_logits, atol=1e-5, rtol=1e-5,
        ))

    def test_stream_state_rejects_a_different_model_instance(self):
        prompt = torch.tensor([encode_utf8_bytes("模型绑定")], dtype=torch.long)
        continuation = torch.tensor([encode_utf8_bytes("续")], dtype=torch.long)
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
        other = NativeClassiangLanguageModel(self.model.config)
        other.load_state_dict(self.model.state_dict())
        with self.assertRaisesRegex(ValueError, "different model instance"):
            other.forward_stream(continuation, state)

    def test_stream_state_rejects_same_instance_after_in_place_weight_update(self):
        prompt = torch.tensor([encode_utf8_bytes("权重版本")], dtype=torch.long)
        continuation = torch.tensor([encode_utf8_bytes("继续")], dtype=torch.long)
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
            self.model.token_embedding.weight[0, 0].add_(0.01)
        with self.assertRaisesRegex(ValueError, "weights fingerprint mismatch"):
            self.model.forward_stream(continuation, state)

    def test_stream_state_payload_rejects_weights_changed_after_state_creation(self):
        prompt = torch.tensor([encode_utf8_bytes("指纹校验")], dtype=torch.long)
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
            self.model.token_embedding.weight[0, 0].add_(0.01)
        with self.assertRaisesRegex(ValueError, "weights fingerprint mismatch"):
            state.to_payload(self.model)

    def test_stream_state_round_trip_preserves_exact_continuation(self):
        ids = torch.tensor([encode_utf8_bytes("状态恢复")], dtype=torch.long)
        continuation = torch.tensor([encode_utf8_bytes("精确续写")], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            _, state = self.model.forward_stream(ids)
            restored = NativeLanguageStreamState.from_payload(state.to_payload(self.model), model=self.model)
            expected, _ = self.model.forward_stream(continuation, state)
            actual, restored_state = self.model.forward_stream(continuation, restored)
        self.assertTrue(torch.equal(expected["logits"], actual["logits"]))
        self.assertEqual(restored_state.position_offset, state.position_offset + continuation.shape[1])

    def test_utf8_dfa_rejects_overlong_surrogates_and_out_of_range_codepoints(self):
        e0 = _utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xE0)
        self.assertEqual(e0, (2, 0xA0, 0xBF))
        self.assertIsNone(_utf8_advance_state(e0, 3 + 0x9F))
        e0_first = _utf8_advance_state(e0, 3 + 0xA0)
        self.assertEqual(e0_first, (1, 0x80, 0xBF))
        self.assertEqual(_utf8_advance_state(e0_first, 3 + 0x80), _UTF8_BOUNDARY_STATE)

        ed = _utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xED)
        self.assertEqual(ed, (2, 0x80, 0x9F))
        self.assertIsNone(_utf8_advance_state(ed, 3 + 0xA0))
        f0 = _utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xF0)
        self.assertEqual(f0, (3, 0x90, 0xBF))
        self.assertIsNone(_utf8_advance_state(f0, 3 + 0x8F))
        f4 = _utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xF4)
        self.assertEqual(f4, (3, 0x80, 0x8F))
        self.assertIsNone(_utf8_advance_state(f4, 3 + 0x90))
        self.assertIsNone(_utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xC0))
        self.assertIsNone(_utf8_advance_state(_UTF8_BOUNDARY_STATE, 3 + 0xF5))

    def test_utf8_dfa_validates_general_four_byte_continuation_state(self):
        for lead in (0xF1, 0xF2, 0xF3):
            prompt = torch.tensor([[BOS_ID, BYTE_OFFSET + lead]], dtype=torch.long)
            with torch.no_grad():
                base = self.model.prefill_stream(prompt)
            active = self.model._activate_utf8_for_fresh_prompt(
                base, prompt, fresh_prompt=True,
            )
            self.assertEqual(active.utf8_states, ((3, 0x80, 0xBF),))
            active.validate_for(self.model)

    def test_utf8_constrained_selector_masks_invalid_leads_and_continuations(self):
        logits = torch.zeros((1, self.model.config.vocab_size), dtype=torch.float32)
        logits[0, 3 + 0xC0] = 1000.0  # Overlong/invalid lead.
        logits[0, 3 + ord("A")] = 10.0
        chosen = _select_generation_tokens(
            logits, temperature=1.0, do_sample=False,
            utf8_states=(_UTF8_BOUNDARY_STATE,), remaining_steps_after=0,
        )
        self.assertEqual(int(chosen[0]), 3 + ord("A"))

        continuation_state = (1, 0xA0, 0xBF)
        logits.fill_(0.0)
        logits[0, 3 + 0x80] = 1000.0  # Outside the constrained E0 continuation range.
        logits[0, 3 + 0xA0] = 10.0
        chosen = _select_generation_tokens(
            logits, temperature=1.0, do_sample=False,
            utf8_states=(continuation_state,), remaining_steps_after=0,
        )
        self.assertEqual(int(chosen[0]), 3 + 0xA0)

    def test_utf8_generation_never_emits_invalid_byte_sequences(self):
        prompt = torch.tensor([encode_utf8_bytes("中文流式生成", add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            generated, state = self.model.generate_stream(prompt, max_new_tokens=80)
            parallel, parallel_state = self.model.generate_parallel_stream(
                prompt, max_new_tokens=80, block_size=3,
            )
        for tokens in (generated, parallel):
            raw = bytes(int(token) - 3 for token in tokens[0].tolist() if int(token) >= 3)
            raw.decode("utf-8", errors="strict")
        self.assertTrue(all(item == _UTF8_BOUNDARY_STATE for item in state.utf8_states))
        self.assertTrue(all(item == _UTF8_BOUNDARY_STATE for item in parallel_state.utf8_states))

    def test_utf8_generation_rejects_budget_that_cannot_finish_pending_codepoint(self):
        prompt = torch.tensor([[1, 3 + 0xE0]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "cannot finish"):
            self.model.generate_stream(prompt, max_new_tokens=1)
        generated, state = self.model.generate_stream(prompt, max_new_tokens=2)
        self.assertEqual(generated.shape[1], 2)
        self.assertEqual(state.utf8_states, (_UTF8_BOUNDARY_STATE,))

    def test_utf8_dfa_state_survives_stream_state_serialization_and_resume(self):
        prompt = torch.tensor([encode_utf8_bytes("可恢复中文", add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            uninterrupted, _ = self.model.generate_stream(prompt, max_new_tokens=24)
        iterator = self.model.iter_generate_stream(prompt, max_new_tokens=24)
        first_rows = []
        for _ in range(9):
            try:
                first_rows.append(next(iterator))
            except StopIteration:
                break
        iterator.close()
        first = torch.cat([row[0] for row in first_rows], dim=1)
        state = first_rows[-1][1]
        payload = state.to_payload(self.model)
        self.assertEqual(payload["format"], "zhouyi-classiang-native-stream-state-v5")
        self.assertIsNotNone(payload["utf8_states"])
        restored = NativeLanguageStreamState.from_payload(payload, model=self.model)
        with torch.no_grad():
            second, resumed = self.model.generate_stream(
                prompt.new_empty((1, 0)), state=restored,
                max_new_tokens=24 - len(first_rows),
            )
        self.assertTrue(torch.equal(uninterrupted, torch.cat((first, second), dim=1)))
        self.assertEqual(resumed.utf8_states, (_UTF8_BOUNDARY_STATE,))
        raw = bytes(int(token) - 3 for token in torch.cat((first, second), dim=1)[0].tolist() if int(token) >= 3)
        raw.decode("utf-8", errors="strict")

    def test_v3_utf8_stream_state_remains_readable_without_eos_flag(self):
        prompt = torch.tensor([encode_utf8_bytes("旧版状态", add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            state = self.model._activate_utf8_for_fresh_prompt(
                self.model.prefill_stream(prompt), prompt, fresh_prompt=True,
            )
        payload = state.to_payload(self.model)
        payload["format"] = "zhouyi-classiang-native-stream-state-v3"
        payload.pop("eos_finished")
        restored = NativeLanguageStreamState.from_payload(payload, model=self.model)
        self.assertIsNotNone(restored.utf8_states)
        self.assertFalse(restored.eos_finished)

    def test_eos_finished_state_round_trips_and_never_resumes_output(self):
        prompt = torch.tensor([encode_utf8_bytes("完成字符", add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            state = self.model.prefill_stream(prompt)
        finished = replace(state, eos_finished=True)
        payload = finished.to_payload(self.model)
        self.assertEqual(payload["format"], "zhouyi-classiang-native-stream-state-v5")
        self.assertTrue(payload["eos_finished"])
        restored = NativeLanguageStreamState.from_payload(payload, model=self.model)
        empty = prompt.new_empty((1, 0))
        with torch.no_grad():
            single, single_state = self.model.generate_stream(
                empty, state=restored, max_new_tokens=7,
            )
            parallel, parallel_state = self.model.generate_parallel_stream(
                empty, state=restored, max_new_tokens=7,
            )
            single_iter = list(self.model.iter_generate_stream(
                empty, state=restored, max_new_tokens=7,
            ))
            parallel_iter = list(self.model.iter_generate_parallel_stream(
                empty, state=restored, max_new_tokens=7,
            ))
        self.assertEqual(tuple(single.shape), (1, 0))
        self.assertEqual(tuple(parallel.shape), (1, 0))
        self.assertTrue(single_state.eos_finished)
        self.assertTrue(parallel_state.eos_finished)
        self.assertEqual(single_iter, [])
        self.assertEqual(parallel_iter, [])
        with self.assertRaisesRegex(ValueError, "after EOS completion"):
            self.model.forward_stream(torch.tensor([[3 + ord("x")]]), restored)

    def test_legacy_v2_stream_state_remains_readable_without_utf8_constraints(self):
        prompt = torch.tensor([encode_utf8_bytes("旧态", add_special_tokens=True)], dtype=torch.long)
        _, state = self.model.forward_stream(prompt)
        payload = state.to_payload(self.model)
        payload["format"] = "zhouyi-classiang-native-stream-state-v2"
        payload.pop("utf8_states")
        payload.pop("eos_finished")
        restored = NativeLanguageStreamState.from_payload(payload, model=self.model)
        self.assertIsNone(restored.utf8_states)

    def test_generate_stream_consumes_prompt_longer_than_position_window(self):
        prompt = torch.tensor([[1] + [20 + (i % 30) for i in range(40)]], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            generated, state = self.model.generate_stream(prompt, max_new_tokens=2)
        self.assertEqual(state.position_offset, prompt.shape[1] + generated.shape[1])
        self.assertEqual(tuple(generated.shape), (1, 2))

    def test_iter_generate_stream_yields_tokens_and_resumes_exactly(self):
        prompt = torch.tensor([encode_utf8_bytes("持续输出")], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            uninterrupted, _ = self.model.generate_stream(prompt, max_new_tokens=7)
        iterator = self.model.iter_generate_stream(prompt, max_new_tokens=7)
        first_rows = []
        for _ in range(3):
            try:
                first_rows.append(next(iterator))
            except StopIteration:
                break
        iterator.close()
        first = torch.cat([row[0] for row in first_rows], dim=1)
        saved_state = NativeLanguageStreamState.from_payload(
            first_rows[-1][1].to_payload(self.model), model=self.model,
        )
        if saved_state.eos_finished:
            second_rows = []
            second = prompt.new_empty((1, 0))
        else:
            second_rows = list(self.model.iter_generate_stream(
                prompt.new_empty((1, 0)), state=saved_state,
                max_new_tokens=7 - len(first_rows),
            ))
            second = torch.cat([row[0] for row in second_rows], dim=1)
        self.assertEqual(
            first_rows[-1][1].position_offset, prompt.shape[1] + first.shape[1],
        )
        self.assertTrue(torch.equal(uninterrupted, torch.cat((first, second), dim=1)))

    def test_batched_generation_tracks_eos_per_row_and_resumes(self):
        prompt = torch.tensor([[1, 20], [1, 21]], dtype=torch.long)
        empty = prompt.new_empty((2, 0))

        with torch.no_grad():
            initial = self.model.prefill_stream(prompt)
        logits = torch.zeros((2, self.model.config.vocab_size), dtype=self.model.token_embedding.weight.dtype)
        logits[0, 2] = 10.0
        logits[1, 20] = 10.0
        state = replace(initial, next_token_logits=logits)

        generated, partial = self.model.generate_stream(
            empty, state=state, max_new_tokens=1,
        )
        self.assertEqual(generated.tolist(), [[2], [20]])
        self.assertEqual(partial.eos_finished_rows, (True, False))
        self.assertFalse(partial.eos_finished)

        restored = NativeLanguageStreamState.from_payload(
            partial.to_payload(self.model), model=self.model,
        )
        self.assertEqual(restored.eos_finished_rows, (True, False))
        resumed_logits = torch.zeros((2, self.model.config.vocab_size), dtype=self.model.token_embedding.weight.dtype)
        resumed_logits[0, 33] = 10.0  # Must be overridden to EOS for the finished row.
        resumed_logits[1, 2] = 10.0
        restored = replace(restored, next_token_logits=resumed_logits)
        final_tokens, finished = self.model.generate_stream(
            empty, state=restored, max_new_tokens=1,
        )
        self.assertEqual(final_tokens.tolist(), [[2], [2]])
        self.assertEqual(finished.eos_finished_rows, (True, True))
        self.assertTrue(finished.eos_finished)

    def test_parallel_batched_generation_tracks_eos_per_row_and_resumes(self):
        prompt = torch.tensor([[1, 20], [1, 21]], dtype=torch.long)
        empty = prompt.new_empty((2, 0))
        horizon = self.model.config.parallel_prediction_horizon
        proposals = torch.full(
            (2, horizon, self.model.config.vocab_size), -100.0,
            dtype=self.model.token_embedding.weight.dtype,
        )
        proposals[0, :, 30] = 10.0
        proposals[0, 0, 2] = 20.0
        proposals[1, :, 20] = 10.0
        with torch.no_grad():
            initial = self.model.prefill_stream(prompt)
        state = replace(initial, next_parallel_logits=proposals)
        generated, partial = self.model.generate_parallel_stream(
            empty, state=state, max_new_tokens=2, block_size=2,
        )
        self.assertEqual(generated.tolist(), [[2, 2], [20, 20]])
        self.assertEqual(partial.eos_finished_rows, (True, False))
        self.assertFalse(partial.eos_finished)

        restored = NativeLanguageStreamState.from_payload(
            partial.to_payload(self.model), model=self.model,
        )
        resumed_proposals = torch.full_like(proposals, -100.0)
        resumed_proposals[0, 0, 31] = 10.0
        resumed_proposals[1, 0, 2] = 20.0
        restored = replace(restored, next_parallel_logits=resumed_proposals)
        next_block, finished = self.model.generate_parallel_stream(
            empty, state=restored, max_new_tokens=1, block_size=1,
        )
        self.assertEqual(next_block.tolist(), [[2], [2]])
        self.assertEqual(finished.eos_finished_rows, (True, True))
        self.assertTrue(finished.eos_finished)

    def test_token_and_parallel_iterators_keep_eos_completion_per_row(self):
        prompt = torch.tensor([[1, 20], [1, 21]], dtype=torch.long)
        empty = prompt.new_empty((2, 0))
        with torch.no_grad():
            initial = self.model.prefill_stream(prompt)
        logits = torch.zeros((2, self.model.config.vocab_size), dtype=self.model.token_embedding.weight.dtype)
        logits[0, 2] = 10.0
        logits[1, 20] = 10.0
        state = replace(initial, next_token_logits=logits)
        first_token, partial = next(self.model.iter_generate_stream(
            empty, state=state, max_new_tokens=2,
        ))
        self.assertEqual(first_token.tolist(), [[2], [20]])
        self.assertEqual(partial.eos_finished_rows, (True, False))

        proposals = torch.full(
            (2, self.model.config.parallel_prediction_horizon, self.model.config.vocab_size),
            -100.0, dtype=self.model.token_embedding.weight.dtype,
        )
        proposals[0, :, 30] = 10.0
        proposals[0, 0, 2] = 20.0
        proposals[1, :, 20] = 10.0
        parallel_state = replace(initial, next_parallel_logits=proposals)
        first_block, parallel_partial = next(self.model.iter_generate_parallel_stream(
            empty, state=parallel_state, max_new_tokens=2, block_size=2,
        ))
        self.assertEqual(first_block.tolist(), [[2, 2], [20, 20]])
        self.assertEqual(parallel_partial.eos_finished_rows, (True, False))

    def test_stream_iterators_restore_caller_modes_before_each_yield(self):
        prompt = torch.tensor([encode_utf8_bytes("迭代器执行环境")], dtype=torch.long)

        self.model.train()
        single = self.model.iter_generate_stream(prompt, max_new_tokens=3)
        with torch.enable_grad():
            token, single_state = next(single)
            self.assertEqual(tuple(token.shape), (1, 1))
            self.assertTrue(torch.is_grad_enabled())
            self.assertTrue(self.model.training)
        self.assertFalse(single_state.next_token_logits.requires_grad)
        self.assertIsNone(single_state.next_token_logits.grad_fn)
        self.assertTrue(all(value.grad_fn is None for value in single_state.recurrent_states))
        single.close()
        self.assertTrue(self.model.training)

        self.model.eval()
        parallel = self.model.iter_generate_parallel_stream(
            prompt, max_new_tokens=3, block_size=2,
        )
        with torch.enable_grad():
            block, parallel_state = next(parallel)
            self.assertGreaterEqual(block.shape[1], 1)
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(self.model.training)
        self.assertFalse(parallel_state.next_token_logits.requires_grad)
        self.assertIsNone(parallel_state.next_token_logits.grad_fn)
        self.assertTrue(all(value.grad_fn is None for value in parallel_state.recurrent_states))
        parallel.close()
        self.assertFalse(self.model.training)

    def test_iter_generate_stream_rejects_zero_length_output_request(self):
        prompt = torch.tensor([encode_utf8_bytes("流式")], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            list(self.model.iter_generate_stream(prompt, max_new_tokens=0))

    def test_generation_resume_matches_uninterrupted_generation(self):
        prompt = torch.tensor([encode_utf8_bytes("原生组合生成")], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            complete, _ = self.model.generate_stream(prompt, max_new_tokens=7)
        iterator = self.model.iter_generate_stream(prompt, max_new_tokens=7)
        first_rows = []
        for _ in range(3):
            try:
                first_rows.append(next(iterator))
            except StopIteration:
                break
        iterator.close()
        first = torch.cat([row[0] for row in first_rows], dim=1)
        state = NativeLanguageStreamState.from_payload(
            first_rows[-1][1].to_payload(self.model), model=self.model,
        )
        with torch.no_grad():
            second, _ = self.model.generate_stream(
                prompt.new_empty((1, 0)), state=state,
                max_new_tokens=7 - len(first_rows),
            )
        self.assertTrue(torch.equal(complete, torch.cat((first, second), dim=1)))

    def test_legacy_stream_state_without_parallel_logits_remains_recurrent_resumable(self):
        prompt = torch.tensor([encode_utf8_bytes("旧态")], dtype=torch.long)
        _, state = self.model.forward_stream(prompt)
        payload = state.to_payload(self.model)
        payload.pop("next_parallel_logits")
        restored = NativeLanguageStreamState.from_payload(payload, model=self.model)
        self.assertIsNone(restored.next_parallel_logits)
        continuation = torch.tensor([encode_utf8_bytes("续")], dtype=torch.long)
        output, continued = self.model.forward_stream(continuation, restored)
        self.assertEqual(continued.position_offset, prompt.shape[1] + continuation.shape[1])
        self.assertIsNotNone(continued.next_parallel_logits)
        self.assertTrue(torch.isfinite(output["logits"]).all())
        with self.assertRaisesRegex(ValueError, "lacks parallel proposals"):
            self.model.generate_parallel_stream(
                prompt.new_empty((1, 0)), state=restored, max_new_tokens=1,
            )

    def test_stream_state_disk_round_trip_and_model_weight_binding(self):
        prompt = torch.tensor([encode_utf8_bytes("持久状态")], dtype=torch.long)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stream-state.pt"
            _, state = self.model.forward_stream(prompt)
            save_native_language_stream_state(self.model, state, path)
            restored = load_native_language_stream_state(self.model, path)
            continuation = torch.tensor([encode_utf8_bytes("精确恢复")], dtype=torch.long)
            expected, _ = self.model.forward_stream(continuation, state)
            actual, _ = self.model.forward_stream(continuation, restored)
            self.assertTrue(torch.equal(expected["logits"], actual["logits"]))
            other = NativeClassiangLanguageModel(self.model.config)
            other.load_state_dict(self.model.state_dict())
            with torch.no_grad():
                other.token_embedding.weight[0, 0].add_(1.0)
            with self.assertRaisesRegex(ValueError, "weights fingerprint mismatch"):
                load_native_language_stream_state(other, path)

    def test_legacy_language_checkpoint_initializes_shared_structure_head(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy-native-language.pt"
            save_native_language_checkpoint(self.model, path)
            payload = torch.load(path, weights_only=True)
            legacy_keys = {
                "shared_structure_classifier.weight", "shared_structure_classifier.bias",
                *(f"blocks.{index}.workspace.hyperedge_projection.weight" for index in range(len(self.model.blocks))),
                *(f"parallel_token_heads.{index}.{suffix}" for index in range(self.model.config.parallel_prediction_horizon) for suffix in ("weight", "bias")),
            }
            legacy_count = 0
            for key in legacy_keys:
                legacy_count += payload["state_dict"].pop(key).numel()
            payload["parameter_count"] -= legacy_count
            torch.save(payload, path)
            restored = load_native_language_checkpoint(path)
            self.assertEqual(restored.parameter_count(), self.model.parameter_count())
            self.assertEqual(
                tuple(restored.shared_structure_classifier.weight.shape),
                (3, self.model.config.d_model),
            )
            self.assertEqual(
                restored.checkpoint_migrations,
                ("initialized_new_shared_core_parameters",),
            )
            migrated_path = Path(directory) / "migrated-native-language.pt"
            save_native_language_checkpoint(restored, migrated_path)
            reloaded = load_native_language_checkpoint(migrated_path)
            self.assertEqual(reloaded.checkpoint_migrations, restored.checkpoint_migrations)

    def test_parallel_heads_predict_multiple_future_offsets(self):
        ids = torch.tensor([[1, 20, 21, 22, 23, 24, 0]], dtype=torch.long)
        output = self.model(ids)
        horizon = self.model.config.parallel_prediction_horizon
        self.assertEqual(tuple(output["parallel_logits"].shape), (1, 7, horizon, 259))
        loss = parallel_span_loss(output["parallel_logits"], ids)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(head.weight.grad is not None for head in self.model.parallel_token_heads))
        self.assertIsNotNone(self.model.blocks[0].workspace.slots.grad)
        self.assertIsNotNone(self.model.blocks[0].workspace.hyperedge_projection.weight.grad)
        self.assertIsNotNone(self.model.blocks[0].recurrent.weight_ih_l0.grad)

    def test_parallel_span_loss_ignores_right_padding_and_short_sequences(self):
        ids = torch.tensor([[1, 20, 21, 0, 0]], dtype=torch.long)
        logits = torch.zeros((1, 5, 3, 259), dtype=torch.float32)
        baseline = parallel_span_loss(logits, ids)
        changed = logits.clone()
        changed[:, 2:, :, :] = 1000.0
        self.assertTrue(torch.isfinite(baseline))
        self.assertAlmostEqual(float(parallel_span_loss(changed, ids)), float(baseline), places=6)
        short_ids = torch.tensor([[1]], dtype=torch.long)
        short_logits = torch.zeros((1, 1, 3, 259), dtype=torch.float32, requires_grad=True)
        zero = parallel_span_loss(short_logits, short_ids)
        self.assertEqual(float(zero), 0.0)

    def test_parallel_span_boundary_mask_excludes_cross_document_targets(self):
        ids = torch.tensor([[1, 20, 2, 1, 21, 22, 2]], dtype=torch.long)
        mask = parallel_span_boundary_mask(ids, horizon=3)
        expected = torch.tensor([[
            [True, True, False],
            [True, False, False],
            [False, False, False],
            [True, True, True],
            [True, True, False],
            [True, False, False],
            [False, False, False],
        ]], dtype=torch.bool)
        self.assertTrue(torch.equal(mask, expected))

        logits = torch.randn((1, 7, 3, 259), dtype=torch.float32, requires_grad=True)
        loss = parallel_span_loss(logits, ids, target_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(logits.grad[0, 0, 0].abs().sum()), 0.0)
        self.assertGreater(float(logits.grad[0, 1, 0].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 0, 2].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 1, 1].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[0, 2].abs().sum()), 0.0)

    def test_parallel_span_boundary_mask_validates_shape_and_horizon(self):
        ids = torch.tensor([[1, 20, 2]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            parallel_span_boundary_mask(ids, horizon=True)
        with self.assertRaisesRegex(ValueError, "non-PAD"):
            parallel_span_boundary_mask(ids, horizon=2, eos_token_id=0)
        logits = torch.zeros((1, 3, 2, 259), dtype=torch.float32)
        malformed = torch.ones((1, 3, 2), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "boolean"):
            parallel_span_loss(logits, ids, target_mask=malformed)

    def test_streaming_projects_parallel_proposals_only_for_final_state(self):
        prompt = torch.tensor([encode_utf8_bytes("长上下文流式预填")], dtype=torch.long)
        calls = [0 for _ in self.model.parallel_token_heads]
        handles = [
            head.register_forward_hook(
                lambda _module, _inputs, _output, index=index: calls.__setitem__(index, calls[index] + 1)
            )
            for index, head in enumerate(self.model.parallel_token_heads)
        ]
        try:
            self.model.eval()
            with torch.no_grad():
                state = self.model.prefill_stream(prompt)
            self.assertEqual(calls, [1] * len(self.model.parallel_token_heads))
            self.assertEqual(tuple(state.next_parallel_logits.shape), (1, self.model.config.parallel_prediction_horizon, 259))
        finally:
            for handle in handles:
                handle.remove()

    def test_parallel_generation_commits_blocks_and_resumes_exactly(self):
        prompt = torch.tensor([encode_utf8_bytes("类象组合生成")], dtype=torch.long)
        self.model.eval()
        with torch.no_grad():
            complete, complete_state = self.model.generate_parallel_stream(
                prompt, max_new_tokens=9, block_size=3,
            )
            iterator = self.model.iter_generate_parallel_stream(
                prompt, max_new_tokens=9, block_size=3,
            )
            first, state = next(iterator)
            iterator.close()
            restored = NativeLanguageStreamState.from_payload(state.to_payload(self.model), model=self.model)
            rest_rows = list(self.model.iter_generate_parallel_stream(
                prompt.new_empty((1, 0)), state=restored, max_new_tokens=6, block_size=3,
            ))
            if state.eos_finished:
                self.assertEqual(rest_rows, [])
                resumed = prompt.new_empty((1, 0))
                self.assertTrue(complete_state.eos_finished)
            else:
                self.assertGreater(len(rest_rows), 0)
                resumed = torch.cat([row[0] for row in rest_rows], dim=1)
            self.assertTrue(torch.equal(complete, torch.cat((first, resumed), dim=1)))
            self.assertEqual(complete_state.position_offset, prompt.shape[1] + complete.shape[1])

    def test_parallel_generation_does_not_retain_autograd_graph(self):
        prompt = torch.tensor([encode_utf8_bytes("并行生成不应保留反向图")], dtype=torch.long)
        self.model.train()
        generated, state = self.model.generate_parallel_stream(
            prompt, max_new_tokens=9, block_size=3,
        )
        self.assertGreaterEqual(generated.shape[1], 1)
        self.assertLessEqual(generated.shape[1], 9)
        self.assertTrue(self.model.training, "generation must restore the caller's training mode")
        self.assertFalse(generated.requires_grad)
        self.assertFalse(state.next_token_logits.requires_grad)
        self.assertFalse(state.next_parallel_logits.requires_grad)
        self.assertTrue(all(not value.requires_grad for value in state.recurrent_states))

    def test_parallel_generation_validates_sampling_flag_before_zero_length_return(self):
        prompt = torch.tensor([encode_utf8_bytes("并行")], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "do_sample"):
            self.model.generate_parallel_stream(
                prompt, max_new_tokens=0, do_sample="yes",
            )

    def test_parallel_iterator_validates_sampling_flag_before_first_yield(self):
        prompt = torch.tensor([encode_utf8_bytes("并行")], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "do_sample"):
            list(self.model.iter_generate_parallel_stream(
                prompt, max_new_tokens=1, do_sample="yes",
            ))

    def test_parallel_generation_rejects_invalid_block_size(self):
        prompt = torch.tensor([encode_utf8_bytes("并行")], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "block_size"):
            self.model.generate_parallel_stream(prompt, max_new_tokens=4, block_size=99)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-language.pt"
            save_native_language_checkpoint(self.model, path)
            restored = load_native_language_checkpoint(path)
            self.assertEqual(restored.config, self.model.config)
            self.assertEqual(restored.parameter_count(), self.model.parameter_count())


    def test_generation_sampling_uses_temperature_and_is_seed_reproducible(self):
        from prototype.classiang_native_language import _select_generation_tokens
        logits = torch.zeros((128, 259), dtype=torch.float32)
        torch.manual_seed(101)
        first = _select_generation_tokens(logits, temperature=0.5, do_sample=True)
        torch.manual_seed(101)
        second = _select_generation_tokens(logits, temperature=0.5, do_sample=True)
        self.assertTrue(torch.equal(first, second))
        self.assertGreater(torch.unique(first).numel(), 1)
        greedy = _select_generation_tokens(logits, temperature=0.01, do_sample=False)
        self.assertTrue(torch.equal(greedy, torch.zeros(128, dtype=torch.long)))


    def test_parallel_generation_streams_one_million_tokens_with_bounded_state_and_resume(self):
        total_tokens = 1_048_576
        half_tokens = total_tokens // 2
        long_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
                max_seq_len=16,
                dropout=0.0,
                parallel_prediction_horizon=16,
            )
        )
        # Make every parallel proposal deterministic and non-EOS. A raw-token
        # prompt intentionally leaves UTF-8 constraints disabled for this stress test.
        with torch.no_grad():
            for head in long_model.parallel_token_heads:
                head.weight.zero_()
                head.bias.zero_()
                head.bias[3] = 1.0
            prompt = torch.tensor([[10]], dtype=torch.long)
            initial_state = long_model.prefill_stream(prompt)

        empty = prompt.new_empty((1, 0))
        first_iterator = long_model.iter_generate_parallel_stream(
            empty,
            state=initial_state,
            max_new_tokens=total_tokens,
            block_size=16,
            eos_token_id=2,
        )
        first_generated = 0
        first_blocks = 0
        saved_state = None
        for block, state in first_iterator:
            self.assertTrue(torch.all(block == 3))
            first_generated += block.shape[1]
            first_blocks += 1
            saved_state = state
            if first_generated == half_tokens:
                break
        first_iterator.close()

        self.assertEqual(first_generated, half_tokens)
        self.assertEqual(first_blocks, half_tokens // 16)
        self.assertIsNotNone(saved_state)
        self.assertEqual(saved_state.position_offset, prompt.shape[1] + half_tokens)
        restored_state = NativeLanguageStreamState.from_payload(
            saved_state.to_payload(long_model), model=long_model,
        )

        second_generated = 0
        second_blocks = 0
        for block, state in long_model.iter_generate_parallel_stream(
            empty,
            state=restored_state,
            max_new_tokens=half_tokens,
            block_size=16,
            eos_token_id=2,
        ):
            self.assertTrue(torch.all(block == 3))
            second_generated += block.shape[1]
            second_blocks += 1

        self.assertEqual(second_generated, half_tokens)
        self.assertEqual(second_blocks, half_tokens // 16)
        self.assertEqual(
            state.position_offset, prompt.shape[1] + total_tokens,
        )
        retained_state_elements = (
            sum(value.numel() for value in state.recurrent_states)
            + state.next_token_logits.numel()
            + state.next_parallel_logits.numel()
        )
        expected_state_elements = (
            long_model.config.n_layers * long_model.config.d_model
            + long_model.config.vocab_size
            + long_model.config.parallel_prediction_horizon * long_model.config.vocab_size
        )
        self.assertEqual(retained_state_elements, expected_state_elements)
        self.assertTrue(torch.isfinite(state.next_token_logits).all())
        self.assertTrue(torch.isfinite(state.next_parallel_logits).all())
        self.assertFalse(state.eos_finished)



if __name__ == "__main__":
    unittest.main()
