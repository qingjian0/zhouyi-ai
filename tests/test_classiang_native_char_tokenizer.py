"""Tests for the train-only character vocabulary with byte fallback."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native_char_tokenizer import CharacterByteFallbackTokenizer
from prototype.classiang_native_token_ids import (
    BOS_ID,
    BYTE_OFFSET,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
)

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import (
        NativeClassiangLanguageModel,
        NativeLanguageConfig,
        _UTF8_BOUNDARY_STATE,
        _select_generation_tokens,
        _utf8_advance_state,
        _utf8_allowed_token_ids,
        _utf8_states_from_prompt,
        load_native_language_checkpoint,
        save_native_language_checkpoint,
    )


def make_tokenizer(texts=("甲甲甲乙", "乙丙"), *, max_characters=2):
    return CharacterByteFallbackTokenizer.build_from_texts(
        texts,
        max_characters=max_characters,
        source_manifest_sha256=hashlib.sha256(b"manifest").hexdigest(),
        training_records_sha256=hashlib.sha256(b"train-only").hexdigest(),
        license_cohort="CC0-1.0",
    )


class CharacterByteFallbackTokenizerTests(unittest.TestCase):
    def test_vocab_is_deterministic_frequency_sorted_and_train_input_only(self):
        first = make_tokenizer()
        second = make_tokenizer(tuple(reversed(("甲甲甲乙", "乙丙"))))
        self.assertEqual(first.characters, second.characters)
        self.assertEqual(first.characters, ("甲", "乙"))
        self.assertNotIn("丙", first.char_to_id)
        self.assertEqual(first.vocab_size, VOCAB_SIZE + 2)

    def test_mixed_known_character_and_unknown_byte_fallback_is_lossless(self):
        tokenizer = make_tokenizer()
        text = "甲A丙🧬"
        ids, byte_lengths = tokenizer.encode_with_byte_lengths(
            text, add_special_tokens=True,
        )
        self.assertEqual(ids[0], BOS_ID)
        self.assertEqual(ids[-1], EOS_ID)
        self.assertIn(tokenizer.char_to_id["甲"], ids)
        self.assertTrue(any(BYTE_OFFSET <= token < VOCAB_SIZE for token in ids))
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(sum(byte_lengths), len(text.encode("utf-8")))
        self.assertEqual(tokenizer.byte_length(ids), len(text.encode("utf-8")))

    def test_ascii_remains_in_the_byte_vocabulary(self):
        tokenizer = make_tokenizer()
        ids = tokenizer.encode("ABC", add_special_tokens=False)
        self.assertEqual(ids, [BYTE_OFFSET + ord(char) for char in "ABC"])
        self.assertEqual(tokenizer.decode(ids), "ABC")

    def test_empty_text_round_trips(self):
        tokenizer = make_tokenizer()
        ids = tokenizer.encode("")
        self.assertEqual(ids, [BOS_ID, EOS_ID])
        self.assertEqual(tokenizer.decode(ids), "")

    def test_json_round_trip_binds_vocabulary_and_training_provenance(self):
        tokenizer = make_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(path)
            restored = CharacterByteFallbackTokenizer.load(path)
        self.assertEqual(restored.sha256, tokenizer.sha256)
        self.assertEqual(restored.characters, tokenizer.characters)
        self.assertEqual(restored.training_records_sha256, tokenizer.training_records_sha256)
        self.assertEqual(restored.license_cohort, "CC0-1.0")

    def test_tampered_vocabulary_is_rejected_by_digest(self):
        tokenizer = make_tokenizer()
        payload = tokenizer.to_dict()
        payload["characters"][0] = "丁"
        with self.assertRaisesRegex(ValueError, "content SHA-256 mismatch"):
            CharacterByteFallbackTokenizer.from_dict(payload)

    def test_serialized_payload_is_a_defensive_copy(self):
        tokenizer = make_tokenizer()
        payload = tokenizer.to_dict()
        payload["characters"][0] = "丁"
        self.assertEqual(tokenizer.characters, ("甲", "乙"))
        self.assertEqual(tokenizer.to_dict()["sha256"], tokenizer.sha256)

    def test_surrogate_code_points_are_rejected(self):
        kwargs = {
            "source_manifest_sha256": hashlib.sha256(b"manifest").hexdigest(),
            "training_records_sha256": hashlib.sha256(b"train").hexdigest(),
            "license_cohort": "CC0-1.0",
            "max_characters": 4,
        }
        with self.assertRaisesRegex(ValueError, "surrogate code points"):
            CharacterByteFallbackTokenizer((chr(0xD800),), **kwargs)

    def test_duplicate_and_ascii_vocabulary_entries_are_rejected(self):
        kwargs = {
            "source_manifest_sha256": hashlib.sha256(b"manifest").hexdigest(),
            "training_records_sha256": hashlib.sha256(b"train").hexdigest(),
            "license_cohort": "CC0-1.0",
            "max_characters": 4,
        }
        with self.assertRaisesRegex(ValueError, "unique"):
            CharacterByteFallbackTokenizer(("甲", "甲"), **kwargs)
        with self.assertRaisesRegex(ValueError, "ASCII"):
            CharacterByteFallbackTokenizer(("A",), **kwargs)

    def test_training_texts_must_be_non_empty_and_limit_must_be_positive(self):
        kwargs = {
            "source_manifest_sha256": hashlib.sha256(b"manifest").hexdigest(),
            "training_records_sha256": hashlib.sha256(b"train").hexdigest(),
            "license_cohort": "CC0-1.0",
        }
        with self.assertRaisesRegex(ValueError, "at least one training"):
            CharacterByteFallbackTokenizer.build_from_texts([], **kwargs)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            CharacterByteFallbackTokenizer.build_from_texts(["甲"], max_characters=0, **kwargs)

    def test_byte_only_base_vocabulary_remains_unchanged(self):
        tokenizer = make_tokenizer()
        self.assertEqual(VOCAB_SIZE, 259)
        self.assertEqual(PAD_ID, 0)
        self.assertEqual(BOS_ID, 1)
        self.assertEqual(EOS_ID, 2)
        self.assertEqual(tokenizer.encode("A", add_special_tokens=False), [BYTE_OFFSET + 65])


@unittest.skipIf(torch is None, "install the optional model extra")
class ExtendedVocabularyLanguageModelTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = make_tokenizer()
        self.config = NativeLanguageConfig(
            vocab_size=self.tokenizer.vocab_size,
            tokenizer_sha256=self.tokenizer.sha256,
            d_model=8,
            n_layers=1,
            num_classiang_slots=2,
            max_seq_len=16,
            parallel_prediction_horizon=2,
        )

    def test_extended_vocab_requires_a_tokenizer_digest(self):
        with self.assertRaisesRegex(ValueError, "require a tokenizer_sha256"):
            NativeLanguageConfig(vocab_size=VOCAB_SIZE + 1, d_model=8, n_layers=1, num_classiang_slots=2)
        with self.assertRaisesRegex(ValueError, "lowercase SHA-256"):
            NativeLanguageConfig(
                vocab_size=VOCAB_SIZE + 1,
                tokenizer_sha256="not-a-digest",
                d_model=8,
                n_layers=1,
                num_classiang_slots=2,
            )

    def test_utf8_dfa_accepts_whole_character_tokens_only_at_codepoint_boundary(self):
        char_token = VOCAB_SIZE
        self.assertEqual(
            _utf8_advance_state(_UTF8_BOUNDARY_STATE, char_token),
            _UTF8_BOUNDARY_STATE,
        )
        pending = (1, 0x80, 0xBF)
        self.assertIsNone(_utf8_advance_state(pending, char_token))
        allowed = _utf8_allowed_token_ids(
            _UTF8_BOUNDARY_STATE,
            remaining_steps_after=0,
            vocab_size=VOCAB_SIZE + 2,
        )
        self.assertIn(VOCAB_SIZE, allowed)
        self.assertIn(VOCAB_SIZE + 1, allowed)
        pending_allowed = _utf8_allowed_token_ids(
            pending, remaining_steps_after=0, vocab_size=VOCAB_SIZE + 2,
        )
        self.assertNotIn(VOCAB_SIZE, pending_allowed)
        self.assertTrue(all(BYTE_OFFSET + 0x80 <= token <= BYTE_OFFSET + 0xBF for token in pending_allowed))

    def test_constrained_argmax_can_select_extended_character_ids(self):
        logits = torch.zeros((1, self.config.vocab_size))
        logits[0, VOCAB_SIZE + 1] = 10.0
        token = _select_generation_tokens(
            logits,
            temperature=1.0,
            do_sample=False,
            utf8_states=(_UTF8_BOUNDARY_STATE,),
            remaining_steps_after=0,
        )
        self.assertEqual(int(token.item()), VOCAB_SIZE + 1)

    def test_prompt_utf8_state_recognizes_extended_character_tokens(self):
        token = self.tokenizer.char_to_id["甲"]
        prompt = torch.tensor([[BOS_ID, token, EOS_ID]], dtype=torch.long)
        states = _utf8_states_from_prompt(prompt, chunk_size=2)
        self.assertEqual(states, (_UTF8_BOUNDARY_STATE,))

    def test_generation_evaluator_loads_adjacent_tokenizer_and_decodes_outputs(self):
        from prototype.classiang_native_generation_eval import evaluate_checkpoint

        model = NativeClassiangLanguageModel(self.config)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "extended-model.pt"
            save_native_language_checkpoint(model, checkpoint)
            self.tokenizer.save(checkpoint.with_suffix(".tokenizer.json"))
            report = evaluate_checkpoint(checkpoint, max_new_tokens=6)
        self.assertEqual(report["tokenizer"]["type"], "character_byte_fallback")
        self.assertEqual(report["tokenizer"]["sha256"], self.tokenizer.sha256)
        self.assertEqual(report["utf8_valid_output_count"], report["prompt_count"])

    def test_extended_model_forward_and_checkpoint_round_trip(self):
        model = NativeClassiangLanguageModel(self.config)
        ids = torch.tensor(
            [[BOS_ID, self.tokenizer.char_to_id["甲"], BYTE_OFFSET + ord("A"), EOS_ID]],
            dtype=torch.long,
        )
        output = model(ids)
        self.assertEqual(output["logits"].shape[-1], self.tokenizer.vocab_size)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_native_language_checkpoint(model, path)
            restored = load_native_language_checkpoint(path)
        self.assertEqual(restored.config.tokenizer_sha256, self.tokenizer.sha256)
        self.assertEqual(restored.config.vocab_size, self.tokenizer.vocab_size)
        self.assertEqual(restored.architecture, model.architecture)
        self.assertEqual(restored.parameter_count(), model.parameter_count())


if __name__ == "__main__":
    unittest.main()
