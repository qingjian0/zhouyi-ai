"""Train-split-only character vocabulary with lossless UTF-8 byte fallback.

The tokenizer keeps the existing PAD/BOS/EOS + 256-byte IDs unchanged and
assigns additional IDs only to frequent non-ASCII Unicode code points found
in the selected training split. Any unseen code point is represented by its
original UTF-8 bytes. No normalization, replacement character, or UNK token is
introduced, so encoding remains lossless and open-vocabulary.

The serialized tokenizer is bound to the source manifest, license cohort and
exact training-record digest. Its canonical content SHA-256 is stored in the
model config/checkpoint and is required for inference compatibility.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from prototype.classiang_native_token_ids import (
    BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, VOCAB_SIZE,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


class CharacterByteFallbackTokenizer:
    """A deterministic train-only character tokenizer with byte fallback."""

    format = "zhouyi-ai.native-char-byte-fallback-tokenizer"
    schema_version = 1

    def __init__(
        self,
        characters: Sequence[str],
        *,
        source_manifest_sha256: str,
        training_records_sha256: str,
        license_cohort: str,
        max_characters: int,
    ) -> None:
        if not _is_sha256(source_manifest_sha256):
            raise ValueError("source_manifest_sha256 must be a lowercase SHA-256 digest")
        if not _is_sha256(training_records_sha256):
            raise ValueError("training_records_sha256 must be a lowercase SHA-256 digest")
        if not isinstance(license_cohort, str) or not license_cohort.strip():
            raise ValueError("license_cohort must be non-empty text")
        if (
            isinstance(max_characters, bool)
            or not isinstance(max_characters, int)
            or max_characters < 1
        ):
            raise ValueError("max_characters must be a positive integer")
        rows = tuple(characters)
        if any(
            isinstance(char, str) and len(char) == 1
            and 0xD800 <= ord(char) <= 0xDFFF
            for char in rows
        ):
            raise ValueError("surrogate code points are not valid Unicode scalar values")
        if any(not isinstance(char, str) or len(char) != 1 for char in rows):
            raise ValueError("characters must contain individual Unicode code points")
        if any(ord(char) < 128 for char in rows):
            raise ValueError("ASCII characters remain in the existing byte vocabulary")
        if len(rows) != len(set(rows)):
            raise ValueError("character vocabulary entries must be unique")
        if len(rows) > max_characters:
            raise ValueError("character vocabulary exceeds max_characters")
        self.characters = rows
        self.char_to_id = {
            char: VOCAB_SIZE + index for index, char in enumerate(rows)
        }
        self.source_manifest_sha256 = source_manifest_sha256
        self.training_records_sha256 = training_records_sha256
        self.license_cohort = license_cohort
        self.max_characters = max_characters
        self._payload = {
            "format": self.format,
            "schema_version": self.schema_version,
            "base_byte_vocab_size": VOCAB_SIZE,
            "character_token_start_id": VOCAB_SIZE,
            "characters": list(self.characters),
            "source_manifest_sha256": self.source_manifest_sha256,
            "training_records_sha256": self.training_records_sha256,
            "license_cohort": self.license_cohort,
            "max_characters": self.max_characters,
            "normalization": "none_exact_unicode_codepoints",
            "fallback": "original_utf8_bytes",
        }
        encoded = json.dumps(
            self._payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        self.sha256 = _sha256(encoded)

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE + len(self.characters)

    @classmethod
    def build_from_texts(
        cls,
        texts: Iterable[str],
        *,
        max_characters: int = 4096,
        source_manifest_sha256: str,
        training_records_sha256: str,
        license_cohort: str,
    ) -> "CharacterByteFallbackTokenizer":
        """Build from supplied training texts only; never accepts a dev/test input."""
        if (
            isinstance(max_characters, bool)
            or not isinstance(max_characters, int)
            or max_characters < 1
        ):
            raise ValueError("max_characters must be a positive integer")
        frequencies: Counter[str] = Counter()
        seen_texts = 0
        for text in texts:
            if not isinstance(text, str) or not text:
                raise ValueError("training texts must be non-empty strings")
            seen_texts += 1
            frequencies.update(char for char in text if ord(char) >= 128)
        if seen_texts == 0:
            raise ValueError("at least one training text is required")
        # Stable tie break by Unicode code point. ASCII remains byte encoded.
        characters = sorted(
            frequencies,
            key=lambda char: (-frequencies[char], ord(char)),
        )[:max_characters]
        return cls(
            characters,
            source_manifest_sha256=source_manifest_sha256,
            training_records_sha256=training_records_sha256,
            license_cohort=license_cohort,
            max_characters=max_characters,
        )

    def encode_with_byte_lengths(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Return token IDs and raw UTF-8 bytes represented by each token."""
        if not isinstance(text, str):
            raise TypeError("text must be str")
        token_ids: list[int] = []
        byte_lengths: list[int] = []
        if add_special_tokens:
            token_ids.append(BOS_ID)
            byte_lengths.append(0)
        for char in text:
            token_id = self.char_to_id.get(char)
            if token_id is not None:
                token_ids.append(token_id)
                byte_lengths.append(len(char.encode("utf-8")))
            else:
                raw = char.encode("utf-8")
                token_ids.extend(BYTE_OFFSET + value for value in raw)
                byte_lengths.extend(1 for _ in raw)
        if add_special_tokens:
            token_ids.append(EOS_ID)
            byte_lengths.append(0)
        return token_ids, byte_lengths

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        return self.encode_with_byte_lengths(
            text, add_special_tokens=add_special_tokens,
        )[0]

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
        errors: str = "strict",
    ) -> str:
        if errors not in {"strict", "replace"}:
            raise ValueError("errors must be 'strict' or 'replace'")
        output: list[str] = []
        byte_buffer = bytearray()

        def flush_bytes() -> None:
            if byte_buffer:
                output.append(bytes(byte_buffer).decode("utf-8", errors=errors))
                byte_buffer.clear()

        for raw_id in token_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError("token IDs must be integers")
            if raw_id < 0 or raw_id >= self.vocab_size:
                raise ValueError("token ID is outside the tokenizer vocabulary")
            if raw_id in (PAD_ID, BOS_ID, EOS_ID):
                if not skip_special_tokens:
                    raise ValueError("special tokens cannot be decoded as text")
                flush_bytes()
            elif BYTE_OFFSET <= raw_id < VOCAB_SIZE:
                byte_buffer.append(raw_id - BYTE_OFFSET)
            else:
                flush_bytes()
                char = self.characters[raw_id - VOCAB_SIZE]
                output.append(char)
        flush_bytes()
        return "".join(output)

    def byte_length(self, token_ids: Sequence[int]) -> int:
        total = 0
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise ValueError("token IDs must be integers")
            if token_id in (PAD_ID, BOS_ID, EOS_ID):
                continue
            if BYTE_OFFSET <= token_id < VOCAB_SIZE:
                total += 1
            elif VOCAB_SIZE <= token_id < self.vocab_size:
                total += len(self.characters[token_id - VOCAB_SIZE].encode("utf-8"))
            else:
                raise ValueError("token ID is outside the tokenizer vocabulary")
        return total

    def to_dict(self) -> dict:
        # Return a defensive copy: callers must not mutate the internal digest payload.
        return {**self._payload, "characters": list(self.characters), "sha256": self.sha256}

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(target)

    @classmethod
    def from_dict(cls, payload: dict) -> "CharacterByteFallbackTokenizer":
        if not isinstance(payload, dict):
            raise ValueError("tokenizer payload must be an object")
        if payload.get("format") != cls.format or payload.get("schema_version") != cls.schema_version:
            raise ValueError("unsupported character-byte tokenizer format")
        if payload.get("base_byte_vocab_size") != VOCAB_SIZE:
            raise ValueError("tokenizer base byte vocabulary mismatch")
        if payload.get("character_token_start_id") != VOCAB_SIZE:
            raise ValueError("tokenizer character token offset mismatch")
        tokenizer = cls(
            payload.get("characters", ()),
            source_manifest_sha256=payload.get("source_manifest_sha256"),
            training_records_sha256=payload.get("training_records_sha256"),
            license_cohort=payload.get("license_cohort"),
            max_characters=payload.get("max_characters"),
        )
        if payload.get("sha256") != tokenizer.sha256:
            raise ValueError("tokenizer content SHA-256 mismatch")
        if payload.get("normalization") != "none_exact_unicode_codepoints":
            raise ValueError("unsupported tokenizer normalization policy")
        if payload.get("fallback") != "original_utf8_bytes":
            raise ValueError("unsupported tokenizer fallback policy")
        return tokenizer

    @classmethod
    def load(cls, path: str | Path) -> "CharacterByteFallbackTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
