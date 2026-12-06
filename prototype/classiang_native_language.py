"""Native UTF-8 byte language branch for Classiang.

This is a from-scratch causal language model. It uses recurrent state updates
and a learned Classiang slot workspace; it has no Transformer/self-attention
sequence block and loads no external pretrained weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import math
from pathlib import Path
import json
from typing import Iterable, Iterator, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the optional model extra: pip install -e '.[model]'") from exc

from prototype.classiang_native_token_ids import (
    PAD_ID, BOS_ID, EOS_ID, BYTE_OFFSET, BYTE_COUNT, VOCAB_SIZE,
)


def encode_utf8_bytes(text: str, *, add_special_tokens: bool = True) -> list[int]:
    if not isinstance(text, str):
        raise TypeError("text must be str")
    ids = [byte + BYTE_OFFSET for byte in text.encode("utf-8")]
    return [BOS_ID, *ids, EOS_ID] if add_special_tokens else ids


def decode_utf8_bytes(ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
    payload = []
    for value in ids:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < VOCAB_SIZE:
            raise ValueError("token ID is outside the UTF-8 byte vocabulary")
        if value < BYTE_OFFSET:
            if skip_special_tokens:
                continue
            raise ValueError("special tokens cannot be decoded as UTF-8 bytes")
        payload.append(value - BYTE_OFFSET)
    return bytes(payload).decode("utf-8", errors="replace")


_UTF8_BOUNDARY_STATE = (0, 0x80, 0xBF)
_UTF8_CONTINUATION_RANGES = {
    (1, 0x80, 0xBF), (2, 0x80, 0xBF), (2, 0xA0, 0xBF),
    (2, 0x80, 0x9F), (3, 0x80, 0xBF), (3, 0x90, 0xBF),
    (3, 0x80, 0x8F),
}


def _utf8_advance_state(
    state: tuple[int, int, int] | None, token_id: int,
) -> tuple[int, int, int] | None:
    """Advance one UTF-8 DFA state; None means the source is not valid UTF-8."""
    if state is None:
        return None
    remaining, low, high = state
    if token_id in (BOS_ID, EOS_ID):
        return _UTF8_BOUNDARY_STATE if remaining == 0 else None
    # Additional tokenizer IDs represent complete Unicode code points.
    # They may only appear at a UTF-8 code-point boundary.
    if token_id >= VOCAB_SIZE:
        return _UTF8_BOUNDARY_STATE if remaining == 0 else None
    if token_id < BYTE_OFFSET:
        return None
    byte = token_id - BYTE_OFFSET
    if remaining:
        if not low <= byte <= high:
            return None
        return (remaining - 1, 0x80, 0xBF)
    if byte <= 0x7F:
        return _UTF8_BOUNDARY_STATE
    if 0xC2 <= byte <= 0xDF:
        return (1, 0x80, 0xBF)
    if byte == 0xE0:
        return (2, 0xA0, 0xBF)
    if 0xE1 <= byte <= 0xEC or 0xEE <= byte <= 0xEF:
        return (2, 0x80, 0xBF)
    if byte == 0xED:
        return (2, 0x80, 0x9F)
    if byte == 0xF0:
        return (3, 0x90, 0xBF)
    if 0xF1 <= byte <= 0xF3:
        return (3, 0x80, 0xBF)
    if byte == 0xF4:
        return (3, 0x80, 0x8F)
    return None


def _advance_utf8_states(
    states: tuple[tuple[int, int, int] | None, ...],
    input_ids: Tensor,
    *,
    strict: bool = True,
) -> tuple[tuple[int, int, int] | None, ...]:
    """Advance per-row UTF-8 states over one bounded input chunk."""
    rows = input_ids.detach().to(device="cpu").tolist()
    updated = []
    for row_index, (state, row) in enumerate(zip(states, rows)):
        current = state
        if current is not None:
            for token_id in row:
                next_state = _utf8_advance_state(current, int(token_id))
                if next_state is None:
                    if strict:
                        raise ValueError(
                            f"input chunk contains invalid UTF-8 at batch row {row_index}"
                        )
                    current = None
                    break
                current = next_state
        updated.append(current)
    return tuple(updated)


def _utf8_states_from_prompt(input_ids: Tensor, *, chunk_size: int) -> tuple[tuple[int, int, int] | None, ...]:
    states: tuple[tuple[int, int, int] | None, ...] = tuple(
        _UTF8_BOUNDARY_STATE for _ in range(input_ids.shape[0])
    )
    for start in range(0, input_ids.shape[1], chunk_size):
        states = _advance_utf8_states(
            states, input_ids[:, start:start + chunk_size], strict=False,
        )
    return states


def _utf8_allowed_token_ids(
    state: tuple[int, int, int], *, remaining_steps_after: int,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[int, ...]:
    if (
        isinstance(vocab_size, bool) or not isinstance(vocab_size, int)
        or vocab_size < VOCAB_SIZE
    ):
        raise ValueError("vocab_size must be at least the canonical byte vocabulary size")
    remaining, low, high = state
    if remaining:
        if remaining_steps_after < remaining - 1:
            raise ValueError("max_new_tokens cannot finish the prompt's pending UTF-8 code point")
        return tuple(BYTE_OFFSET + byte for byte in range(low, high + 1))
    allowed = [BYTE_OFFSET + byte for byte in range(0x00, 0x80)]
    if remaining_steps_after >= 1:
        allowed.extend(BYTE_OFFSET + byte for byte in range(0xC2, 0xE0))
    if remaining_steps_after >= 2:
        allowed.extend(BYTE_OFFSET + byte for byte in range(0xE0, 0xF0))
    if remaining_steps_after >= 3:
        allowed.extend(BYTE_OFFSET + byte for byte in range(0xF0, 0xF5))
    allowed.extend(range(VOCAB_SIZE, vocab_size))
    allowed.append(EOS_ID)
    return tuple(allowed)


def _select_generation_tokens(
    logits: Tensor, *, temperature: float, do_sample: bool,
    utf8_states: tuple[tuple[int, int, int] | None, ...] | None = None,
    remaining_steps_after: int | None = None,
) -> Tensor:
    """Select next tokens, optionally enforcing a resumable UTF-8 DFA."""
    if not isinstance(do_sample, bool):
        raise ValueError("do_sample must be a boolean")
    if utf8_states is not None:
        if logits.ndim != 2 or len(utf8_states) != logits.shape[0]:
            raise ValueError("UTF-8 generation state must match the logits batch")
        if remaining_steps_after is None or remaining_steps_after < 0:
            raise ValueError("UTF-8 constrained generation requires remaining_steps_after")
        allowed = torch.zeros_like(logits, dtype=torch.bool)
        for row, state in enumerate(utf8_states):
            if state is None:
                allowed[row] = True
                continue
            token_ids = _utf8_allowed_token_ids(
                state,
                remaining_steps_after=remaining_steps_after,
                vocab_size=logits.shape[-1],
            )
            allowed[row, list(token_ids)] = True
        if torch.any(~allowed.any(dim=-1)):
            raise ValueError("UTF-8 DFA has no legal next token")
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    probabilities = F.softmax(logits / temperature, dim=-1)
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    sampled = torch.multinomial(flat, num_samples=1)
    return sampled.reshape(probabilities.shape[:-1])


def _effective_eos_finished_rows(
    state: "NativeLanguageStreamState | None", batch_size: int,
) -> tuple[bool, ...]:
    if state is None:
        return (False,) * batch_size
    if state.eos_finished_rows is not None:
        return state.eos_finished_rows
    return (state.eos_finished,) * batch_size


def _force_eos_for_finished_rows(
    tokens: Tensor, finished_rows: tuple[bool, ...], eos_token_id: int,
) -> Tensor:
    if not any(finished_rows):
        return tokens
    result = tokens.clone()
    for row, finished in enumerate(finished_rows):
        if finished:
            result[row] = eos_token_id
    return result


def _truncate_rows_after_eos(tokens: Tensor, eos_token_id: int) -> Tensor:
    """Replace each row's tokens after its first EOS with EOS padding."""
    result = tokens.clone()
    for row in range(result.shape[0]):
        positions = torch.nonzero(result[row].eq(eos_token_id), as_tuple=False)
        if positions.numel():
            result[row, int(positions[0, 0].item()):] = eos_token_id
    return result


def _update_eos_finished_rows(
    finished_rows: tuple[bool, ...], tokens: Tensor, eos_token_id: int,
) -> tuple[bool, ...]:
    return tuple(
        was_finished or bool(torch.any(tokens[row].eq(eos_token_id)))
        for row, was_finished in enumerate(finished_rows)
    )


@dataclass(frozen=True)
class NativeLanguageConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_layers: int = 2
    num_classiang_slots: int = 16
    max_seq_len: int = 512
    dropout: float = 0.0
    parallel_prediction_horizon: int = 4
    tokenizer_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.vocab_size, bool)
            or not isinstance(self.vocab_size, int)
            or self.vocab_size < VOCAB_SIZE
        ):
            raise ValueError("vocab_size must be at least the canonical UTF-8 byte vocabulary size")
        if self.tokenizer_sha256 is not None and (
            not isinstance(self.tokenizer_sha256, str)
            or len(self.tokenizer_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.tokenizer_sha256)
        ):
            raise ValueError("tokenizer_sha256 must be a lowercase SHA-256 digest")
        if self.vocab_size > VOCAB_SIZE and self.tokenizer_sha256 is None:
            raise ValueError("extended vocabularies require a tokenizer_sha256")
        if self.d_model < 8 or self.n_layers < 1 or self.num_classiang_slots < 2:
            raise ValueError("invalid native language model dimensions")
        if self.max_seq_len < 2 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("invalid sequence length or dropout")
        if isinstance(self.parallel_prediction_horizon, bool) or not isinstance(self.parallel_prediction_horizon, int) or not 1 <= self.parallel_prediction_horizon <= 16:
            raise ValueError("parallel_prediction_horizon must be between 1 and 16")




@dataclass(frozen=True)
class NativeLanguageStreamState:
    """Serializable recurrent state for one continuous native-language stream."""

    recurrent_states: tuple[Tensor, ...]
    position_offset: int
    batch_size: int
    next_token_logits: Tensor
    next_parallel_logits: Tensor | None = None
    utf8_states: tuple[tuple[int, int, int] | None, ...] | None = None
    eos_finished: bool = False
    model_sha256: str = ""
    model_identity: int | None = field(default=None, repr=False, compare=False)
    model_parameter_versions: tuple[tuple[str, int], ...] = field(default=(), repr=False, compare=False)
    eos_finished_rows: tuple[bool, ...] | None = None

    def to_payload(self, model: "NativeClassiangLanguageModel") -> dict:
        if not isinstance(model, NativeClassiangLanguageModel):
            raise TypeError("model must be NativeClassiangLanguageModel")
        self.validate_for(model)
        current_model_sha256 = native_language_model_sha256(model)
        if self.model_sha256 != current_model_sha256:
            raise ValueError("stream-state model weights fingerprint mismatch")
        return {
            "format": "zhouyi-classiang-native-stream-state-v5",
            "model_type": model.model_type,
            "model_config": asdict(model.config),
            "model_sha256": self.model_sha256,
            "position_offset": self.position_offset,
            "batch_size": self.batch_size,
            "recurrent_states": [value.detach().cpu().clone() for value in self.recurrent_states],
            "next_token_logits": self.next_token_logits.detach().cpu().clone(),
            "next_parallel_logits": (
                None if self.next_parallel_logits is None
                else self.next_parallel_logits.detach().cpu().clone()
            ),
            "utf8_states": (
                None if self.utf8_states is None
                else [None if item is None else list(item) for item in self.utf8_states]
            ),
            "eos_finished": self.eos_finished,
            "eos_finished_rows": list(
                _effective_eos_finished_rows(self, self.batch_size)
            ),
        }

    def validate_for(self, model: "NativeClassiangLanguageModel") -> None:
        if self.model_identity != id(model):
            raise ValueError("stream-state belongs to a different model instance")
        if (
            not isinstance(self.model_sha256, str)
            or len(self.model_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.model_sha256)
        ):
            raise ValueError("stream-state model fingerprint is missing or malformed")
        if self.model_parameter_versions != native_language_model_parameter_versions(model):
            raise ValueError("stream-state model weights fingerprint mismatch")
        if isinstance(self.position_offset, bool) or not isinstance(self.position_offset, int) or self.position_offset < 0:
            raise ValueError("stream-state position_offset must be a non-negative integer")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("stream-state batch_size must be a positive integer")
        if len(self.recurrent_states) != len(model.blocks):
            raise ValueError("stream-state recurrent layer count mismatch")
        if not isinstance(self.eos_finished, bool):
            raise ValueError("stream-state eos_finished must be a boolean")
        if self.eos_finished_rows is not None:
            if (
                not isinstance(self.eos_finished_rows, tuple)
                or len(self.eos_finished_rows) != self.batch_size
                or any(type(value) is not bool for value in self.eos_finished_rows)
            ):
                raise ValueError("stream-state EOS completion rows must match the batch size")
            if self.eos_finished != all(self.eos_finished_rows):
                raise ValueError("stream-state global EOS flag must match row-wise completion")
        if self.utf8_states is not None:
            if not isinstance(self.utf8_states, tuple) or len(self.utf8_states) != self.batch_size:
                raise ValueError("stream-state UTF-8 DFA rows do not match the batch size")
            for state in self.utf8_states:
                if state is None:
                    continue
                if (
                    not isinstance(state, tuple) or len(state) != 3
                    or any(isinstance(value, bool) or not isinstance(value, int) for value in state)
                    or state not in _UTF8_CONTINUATION_RANGES | {_UTF8_BOUNDARY_STATE}
                ):
                    raise ValueError("stream-state contains an invalid UTF-8 DFA state")
        parameter = next(model.parameters())
        if self.next_token_logits.ndim != 2 or tuple(self.next_token_logits.shape) != (
            self.batch_size, model.config.vocab_size
        ):
            raise ValueError("stream-state next-token logits have an incompatible shape")
        if self.next_token_logits.device != parameter.device or self.next_token_logits.dtype != parameter.dtype:
            raise ValueError("stream-state logits device or dtype does not match the model")
        if self.next_parallel_logits is not None:
            expected_parallel = (self.batch_size, model.config.parallel_prediction_horizon, model.config.vocab_size)
            if tuple(self.next_parallel_logits.shape) != expected_parallel:
                raise ValueError("stream-state parallel logits have an incompatible shape")
            if self.next_parallel_logits.device != parameter.device or self.next_parallel_logits.dtype != parameter.dtype:
                raise ValueError("stream-state parallel logits device or dtype does not match the model")
            if not torch.isfinite(self.next_parallel_logits).all():
                raise ValueError("stream-state parallel logits must contain only finite values")
        for value in self.recurrent_states:
            if tuple(value.shape) != (1, self.batch_size, model.config.d_model):
                raise ValueError("stream-state recurrent tensor has an incompatible shape")
            if value.device != parameter.device or value.dtype != parameter.dtype:
                raise ValueError("stream-state recurrent tensor device or dtype does not match the model")
        if not torch.isfinite(self.next_token_logits).all() or any(
            not torch.isfinite(value).all() for value in self.recurrent_states
        ):
            raise ValueError("stream-state tensors must contain only finite values")

    @classmethod
    def from_payload(
        cls, payload: dict, *, model: "NativeClassiangLanguageModel",
        map_location: str | torch.device = "cpu",
    ) -> "NativeLanguageStreamState":
        if not isinstance(payload, dict) or payload.get("format") not in {
            "zhouyi-classiang-native-stream-state-v2",
            "zhouyi-classiang-native-stream-state-v3",
            "zhouyi-classiang-native-stream-state-v4",
            "zhouyi-classiang-native-stream-state-v5",
        }:
            raise ValueError("unsupported native language stream-state payload")
        if not isinstance(model, NativeClassiangLanguageModel):
            raise TypeError("model must be NativeClassiangLanguageModel")
        if payload.get("model_type") != model.model_type or payload.get("model_config") != asdict(model.config):
            raise ValueError("stream-state model configuration mismatch")
        if payload.get("model_sha256") != native_language_model_sha256(model):
            raise ValueError("stream-state model weights fingerprint mismatch")
        offset, batch_size = payload.get("position_offset"), payload.get("batch_size")
        states, logits = payload.get("recurrent_states"), payload.get("next_token_logits")
        parallel_logits = payload.get("next_parallel_logits")
        raw_utf8_states = payload.get("utf8_states") if payload.get("format") in {
            "zhouyi-classiang-native-stream-state-v3",
            "zhouyi-classiang-native-stream-state-v4",
            "zhouyi-classiang-native-stream-state-v5",
        } else None
        state_format = payload.get("format")
        eos_finished = payload.get("eos_finished", False) if state_format in {
            "zhouyi-classiang-native-stream-state-v4",
            "zhouyi-classiang-native-stream-state-v5",
        } else False
        if not isinstance(eos_finished, bool):
            raise ValueError("stream-state eos_finished must be a boolean")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("stream-state position_offset must be a non-negative integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("stream-state batch_size must be a positive integer")
        raw_eos_rows = payload.get("eos_finished_rows") if state_format == "zhouyi-classiang-native-stream-state-v5" else None
        if raw_eos_rows is None:
            restored_eos_rows = tuple(eos_finished for _ in range(batch_size))
        else:
            if (
                not isinstance(raw_eos_rows, list)
                or len(raw_eos_rows) != batch_size
                or any(type(value) is not bool for value in raw_eos_rows)
            ):
                raise ValueError("stream-state EOS completion rows are malformed")
            restored_eos_rows = tuple(raw_eos_rows)
            if eos_finished != all(restored_eos_rows):
                raise ValueError("stream-state global EOS flag does not match row-wise completion")
        if not isinstance(states, list) or not states or not all(torch.is_tensor(value) for value in states):
            raise ValueError("stream-state recurrent_states must be a non-empty tensor list")
        if not torch.is_tensor(logits):
            raise ValueError("stream-state next_token_logits must be a tensor")
        if parallel_logits is not None and not torch.is_tensor(parallel_logits):
            raise ValueError("stream-state next_parallel_logits must be a tensor when present")
        if raw_utf8_states is not None:
            if not isinstance(raw_utf8_states, list) or len(raw_utf8_states) != batch_size:
                raise ValueError("stream-state UTF-8 DFA state must be a batch-sized list")
            parsed_utf8_states = []
            for item in raw_utf8_states:
                if item is None:
                    parsed_utf8_states.append(None)
                elif isinstance(item, list) and len(item) == 3 and all(
                    isinstance(value, int) and not isinstance(value, bool) for value in item
                ):
                    parsed_utf8_states.append(tuple(item))
                else:
                    raise ValueError("stream-state UTF-8 DFA row is malformed")
            restored_utf8_states = tuple(parsed_utf8_states)
        else:
            restored_utf8_states = None
        restored_states = tuple(value.to(map_location) for value in states)
        restored_logits = logits.to(map_location)
        restored_parallel = None if parallel_logits is None else parallel_logits.to(map_location)
        result = cls(
            recurrent_states=restored_states,
            position_offset=offset,
            batch_size=batch_size,
            next_token_logits=restored_logits,
            next_parallel_logits=restored_parallel,
            utf8_states=restored_utf8_states,
            eos_finished=eos_finished,
            model_sha256=payload["model_sha256"],
            model_identity=id(model),
            model_parameter_versions=native_language_model_parameter_versions(model),
            eos_finished_rows=restored_eos_rows,
        )
        result.validate_for(model)
        return result



class ClassiangSlotWorkspace(nn.Module):
    """Per-position role-like latent slots with bounded pairwise interaction."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        width, count = config.d_model, config.num_classiang_slots
        self.slots = nn.Parameter(torch.randn(count, width) * (width ** -0.5))
        self.context = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.relation_out = nn.Linear(width, width)
        self.hyperedge_projection = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.scale = width ** -0.5

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        # states: [batch, time, width]; all sequence conditioning is causal.
        slots = self.slots.view(1, 1, *self.slots.shape)
        slots = slots + self.context(states).unsqueeze(-2)
        q, k, v = self.query(slots), self.key(slots), self.value(slots)
        relation = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        related = slots + self.relation_out(torch.matmul(relation, v))
        assignment = torch.softmax(
            torch.sum(self.query(states).unsqueeze(-2) * related, dim=-1) * self.scale,
            dim=-1,
        )
        context = torch.sum(assignment.unsqueeze(-1) * related, dim=-2)
        # Factorized all-subset interaction: product(1 + slot / S) expands
        # every non-empty slot subset without materializing a dense hyperedge tensor.
        hyperedge_input = torch.tanh(related) / related.shape[-2]
        hyperedge = torch.prod(1.0 + hyperedge_input, dim=-2) - 1.0
        context = context + self.hyperedge_projection(hyperedge)
        return self.norm(states + self.readout(context)), relation


class NativeLanguageBlock(nn.Module):
    """Causal GRU state transition mixed with a Classiang relational workspace."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        self.recurrent = nn.GRU(config.d_model, config.d_model, batch_first=True)
        self.workspace = ClassiangSlotWorkspace(config)
        self.mix = nn.Linear(2 * config.d_model, config.d_model)
        self.norm = nn.LayerNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: Tensor, recurrent_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        recurrent, next_state = self.recurrent(x, recurrent_state)
        relational, relation = self.workspace(recurrent)
        gate = torch.sigmoid(self.mix(torch.cat((recurrent, relational), dim=-1)))
        mixed = gate * relational + (1.0 - gate) * recurrent
        return self.norm(x + self.dropout(mixed)), relation, next_state


class NativeClassiangLanguageModel(nn.Module):
    """From-scratch causal byte LM with recurrent and structural latent paths."""

    model_type = "zhouyi-classiang-native-language-v1"
    architecture = "utf8-byte-embedding+causal-gru+shared-classiang-slot-hyperedge-workspace+multi-offset-parallel-span-head+structure-head"

    def __init__(self, config: NativeLanguageConfig = NativeLanguageConfig()) -> None:
        super().__init__()
        self.config = config
        if config.tokenizer_sha256 is not None:
            self.architecture = (
                "utf8-byte-embedding+train-only-char-token+byte-fallback+"
                "causal-gru+shared-classiang-slot-hyperedge-workspace+"
                "multi-offset-parallel-span-head+structure-head"
            )
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.blocks = nn.ModuleList([NativeLanguageBlock(config) for _ in range(config.n_layers)])
        self.final_norm = nn.LayerNorm(config.d_model)
        self.structure_projection = nn.Linear(config.d_model, config.d_model, bias=False)
        self.shared_structure_classifier = nn.Linear(config.d_model, 3)
        # Distinct offsets are proposed from the same causal latent state.
        self.parallel_token_heads = nn.ModuleList([
            nn.Linear(config.d_model, config.vocab_size)
            for _ in range(config.parallel_prediction_horizon)
        ])

    def _forward_with_state(
        self, input_ids: Tensor, *, state: NativeLanguageStreamState | None,
        position_offset: int, include_parallel_logits: bool = True,
    ) -> tuple[dict[str, Tensor], tuple[Tensor, ...]]:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor with shape [batch, time]")
        batch, time = input_ids.shape
        if time < 1 or time > self.config.max_seq_len:
            raise ValueError("sequence length is outside the configured range")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("input token is outside the configured vocabulary")
        pad_mask = input_ids.eq(PAD_ID)
        if torch.any(pad_mask.cumsum(dim=1).gt(0) & input_ids.ne(PAD_ID)):
            raise ValueError("PAD tokens must be right-padded")
        valid_mask = input_ids.ne(PAD_ID)
        if torch.any(valid_mask.sum(dim=1).eq(0)):
            raise ValueError("each sequence must contain at least one non-padding token")
        if state is not None:
            if not isinstance(state, NativeLanguageStreamState):
                raise TypeError("state must be NativeLanguageStreamState")
            if state.batch_size != batch or len(state.recurrent_states) != len(self.blocks):
                raise ValueError("stream-state batch size or recurrent layer count mismatch")
            for recurrent_state in state.recurrent_states:
                if recurrent_state.shape != (1, batch, self.config.d_model):
                    raise ValueError("stream-state recurrent tensor has an incompatible shape")
                if recurrent_state.device != input_ids.device:
                    raise ValueError("stream-state and input must be on the same device")
        positions = (torch.arange(time, device=input_ids.device) + position_offset) % self.config.max_seq_len
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions.unsqueeze(0))
        relations = []
        next_states = []
        for index, block in enumerate(self.blocks):
            initial = None if state is None else state.recurrent_states[index]
            hidden, relation, next_state = block(hidden, initial)
            relations.append(relation)
            next_states.append(next_state)
        hidden = self.final_norm(hidden)
        pool_mask = valid_mask.unsqueeze(-1).to(hidden.dtype)
        pooled_text = (hidden * pool_mask).sum(dim=1) / pool_mask.sum(dim=1).clamp_min(1.0)
        logits = F.linear(hidden, self.token_embedding.weight)
        output = {
            "logits": logits,
            "hidden_states": hidden,
            "pooled_text": pooled_text,
            "relation_logits": torch.stack(relations, dim=0),
        }
        if include_parallel_logits:
            output["parallel_logits"] = torch.stack(
                [head(hidden) for head in self.parallel_token_heads], dim=2,
            )
        return output, tuple(next_states)

    def forward(self, input_ids: Tensor) -> dict[str, Tensor]:
        output, _ = self._forward_with_state(input_ids, state=None, position_offset=0)
        return output

    def _parallel_proposals_from_hidden(self, hidden: Tensor) -> Tensor:
        """Project only the final committed state into future-offset proposals."""
        return torch.stack([head(hidden) for head in self.parallel_token_heads], dim=1)

    def forward_stream(
        self, input_ids: Tensor, state: NativeLanguageStreamState | None = None, *,
        include_parallel_logits: bool = False,
    ) -> tuple[dict[str, Tensor], NativeLanguageStreamState]:
        """Consume the next contiguous chunk without replaying prior tokens.

        Chunks are bounded by max_seq_len. Recurrent state and a monotonic token
        offset persist across chunks; the learned position table is indexed
        modulo its configured period while recurrent state carries history.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("stream input must have shape [batch, non-empty time]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("stream chunk exceeds max_seq_len")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("stream input must not contain padding")
        if state is not None:
            if not isinstance(state, NativeLanguageStreamState):
                raise TypeError("state must be NativeLanguageStreamState")
            state.validate_for(self)
            if state.eos_finished:
                raise ValueError("cannot append stream input after EOS completion")
            if state.next_token_logits.device != input_ids.device:
                raise ValueError("stream-state and input must be on the same device")
            if state.next_token_logits.shape != (input_ids.shape[0], self.config.vocab_size):
                raise ValueError("stream-state next-token logits have an incompatible shape")
            offset = state.position_offset
        else:
            offset = 0
        output, recurrent_states = self._forward_with_state(
            input_ids, state=state, position_offset=offset,
            include_parallel_logits=include_parallel_logits,
        )
        utf8_states = None if state is None else state.utf8_states
        if utf8_states is not None:
            utf8_states = _advance_utf8_states(utf8_states, input_ids)
        model_parameter_versions = (
            native_language_model_parameter_versions(self)
            if state is None else state.model_parameter_versions
        )
        next_state = NativeLanguageStreamState(
            recurrent_states=recurrent_states,
            position_offset=offset + input_ids.shape[1],
            batch_size=input_ids.shape[0],
            next_token_logits=output["logits"][:, -1, :],
            next_parallel_logits=self._parallel_proposals_from_hidden(output["hidden_states"][:, -1, :]),
            utf8_states=utf8_states,
            eos_finished=False if state is None else state.eos_finished,
            model_sha256=(
                native_language_model_sha256(self) if state is None else state.model_sha256
            ),
            model_identity=id(self),
            model_parameter_versions=model_parameter_versions,
            eos_finished_rows=None if state is None else state.eos_finished_rows,
        )
        return output, next_state

    @torch.no_grad()
    def prefill_stream(
        self, input_ids: Tensor, *, state: NativeLanguageStreamState | None = None,
    ) -> NativeLanguageStreamState:
        """Consume an arbitrarily long prompt one token at a time.

        Only fixed-size recurrent tensors and the latest next-token logits are
        retained. Historical tokens, hidden-state sequences, and KV caches are
        never accumulated. Position embeddings wrap modulo max_seq_len.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("prefill input must have shape [batch, non-empty time]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("prefill input must use an integer token dtype")
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.config.vocab_size):
            raise ValueError("prefill token is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("prefill input must not contain padding")
        if state is not None:
            state.validate_for(self)
            if any(_effective_eos_finished_rows(state, state.batch_size)):
                raise ValueError("cannot append prefill input after any batch row reached EOS")
            if state.batch_size != input_ids.shape[0]:
                raise ValueError("stream-state batch size mismatch")
            if state.next_token_logits.device != input_ids.device:
                raise ValueError("stream-state and input must be on the same device")
        model_sha256 = native_language_model_sha256(self) if state is None else state.model_sha256
        model_parameter_versions = (
            native_language_model_parameter_versions(self)
            if state is None else state.model_parameter_versions
        )
        was_training = self.training
        self.eval()
        try:
            next_state = state
            offset = 0 if state is None else state.position_offset
            utf8_states = None if state is None else state.utf8_states
            output = None
            # Process bounded chunks rather than invoking the model once per
            # token. Recurrent state remains fixed-size; only the final chunk's
            # hidden states are retained long enough to produce next proposals.
            for start in range(0, input_ids.shape[1], self.config.max_seq_len):
                chunk = input_ids[:, start:start + self.config.max_seq_len]
                output, recurrent_states = self._forward_with_state(
                    chunk, state=next_state, position_offset=offset,
                    include_parallel_logits=False,
                )
                offset += chunk.shape[1]
                if utf8_states is not None:
                    utf8_states = _advance_utf8_states(utf8_states, chunk)
                next_state = NativeLanguageStreamState(
                    recurrent_states=recurrent_states,
                    position_offset=offset,
                    batch_size=input_ids.shape[0],
                    next_token_logits=output["logits"][:, -1, :],
                    next_parallel_logits=None,
                    utf8_states=utf8_states,
                    model_sha256=model_sha256,
                    model_identity=id(self),
                    model_parameter_versions=model_parameter_versions,
                    eos_finished_rows=None if state is None else state.eos_finished_rows,
                )
            if next_state is None or output is None:
                raise RuntimeError("non-empty prefill did not produce a stream state")
            return NativeLanguageStreamState(
                recurrent_states=next_state.recurrent_states,
                position_offset=next_state.position_offset,
                batch_size=next_state.batch_size,
                next_token_logits=next_state.next_token_logits,
                next_parallel_logits=self._parallel_proposals_from_hidden(output["hidden_states"][:, -1, :]),
                utf8_states=next_state.utf8_states,
                eos_finished=False if state is None else state.eos_finished,
                model_sha256=model_sha256,
                model_identity=id(self),
                model_parameter_versions=model_parameter_versions,
                eos_finished_rows=None if state is None else state.eos_finished_rows,
            )
        finally:
            self.train(was_training)

    @torch.no_grad()
    def prefill_token_stream(
        self, chunks: Iterable[Tensor], *,
        state: NativeLanguageStreamState | None = None,
    ) -> NativeLanguageStreamState:
        """Consume a lazy iterable of bounded token chunks with constant retained state.

        The producer may read from a file, tokenizer, socket, or other incremental
        source. Each chunk is discarded after consumption; chunks are never
        concatenated and previously consumed token IDs are never retained.
        """
        if state is not None:
            if not isinstance(state, NativeLanguageStreamState):
                raise TypeError("state must be NativeLanguageStreamState")
            state.validate_for(self)
        current = state
        consumed = False
        for chunk in chunks:
            if not torch.is_tensor(chunk):
                raise TypeError("each token-stream chunk must be a Tensor")
            if chunk.ndim != 2:
                raise ValueError("token-stream chunks must have shape [batch, time]")
            if chunk.shape[1] == 0:
                continue
            if chunk.shape[1] > self.config.max_seq_len:
                raise ValueError("token-stream chunk exceeds max_seq_len")
            if current is not None and chunk.shape[0] != current.batch_size:
                raise ValueError("token-stream batch size changed between chunks")
            current = self.prefill_stream(chunk, state=current)
            consumed = True
        if current is None:
            raise ValueError("token stream produced no tokens and no initial state was supplied")
        if not consumed and state is not None:
            return state
        return current

    def _activate_utf8_for_fresh_prompt(
        self, state: NativeLanguageStreamState, input_ids: Tensor, *, fresh_prompt: bool,
    ) -> NativeLanguageStreamState:
        """Enable UTF-8 constraints only when the complete fresh prompt is valid UTF-8."""
        if not fresh_prompt or state.utf8_states is not None or input_ids.shape[1] == 0:
            return state
        utf8_states = _utf8_states_from_prompt(
            input_ids, chunk_size=self.config.max_seq_len,
        )
        return NativeLanguageStreamState(
            recurrent_states=state.recurrent_states,
            position_offset=state.position_offset,
            batch_size=state.batch_size,
            next_token_logits=state.next_token_logits,
            next_parallel_logits=state.next_parallel_logits,
            utf8_states=utf8_states,
            eos_finished=state.eos_finished,
            model_sha256=state.model_sha256,
            model_identity=state.model_identity,
            model_parameter_versions=state.model_parameter_versions,
            eos_finished_rows=state.eos_finished_rows,
        )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate_stream(
        self, input_ids: Tensor, *, state: NativeLanguageStreamState | None = None,
        max_new_tokens: int = 64, temperature: float = 1.0,
        do_sample: bool = False,
        eos_token_id: int = EOS_ID,
    ) -> tuple[Tensor, NativeLanguageStreamState]:
        """Generate from one persistent batch stream with independent row EOS state."""
        if input_ids.ndim != 2:
            raise ValueError("generation input must have shape [batch, time]")
        if (
            isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int)
            or max_new_tokens < 0
            or isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer and temperature positive")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("eos_token_id is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("generation input must not contain padding")
        if state is None and input_ids.shape[1] == 0:
            raise ValueError("an empty generation input requires an existing stream state")
        if state is not None:
            state.validate_for(self)
            if state.batch_size != input_ids.shape[0]:
                raise ValueError("stream-state batch size mismatch")
            if state.eos_finished:
                if input_ids.shape[1] > 0:
                    raise ValueError("cannot append input to an EOS-finished stream")
                return input_ids.new_empty((input_ids.shape[0], 0)), state
        fresh_prompt = state is None
        was_training = self.training
        self.eval()
        try:
            next_state = state
            if input_ids.shape[1] > 0:
                next_state = self.prefill_stream(input_ids, state=state)
            if next_state is None:
                raise ValueError("generation requires a prompt or a resumable stream state")
            next_state = self._activate_utf8_for_fresh_prompt(
                next_state, input_ids, fresh_prompt=fresh_prompt,
            )
            if next_state.utf8_states is not None and eos_token_id != EOS_ID:
                raise ValueError("UTF-8 constrained generation requires the canonical EOS_ID")
            finished_rows = _effective_eos_finished_rows(next_state, next_state.batch_size)
            logits = next_state.next_token_logits
            generated = []
            for step_index in range(max_new_tokens):
                token = _select_generation_tokens(
                    logits, temperature=temperature, do_sample=do_sample,
                    utf8_states=next_state.utf8_states,
                    remaining_steps_after=max_new_tokens - step_index - 1,
                ).unsqueeze(-1)
                token = _force_eos_for_finished_rows(token, finished_rows, eos_token_id)
                generated.append(token)
                _, next_state = self.forward_stream(token, next_state)
                finished_rows = _update_eos_finished_rows(finished_rows, token, eos_token_id)
                next_state = replace(
                    next_state,
                    eos_finished=all(finished_rows),
                    eos_finished_rows=finished_rows,
                )
                logits = next_state.next_token_logits
                if next_state.eos_finished:
                    break
            if generated:
                return torch.cat(generated, dim=1), next_state
            return input_ids.new_empty((input_ids.shape[0], 0)), next_state
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_parallel_stream(
        self, input_ids: Tensor, *, state: NativeLanguageStreamState | None = None,
        max_new_tokens: int = 64, temperature: float = 1.0,
        do_sample: bool = False,
        block_size: int | None = None, eos_token_id: int = EOS_ID,
    ) -> tuple[Tensor, NativeLanguageStreamState]:
        """Propose parallel blocks with independent, resumable EOS state per batch row.

        Tokens after a row's first EOS are represented as EOS padding in the
        rectangular output, while unfinished rows continue to generate.
        """
        if input_ids.ndim != 2:
            raise ValueError("generation input must have shape [batch, time]")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        horizon = self.config.parallel_prediction_horizon
        block_size = horizon if block_size is None else block_size
        if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= horizon:
            raise ValueError("block_size must be between 1 and parallel_prediction_horizon")
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("eos_token_id is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("generation input must not contain padding")
        if state is None and input_ids.shape[1] == 0:
            raise ValueError("an empty generation input requires an existing stream state")
        if state is not None:
            state.validate_for(self)
            if state.batch_size != input_ids.shape[0]:
                raise ValueError("stream-state batch size mismatch")
            if state.next_token_logits.device != input_ids.device:
                raise ValueError("stream-state and input must be on the same device")
            if state.eos_finished:
                if input_ids.shape[1] > 0:
                    raise ValueError("cannot append input to an EOS-finished stream")
                return input_ids.new_empty((input_ids.shape[0], 0)), state
        fresh_prompt = state is None
        was_training = self.training
        self.eval()
        try:
            current = state
            if input_ids.shape[1]:
                current = self.prefill_stream(input_ids, state=current)
            if current is None:
                raise ValueError("generation requires a prompt or resumable state")
            current = self._activate_utf8_for_fresh_prompt(
                current, input_ids, fresh_prompt=fresh_prompt,
            )
            if current.utf8_states is not None and eos_token_id != EOS_ID:
                raise ValueError("UTF-8 constrained generation requires the canonical EOS_ID")
            if current.next_parallel_logits is None:
                raise ValueError("stream state lacks parallel proposals; prefill with this model version first")
            finished_rows = _effective_eos_finished_rows(current, current.batch_size)
            blocks = []
            remaining = max_new_tokens
            while remaining > 0:
                width = min(block_size, remaining)
                proposal_logits = current.next_parallel_logits[:, :width, :]
                proposal_states = current.utf8_states
                proposal_finished_rows = finished_rows
                if proposal_states is None and not do_sample:
                    proposed = torch.argmax(proposal_logits, dim=-1)
                else:
                    proposed_rows = []
                    for offset in range(width):
                        token = _select_generation_tokens(
                            proposal_logits[:, offset, :],
                            temperature=temperature,
                            do_sample=do_sample,
                            utf8_states=proposal_states,
                            remaining_steps_after=remaining - offset - 1,
                        )
                        token = _force_eos_for_finished_rows(
                            token.unsqueeze(-1), proposal_finished_rows, eos_token_id,
                        ).squeeze(-1)
                        proposed_rows.append(token)
                        proposal_finished_rows = _update_eos_finished_rows(
                            proposal_finished_rows, token.unsqueeze(-1), eos_token_id,
                        )
                        if proposal_states is not None:
                            proposal_states = _advance_utf8_states(
                                proposal_states, token.unsqueeze(1),
                            )
                    proposed = torch.stack(proposed_rows, dim=1)
                proposed = _force_eos_for_finished_rows(proposed, finished_rows, eos_token_id)
                block = _truncate_rows_after_eos(proposed, eos_token_id)
                _, current = self.forward_stream(block, current)
                finished_rows = _update_eos_finished_rows(finished_rows, block, eos_token_id)
                current = replace(
                    current,
                    eos_finished=all(finished_rows),
                    eos_finished_rows=finished_rows,
                )
                blocks.append(block)
                remaining -= width
                if current.eos_finished:
                    break
            generated = torch.cat(blocks, dim=1) if blocks else input_ids.new_empty((input_ids.shape[0], 0))
            return generated, current
        finally:
            self.train(was_training)

    def iter_generate_parallel_stream(
        self, input_ids: Tensor, *, state: NativeLanguageStreamState | None = None,
        max_new_tokens: int = 64, temperature: float = 1.0,
        do_sample: bool = False,
        block_size: int | None = None, eos_token_id: int = EOS_ID,
    ) -> Iterator[tuple[Tensor, NativeLanguageStreamState]]:
        """Yield committed blocks with row-wise EOS state and caller-mode isolation."""
        if input_ids.ndim != 2:
            raise ValueError("generation input must have shape [batch, time]")
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("eos_token_id is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("generation input must not contain padding")
        if state is not None:
            state.validate_for(self)
            if state.batch_size != input_ids.shape[0] or state.next_token_logits.device != input_ids.device:
                raise ValueError("stream-state batch size or device mismatch")
            if state.eos_finished:
                if input_ids.shape[1] > 0:
                    raise ValueError("cannot append input to an EOS-finished stream")
                return
        elif input_ids.shape[1] == 0:
            raise ValueError("an empty generation input requires an existing stream state")
        horizon = self.config.parallel_prediction_horizon
        block_size = horizon if block_size is None else block_size
        if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= horizon:
            raise ValueError("block_size must be between 1 and parallel_prediction_horizon")
        fresh_prompt = state is None
        current = state
        if input_ids.shape[1]:
            current = self.prefill_stream(input_ids, state=current)
        if current is None or current.next_parallel_logits is None:
            raise ValueError("parallel generation requires a prompt or state with parallel proposals")
        current = self._activate_utf8_for_fresh_prompt(
            current, input_ids, fresh_prompt=fresh_prompt,
        )
        if current.utf8_states is not None and eos_token_id != EOS_ID:
            raise ValueError("UTF-8 constrained generation requires the canonical EOS_ID")

        finished_rows = _effective_eos_finished_rows(current, current.batch_size)
        remaining = max_new_tokens
        while remaining > 0:
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad():
                    width = min(block_size, remaining)
                    proposal_logits = current.next_parallel_logits[:, :width, :]
                    proposal_states = current.utf8_states
                    proposal_finished_rows = finished_rows
                    if proposal_states is None and not do_sample:
                        proposed = torch.argmax(proposal_logits, dim=-1)
                    else:
                        proposed_rows = []
                        for offset in range(width):
                            token = _select_generation_tokens(
                                proposal_logits[:, offset, :],
                                temperature=temperature,
                                do_sample=do_sample,
                                utf8_states=proposal_states,
                                remaining_steps_after=remaining - offset - 1,
                            )
                            token = _force_eos_for_finished_rows(
                                token.unsqueeze(-1), proposal_finished_rows, eos_token_id,
                            ).squeeze(-1)
                            proposed_rows.append(token)
                            proposal_finished_rows = _update_eos_finished_rows(
                                proposal_finished_rows, token.unsqueeze(-1), eos_token_id,
                            )
                            if proposal_states is not None:
                                proposal_states = _advance_utf8_states(
                                    proposal_states, token.unsqueeze(1),
                                )
                        proposed = torch.stack(proposed_rows, dim=1)
                    proposed = _force_eos_for_finished_rows(proposed, finished_rows, eos_token_id)
                    block = _truncate_rows_after_eos(proposed, eos_token_id)
                    _, current = self.forward_stream(block, current)
                    finished_rows = _update_eos_finished_rows(finished_rows, block, eos_token_id)
                    current = replace(
                        current,
                        eos_finished=all(finished_rows),
                        eos_finished_rows=finished_rows,
                    )
            finally:
                self.train(was_training)
            yield block, current
            remaining -= width
            if current.eos_finished:
                break

    def iter_generate_stream(
        self, input_ids: Tensor, *,
        state: NativeLanguageStreamState | None = None,
        max_new_tokens: int = 64, temperature: float = 1.0,
        do_sample: bool = False,
        eos_token_id: int = EOS_ID,
    ) -> Iterator[tuple[Tensor, NativeLanguageStreamState]]:
        """Yield one token with independently resumable EOS state for each row."""
        if input_ids.ndim != 2:
            raise ValueError("generation input must have shape [batch, time]")
        if (
            isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
            or isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or temperature <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer and temperature positive")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        if isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int) or not 0 <= eos_token_id < self.config.vocab_size:
            raise ValueError("eos_token_id is outside the configured vocabulary")
        if torch.any(input_ids == PAD_ID):
            raise ValueError("generation input must not contain padding")
        if state is None and input_ids.shape[1] == 0:
            raise ValueError("an empty generation input requires an existing stream state")
        if state is not None:
            state.validate_for(self)
            if state.batch_size != input_ids.shape[0]:
                raise ValueError("stream-state batch size mismatch")
            if state.next_token_logits.device != input_ids.device:
                raise ValueError("stream-state and input must be on the same device")
            if state.eos_finished:
                if input_ids.shape[1] > 0:
                    raise ValueError("cannot append input to an EOS-finished stream")
                return

        fresh_prompt = state is None
        next_state = state
        if input_ids.shape[1] > 0:
            next_state = self.prefill_stream(input_ids, state=state)
        if next_state is None:
            raise ValueError("generation requires a prompt or a resumable stream state")
        next_state = self._activate_utf8_for_fresh_prompt(
            next_state, input_ids, fresh_prompt=fresh_prompt,
        )
        if next_state.utf8_states is not None and eos_token_id != EOS_ID:
            raise ValueError("UTF-8 constrained generation requires the canonical EOS_ID")

        finished_rows = _effective_eos_finished_rows(next_state, next_state.batch_size)
        logits = next_state.next_token_logits
        for step_index in range(max_new_tokens):
            was_training = self.training
            self.eval()
            try:
                with torch.no_grad():
                    token = _select_generation_tokens(
                        logits, temperature=temperature, do_sample=do_sample,
                        utf8_states=next_state.utf8_states,
                        remaining_steps_after=max_new_tokens - step_index - 1,
                    ).unsqueeze(-1)
                    token = _force_eos_for_finished_rows(token, finished_rows, eos_token_id)
                    _, next_state = self.forward_stream(token, next_state)
                    finished_rows = _update_eos_finished_rows(finished_rows, token, eos_token_id)
                    next_state = replace(
                        next_state,
                        eos_finished=all(finished_rows),
                        eos_finished_rows=finished_rows,
                    )
                    logits = next_state.next_token_logits
            finally:
                self.train(was_training)
            yield token, next_state
            if next_state.eos_finished:
                break

    @torch.no_grad()
    def generate(
        self, input_ids: Tensor, *, max_new_tokens: int = 64,
        temperature: float = 1.0, do_sample: bool = False, eos_token_id: int = EOS_ID,
    ) -> Tensor:
        generated, _state = self.generate_stream(
            input_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, do_sample=do_sample, eos_token_id=eos_token_id,
        )
        return torch.cat((input_ids, generated), dim=1)

    def encode_structure_vectors(self, structure_vectors: Tensor) -> dict[str, Tensor]:
        """Route symbolic structure vectors through the same Classiang workspaces as text."""
        if structure_vectors.ndim != 2 or structure_vectors.shape[1] != self.config.d_model:
            raise ValueError("structure_vectors must have shape [batch, d_model]")
        if structure_vectors.shape[0] < 1:
            raise ValueError("structure_vectors must not be empty")
        hidden = structure_vectors.unsqueeze(1)
        relations = []
        for block in self.blocks:
            hidden, relation = block.workspace(hidden)
            relations.append(relation)
        shared = self.final_norm(hidden.squeeze(1))
        return {
            "shared_vectors": shared,
            "logits": self.shared_structure_classifier(shared),
            "relation_logits": torch.stack(relations, dim=0),
        }

    def structure_alignment_loss(
        self, pooled_text: Tensor, structure_vectors: Tensor, *, temperature: float = 0.07
    ) -> Tensor:
        if pooled_text.ndim != 2 or structure_vectors.shape != pooled_text.shape:
            raise ValueError("text and structure vectors must have matching [batch, width] shapes")
        if pooled_text.shape[0] < 2:
            raise ValueError("contrastive alignment requires at least two paired examples")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        text = F.normalize(self.structure_projection(pooled_text), dim=-1)
        structure = F.normalize(structure_vectors, dim=-1)
        scores = text @ structure.transpose(0, 1) / temperature
        targets = torch.arange(scores.shape[0], device=scores.device)
        return (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets)) / 2


def native_language_model_sha256(model: NativeClassiangLanguageModel) -> str:
    """Fingerprint every parameter and buffer to bind stream state to exact weights."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii"))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def native_language_model_parameter_versions(
    model: NativeClassiangLanguageModel,
) -> tuple[tuple[str, int], ...]:
    """Return cheap in-process mutation versions for parameters and persistent buffers.

    This is an in-memory continuation guard, not a serialized cryptographic
    identity. Serialized states remain bound by the full SHA-256 fingerprint.
    Standard in-place optimizer updates increment each tensor's PyTorch version.
    """
    return tuple(
        (name, int(value._version))
        for name, value in sorted(model.state_dict().items())
    )


def parallel_span_boundary_mask(
    input_ids: Tensor, horizon: int, *, eos_token_id: int = EOS_ID,
) -> Tensor:
    """Return [batch,time,horizon] validity for within-document future spans.

    EOS is a valid target when it closes the current document. A proposal is
    masked when its source token is EOS or an EOS occurs strictly between the
    source and target. Thus no future-offset head learns across document joins.
    """
    if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be an integer tensor with shape [batch,time]")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(eos_token_id, bool) or not isinstance(eos_token_id, int)
        or eos_token_id <= PAD_ID or eos_token_id >= VOCAB_SIZE
    ):
        raise ValueError("eos_token_id must be a non-PAD token in the model vocabulary")

    batch, time = input_ids.shape
    valid = torch.zeros(
        (batch, time, horizon), dtype=torch.bool, device=input_ids.device,
    )
    for offset in range(1, horizon + 1):
        usable = time - offset
        if usable <= 0:
            continue
        row_valid = input_ids[:, :usable].ne(eos_token_id)
        for distance in range(1, offset):
            row_valid &= input_ids[:, distance:distance + usable].ne(eos_token_id)
        valid[:, :usable, offset - 1] = row_valid
    return valid


def parallel_span_loss(
    parallel_logits: Tensor, input_ids: Tensor, *, ignore_index: int = PAD_ID,
    target_mask: Tensor | None = None,
) -> Tensor:
    """Train future-offset proposals, optionally excluding cross-document targets."""
    if parallel_logits.ndim != 4 or input_ids.ndim != 2:
        raise ValueError("expected parallel_logits [batch,time,horizon,vocab] and input_ids [batch,time]")
    if parallel_logits.shape[:2] != input_ids.shape:
        raise ValueError("parallel logits and input token dimensions must match")
    horizon = parallel_logits.shape[2]
    if horizon < 1 or parallel_logits.shape[3] < 1:
        raise ValueError("parallel prediction horizon and vocabulary must be non-empty")
    if parallel_logits.device != input_ids.device:
        raise ValueError("parallel logits and input tokens must be on the same device")
    if target_mask is not None and (
        not torch.is_tensor(target_mask)
        or target_mask.dtype != torch.bool
        or tuple(target_mask.shape) != (input_ids.shape[0], input_ids.shape[1], horizon)
        or target_mask.device != input_ids.device
    ):
        raise ValueError("target_mask must be a boolean [batch,time,horizon] tensor on the input device")

    total_loss = parallel_logits.new_zeros(())
    total_targets = 0
    time = input_ids.shape[1]
    for offset in range(1, horizon + 1):
        usable = time - offset
        if usable <= 0:
            continue
        targets = input_ids[:, offset:]
        valid_targets = targets.ne(ignore_index)
        if target_mask is not None:
            valid_targets &= target_mask[:, :usable, offset - 1]
        count = int(valid_targets.sum().item())
        if not count:
            continue
        masked_targets = targets.masked_fill(~valid_targets, ignore_index)
        logits = parallel_logits[:, :usable, offset - 1, :]
        total_loss = total_loss + F.cross_entropy(
            logits.contiguous().view(-1, logits.shape[-1]),
            masked_targets.contiguous().view(-1), ignore_index=ignore_index, reduction="sum",
        )
        total_targets += count
    if total_targets == 0:
        return parallel_logits.sum() * 0.0
    return total_loss / total_targets


def causal_language_loss(logits: Tensor, input_ids: Tensor, *, ignore_index: int = PAD_ID) -> Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("expected logits [batch,time,vocab] and input_ids [batch,time]")
    if input_ids.shape[1] < 2:
        raise ValueError("causal language loss requires at least two tokens")
    return F.cross_entropy(
        logits[:, :-1, :].contiguous().view(-1, logits.shape[-1]),
        input_ids[:, 1:].contiguous().view(-1),
        ignore_index=ignore_index,
    )


def save_native_language_stream_state(
    model: NativeClassiangLanguageModel, state: NativeLanguageStreamState, path: str | Path,
) -> None:
    """Atomically persist an exact-model-bound inference state."""
    if not isinstance(state, NativeLanguageStreamState):
        raise TypeError("state must be NativeLanguageStreamState")
    payload = state.to_payload(model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(target)


def load_native_language_stream_state(
    model: NativeClassiangLanguageModel, path: str | Path, *,
    map_location: str | torch.device = "cpu",
) -> NativeLanguageStreamState:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    return NativeLanguageStreamState.from_payload(payload, model=model, map_location=map_location)


def save_native_language_checkpoint(model: NativeClassiangLanguageModel, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save({
        "model_type": model.model_type,
        "architecture": model.architecture,
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "parameter_count": model.parameter_count(),
        "checkpoint_migrations": list(getattr(model, "checkpoint_migrations", ())),
    }, temporary)
    temporary.replace(target)


def load_native_language_checkpoint(path: str | Path, *, map_location: str = "cpu") -> NativeClassiangLanguageModel:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("model_type") != NativeClassiangLanguageModel.model_type:
        raise ValueError("checkpoint model type mismatch")
    model = NativeClassiangLanguageModel(NativeLanguageConfig(**payload["config"]))
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    legacy_shared_parameters = {
        "shared_structure_classifier.weight", "shared_structure_classifier.bias",
        *(f"blocks.{index}.workspace.hyperedge_projection.weight" for index in range(len(model.blocks))),
        *(f"parallel_token_heads.{index}.{suffix}" for index in range(model.config.parallel_prediction_horizon) for suffix in ("weight", "bias")),
    }
    if unexpected or not set(missing).issubset(legacy_shared_parameters):
        raise ValueError("checkpoint parameters do not match the native language architecture")
    expected_count = model.parameter_count()
    legacy_parameter_count = sum(model.state_dict()[name].numel() for name in missing)
    legacy_count = expected_count - legacy_parameter_count
    if payload.get("parameter_count") not in {expected_count, legacy_count}:
        raise ValueError("checkpoint parameter-count mismatch")
    migrations = list(payload.get("checkpoint_migrations", ()))
    if missing:
        migrations.append("initialized_new_shared_core_parameters")
    model.checkpoint_migrations = tuple(dict.fromkeys(migrations))
    return model
