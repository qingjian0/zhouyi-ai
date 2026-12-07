"""Unicode-codepoint CPG-EI denoising and confidence-wavefront model.

Unlike byte-wavefront, each generated position represents a complete Unicode
scalar value. UTF-8 validity therefore follows from the token representation,
not from post-hoc byte repair. The vocabulary is fitted on train records only;
out-of-vocabulary codepoints map to a single explicit UNK token.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prototype.classiang_native_language import (
    BOS_ID, EOS_ID, PAD_ID, NativeLanguageConfig, ClassiangSlotWorkspace,
)
from prototype.classiang_masked_wavefront import (
    BidirectionalDenoisingUpdate, masked_suffix_denoising_loss,
)


UNICODE_UNK_ID = 3
UNICODE_CHAR_OFFSET = 4


@dataclass(frozen=True)
class UnicodeCharacterVocabulary:
    """Deterministic train-only codepoint vocabulary."""

    characters: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.characters:
            raise ValueError("Unicode character vocabulary must not be empty")
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("Unicode character vocabulary must contain unique codepoints")
        if any(not isinstance(char, str) or len(char) != 1 for char in self.characters):
            raise ValueError("vocabulary entries must each be one Unicode codepoint")
        if any(0xD800 <= ord(char) <= 0xDFFF for char in self.characters):
            raise ValueError("surrogate codepoints are not valid Unicode scalar values")

    @classmethod
    def fit(cls, texts: Sequence[str], *, max_chars: int = 2048) -> "UnicodeCharacterVocabulary":
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 1:
            raise ValueError("max_chars must be a positive integer")
        counts: Counter[str] = Counter()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("vocabulary training texts must be strings")
            counts.update(char for char in text if not 0xD800 <= ord(char) <= 0xDFFF)
        if not counts:
            raise ValueError("training texts contain no Unicode scalar values")
        selected = sorted(counts, key=lambda char: (-counts[char], ord(char)))[:max_chars]
        return cls(tuple(selected))

    @property
    def vocab_size(self) -> int:
        return UNICODE_CHAR_OFFSET + len(self.characters)

    @property
    def mask_token_id(self) -> int:
        return self.vocab_size

    @property
    def char_to_id(self) -> dict[str, int]:
        return {char: UNICODE_CHAR_OFFSET + index for index, char in enumerate(self.characters)}

    def encode(self, text: str, *, add_special_tokens: bool = True) -> tuple[list[int], int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        lookup = self.char_to_id
        ids = [lookup.get(char, UNICODE_UNK_ID) for char in text]
        unknown_count = sum(token == UNICODE_UNK_ID for token in ids)
        if add_special_tokens:
            ids = [BOS_ID, *ids, EOS_ID]
        return ids, unknown_count

    def decode(self, ids: Sequence[int], *, stop_at_eos: bool = True) -> tuple[str, int]:
        output: list[str] = []
        unknown_count = 0
        for value in ids:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("token IDs must be integers")
            if value in (PAD_ID, BOS_ID):
                continue
            if value == EOS_ID and stop_at_eos:
                break
            if value == UNICODE_UNK_ID:
                output.append("\ufffd")
                unknown_count += 1
            elif UNICODE_CHAR_OFFSET <= value < self.vocab_size:
                output.append(self.characters[value - UNICODE_CHAR_OFFSET])
            else:
                raise ValueError("token ID is outside the Unicode vocabulary")
        text = "".join(output)
        text.encode("utf-8", errors="strict")
        return text, unknown_count


class NativeUnicodeMaskedSuffixDenoiser(nn.Module):
    """Shared-depth bidirectional Classiang denoiser over Unicode codepoints."""

    model_type = "zhouyi-classiang-native-unicode-masked-suffix-v1"

    def __init__(
        self,
        vocabulary: UnicodeCharacterVocabulary,
        *,
        dimension: int = 32,
        slots: int = 8,
        max_seq_len: int = 128,
        max_depth: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(vocabulary, UnicodeCharacterVocabulary):
            raise TypeError("vocabulary must be UnicodeCharacterVocabulary")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        # ClassiangSlotWorkspace uses the native dimensional/slot schema; the
        # Unicode token embedding and output head have their own train-only size.
        self.config = NativeLanguageConfig(
            vocab_size=259,
            d_model=dimension,
            n_layers=1,
            num_classiang_slots=slots,
            max_seq_len=max_seq_len,
            dropout=dropout,
            parallel_prediction_horizon=1,
        )
        self.vocabulary = vocabulary
        self.vocab_size = vocabulary.vocab_size
        self.mask_token_id = vocabulary.mask_token_id
        self.max_depth = max_depth
        self.token_embedding = nn.Embedding(self.vocab_size + 1, dimension, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(max_seq_len, dimension)
        self.noise_level_embedding = nn.Linear(1, dimension, bias=False)
        self.shared_update = BidirectionalDenoisingUpdate(self.config)
        self.final_norm = nn.LayerNorm(dimension)
        self.output_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        input_ids: Tensor,
        *,
        mask_ratio: float | Tensor = 0.5,
        depths: Sequence[int] | None = None,
        return_latents: bool = False,
    ) -> dict[str, Any]:
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("input_ids must have [batch,time] shape")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use integer dtype")
        batch, time = input_ids.shape
        if batch < 1 or time < 1 or time > self.config.max_seq_len:
            raise ValueError("input shape is outside configured bounds")
        if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids > self.mask_token_id)):
            raise ValueError("token ID is outside Unicode vocabulary plus MASK")
        pad_seen = input_ids.eq(PAD_ID).cummax(dim=1).values
        if bool(torch.any(pad_seen & input_ids.ne(PAD_ID))):
            raise ValueError("PAD tokens must be right-padded")
        valid = input_ids.ne(PAD_ID)
        if bool(torch.any(valid.sum(dim=1).eq(0))):
            raise ValueError("each sequence must contain a non-padding token")

        if isinstance(mask_ratio, bool):
            raise ValueError("mask_ratio must be finite and in [0, 1]")
        if isinstance(mask_ratio, (int, float)):
            if not math.isfinite(mask_ratio) or not 0 <= mask_ratio <= 1:
                raise ValueError("mask_ratio must be finite and in [0, 1]")
            noise = torch.full(
                (batch, time, 1), float(mask_ratio),
                device=input_ids.device, dtype=self.token_embedding.weight.dtype,
            )
        elif torch.is_tensor(mask_ratio):
            if mask_ratio.ndim == 0:
                noise = mask_ratio.to(device=input_ids.device, dtype=self.token_embedding.weight.dtype).view(1, 1, 1).expand(batch, time, 1)
            elif tuple(mask_ratio.shape) == (batch,):
                noise = mask_ratio.to(device=input_ids.device, dtype=self.token_embedding.weight.dtype).view(batch, 1, 1).expand(batch, time, 1)
            elif tuple(mask_ratio.shape) == (batch, time):
                noise = mask_ratio.to(device=input_ids.device, dtype=self.token_embedding.weight.dtype).unsqueeze(-1)
            else:
                raise ValueError("mask_ratio tensor must be scalar, [batch], or [batch,time]")
            if not bool(torch.isfinite(noise).all()) or bool(torch.any(noise < 0)) or bool(torch.any(noise > 1)):
                raise ValueError("mask_ratio tensor values must be finite and in [0, 1]")
        else:
            raise TypeError("mask_ratio must be a number or tensor")

        if depths is None:
            requested = tuple(range(1, self.max_depth + 1))
        else:
            requested = tuple(depths)
            if not requested or any(
                isinstance(depth, bool) or not isinstance(depth, int)
                or not 1 <= depth <= self.max_depth for depth in requested
            ):
                raise ValueError("requested depths must be inside configured depth")
            if len(set(requested)) != len(requested) or tuple(sorted(requested)) != requested:
                raise ValueError("requested depths must be unique and increasing")

        positions = torch.arange(time, device=input_ids.device)
        token_input = self.token_embedding(input_ids)
        token_input = token_input + self.position_embedding(positions).unsqueeze(0)
        token_input = token_input + self.noise_level_embedding(noise)
        token_input = token_input * valid.unsqueeze(-1).to(token_input.dtype)

        latent = token_input
        logits_by_depth = []
        latents_by_depth = []
        relations_by_depth = []
        requested_set = set(requested)
        for depth in range(1, max(requested) + 1):
            latent, relation = self.shared_update(token_input, latent)
            if depth in requested_set:
                hidden = self.final_norm(latent)
                logits = F.linear(hidden, self.token_embedding.weight[:self.vocab_size], self.output_bias)
                logits_by_depth.append(logits)
                relations_by_depth.append(relation)
                if return_latents:
                    latents_by_depth.append(latent)
        result = {
            "depths": requested,
            "logits_by_depth": tuple(logits_by_depth),
            "relations_by_depth": tuple(relations_by_depth),
            "max_depth": self.max_depth,
        }
        if return_latents:
            result["latents_by_depth"] = tuple(latents_by_depth)
        return result


@torch.no_grad()
def generate_unicode_left_to_right_reference(
    model: NativeUnicodeMaskedSuffixDenoiser,
    prefix_ids: Tensor,
    *,
    max_new_tokens: int,
    depth: int,
    noise_level: float = 1.0,
) -> Tensor:
    """Greedy left-to-right reference using one masked final codepoint at a time.

    This deliberately removes future context and confidence-ranked commits.
    It provides a diagnostic baseline for separating denoiser collapse from
    wavefront-scheduler collapse; it is not intended as the fast sampler.
    """
    if not isinstance(model, NativeUnicodeMaskedSuffixDenoiser):
        raise TypeError("model must be NativeUnicodeMaskedSuffixDenoiser")
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1 or prefix_ids.shape[1] < 1:
        raise ValueError("reference generation requires a single non-empty prefix row")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= model.max_depth:
        raise ValueError("depth must be inside configured recurrent depth")
    if isinstance(noise_level, bool) or not isinstance(noise_level, (int, float)) or not math.isfinite(noise_level) or not 0.0 <= noise_level <= 1.0:
        raise ValueError("noise_level must be finite and in [0, 1]")
    if prefix_ids.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prefix plus generation exceeds max_seq_len")
    if bool(torch.any(prefix_ids < 0)) or bool(torch.any(prefix_ids >= model.vocab_size)):
        raise ValueError("prefix_ids must contain Unicode vocabulary IDs only")

    was_training = model.training
    model.eval()
    try:
        generated = prefix_ids.clone()
        for _ in range(max_new_tokens):
            mask_slot = torch.full(
                (1, 1), model.mask_token_id,
                dtype=generated.dtype, device=generated.device,
            )
            input_ids = torch.cat((generated, mask_slot), dim=1)
            noise_levels = torch.zeros(
                (1, input_ids.shape[1]),
                dtype=torch.float32,
                device=input_ids.device,
            )
            noise_levels[:, -1] = float(noise_level)
            output = model(input_ids, mask_ratio=noise_levels, depths=(depth,))
            logits = output["logits_by_depth"][0][:, -1, :].float()
            logits[:, PAD_ID] = -torch.inf
            logits[:, BOS_ID] = -torch.inf
            logits[:, EOS_ID] = -torch.inf
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token.to(generated.dtype)), dim=1)
        return generated
    finally:
        model.train(was_training)


@torch.no_grad()
def generate_unicode_wavefront(
    model: NativeUnicodeMaskedSuffixDenoiser,
    prefix_ids: Tensor,
    *,
    max_new_tokens: int,
    denoising_steps: int,
    depth: int,
    confidence_power: float = 1.0,
    noise_level: float = 1.0,
) -> tuple[Tensor, list[dict]]:
    """Fill Unicode codepoint slots by confidence while freezing the prefix.

    Since every output token is a complete Unicode scalar or one UNK marker,
    generated strings are always valid UTF-8 regardless of commit order.
    """
    if not isinstance(model, NativeUnicodeMaskedSuffixDenoiser):
        raise TypeError("model must be NativeUnicodeMaskedSuffixDenoiser")
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1 or prefix_ids.shape[1] < 1:
        raise ValueError("wavefront requires a single non-empty prefix row")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if isinstance(denoising_steps, bool) or not isinstance(denoising_steps, int) or not 1 <= denoising_steps <= max_new_tokens:
        raise ValueError("denoising_steps must be in [1, max_new_tokens]")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= model.max_depth:
        raise ValueError("depth must be inside configured recurrent depth")
    if isinstance(confidence_power, bool) or not isinstance(confidence_power, (int, float)) or not math.isfinite(confidence_power) or confidence_power <= 0:
        raise ValueError("confidence_power must be finite and positive")
    if isinstance(noise_level, bool) or not isinstance(noise_level, (int, float)) or not math.isfinite(noise_level) or not 0.0 <= noise_level <= 1.0:
        raise ValueError("noise_level must be finite and in [0, 1]")
    if prefix_ids.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prefix plus suffix exceeds max_seq_len")
    if bool(torch.any(prefix_ids < 0)) or bool(torch.any(prefix_ids >= model.vocab_size)):
        raise ValueError("prefix must contain Unicode vocabulary IDs only")

    was_training = model.training
    model.eval()
    try:
        suffix = torch.full(
            (1, max_new_tokens), model.mask_token_id,
            dtype=prefix_ids.dtype, device=prefix_ids.device,
        )
        sequence = torch.cat((prefix_ids, suffix), dim=1)
        committed = torch.zeros(max_new_tokens, dtype=torch.bool, device=prefix_ids.device)
        trace: list[dict] = []
        for wave in range(denoising_steps):
            unresolved = ~committed
            noise_levels = torch.cat((
                torch.zeros((1, prefix_ids.shape[1]), dtype=torch.float32, device=prefix_ids.device),
                (unresolved.to(dtype=torch.float32) * float(noise_level)).unsqueeze(0),
            ), dim=1)
            output = model(
                sequence,
                mask_ratio=noise_levels,
                depths=(depth,),
            )
            logits = output["logits_by_depth"][0][0, prefix_ids.shape[1]:, :].float()
            logits[:, PAD_ID] = -torch.inf
            logits[:, BOS_ID] = -torch.inf
            # The denoising objective never masks EOS, so the model has no
            # positive EOS target. This pilot emits a fixed number of
            # codepoints and keeps untrained EOS out of the candidate set.
            logits[:, EOS_ID] = -torch.inf
            probabilities = torch.softmax(logits, dim=-1)
            confidence, proposals = probabilities.max(dim=-1)
            confidence = confidence.clamp_min(1e-8).pow(float(confidence_power))
            confidence = confidence.masked_fill(committed, -1.0)
            remaining = int(unresolved.sum().item())
            waves_left = denoising_steps - wave
            count = remaining if waves_left == 1 else max(1, math.ceil(remaining / waves_left))
            selected = torch.topk(confidence, k=count).indices
            sequence[0, prefix_ids.shape[1] + selected] = proposals[selected].to(sequence.dtype)
            committed[selected] = True
            trace.append({
                "wave": wave + 1,
                "committed_count": count,
                "remaining_count": int((~committed).sum().item()),
                "mean_selected_confidence": float(confidence[selected].mean().item()),
                "selected_positions": selected.tolist(),
            })
        return sequence, trace
    finally:
        model.train(was_training)
