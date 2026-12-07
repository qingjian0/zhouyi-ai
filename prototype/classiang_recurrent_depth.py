"""Shared-depth recurrent CPG-EI language-model prototype.

Each recurrent refinement re-injects the immutable token/position embedding and
reuses the same causal parallel-scan + Classiang relational workspace. Every
intermediate depth emits next-token logits and can receive direct supervision.
This module is an architecture experiment; it does not modify existing native
byte-GRU checkpoints or generation defaults.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prototype.classiang_native_language import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    NativeLanguageConfig,
    ClassiangSlotWorkspace,
    _advance_utf8_states,
    _force_eos_for_finished_rows,
    _select_generation_tokens,
    _utf8_states_from_prompt,
)
from prototype.classiang_parallel_scan import CausalParallelScanMixer


class SharedDepthClassiangUpdate(nn.Module):
    """One update operator shared by every recurrent-depth iteration."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        width = config.d_model
        self.scan = CausalParallelScanMixer(width)
        self.workspace = ClassiangSlotWorkspace(config)
        self.fusion = nn.Linear(2 * width, width)
        self.depth_gate = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_input: Tensor, latent: Tensor) -> tuple[Tensor, Tensor]:
        if token_input.shape != latent.shape or token_input.ndim != 3:
            raise ValueError("token_input and latent must have matching [batch, time, width] shapes")
        # Input injection is explicit on every depth pass; the token evidence
        # cannot disappear behind a repeatedly transformed latent.
        scan_input = token_input + latent
        causal_context, _ = self.scan(scan_input)
        relational_context, relation = self.workspace(causal_context)
        fused = torch.cat((causal_context, relational_context), dim=-1)
        candidate = torch.tanh(self.fusion(fused))
        gate = torch.sigmoid(self.depth_gate(torch.cat((token_input, latent), dim=-1)))
        updated = self.norm(latent + self.dropout(gate * candidate))
        return updated, relation


class NativeRecurrentDepthClassiangLM(nn.Module):
    """A causal CPG-EI language model with one operator reused across depth."""

    model_type = "zhouyi-classiang-native-recurrent-depth-v1"

    def __init__(
        self,
        config: NativeLanguageConfig = NativeLanguageConfig(),
        *,
        max_depth: int = 4,
    ) -> None:
        super().__init__()
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        self.config = config
        self.max_depth = max_depth
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.d_model, padding_idx=PAD_ID,
        )
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        # Exactly one update block, reused at all depths.
        self.shared_update = SharedDepthClassiangUpdate(config)
        self.final_norm = nn.LayerNorm(config.d_model)
        # Tied output weights preserve the canonical byte vocabulary.
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(
        self,
        input_ids: Tensor,
        *,
        depths: Sequence[int] | None = None,
        return_latents: bool = False,
    ) -> dict[str, tuple[Tensor, ...] | int]:
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            raise ValueError("input_ids must have [batch, time] shape")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer dtype")
        batch, time = input_ids.shape
        if batch < 1 or time < 1 or time > self.config.max_seq_len:
            raise ValueError("input shape is outside the configured batch/sequence bounds")
        if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids >= self.config.vocab_size)):
            raise ValueError("input token is outside the configured vocabulary")
        pad_mask = input_ids.eq(PAD_ID)
        if bool(torch.any(pad_mask.cumsum(dim=1).gt(0) & input_ids.ne(PAD_ID))):
            raise ValueError("PAD tokens must be right-padded")
        valid_mask = input_ids.ne(PAD_ID)
        if bool(torch.any(valid_mask.sum(dim=1).eq(0))):
            raise ValueError("each sequence must contain at least one non-padding token")

        if depths is None:
            requested = tuple(range(1, self.max_depth + 1))
        else:
            requested = tuple(depths)
            if not requested:
                raise ValueError("at least one recurrent depth must be requested")
            if any(
                isinstance(depth, bool) or not isinstance(depth, int)
                or depth < 1 or depth > self.max_depth
                for depth in requested
            ):
                raise ValueError("requested depths must be integers within [1, max_depth]")
            if len(set(requested)) != len(requested):
                raise ValueError("requested depths must be unique")
            if tuple(sorted(requested)) != requested:
                raise ValueError("requested depths must be increasing")

        positions = torch.arange(time, device=input_ids.device)
        token_input = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions).unsqueeze(0)
        )
        latent = token_input
        logits_by_depth = []
        latents_by_depth = []
        relations_by_depth = []
        requested_set = set(requested)

        for depth in range(1, max(requested) + 1):
            latent, relation = self.shared_update(token_input, latent)
            if depth in requested_set:
                decoded = self.final_norm(latent)
                logits = F.linear(decoded, self.token_embedding.weight, self.output_bias)
                logits_by_depth.append(logits)
                relations_by_depth.append(relation)
                if return_latents:
                    latents_by_depth.append(latent)

        result: dict[str, tuple[Tensor, ...] | int] = {
            "depths": requested,
            "logits_by_depth": tuple(logits_by_depth),
            "relations_by_depth": tuple(relations_by_depth),
            "max_depth": self.max_depth,
        }
        if return_latents:
            result["latents_by_depth"] = tuple(latents_by_depth)
        return result


def multidepth_next_token_loss(
    logits_by_depth: Sequence[Tensor],
    targets: Tensor,
    *,
    depth_weights: Sequence[float] | None = None,
    target_mask: Tensor | None = None,
    ignore_index: int = PAD_ID,
) -> tuple[Tensor, dict[str, float]]:
    """Apply next-token cross entropy at every requested recurrent depth."""
    if not logits_by_depth:
        raise ValueError("logits_by_depth must be non-empty")
    if not torch.is_tensor(targets) or targets.ndim != 2:
        raise ValueError("targets must have [batch, time] shape")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must use an integer dtype")
    if target_mask is not None:
        if not torch.is_tensor(target_mask) or target_mask.shape != targets.shape:
            raise ValueError("target_mask must match targets shape")
        if target_mask.dtype != torch.bool:
            raise TypeError("target_mask must be boolean")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ValueError("ignore_index must be an integer")

    if depth_weights is None:
        weights = [1.0] * len(logits_by_depth)
    else:
        weights = list(depth_weights)
        if len(weights) != len(logits_by_depth):
            raise ValueError("depth_weights length must match logits_by_depth")
        if any(
            isinstance(weight, bool) or not isinstance(weight, (int, float))
            or not math.isfinite(weight) or weight < 0
            for weight in weights
        ):
            raise ValueError("depth weights must be finite and non-negative")
    if not any(weight > 0 for weight in weights):
        raise ValueError("at least one depth weight must be positive")

    valid = targets.ne(ignore_index)
    if target_mask is not None:
        valid &= target_mask
    if not bool(valid.any()):
        raise ValueError("no valid next-token targets")

    total = None
    metrics: dict[str, float] = {}
    weight_sum = float(sum(weights))
    for depth, (logits, weight) in enumerate(zip(logits_by_depth, weights), start=1):
        if not torch.is_tensor(logits) or logits.ndim != 3:
            raise ValueError("each depth logit tensor must have [batch,time,vocab] shape")
        if logits.shape[:2] != targets.shape:
            raise ValueError("logit batch/time dimensions must match targets")
        if weight == 0:
            continue
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("depth logits must be finite")
        loss = F.cross_entropy(
            logits[valid].float(),
            targets[valid].long(),
            reduction="mean",
        )
        metrics[f"depth_{depth}_cross_entropy"] = float(loss.detach().item())
        weighted = loss * float(weight)
        total = weighted if total is None else total + weighted

    if total is None:
        raise RuntimeError("no active recurrent depth produced a loss")
    total = total / weight_sum
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("multi-depth loss is not finite")
    metrics["weighted_next_token_loss"] = float(total.detach().item())
    metrics["valid_target_count"] = int(valid.sum().item())
    return total, metrics


@torch.no_grad()
def generate_greedy_at_depth(
    model: NativeRecurrentDepthClassiangLM,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    depth: int,
    eos_token_id: int = EOS_ID,
    constrain_utf8: bool = True,
) -> Tensor:
    """Greedy AR reference at a fixed latent-refinement depth.

    This is a quality/cost baseline only, not a diffusion-forcing wavefront
    sampler. Each new token is still causally appended and recomputed.
    """
    if not isinstance(model, NativeRecurrentDepthClassiangLM):
        raise TypeError("model must be NativeRecurrentDepthClassiangLM")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= model.max_depth:
        raise ValueError("depth must be within the model's configured recurrent depth")
    if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
        raise ValueError("prompt_ids must have [batch, non-empty time] shape")
    if prompt_ids.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prompt plus generation exceeds max_seq_len")
    if not isinstance(constrain_utf8, bool):
        raise ValueError("constrain_utf8 must be a boolean")
    if constrain_utf8 and eos_token_id != EOS_ID:
        raise ValueError("UTF-8 constrained generation requires the canonical EOS token")
    was_training = model.training
    model.eval()
    try:
        generated = prompt_ids
        utf8_states = (
            _utf8_states_from_prompt(prompt_ids, chunk_size=model.config.max_seq_len)
            if constrain_utf8 else None
        )
        finished_rows = (False,) * prompt_ids.shape[0]
        for step in range(max_new_tokens):
            result = model(generated, depths=(depth,))
            logits = result["logits_by_depth"][0][:, -1, :]
            if constrain_utf8:
                next_token = _select_generation_tokens(
                    logits,
                    temperature=1.0,
                    do_sample=False,
                    utf8_states=utf8_states,
                    remaining_steps_after=max_new_tokens - step - 1,
                )
                next_token = _force_eos_for_finished_rows(
                    next_token, finished_rows, eos_token_id,
                )
                utf8_states = _advance_utf8_states(
                    utf8_states, next_token.unsqueeze(1), strict=True,
                )
            else:
                next_token = logits.argmax(dim=-1)
            generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
            finished_rows = tuple(
                previous or bool(token.eq(eos_token_id).item())
                for previous, token in zip(finished_rows, next_token)
            )
            if all(finished_rows):
                break
        return generated
    finally:
        model.train(was_training)
