"""Bidirectional masked-suffix denoising and confidence wavefront prototype.

This is deliberately separate from the causal recurrent-depth LM. It shares
Classiang slot/workspace machinery and scan mixers, but uses forward+reverse
state scans so masked suffix positions can exchange information. It is a
non-causal denoising experiment, not an exact autoregressive decoder.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prototype.classiang_native_language import (
    BOS_ID, BYTE_OFFSET, EOS_ID, PAD_ID, NativeLanguageConfig, ClassiangSlotWorkspace,
)
from prototype.classiang_parallel_scan import CausalParallelScanMixer


class BidirectionalDenoisingUpdate(nn.Module):
    """Shared recurrent-depth update using forward and reverse state scans."""

    def __init__(self, config: NativeLanguageConfig) -> None:
        super().__init__()
        width = config.d_model
        self.forward_scan = CausalParallelScanMixer(width)
        self.reverse_scan = CausalParallelScanMixer(width)
        self.workspace = ClassiangSlotWorkspace(config)
        self.context_fusion = nn.Linear(2 * width, width)
        self.relation_fusion = nn.Linear(2 * width, width)
        self.depth_gate = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_input: Tensor, latent: Tensor) -> tuple[Tensor, Tensor]:
        if token_input.ndim != 3 or token_input.shape != latent.shape:
            raise ValueError("token_input and latent must have matching [batch,time,width] shapes")
        injected = token_input + latent
        forward_context, _ = self.forward_scan(injected)
        reverse_context_reversed, _ = self.reverse_scan(torch.flip(injected, dims=(1,)))
        reverse_context = torch.flip(reverse_context_reversed, dims=(1,))
        bidirectional = self.context_fusion(torch.cat((forward_context, reverse_context), dim=-1))
        relational, relation = self.workspace(bidirectional)
        candidate = torch.tanh(self.relation_fusion(torch.cat((bidirectional, relational), dim=-1)))
        gate = torch.sigmoid(self.depth_gate(torch.cat((token_input, latent), dim=-1)))
        updated = self.norm(latent + self.dropout(gate * candidate))
        return updated, relation


class NativeMaskedSuffixDenoiser(nn.Module):
    """One shared bidirectional update operator reused across denoising depth."""

    model_type = "zhouyi-classiang-native-masked-suffix-denoiser-v1"

    def __init__(self, config: NativeLanguageConfig = NativeLanguageConfig(), *, max_depth: int = 4) -> None:
        super().__init__()
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
            raise ValueError("max_depth must be a positive integer")
        self.config = config
        self.max_depth = max_depth
        self.mask_token_id = config.vocab_size
        self.token_embedding = nn.Embedding(config.vocab_size + 1, config.d_model, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.noise_level_embedding = nn.Linear(1, config.d_model, bias=False)
        self.shared_update = BidirectionalDenoisingUpdate(config)
        self.final_norm = nn.LayerNorm(config.d_model)
        self.output_bias = nn.Parameter(torch.zeros(config.vocab_size))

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
            raise TypeError("input_ids must use an integer dtype")
        batch, time = input_ids.shape
        if batch < 1 or time < 1 or time > self.config.max_seq_len:
            raise ValueError("input shape is outside configured bounds")
        if bool(torch.any(input_ids < 0)) or bool(torch.any(input_ids > self.mask_token_id)):
            raise ValueError("input token is outside base vocabulary plus MASK")
        pad_seen = input_ids.eq(PAD_ID).cummax(dim=1).values
        if bool(torch.any(pad_seen & input_ids.ne(PAD_ID))):
            raise ValueError("PAD tokens must be right-padded")
        valid_mask = input_ids.ne(PAD_ID)
        if bool(torch.any(valid_mask.sum(dim=1).eq(0))):
            raise ValueError("each sequence must contain at least one non-padding token")

        if isinstance(mask_ratio, bool):
            raise ValueError("mask_ratio must be finite and in [0, 1]")
        if isinstance(mask_ratio, (int, float)):
            if not math.isfinite(mask_ratio) or not 0.0 <= mask_ratio <= 1.0:
                raise ValueError("mask_ratio must be finite and in [0, 1]")
            noise = torch.full((batch, time, 1), float(mask_ratio), dtype=self.token_embedding.weight.dtype, device=input_ids.device)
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
            if not requested:
                raise ValueError("at least one recurrent depth must be requested")
            if any(isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= self.max_depth for depth in requested):
                raise ValueError("requested depths must be integers in [1, max_depth]")
            if len(set(requested)) != len(requested) or tuple(sorted(requested)) != requested:
                raise ValueError("requested depths must be unique and increasing")

        positions = torch.arange(time, device=input_ids.device)
        token_input = self.token_embedding(input_ids)
        token_input = token_input + self.position_embedding(positions).unsqueeze(0)
        token_input = token_input + self.noise_level_embedding(noise)
        token_input = token_input * valid_mask.unsqueeze(-1).to(token_input.dtype)
        latent = token_input
        logits_by_depth = []
        latents_by_depth = []
        relations_by_depth = []
        requested_set = set(requested)

        for depth in range(1, max(requested) + 1):
            latent, relation = self.shared_update(token_input, latent)
            if depth in requested_set:
                hidden = self.final_norm(latent)
                logits = F.linear(hidden, self.token_embedding.weight[:self.config.vocab_size], self.output_bias)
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


def mask_suffix_after_prefix(
    input_ids: Tensor,
    *,
    prefix_lengths: Tensor,
    mask_ratio: float,
    mask_token_id: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Randomly corrupt only positions after each known prefix."""
    if not torch.is_tensor(input_ids) or input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be an integer [batch,time] tensor")
    batch, time = input_ids.shape
    if tuple(prefix_lengths.shape) != (batch,):
        raise ValueError("prefix_lengths must have [batch] shape")
    if prefix_lengths.dtype not in (torch.int32, torch.int64):
        raise TypeError("prefix_lengths must be integer")
    if isinstance(mask_ratio, bool) or not isinstance(mask_ratio, (int, float)) or not math.isfinite(mask_ratio) or not 0.0 < mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be finite and in (0, 1]")
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int) or mask_token_id < 1:
        raise ValueError("mask_token_id must be a positive integer")
    if bool(torch.any(prefix_lengths < 0)) or bool(torch.any(prefix_lengths > time)):
        raise ValueError("prefix_lengths must lie inside the sequence")
    valid = input_ids.ne(PAD_ID)
    corrupted = input_ids.clone()
    selected = torch.zeros_like(input_ids, dtype=torch.bool)
    for row in range(batch):
        prefix = int(prefix_lengths[row].item())
        suffix_positions = torch.arange(prefix, time, device=input_ids.device)
        suffix_positions = suffix_positions[
            valid[row, prefix:] & input_ids[row, prefix:].ge(BYTE_OFFSET)
        ]
        if suffix_positions.numel() == 0:
            continue
        random_values = torch.rand(suffix_positions.numel(), device=input_ids.device, generator=generator)
        chosen = suffix_positions[random_values < float(mask_ratio)]
        if chosen.numel() == 0:
            chosen = suffix_positions[torch.randint(suffix_positions.numel(), (1,), device=input_ids.device, generator=generator)]
        selected[row, chosen] = True
        corrupted[row, chosen] = mask_token_id
    return corrupted, selected


def masked_suffix_denoising_loss(
    logits_by_depth: Sequence[Tensor],
    targets: Tensor,
    masked_positions: Tensor,
    *,
    depth_weights: Sequence[float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Cross-entropy only on deliberately hidden suffix positions."""
    if not logits_by_depth:
        raise ValueError("logits_by_depth must be non-empty")
    if targets.ndim != 2 or masked_positions.shape != targets.shape:
        raise ValueError("targets and masked_positions must have matching [batch,time] shape")
    if masked_positions.dtype != torch.bool:
        raise TypeError("masked_positions must be boolean")
    valid = masked_positions & targets.ne(PAD_ID)
    if not bool(valid.any()):
        raise ValueError("no masked suffix targets")
    weights = [1.0] * len(logits_by_depth) if depth_weights is None else list(depth_weights)
    if len(weights) != len(logits_by_depth) or any(
        isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0 for weight in weights
    ):
        raise ValueError("depth_weights must be finite non-negative and match logits")
    if not any(weight > 0 for weight in weights):
        raise ValueError("at least one depth weight must be positive")
    total = None
    metrics = {"masked_target_count": int(valid.sum().item())}
    weight_sum = float(sum(weights))
    for index, (logits, weight) in enumerate(zip(logits_by_depth, weights), 1):
        if weight == 0:
            continue
        if logits.ndim != 3 or logits.shape[:2] != targets.shape:
            raise ValueError("each logits tensor must match target batch/time dimensions")
        loss = F.cross_entropy(logits[valid].float(), targets[valid].long())
        metrics[f"depth_{index}_cross_entropy"] = float(loss.detach().item())
        contribution = loss * float(weight)
        total = contribution if total is None else total + contribution
    if total is None:
        raise RuntimeError("no active denoising depth")
    total = total / weight_sum
    if not bool(torch.isfinite(total)):
        raise FloatingPointError("masked suffix loss is non-finite")
    metrics["weighted_masked_suffix_loss"] = float(total.detach().item())
    return total, metrics


@torch.no_grad()
def generate_masked_wavefront(
    model: NativeMaskedSuffixDenoiser,
    prefix_ids: Tensor,
    *,
    max_new_tokens: int,
    denoising_steps: int,
    depth: int,
    confidence_power: float = 1.0,
) -> tuple[Tensor, list[dict]]:
    """Confidence-ordered mask filling with immutable committed prefix tokens.

    Each wave runs a bidirectional denoiser over visible tokens plus unresolved
    MASK slots. Highest-confidence unresolved positions are frozen first.
    This sampler is not guaranteed to match serial autoregressive output.
    """
    if not isinstance(model, NativeMaskedSuffixDenoiser):
        raise TypeError("model must be NativeMaskedSuffixDenoiser")
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1 or prefix_ids.shape[1] < 1:
        raise ValueError("wavefront v1 requires a single non-empty prefix row")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if isinstance(denoising_steps, bool) or not isinstance(denoising_steps, int) or not 1 <= denoising_steps <= max_new_tokens:
        raise ValueError("denoising_steps must be in [1, max_new_tokens]")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= model.max_depth:
        raise ValueError("depth must be inside configured recurrent depth")
    if isinstance(confidence_power, bool) or not isinstance(confidence_power, (int, float)) or not math.isfinite(confidence_power) or confidence_power <= 0:
        raise ValueError("confidence_power must be finite and positive")
    if prefix_ids.shape[1] + max_new_tokens > model.config.max_seq_len:
        raise ValueError("prefix plus suffix exceeds max_seq_len")
    if bool(torch.any(prefix_ids < 0)) or bool(torch.any(prefix_ids >= model.config.vocab_size)):
        raise ValueError("prefix must contain base-vocabulary IDs only")

    was_training = model.training
    model.eval()
    try:
        suffix = torch.full((1, max_new_tokens), model.mask_token_id, dtype=prefix_ids.dtype, device=prefix_ids.device)
        sequence = torch.cat((prefix_ids, suffix), dim=1)
        history: list[dict] = []
        committed = torch.zeros(max_new_tokens, dtype=torch.bool, device=prefix_ids.device)
        for wave in range(denoising_steps):
            unresolved = ~committed
            output = model(sequence, mask_ratio=float(unresolved.float().mean().item()), depths=(depth,))
            logits = output["logits_by_depth"][0][0, prefix_ids.shape[1]:, :].float()
            # A generated suffix may contain EOS, but PAD and BOS must never
            # appear as ordinary content tokens.
            logits[:, PAD_ID] = -torch.inf
            logits[:, BOS_ID] = -torch.inf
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
            history.append({
                "wave": wave + 1,
                "committed_count": count,
                "remaining_count": int((~committed).sum().item()),
                "mean_selected_confidence": float(confidence[selected].mean().item()),
                "selected_positions": selected.tolist(),
            })
        return sequence, history
    finally:
        model.train(was_training)


