"""Padding-aware Unicode Classiang denoiser with optional local n-gram mixing.

The base Unicode wavefront model uses bidirectional diagonal scans. In a
right-padded batch, projection biases can make PAD positions emit non-zero
scan drive; in the reverse scan those PAD states then leak into valid positions.
This variant makes PAD positions the identity affine map (decay=1, drive=0),
and optionally adds a depthwise local convolution over codepoint neighbours.
"""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prototype.classiang_native_language import ClassiangSlotWorkspace, PAD_ID
from prototype.classiang_parallel_scan import CausalParallelScanMixer, causal_affine_parallel_scan
from prototype.classiang_unicode_wavefront import (
    NativeUnicodeMaskedSuffixDenoiser,
    UnicodeCharacterVocabulary,
)


def _mask_aware_scan(
    mixer: CausalParallelScanMixer,
    inputs: Tensor,
    valid_mask: Tensor,
) -> Tensor:
    """Run a selective affine scan while PAD positions are exact identities."""
    if inputs.ndim != 3 or valid_mask.shape != inputs.shape[:2]:
        raise ValueError("inputs and valid_mask must have [batch,time,width] and [batch,time] shapes")
    active = valid_mask.to(dtype=torch.bool).unsqueeze(-1)
    candidate = torch.tanh(mixer.candidate_projection(inputs))
    gate = torch.sigmoid(mixer.gate_projection(inputs))
    decay = mixer.decay_min + (
        mixer.decay_max - mixer.decay_min
    ) * torch.sigmoid(mixer.decay_projection(inputs))
    drive = (1.0 - decay) * gate * candidate
    # PAD is not an observation. Its affine map must be exactly h -> h.
    decay = torch.where(active, decay, torch.ones_like(decay))
    drive = torch.where(active, drive, torch.zeros_like(drive))
    hidden, _ = causal_affine_parallel_scan(decay, drive)
    outputs = mixer.output_projection(hidden)
    return outputs * active.to(dtype=outputs.dtype)


class PaddingAwareUnicodeDenoisingUpdate(nn.Module):
    """Shared-depth bidirectional update with neutral PAD and optional local mixing."""

    def __init__(
        self, config, *, local_kernel_size: int = 0,
        fusion_preactivation_scale: float = 1.0,
        depth_gate_mode: str = "learned",
    ) -> None:
        super().__init__()
        if (
            isinstance(fusion_preactivation_scale, bool)
            or not isinstance(fusion_preactivation_scale, (int, float))
            or not math.isfinite(fusion_preactivation_scale)
            or fusion_preactivation_scale <= 0.0
        ):
            raise ValueError("fusion_preactivation_scale must be finite and positive")
        if depth_gate_mode not in ("learned", "open"):
            raise ValueError("depth_gate_mode must be 'learned' or 'open'")
        if isinstance(local_kernel_size, bool) or not isinstance(local_kernel_size, int):
            raise ValueError("local_kernel_size must be an integer")
        if local_kernel_size != 0 and (local_kernel_size < 3 or local_kernel_size % 2 == 0):
            raise ValueError("local_kernel_size must be 0 or an odd integer >= 3")
        width = config.d_model
        self.local_kernel_size = local_kernel_size
        self.fusion_preactivation_scale = float(fusion_preactivation_scale)
        self.depth_gate_mode = depth_gate_mode
        self.forward_scan = CausalParallelScanMixer(width)
        self.reverse_scan = CausalParallelScanMixer(width)
        self.workspace = ClassiangSlotWorkspace(config)
        # Keep the common fusion shape and initialization identical in both
        # ablations. Scan-only receives a zero local branch; kernel-5 supplies
        # the learned local n-gram branch.
        self.context_fusion = nn.Linear(3 * width, width)
        self.relation_fusion = nn.Linear(2 * width, width)
        self.depth_gate = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config.dropout)
        if local_kernel_size:
            # Local-only parameters are created after every shared parameter,
            # so a fixed seed gives bit-identical common initialization.
            self.local_convolution = nn.Conv1d(
                width, width, kernel_size=local_kernel_size,
                padding=local_kernel_size // 2, groups=width,
            )
            self.local_projection = nn.Linear(width, width, bias=False)
        else:
            self.local_convolution = None
            self.local_projection = None

    def forward(
        self,
        token_input: Tensor,
        latent: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if token_input.ndim != 3 or token_input.shape != latent.shape:
            raise ValueError("token_input and latent must have matching [batch,time,width] shapes")
        if valid_mask.shape != token_input.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be boolean [batch,time]")
        active = valid_mask.unsqueeze(-1).to(dtype=token_input.dtype)
        injected = (token_input + latent) * active

        forward_context = _mask_aware_scan(self.forward_scan, injected, valid_mask)
        reverse_input = torch.flip(injected, dims=(1,))
        reverse_mask = torch.flip(valid_mask, dims=(1,))
        reverse_context = torch.flip(
            _mask_aware_scan(self.reverse_scan, reverse_input, reverse_mask),
            dims=(1,),
        )

        if self.local_convolution is not None:
            local = self.local_convolution(injected.transpose(1, 2)).transpose(1, 2)
            local = torch.tanh(self.local_projection(local)) * active
        else:
            local = torch.zeros_like(forward_context)

        bidirectional = self.context_fusion(
            torch.cat((forward_context, reverse_context, local), dim=-1)
        ) * active
        relational, relation = self.workspace(bidirectional)
        relational = relational * active
        relation_preactivation = self.relation_fusion(
            torch.cat((bidirectional, relational), dim=-1)
        ) * self.fusion_preactivation_scale
        candidate = torch.tanh(relation_preactivation) * active
        if self.depth_gate_mode == "open":
            gate = torch.ones_like(token_input) * active
        else:
            gate = torch.sigmoid(
                self.depth_gate(torch.cat((token_input, latent), dim=-1))
            ) * active
        updated = self.norm(latent + self.dropout(gate * candidate)) * active
        return updated, relation


class NativeUnicodeLocalContextDenoiser(NativeUnicodeMaskedSuffixDenoiser):
    """Unicode denoiser with exact PAD-neutral scans and optional local context."""

    model_type = "zhouyi-classiang-native-unicode-local-context-v1"

    def __init__(
        self,
        vocabulary: UnicodeCharacterVocabulary,
        *,
        dimension: int = 32,
        slots: int = 8,
        max_seq_len: int = 128,
        max_depth: int = 3,
        dropout: float = 0.0,
        local_kernel_size: int = 0,
        fusion_preactivation_scale: float = 1.0,
        depth_gate_mode: str = "learned",
    ) -> None:
        super().__init__(
            vocabulary,
            dimension=dimension,
            slots=slots,
            max_seq_len=max_seq_len,
            max_depth=max_depth,
            dropout=dropout,
        )
        self.local_kernel_size = local_kernel_size
        self.shared_update = PaddingAwareUnicodeDenoisingUpdate(
            self.config, local_kernel_size=local_kernel_size,
            fusion_preactivation_scale=fusion_preactivation_scale,
            depth_gate_mode=depth_gate_mode,
        )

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
            if not torch.isfinite(torch.tensor(float(mask_ratio))) or not 0.0 <= mask_ratio <= 1.0:
                raise ValueError("mask_ratio must be finite and in [0, 1]")
            noise = torch.full(
                (batch, time, 1), float(mask_ratio),
                device=input_ids.device, dtype=self.token_embedding.weight.dtype,
            )
        elif torch.is_tensor(mask_ratio):
            if mask_ratio.ndim == 0:
                noise = mask_ratio.to(
                    device=input_ids.device, dtype=self.token_embedding.weight.dtype,
                ).view(1, 1, 1).expand(batch, time, 1)
            elif tuple(mask_ratio.shape) == (batch,):
                noise = mask_ratio.to(
                    device=input_ids.device, dtype=self.token_embedding.weight.dtype,
                ).view(batch, 1, 1).expand(batch, time, 1)
            elif tuple(mask_ratio.shape) == (batch, time):
                noise = mask_ratio.to(
                    device=input_ids.device, dtype=self.token_embedding.weight.dtype,
                ).unsqueeze(-1)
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
        active = valid.unsqueeze(-1).to(dtype=token_input.dtype)
        token_input = token_input * active

        latent = token_input
        logits_by_depth = []
        latents_by_depth = []
        relations_by_depth = []
        requested_set = set(requested)
        for depth in range(1, max(requested) + 1):
            latent, relation = self.shared_update(token_input, latent, valid)
            if depth in requested_set:
                hidden = self.final_norm(latent)
                logits = F.linear(
                    hidden, self.token_embedding.weight[:self.vocab_size], self.output_bias,
                )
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
