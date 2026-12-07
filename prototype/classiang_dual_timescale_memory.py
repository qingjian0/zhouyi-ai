"""Dual-timescale Classiang memory: fast delta writes plus slow additive trace."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from prototype.classiang_content_addressable_memory import (
    AssociativeMemoryState,
    CausalContentAddressableMemory,
)
from prototype.classiang_delta_rule_memory import (
    CausalDeltaRuleMemory,
    DeltaRuleMemoryState,
)


@dataclass(frozen=True)
class DualTimescaleMemoryState:
    fast: DeltaRuleMemoryState
    slow: AssociativeMemoryState


class CausalDualTimescaleMemory(nn.Module):
    """Mix a fast overwrite-capable state with a slower additive association trace.

    The two paths are independent candidates with separate decay/write gates.
    Defaults initialize the fast delta state at 0.90 retention and the slow
    additive trace at 0.99 retention, with independently trainable projections.
    A learned position-wise gate chooses how much of each path contributes to
    the output. This is a compositional experiment, not a claim of novelty.
    """

    def __init__(
        self,
        d_model: int,
        *,
        key_dim: int = 8,
        value_dim: int = 4,
        slow_decay_min: float = 0.95,
        slow_decay_max: float = 0.9999,
        slow_initial_decay: float = 0.99,
        fast_decay_min: float = 0.80,
        fast_decay_max: float = 0.97,
        fast_initial_decay: float = 0.90,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.fast_memory = CausalDeltaRuleMemory(
            d_model,
            heads=1,
            key_dim=key_dim,
            value_dim=value_dim,
            decay_min=fast_decay_min,
            decay_max=fast_decay_max,
            initial_decay=fast_initial_decay,
        )
        self.slow_memory = CausalContentAddressableMemory(
            d_model,
            heads=1,
            key_dim=key_dim,
            value_dim=value_dim,
            decay_min=slow_decay_min,
            decay_max=slow_decay_max,
            initial_decay=slow_initial_decay,
        )
        self.read_mix = nn.Linear(3 * d_model, d_model)

    def forward(
        self,
        inputs: Tensor,
        state: DualTimescaleMemoryState | None = None,
    ) -> tuple[Tensor, DualTimescaleMemoryState]:
        if state is not None and not isinstance(state, DualTimescaleMemoryState):
            raise TypeError("state must be DualTimescaleMemoryState or None")
        fast_state = None if state is None else state.fast
        slow_state = None if state is None else state.slow

        fast_output, next_fast = self.fast_memory(inputs, fast_state)
        slow_output, next_slow = self.slow_memory(inputs, slow_state)
        gate = torch.sigmoid(
            self.read_mix(torch.cat((inputs, fast_output, slow_output), dim=-1))
        )
        output = gate * fast_output + (1.0 - gate) * slow_output
        return output, DualTimescaleMemoryState(
            fast=next_fast,
            slow=next_slow,
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
