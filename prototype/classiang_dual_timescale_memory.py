"""Dual-timescale Classiang memory with shared content projections.

The fast delta-rule state and slow additive trace share one Q/K/V space. Their
write and retention controls remain independent, reducing duplicated
projections while allowing two different update timescales.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from prototype.classiang_content_addressable_memory import (
    AssociativeMemoryState,
    causal_content_addressed_scan,
)
from prototype.classiang_delta_rule_memory import (
    DeltaRuleMemoryState,
    causal_delta_rule_scan,
)


@dataclass(frozen=True)
class DualTimescaleMemoryState:
    fast: DeltaRuleMemoryState
    slow: AssociativeMemoryState


class CausalDualTimescaleMemory(nn.Module):
    """Shared-QKV fast/slow associative memory with independent update gates.

    The fast path applies a delta-rule correction for precise updates. The slow
    path accumulates a normalized additive trace. Both paths use the same
    content coordinates, but have separate decay and write projections.
    """

    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 1,
        key_dim: int = 16,
        value_dim: int = 8,
        fast_decay_min: float = 0.80,
        fast_decay_max: float = 0.97,
        fast_initial_decay: float = 0.90,
        slow_decay_min: float = 0.95,
        slow_decay_max: float = 0.9999,
        slow_initial_decay: float = 0.99,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (d_model, heads, key_dim, value_dim)
        ):
            raise ValueError("d_model, heads, key_dim and value_dim must be positive integers")
        for name, lower, upper, initial in (
            ("fast", fast_decay_min, fast_decay_max, fast_initial_decay),
            ("slow", slow_decay_min, slow_decay_max, slow_initial_decay),
        ):
            values = (lower, upper, initial)
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                raise ValueError(f"{name} decay values must be finite numbers")
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name} decay values must be finite numbers")
            if not 0.0 < lower < initial < upper < 1.0:
                raise ValueError(f"{name} decay must satisfy 0 < min < initial < max < 1")
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

        self.d_model = d_model
        self.heads = heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.fast_decay_min = float(fast_decay_min)
        self.fast_decay_max = float(fast_decay_max)
        self.slow_decay_min = float(slow_decay_min)
        self.slow_decay_max = float(slow_decay_max)
        self.epsilon = float(epsilon)

        # One shared content coordinate system prevents the two timescales
        # from learning unrelated key spaces that cannot be fused coherently.
        self.query_projection = nn.Linear(d_model, heads * key_dim)
        self.key_projection = nn.Linear(d_model, heads * key_dim)
        self.value_projection = nn.Linear(d_model, heads * value_dim)

        self.fast_decay_projection = nn.Linear(d_model, heads)
        self.fast_write_projection = nn.Linear(d_model, heads)
        self.slow_decay_projection = nn.Linear(d_model, heads)
        self.slow_write_projection = nn.Linear(d_model, heads)

        self.read_mix = nn.Linear(d_model + 2 * heads * value_dim, heads)
        self.output_projection = nn.Linear(heads * value_dim, d_model)
        self.output_gate = nn.Linear(d_model, d_model)

        self._initialize_decay(
            self.fast_decay_projection,
            self.fast_decay_min,
            self.fast_decay_max,
            float(fast_initial_decay),
        )
        self._initialize_decay(
            self.slow_decay_projection,
            self.slow_decay_min,
            self.slow_decay_max,
            float(slow_initial_decay),
        )

    @staticmethod
    def _initialize_decay(
        projection: nn.Linear,
        decay_min: float,
        decay_max: float,
        initial_decay: float,
    ) -> None:
        ratio = (initial_decay - decay_min) / (decay_max - decay_min)
        logit = math.log(ratio / (1.0 - ratio))
        nn.init.zeros_(projection.weight)
        nn.init.constant_(projection.bias, logit)

    def forward(
        self,
        inputs: Tensor,
        state: DualTimescaleMemoryState | None = None,
        write_mask: Tensor | None = None,
    ) -> tuple[Tensor, DualTimescaleMemoryState]:
        if not torch.is_tensor(inputs) or inputs.ndim != 3:
            raise ValueError("inputs must have [batch,time,d_model] shape")
        if inputs.shape[0] < 1 or inputs.shape[1] < 1:
            raise ValueError("batch and time dimensions must be positive")
        if inputs.shape[-1] != self.d_model:
            raise ValueError("input width does not match d_model")
        if not torch.is_floating_point(inputs):
            raise TypeError("inputs must use a floating point dtype")
        if not bool(torch.isfinite(inputs).all()):
            raise ValueError("inputs must contain only finite values")
        if state is not None and not isinstance(state, DualTimescaleMemoryState):
            raise TypeError("state must be DualTimescaleMemoryState or None")

        batch, time, _ = inputs.shape
        query = F.softmax(
            self.query_projection(inputs).reshape(batch, time, self.heads, self.key_dim),
            dim=-1,
        )
        key = F.softmax(
            self.key_projection(inputs).reshape(batch, time, self.heads, self.key_dim),
            dim=-1,
        )
        value = torch.tanh(
            self.value_projection(inputs).reshape(batch, time, self.heads, self.value_dim)
        )

        fast_decay = self.fast_decay_min + (
            self.fast_decay_max - self.fast_decay_min
        ) * torch.sigmoid(self.fast_decay_projection(inputs))
        fast_write = torch.sigmoid(self.fast_write_projection(inputs))
        slow_decay = self.slow_decay_min + (
            self.slow_decay_max - self.slow_decay_min
        ) * torch.sigmoid(self.slow_decay_projection(inputs))
        slow_write = torch.sigmoid(self.slow_write_projection(inputs))

        fast_read, next_fast = causal_delta_rule_scan(
            query,
            key,
            value,
            fast_decay,
            fast_write,
            state=None if state is None else state.fast,
            write_mask=write_mask,
            epsilon=self.epsilon,
        )
        slow_read, next_slow = causal_content_addressed_scan(
            query,
            key,
            value,
            slow_decay,
            slow_write,
            state=None if state is None else state.slow,
            write_mask=write_mask,
            epsilon=self.epsilon,
        )

        fast_flat = fast_read.reshape(batch, time, self.heads * self.value_dim)
        slow_flat = slow_read.reshape(batch, time, self.heads * self.value_dim)
        mix_input = torch.cat((inputs, fast_flat, slow_flat), dim=-1)
        mix_gate = torch.sigmoid(self.read_mix(mix_input)).unsqueeze(-1)
        mixed = mix_gate * fast_read + (1.0 - mix_gate) * slow_read
        context = torch.tanh(
            self.output_projection(mixed.reshape(batch, time, self.heads * self.value_dim))
        )
        output = torch.sigmoid(self.output_gate(inputs)) * context

        return output, DualTimescaleMemoryState(
            fast=next_fast,
            slow=next_slow,
        )

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
