"""Causal delta-rule memory candidate for key-selective associative overwrite.

Unlike additive fast-weight writes, this update stores the residual between the
requested value and the value currently retrieved at the write key. It is a
sequential reference implementation; it intentionally does not claim parallel
prefix-scan performance.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class DeltaRuleMemoryState:
    memory: Tensor


def causal_delta_rule_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    write_gate: Tensor,
    *,
    state: DeltaRuleMemoryState | None = None,
    write_mask: Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[Tensor, DeltaRuleMemoryState]:
    """Sequential normalized-key delta-rule writes and causal reads.

    Shapes match CausalContentAddressableMemory:
      query/key: [batch, time, heads, key_dim], non-negative features.
      value: [batch, time, heads, value_dim].
      decay/write_gate: [batch, time, heads] in [0, 1].

    At each position, first decay the old memory, then compute the value already
    stored at the write key, and apply a residual correction:
      M <- decay * M
      e = value - key^T M
      M <- M + write_gate * key * e^T / (key^T key + epsilon)
    With a one-hot key and write_gate=1, a repeated-key write overwrites the
    previous value exactly. Dense keys can interfere with other key directions.
    """
    tensors = (query, key, value, decay, write_gate)
    if any(not torch.is_tensor(item) for item in tensors):
        raise TypeError("query, key, value, decay and write_gate must be tensors")
    if query.ndim != 4 or key.shape != query.shape:
        raise ValueError("query and key must have matching [batch,time,heads,key_dim] shapes")
    if value.ndim != 4 or value.shape[:3] != query.shape[:3]:
        raise ValueError("value must have [batch,time,heads,value_dim] shape")
    if decay.shape != query.shape[:3] or write_gate.shape != query.shape[:3]:
        raise ValueError("decay and write_gate must have [batch,time,heads] shape")
    if any(not torch.is_floating_point(item) for item in tensors):
        raise TypeError("all memory inputs must use floating point dtypes")
    if any(item.dtype != query.dtype or item.device != query.device for item in tensors):
        raise ValueError("all memory inputs must share dtype and device")
    if any(not bool(torch.isfinite(item).all()) for item in tensors):
        raise ValueError("memory inputs must contain only finite values")
    if bool(torch.any(query < 0)) or bool(torch.any(key < 0)):
        raise ValueError("query and key features must be non-negative")
    if bool(torch.any(decay < 0)) or bool(torch.any(decay > 1)):
        raise ValueError("decay must be in [0, 1]")
    if bool(torch.any(write_gate < 0)) or bool(torch.any(write_gate > 1)):
        raise ValueError("write_gate must be in [0, 1]")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be a finite positive number")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive number")

    batch, time, heads, key_dim = query.shape
    value_dim = value.shape[-1]
    if min(batch, time, heads, key_dim, value_dim) < 1:
        raise ValueError("all memory dimensions must be positive")
    if write_mask is None:
        active_writes = torch.ones((batch, time), dtype=torch.bool, device=query.device)
    else:
        if not torch.is_tensor(write_mask) or write_mask.dtype != torch.bool:
            raise TypeError("write_mask must be a boolean tensor")
        if write_mask.shape != (batch, time) or write_mask.device != query.device:
            raise ValueError("write_mask must have [batch,time] shape on the input device")
        active_writes = write_mask

    if state is None:
        memory = query.new_zeros((batch, heads, key_dim, value_dim))
    else:
        if not isinstance(state, DeltaRuleMemoryState):
            raise TypeError("state must be DeltaRuleMemoryState or None")
        if not torch.is_tensor(state.memory):
            raise TypeError("memory state field must be a tensor")
        if state.memory.shape != (batch, heads, key_dim, value_dim):
            raise ValueError("memory state shape does not match current inputs")
        if state.memory.device != query.device or state.memory.dtype != query.dtype:
            raise ValueError("memory state must share input device and dtype")
        if not bool(torch.isfinite(state.memory).all()):
            raise ValueError("memory state must contain only finite values")
        memory = state.memory

    outputs = []
    for position in range(time):
        current_key = key[:, position]
        current_value = value[:, position]
        current_active = active_writes[:, position].view(batch, 1, 1)
        current_decay = torch.where(
            current_active, decay[:, position], torch.ones_like(decay[:, position]),
        ).unsqueeze(-1).unsqueeze(-1)
        current_write = (
            write_gate[:, position] * current_active.squeeze(-1).to(write_gate.dtype)
        ).unsqueeze(-1).unsqueeze(-1)
        memory = memory * current_decay

        prior_at_key = torch.einsum("bhk,bhkv->bhv", current_key, memory)
        residual = current_value - prior_at_key
        key_norm = current_key.square().sum(dim=-1).clamp_min(float(epsilon))
        correction_scale = current_write / key_norm.unsqueeze(-1).unsqueeze(-1)
        memory = memory + (
            current_key.unsqueeze(-1)
            * residual.unsqueeze(-2)
            * correction_scale
        )
        outputs.append(
            torch.einsum("bhk,bhkv->bhv", query[:, position], memory)
        )

    return torch.stack(outputs, dim=1), DeltaRuleMemoryState(memory=memory)


class CausalDeltaRuleMemory(nn.Module):
    """Trainable projection wrapper for the sequential delta-rule memory."""

    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 2,
        key_dim: int = 8,
        value_dim: int = 16,
        decay_min: float = 0.90,
        decay_max: float = 0.999,
        initial_decay: float = 0.97,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (d_model, heads, key_dim, value_dim)):
            raise ValueError("d_model, heads, key_dim and value_dim must be positive integers")
        if (
            not math.isfinite(decay_min)
            or not math.isfinite(decay_max)
            or not 0.0 < decay_min < decay_max < 1.0
        ):
            raise ValueError("decay bounds must satisfy 0 < decay_min < decay_max < 1")
        if isinstance(initial_decay, bool) or not isinstance(initial_decay, (int, float)):
            raise ValueError("initial_decay must be finite and within decay bounds")
        if not math.isfinite(initial_decay) or not decay_min < initial_decay < decay_max:
            raise ValueError("initial_decay must be strictly between decay_min and decay_max")
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

        self.d_model = d_model
        self.heads = heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.decay_min = float(decay_min)
        self.decay_max = float(decay_max)
        self.epsilon = float(epsilon)

        self.query_projection = nn.Linear(d_model, heads * key_dim)
        self.key_projection = nn.Linear(d_model, heads * key_dim)
        self.value_projection = nn.Linear(d_model, heads * value_dim)
        self.decay_projection = nn.Linear(d_model, heads)
        self.write_projection = nn.Linear(d_model, heads)
        self.output_projection = nn.Linear(heads * value_dim, d_model)
        self.output_gate = nn.Linear(d_model, d_model)

        initial_ratio = (float(initial_decay) - self.decay_min) / (
            self.decay_max - self.decay_min
        )
        initial_logit = math.log(initial_ratio / (1.0 - initial_ratio))
        nn.init.zeros_(self.decay_projection.weight)
        nn.init.constant_(self.decay_projection.bias, initial_logit)

    def forward(
        self,
        inputs: Tensor,
        state: DeltaRuleMemoryState | None = None,
        write_mask: Tensor | None = None,
    ) -> tuple[Tensor, DeltaRuleMemoryState]:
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
        decay = self.decay_min + (
            self.decay_max - self.decay_min
        ) * torch.sigmoid(self.decay_projection(inputs))
        write_gate = torch.sigmoid(self.write_projection(inputs))

        retrieved, next_state = causal_delta_rule_scan(
            query, key, value, decay, write_gate, state=state,
            write_mask=write_mask, epsilon=self.epsilon,
        )
        flattened = retrieved.reshape(batch, time, self.heads * self.value_dim)
        context = torch.tanh(self.output_projection(flattened))
        output = torch.sigmoid(self.output_gate(inputs)) * context
        return output, next_state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
