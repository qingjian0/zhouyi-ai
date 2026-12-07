"""Causal content-addressable fast-weight memory for native Classiang experiments.

Each token writes a rank-one key/value update into a decayed associative state.
Queries read only the prefix memory through an associative affine scan. This is
an experimental side path; it does not replace the native GRU or diagonal scan.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from prototype.classiang_parallel_scan import causal_affine_parallel_scan


@dataclass(frozen=True)
class AssociativeMemoryState:
    """Resumable key/value memory and its positive-key normalizer."""

    memory: Tensor
    normalizer: Tensor


def causal_content_addressed_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    write_gate: Tensor,
    *,
    state: AssociativeMemoryState | None = None,
    epsilon: float = 1e-6,
) -> tuple[Tensor, AssociativeMemoryState]:
    """Read a decayed content-addressable memory at every causal position.

    Shapes:
      query/key: [batch, time, heads, key_dim], non-negative features.
      value:     [batch, time, heads, value_dim].
      decay and write_gate: [batch, time, heads], values in [0, 1].

    The state transition is
      M_t = decay_t * M_(t-1) + write_t * key_t outer value_t
      z_t = decay_t * z_(t-1) + write_t * key_t
      read_t = query_t^T M_t / (query_t^T z_t + epsilon)

    The rank-one write is an additive term in an affine recurrence. Flattening
    each head's K x V matrix lets the existing associative prefix scan compute
    every prefix without a Python loop over token positions. A language-model
    caller may use the state at position t to predict token t+1.
    """
    tensors = (query, key, value, decay, write_gate)
    if any(not torch.is_tensor(item) for item in tensors):
        raise TypeError("query, key, value, decay and write_gate must be tensors")
    if query.ndim != 4 or key.shape != query.shape:
        raise ValueError("query and key must have matching [batch,time,heads,key_dim] shapes")
    if value.ndim != 4 or value.shape[:3] != query.shape[:3]:
        raise ValueError("value must have [batch,time,heads,value_dim] shape")
    expected_gate_shape = query.shape[:3]
    if decay.shape != expected_gate_shape or write_gate.shape != expected_gate_shape:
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

    if state is None:
        initial_memory = query.new_zeros((batch, heads, key_dim, value_dim))
        initial_normalizer = query.new_zeros((batch, heads, key_dim))
    else:
        if not isinstance(state, AssociativeMemoryState):
            raise TypeError("state must be AssociativeMemoryState or None")
        if state.memory.shape != (batch, heads, key_dim, value_dim):
            raise ValueError("memory state shape does not match current inputs")
        if state.normalizer.shape != (batch, heads, key_dim):
            raise ValueError("normalizer state shape does not match current inputs")
        if (
            state.memory.device != query.device
            or state.normalizer.device != query.device
            or state.memory.dtype != query.dtype
            or state.normalizer.dtype != query.dtype
        ):
            raise ValueError("memory state must share input device and dtype")
        if not torch.is_tensor(state.memory) or not torch.is_tensor(state.normalizer):
            raise TypeError("memory state fields must be tensors")
        if not bool(torch.isfinite(state.memory).all()) or not bool(
            torch.isfinite(state.normalizer).all()
        ):
            raise ValueError("memory state must contain only finite values")
        if bool(torch.any(state.normalizer < 0)):
            raise ValueError("memory normalizer state must be non-negative")
        initial_memory = state.memory
        initial_normalizer = state.normalizer

    # A rank-one key/value write; each head has one scalar retention factor.
    write = write_gate.unsqueeze(-1).unsqueeze(-1)
    memory_drive = key.unsqueeze(-1) * value.unsqueeze(-2) * write
    memory_decay = decay.unsqueeze(-1).unsqueeze(-1).expand_as(memory_drive)
    memory_history, memory_final = causal_affine_parallel_scan(
        memory_decay.reshape(batch, time, heads * key_dim * value_dim),
        memory_drive.reshape(batch, time, heads * key_dim * value_dim),
        initial_memory.reshape(batch, heads * key_dim * value_dim),
    )
    memory_history = memory_history.reshape(batch, time, heads, key_dim, value_dim)
    memory_final = memory_final.reshape(batch, heads, key_dim, value_dim)

    normalizer_drive = key * write_gate.unsqueeze(-1)
    normalizer_decay = decay.unsqueeze(-1).expand_as(normalizer_drive)
    normalizer_history, normalizer_final = causal_affine_parallel_scan(
        normalizer_decay.reshape(batch, time, heads * key_dim),
        normalizer_drive.reshape(batch, time, heads * key_dim),
        initial_normalizer.reshape(batch, heads * key_dim),
    )
    normalizer_history = normalizer_history.reshape(batch, time, heads, key_dim)
    normalizer_final = normalizer_final.reshape(batch, heads, key_dim)

    numerator = torch.einsum("bthk,bthkv->bthv", query, memory_history)
    denominator = torch.einsum("bthk,bthk->bth", query, normalizer_history)
    retrieved = numerator / denominator.unsqueeze(-1).clamp_min(float(epsilon))

    return retrieved, AssociativeMemoryState(
        memory=memory_final,
        normalizer=normalizer_final,
    )


class CausalContentAddressableMemory(nn.Module):
    """Input-selective, multi-head fast-weight memory with parallel prefix scan.

    This module is intended as a content-retrieval side path beside the native
    CPG-EI state mixer. It does not use full pairwise token attention.
    """

    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 2,
        key_dim: int = 8,
        value_dim: int = 16,
        decay_min: float = 0.90,
        decay_max: float = 0.999,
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

        initial_ratio = (0.97 - self.decay_min) / (self.decay_max - self.decay_min)
        initial_logit = math.log(initial_ratio / (1.0 - initial_ratio))
        nn.init.zeros_(self.decay_projection.weight)
        nn.init.constant_(self.decay_projection.bias, initial_logit)

    def forward(
        self,
        inputs: Tensor,
        state: AssociativeMemoryState | None = None,
    ) -> tuple[Tensor, AssociativeMemoryState]:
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

        retrieved, next_state = causal_content_addressed_scan(
            query,
            key,
            value,
            decay,
            write_gate,
            state=state,
            epsilon=self.epsilon,
        )
        flattened = retrieved.reshape(batch, time, self.heads * self.value_dim)
        context = torch.tanh(self.output_projection(flattened))
        output = torch.sigmoid(self.output_gate(inputs)) * context
        return output, next_state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


@dataclass(frozen=True)
class DeltaRuleMemoryState:
    """Resumable fast-weight matrix for the sequential delta-rule memory."""

    memory: Tensor


def causal_delta_rule_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    write_gate: Tensor,
    *,
    state: DeltaRuleMemoryState | None = None,
    epsilon: float = 1e-6,
) -> tuple[Tensor, DeltaRuleMemoryState]:
    """Sequential delta-rule memory with key-selective error-correcting writes.

    For each token:
      M_bar = decay_t * M_(t-1)
      prediction = key_t^T M_bar
      M_t = M_bar + beta_t * key_t outer
             (value_t - prediction) / ||key_t||_2^2
      read_t = query_t^T M_t

    Unlike additive fast-weight accumulation, a repeated key with beta=1 and
    decay=1 writes the new value over the old key-associated value (for an
    identical key vector). This transition is not a diagonal affine map, so
    this reference implementation uses an explicit recurrent time loop rather
    than claiming the existing diagonal prefix scan can evaluate it.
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

    expected = (batch, heads, key_dim, value_dim)
    if state is None:
        memory = query.new_zeros(expected)
    else:
        if not isinstance(state, DeltaRuleMemoryState):
            raise TypeError("state must be DeltaRuleMemoryState or None")
        if not torch.is_tensor(state.memory):
            raise TypeError("memory state must be a tensor")
        if state.memory.shape != expected:
            raise ValueError("delta-rule memory state shape does not match current inputs")
        if state.memory.dtype != query.dtype or state.memory.device != query.device:
            raise ValueError("delta-rule memory state must share input dtype and device")
        if not bool(torch.isfinite(state.memory).all()):
            raise ValueError("delta-rule memory state must contain only finite values")
        memory = state.memory

    outputs = []
    for position in range(time):
        query_t = query[:, position]
        key_t = key[:, position]
        value_t = value[:, position]
        decay_t = decay[:, position].unsqueeze(-1).unsqueeze(-1)
        beta_t = write_gate[:, position]
        decayed = memory * decay_t
        predicted = torch.einsum("bhk,bhkv->bhv", key_t, decayed)
        residual = value_t - predicted
        key_norm_sq = key_t.square().sum(dim=-1).clamp_min(float(epsilon))
        correction = torch.einsum("bhk,bhv->bhkv", key_t, residual)
        correction = correction / key_norm_sq.unsqueeze(-1).unsqueeze(-1)
        memory = decayed + beta_t.unsqueeze(-1).unsqueeze(-1) * correction
        outputs.append(torch.einsum("bhk,bhkv->bhv", query_t, memory))

    return torch.stack(outputs, dim=1), DeltaRuleMemoryState(memory=memory)


class CausalDeltaRuleMemory(nn.Module):
    """Learned sequential delta-rule memory; explicit overwrite/update baseline."""

    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 1,
        key_dim: int = 16,
        value_dim: int = 8,
        decay_min: float = 0.90,
        decay_max: float = 0.999,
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
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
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

        initial_ratio = (0.97 - self.decay_min) / (self.decay_max - self.decay_min)
        initial_logit = math.log(initial_ratio / (1.0 - initial_ratio))
        nn.init.zeros_(self.decay_projection.weight)
        nn.init.constant_(self.decay_projection.bias, initial_logit)

    def forward(
        self,
        inputs: Tensor,
        state: DeltaRuleMemoryState | None = None,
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
            query, key, value, decay, write_gate, state=state, epsilon=self.epsilon,
        )
        flattened = retrieved.reshape(batch, time, self.heads * self.value_dim)
        context = torch.tanh(self.output_projection(flattened))
        output = torch.sigmoid(self.output_gate(inputs)) * context
        return output, next_state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
