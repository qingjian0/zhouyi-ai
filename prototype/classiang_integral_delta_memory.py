"""Reference Integral DeltaNet-style recurrent memory for Classiang.

This is a small, framework-native recurrence intended for correctness tests and
mechanism comparisons. It is not the upstream chunkwise/Triton implementation
and makes no throughput claim.

The fast state uses the repository's normalized-key delta update. The integral
state tracks a per-key-channel exponential average of the *updated fast state*:
    X_t = lambda_t[:, :, :, None] * S_t
        + (1 - lambda_t[:, :, :, None]) * X_{t-1}
The read splits query channels between the fast and integral states.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class IntegralDeltaMemoryState:
    fast: Tensor
    integral: Tensor


def causal_integral_delta_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    write_gate: Tensor,
    integration_gate: Tensor,
    read_gate: Tensor,
    *,
    state: IntegralDeltaMemoryState | None = None,
    write_mask: Tensor | None = None,
    epsilon: float = 1e-6,
) -> tuple[Tensor, IntegralDeltaMemoryState]:
    """Run causal fast-delta plus integral-state recurrence.

    query/key: [B,T,H,K], non-negative; value: [B,T,H,V].
    decay/write_gate: [B,T,H]; integration_gate/read_gate: [B,T,H,K].
    A false write_mask position is read-only and preserves both states exactly.
    """
    tensors = (query, key, value, decay, write_gate, integration_gate, read_gate)
    if any(not torch.is_tensor(item) for item in tensors):
        raise TypeError("all memory inputs must be tensors")
    if query.ndim != 4 or key.shape != query.shape:
        raise ValueError("query and key must have matching [batch,time,heads,key_dim] shapes")
    if value.ndim != 4 or value.shape[:3] != query.shape[:3]:
        raise ValueError("value must have [batch,time,heads,value_dim] shape")
    batch, time, heads, key_dim = query.shape
    value_dim = value.shape[-1]
    if min(batch, time, heads, key_dim, value_dim) < 1:
        raise ValueError("all memory dimensions must be positive")
    if decay.shape != (batch, time, heads) or write_gate.shape != decay.shape:
        raise ValueError("decay and write_gate must have [batch,time,heads] shape")
    gate_shape = (batch, time, heads, key_dim)
    if integration_gate.shape != gate_shape or read_gate.shape != gate_shape:
        raise ValueError("integration_gate and read_gate must have [batch,time,heads,key_dim] shape")
    if any(not torch.is_floating_point(item) for item in tensors):
        raise TypeError("all memory inputs must use floating point dtypes")
    if any(item.dtype != query.dtype or item.device != query.device for item in tensors):
        raise ValueError("all memory inputs must share dtype and device")
    if any(not bool(torch.isfinite(item).all()) for item in tensors):
        raise ValueError("memory inputs must contain only finite values")
    if bool(torch.any(query < 0)) or bool(torch.any(key < 0)):
        raise ValueError("query and key features must be non-negative")
    for name, gate in (("decay", decay), ("write_gate", write_gate),
                       ("integration_gate", integration_gate), ("read_gate", read_gate)):
        if bool(torch.any(gate < 0)) or bool(torch.any(gate > 1)):
            raise ValueError(f"{name} must be in [0, 1]")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be a finite positive number")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite positive number")

    if write_mask is None:
        active = torch.ones((batch, time), dtype=torch.bool, device=query.device)
    else:
        if not torch.is_tensor(write_mask) or write_mask.dtype != torch.bool:
            raise TypeError("write_mask must be a boolean tensor")
        if write_mask.shape != (batch, time) or write_mask.device != query.device:
            raise ValueError("write_mask must have [batch,time] shape on the input device")
        active = write_mask

    expected_state_shape = (batch, heads, key_dim, value_dim)
    if state is None:
        fast = query.new_zeros(expected_state_shape)
        integral = query.new_zeros(expected_state_shape)
    else:
        if not isinstance(state, IntegralDeltaMemoryState):
            raise TypeError("state must be IntegralDeltaMemoryState or None")
        for name, tensor in (("fast", state.fast), ("integral", state.integral)):
            if not torch.is_tensor(tensor) or tensor.shape != expected_state_shape:
                raise ValueError(f"{name} memory state shape does not match current inputs")
            if tensor.device != query.device or tensor.dtype != query.dtype:
                raise ValueError(f"{name} memory state must share input device and dtype")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} memory state must contain only finite values")
        fast, integral = state.fast, state.integral

    outputs = []
    for position in range(time):
        current_active = active[:, position].view(batch, 1, 1, 1)
        current_decay = torch.where(
            active[:, position].unsqueeze(-1), decay[:, position],
            torch.ones_like(decay[:, position]),
        ).unsqueeze(-1).unsqueeze(-1)
        fast = fast * current_decay

        current_key = key[:, position]
        current_value = value[:, position]
        prior = torch.einsum("bhk,bhkv->bhv", current_key, fast)
        residual = current_value - prior
        key_norm = current_key.square().sum(dim=-1).clamp_min(float(epsilon))
        active_write = (
            write_gate[:, position] * active[:, position].to(write_gate.dtype).unsqueeze(-1)
        ).unsqueeze(-1)
        fast = fast + (
            current_key.unsqueeze(-1) * residual.unsqueeze(-2)
            * (active_write / key_norm.unsqueeze(-1)).unsqueeze(-1)
        )

        candidate_integral = (
            integration_gate[:, position].unsqueeze(-1) * fast
            + (1.0 - integration_gate[:, position]).unsqueeze(-1) * integral
        )
        integral = torch.where(current_active, candidate_integral, integral)

        fast_query = query[:, position] * read_gate[:, position]
        slow_query = query[:, position] * (1.0 - read_gate[:, position])
        fast_read = torch.einsum("bhk,bhkv->bhv", fast_query, fast)
        slow_read = torch.einsum("bhk,bhkv->bhv", slow_query, integral)
        outputs.append(fast_read + slow_read)

    return torch.stack(outputs, dim=1), IntegralDeltaMemoryState(fast=fast, integral=integral)


class CausalIntegralDeltaMemory(nn.Module):
    """Trainable projection wrapper around the Integral Delta recurrence."""

    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 1,
        key_dim: int = 16,
        value_dim: int = 8,
        decay_min: float = 0.80,
        decay_max: float = 0.999,
        initial_decay: float = 0.95,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (d_model, heads, key_dim, value_dim)):
            raise ValueError("d_model, heads, key_dim and value_dim must be positive integers")
        if not all(math.isfinite(v) for v in (decay_min, decay_max, initial_decay)):
            raise ValueError("decay values must be finite")
        if not 0.0 < decay_min < initial_decay < decay_max < 1.0:
            raise ValueError("decay must satisfy 0 < min < initial < max < 1")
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
        self.integration_projection = nn.Linear(d_model, heads * key_dim)
        self.read_projection = nn.Linear(d_model, heads * key_dim)
        self.output_projection = nn.Linear(heads * value_dim, d_model)
        self.output_gate = nn.Linear(d_model, d_model)

        ratio = (initial_decay - decay_min) / (decay_max - decay_min)
        nn.init.zeros_(self.decay_projection.weight)
        nn.init.constant_(self.decay_projection.bias, math.log(ratio / (1.0 - ratio)))
        nn.init.zeros_(self.integration_projection.weight)
        # The paper initializes both slow-path contributions near 1/1024:
        # lambda = 1 - exp(-softplus(b)), 1 - gamma = 1 - exp(-softplus(b)).
        paper_gate_bias = math.log(math.expm1(-math.log1p(-1.0 / 1024.0)))
        nn.init.constant_(self.integration_projection.bias, paper_gate_bias)
        nn.init.zeros_(self.read_projection.weight)
        nn.init.constant_(self.read_projection.bias, paper_gate_bias)

    def forward(
        self,
        inputs: Tensor,
        state: IntegralDeltaMemoryState | None = None,
        write_mask: Tensor | None = None,
    ) -> tuple[Tensor, IntegralDeltaMemoryState]:
        if not torch.is_tensor(inputs) or inputs.ndim != 3:
            raise ValueError("inputs must have [batch,time,d_model] shape")
        if inputs.shape[0] < 1 or inputs.shape[1] < 1 or inputs.shape[-1] != self.d_model:
            raise ValueError("inputs must have non-empty [batch,time,d_model] shape")
        if not torch.is_floating_point(inputs) or not bool(torch.isfinite(inputs).all()):
            raise ValueError("inputs must be finite floating point values")

        batch, time, _ = inputs.shape
        query = F.softmax(self.query_projection(inputs).view(batch, time, self.heads, self.key_dim), dim=-1)
        key = F.softmax(self.key_projection(inputs).view(batch, time, self.heads, self.key_dim), dim=-1)
        value = torch.tanh(self.value_projection(inputs).view(batch, time, self.heads, self.value_dim))
        decay = self.decay_min + (self.decay_max - self.decay_min) * torch.sigmoid(
            self.decay_projection(inputs)
        )
        write_gate = torch.sigmoid(self.write_projection(inputs))
        integration_logits = self.integration_projection(inputs).view(
            batch, time, self.heads, self.key_dim
        )
        read_logits = self.read_projection(inputs).view(
            batch, time, self.heads, self.key_dim
        )
        # Match the paper's bounded parameterization: lambda starts small so
        # the integral state accumulates a long history; gamma starts near one
        # so the fast delta state initially dominates readout.
        integration_gate = 1.0 - torch.exp(-F.softplus(integration_logits))
        read_gate = torch.exp(-F.softplus(read_logits))
        retrieved, next_state = causal_integral_delta_scan(
            query, key, value, decay, write_gate, integration_gate, read_gate,
            state=state, write_mask=write_mask, epsilon=self.epsilon,
        )
        context = torch.tanh(self.output_projection(
            retrieved.reshape(batch, time, self.heads * self.value_dim)
        ))
        output = torch.sigmoid(self.output_gate(inputs)) * context
        return output, next_state

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
