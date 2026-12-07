"""Causal Gated DeltaNet-2 and Integral-Gated-DeltaNet-2 references.

The fast update follows the GDN-2/KDA family: channel-wise key-axis decay,
channel-wise key erase, and channel-wise value write. The Integral variant
maintains a gated exponential trace of the updated fast state.

These are transparent PyTorch recurrent references for correctness and
mechanism studies. They are not chunkwise/Triton kernels and make no throughput
claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class GDN2MemoryState:
    memory: Tensor


@dataclass(frozen=True)
class IntegralGDN2MemoryState:
    fast: Tensor
    integral: Tensor


def _validate_inputs(query, key, value, decay, erase_gate, write_gate, write_mask):
    tensors = (query, key, value, decay, erase_gate, write_gate)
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
    key_gate_shape = (batch, time, heads, key_dim)
    value_gate_shape = (batch, time, heads, value_dim)
    if decay.shape != key_gate_shape or erase_gate.shape != key_gate_shape:
        raise ValueError("decay and erase_gate must have [batch,time,heads,key_dim] shape")
    if write_gate.shape != value_gate_shape:
        raise ValueError("write_gate must have [batch,time,heads,value_dim] shape")
    if any(not torch.is_floating_point(item) for item in tensors):
        raise TypeError("all memory inputs must use floating point dtypes")
    if any(item.dtype != query.dtype or item.device != query.device for item in tensors):
        raise ValueError("all memory inputs must share dtype and device")
    if any(not bool(torch.isfinite(item).all()) for item in tensors):
        raise ValueError("memory inputs must contain only finite values")
    for name, gate in (("decay", decay), ("erase_gate", erase_gate), ("write_gate", write_gate)):
        if bool(torch.any(gate < 0)) or bool(torch.any(gate > 1)):
            raise ValueError(f"{name} must be in [0, 1]")
    if write_mask is None:
        active = torch.ones((batch, time), dtype=torch.bool, device=query.device)
    else:
        if not torch.is_tensor(write_mask) or write_mask.dtype != torch.bool:
            raise TypeError("write_mask must be a boolean tensor")
        if write_mask.shape != (batch, time) or write_mask.device != query.device:
            raise ValueError("write_mask must have [batch,time] shape on the input device")
        active = write_mask
    return batch, time, heads, key_dim, value_dim, active


def _initial_memory(state, shape, reference):
    if state is None:
        return reference.new_zeros(shape)
    if not isinstance(state, GDN2MemoryState):
        raise TypeError("state must be GDN2MemoryState or None")
    memory = state.memory
    if not torch.is_tensor(memory) or memory.shape != shape:
        raise ValueError("memory state shape does not match current inputs")
    if memory.device != reference.device or memory.dtype != reference.dtype:
        raise ValueError("memory state must share input device and dtype")
    if not bool(torch.isfinite(memory).all()):
        raise ValueError("memory state must contain only finite values")
    return memory


def causal_gdn2_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    erase_gate: Tensor,
    write_gate: Tensor,
    *,
    state: GDN2MemoryState | None = None,
    write_mask: Tensor | None = None,
) -> tuple[Tensor, GDN2MemoryState]:
    """Run GDN-2's channel-wise recurrent update and read the updated state.

    State is [B,H,K,V]. Per position:
      S <- decay[:,K] * S
      erased = (erase_gate[:,K] * key)^T S
      S <- S + key * (write_gate[:,V] * value - erased)^T

    A false write_mask position disables decay, erase and write but still reads
    the unchanged state. q/k need not be non-negative; normalization is the
    caller's responsibility.
    """
    batch, time, heads, key_dim, value_dim, active = _validate_inputs(
        query, key, value, decay, erase_gate, write_gate, write_mask,
    )
    memory = _initial_memory(
        state, (batch, heads, key_dim, value_dim), query,
    )
    outputs = []
    for position in range(time):
        enabled = active[:, position].view(batch, 1, 1)
        current_decay = torch.where(
            enabled, decay[:, position], torch.ones_like(decay[:, position]),
        )
        current_erase = erase_gate[:, position] * enabled.to(query.dtype)
        current_write = write_gate[:, position] * enabled.to(query.dtype)

        memory = memory * current_decay.unsqueeze(-1)
        erase_key = key[:, position] * current_erase
        erased_value = torch.einsum("bhk,bhkv->bhv", erase_key, memory)
        written_value = value[:, position] * current_write
        memory = memory + key[:, position].unsqueeze(-1) * (
            written_value - erased_value
        ).unsqueeze(-2)
        outputs.append(torch.einsum("bhk,bhkv->bhv", query[:, position], memory))

    return torch.stack(outputs, dim=1), GDN2MemoryState(memory=memory)


def causal_integral_gdn2_scan(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    erase_gate: Tensor,
    write_gate: Tensor,
    integration_gate: Tensor,
    read_gate: Tensor,
    *,
    state: IntegralGDN2MemoryState | None = None,
    write_mask: Tensor | None = None,
) -> tuple[Tensor, IntegralGDN2MemoryState]:
    """GDN-2 fast state plus channel-wise integral of its updated state.

    integration_gate/read_gate: [B,T,H,K] in [0,1].
    X_t = lambda_t * S_t + (1-lambda_t) * X_(t-1)
    o_t = (gamma_t*q_t)^T S_t + ((1-gamma_t)*q_t)^T X_t
    """
    batch, time, heads, key_dim, value_dim, active = _validate_inputs(
        query, key, value, decay, erase_gate, write_gate, write_mask,
    )
    gate_shape = (batch, time, heads, key_dim)
    for name, gate in (("integration_gate", integration_gate), ("read_gate", read_gate)):
        if not torch.is_tensor(gate) or gate.shape != gate_shape:
            raise ValueError(f"{name} must have [batch,time,heads,key_dim] shape")
        if gate.dtype != query.dtype or gate.device != query.device:
            raise ValueError(f"{name} must share input dtype and device")
        if not bool(torch.isfinite(gate).all()):
            raise ValueError(f"{name} must contain only finite values")
        if bool(torch.any(gate < 0)) or bool(torch.any(gate > 1)):
            raise ValueError(f"{name} must be in [0, 1]")

    shape = (batch, heads, key_dim, value_dim)
    if state is None:
        fast = query.new_zeros(shape)
        integral = query.new_zeros(shape)
    else:
        if not isinstance(state, IntegralGDN2MemoryState):
            raise TypeError("state must be IntegralGDN2MemoryState or None")
        for name, tensor in (("fast", state.fast), ("integral", state.integral)):
            if not torch.is_tensor(tensor) or tensor.shape != shape:
                raise ValueError(f"{name} memory state shape does not match current inputs")
            if tensor.device != query.device or tensor.dtype != query.dtype:
                raise ValueError(f"{name} memory state must share input device and dtype")
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} memory state must contain only finite values")
        fast, integral = state.fast, state.integral

    outputs = []
    for position in range(time):
        enabled = active[:, position].view(batch, 1, 1)
        enabled4 = enabled.unsqueeze(-1)
        current_decay = torch.where(
            enabled, decay[:, position], torch.ones_like(decay[:, position]),
        )
        current_erase = erase_gate[:, position] * enabled.to(query.dtype)
        current_write = write_gate[:, position] * enabled.to(query.dtype)

        fast = fast * current_decay.unsqueeze(-1)
        erase_key = key[:, position] * current_erase
        erased_value = torch.einsum("bhk,bhkv->bhv", erase_key, fast)
        written_value = value[:, position] * current_write
        fast = fast + key[:, position].unsqueeze(-1) * (
            written_value - erased_value
        ).unsqueeze(-2)

        candidate_integral = (
            integration_gate[:, position].unsqueeze(-1) * fast
            + (1.0 - integration_gate[:, position]).unsqueeze(-1) * integral
        )
        integral = torch.where(enabled4, candidate_integral, integral)

        gamma = read_gate[:, position]
        fast_read = torch.einsum(
            "bhk,bhkv->bhv", query[:, position] * gamma, fast,
        )
        slow_read = torch.einsum(
            "bhk,bhkv->bhv", query[:, position] * (1.0 - gamma), integral,
        )
        outputs.append(fast_read + slow_read)

    return torch.stack(outputs, dim=1), IntegralGDN2MemoryState(
        fast=fast, integral=integral,
    )


class _GDN2ProjectionBase(nn.Module):
    def __init__(
        self,
        d_model: int,
        *,
        heads: int,
        key_dim: int,
        value_dim: int,
        initial_decay: float,
        decay_style: str,
    ) -> None:
        super().__init__()
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (d_model, heads, key_dim, value_dim)
        ):
            raise ValueError("d_model, heads, key_dim and value_dim must be positive integers")
        if isinstance(initial_decay, bool) or not isinstance(initial_decay, (int, float)):
            raise ValueError("initial_decay must be finite and in (0,1)")
        if not math.isfinite(initial_decay) or not 0.0 < initial_decay < 1.0:
            raise ValueError("initial_decay must be finite and in (0,1)")
        if decay_style not in ("uniform", "fla_lowrank"):
            raise ValueError("decay_style must be 'uniform' or 'fla_lowrank'")
        self.d_model = d_model
        self.heads = heads
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.decay_style = decay_style

        self.query_projection = nn.Linear(d_model, heads * key_dim)
        self.key_projection = nn.Linear(d_model, heads * key_dim)
        self.value_projection = nn.Linear(d_model, heads * value_dim)
        if decay_style == "uniform":
            self.decay_projection = nn.Linear(d_model, heads * key_dim)
            self.decay_log_scale = nn.Parameter(torch.zeros(heads, key_dim))
        else:
            # FLA-inspired KDA/GDN-2 decay path: low-rank projection through
            # value_dim, per-head A_log and per-key-channel log-uniform dt.
            self.decay_projection = nn.Sequential(
                nn.Linear(d_model, value_dim, bias=False),
                nn.Linear(value_dim, heads * key_dim, bias=False),
            )
            self.A_log = nn.Parameter(
                torch.log(torch.empty(heads, dtype=torch.float32).uniform_(1.0, 16.0))
            )
            dt = torch.exp(
                torch.rand(heads, key_dim, dtype=torch.float32)
                * (math.log(0.1) - math.log(0.001))
                + math.log(0.001)
            )
            inverse_dt = dt + torch.log(-torch.expm1(-dt))
            self.dt_bias = nn.Parameter(inverse_dt)

        self.erase_projection = nn.Linear(d_model, heads * key_dim)
        self.write_projection = nn.Linear(d_model, heads * value_dim)
        self.output_projection = nn.Linear(heads * value_dim, d_model)
        self.output_gate = nn.Linear(d_model, d_model)

        if decay_style == "uniform":
            inverse_softplus = math.log(math.expm1(-math.log(initial_decay)))
            nn.init.zeros_(self.decay_projection.weight)
            nn.init.constant_(self.decay_projection.bias, inverse_softplus)

    def _project_inputs(self, inputs: Tensor) -> tuple[Tensor, ...]:
        if not torch.is_tensor(inputs) or inputs.ndim != 3:
            raise ValueError("inputs must have [batch,time,d_model] shape")
        if inputs.shape[0] < 1 or inputs.shape[1] < 1 or inputs.shape[-1] != self.d_model:
            raise ValueError("inputs must have non-empty [batch,time,d_model] shape")
        if not torch.is_floating_point(inputs) or not bool(torch.isfinite(inputs).all()):
            raise ValueError("inputs must be finite floating point values")
        batch, time, _ = inputs.shape
        query = F.normalize(
            self.query_projection(inputs).view(batch, time, self.heads, self.key_dim),
            p=2, dim=-1, eps=1e-6,
        ) * (self.key_dim ** -0.5)
        key = F.normalize(
            self.key_projection(inputs).view(batch, time, self.heads, self.key_dim),
            p=2, dim=-1, eps=1e-6,
        )
        value = torch.tanh(
            self.value_projection(inputs).view(batch, time, self.heads, self.value_dim)
        )
        raw_decay = self.decay_projection(inputs).view(
            batch, time, self.heads, self.key_dim
        )
        if self.decay_style == "uniform":
            decay = torch.exp(
                -torch.exp(self.decay_log_scale).view(1, 1, self.heads, self.key_dim)
                * F.softplus(raw_decay)
            )
        else:
            decay = torch.exp(
                -torch.exp(self.A_log).view(1, 1, self.heads, 1)
                * F.softplus(
                    raw_decay + self.dt_bias.view(1, 1, self.heads, self.key_dim)
                )
            )
        erase_gate = torch.sigmoid(
            self.erase_projection(inputs).view(batch, time, self.heads, self.key_dim)
        )
        write_gate = torch.sigmoid(
            self.write_projection(inputs).view(batch, time, self.heads, self.value_dim)
        )
        return query, key, value, decay, erase_gate, write_gate

    def _finish(self, inputs: Tensor, retrieved: Tensor) -> Tensor:
        batch, time, _ = inputs.shape
        context = torch.tanh(self.output_projection(
            retrieved.reshape(batch, time, self.heads * self.value_dim)
        ))
        return torch.sigmoid(self.output_gate(inputs)) * context

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class CausalGDN2Memory(_GDN2ProjectionBase):
    """Trainable GDN-2-style recurrent fast-weight memory reference."""
    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 1,
        key_dim: int = 16,
        value_dim: int = 8,
        initial_decay: float = 0.99,
        decay_style: str = "uniform",
    ) -> None:
        super().__init__(
            d_model, heads=heads, key_dim=key_dim, value_dim=value_dim,
            initial_decay=initial_decay, decay_style=decay_style,
        )

    def forward(
        self,
        inputs: Tensor,
        state: GDN2MemoryState | None = None,
        write_mask: Tensor | None = None,
    ) -> tuple[Tensor, GDN2MemoryState]:
        query, key, value, decay, erase, write = self._project_inputs(inputs)
        retrieved, next_state = causal_gdn2_scan(
            query, key, value, decay, erase, write, state=state, write_mask=write_mask,
        )
        return self._finish(inputs, retrieved), next_state


class CausalIntegralGDN2Memory(_GDN2ProjectionBase):
    """Integral memory whose fast recurrence uses channel-wise GDN-2 updates."""
    def __init__(
        self,
        d_model: int,
        *,
        heads: int = 1,
        key_dim: int = 16,
        value_dim: int = 8,
        initial_decay: float = 0.99,
        decay_style: str = "uniform",
    ) -> None:
        super().__init__(
            d_model, heads=heads, key_dim=key_dim, value_dim=value_dim,
            initial_decay=initial_decay, decay_style=decay_style,
        )
        self.integration_projection = nn.Linear(d_model, heads * key_dim)
        self.read_projection = nn.Linear(d_model, heads * key_dim)
        paper_gate_bias = math.log(math.expm1(-math.log1p(-1.0 / 1024.0)))
        nn.init.zeros_(self.integration_projection.weight)
        nn.init.constant_(self.integration_projection.bias, paper_gate_bias)
        nn.init.zeros_(self.read_projection.weight)
        nn.init.constant_(self.read_projection.bias, paper_gate_bias)

    def forward(
        self,
        inputs: Tensor,
        state: IntegralGDN2MemoryState | None = None,
        write_mask: Tensor | None = None,
    ) -> tuple[Tensor, IntegralGDN2MemoryState]:
        query, key, value, decay, erase, write = self._project_inputs(inputs)
        batch, time, _ = inputs.shape
        integration_logits = self.integration_projection(inputs).view(
            batch, time, self.heads, self.key_dim
        )
        read_logits = self.read_projection(inputs).view(
            batch, time, self.heads, self.key_dim
        )
        integration = 1.0 - torch.exp(-F.softplus(integration_logits))
        read = torch.exp(-F.softplus(read_logits))
        retrieved, next_state = causal_integral_gdn2_scan(
            query, key, value, decay, erase, write, integration, read,
            state=state, write_mask=write_mask,
        )
        return self._finish(inputs, retrieved), next_state
