"""Role-conditioned latent memory policy for ANC specialist collaboration.

The module provides differentiable retrieval, gated writes, and a halting
signal. It is a trainable primitive; task-level reward/feedback optimization
is supplied by a future experiment loop.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ANCRoleMemoryPolicy(nn.Module):
    def __init__(self, width: int, num_roles: int, max_slots: int = 32) -> None:
        super().__init__()
        for name, value, minimum in (
            ("width", width, 8), ("num_roles", num_roles, 1),
            ("max_slots", max_slots, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.width = width
        self.num_roles = num_roles
        self.max_slots = max_slots
        self.role_embedding = nn.Embedding(num_roles, width)
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.query_key = nn.Linear(width * 2, width, bias=False)
        self.memory_key = nn.Linear(width, width, bias=False)
        self.memory_value = nn.Linear(width, width, bias=False)
        self.write_gate = nn.Linear(width * 3, 1)
        self.write_cell = nn.GRUCell(width * 2, width)
        self.halt = nn.Sequential(
            nn.Linear(width * 3, width), nn.Tanh(), nn.Linear(width, 1)
        )

    def forward(
        self,
        query: Tensor,
        role_ids: Tensor,
        memory: Tensor,
        memory_mask: Tensor | None = None,
        write_candidate: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if query.ndim != 2 or query.shape[-1] != self.width:
            raise ValueError("query must have shape [batch, width]")
        batch = query.shape[0]
        if memory.ndim != 3 or memory.shape[0] != batch or memory.shape[-1] != self.width:
            raise ValueError("memory must have shape [batch, slots, width]")
        slots = memory.shape[1]
        if slots < 1 or slots > self.max_slots:
            raise ValueError("memory slot count is outside configured bounds")
        if role_ids.shape != (batch,) or role_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("role_ids must be an integer tensor with shape [batch]")
        if role_ids.numel() and (int(role_ids.min()) < 0 or int(role_ids.max()) >= self.num_roles):
            raise ValueError("role_ids contain an unknown role")
        if not torch.isfinite(query).all() or not torch.isfinite(memory).all():
            raise ValueError("query or memory contains non-finite values")
        if memory_mask is None:
            memory_mask = torch.ones((batch, slots), dtype=torch.bool, device=memory.device)
        elif memory_mask.shape != (batch, slots) or memory_mask.dtype != torch.bool:
            raise ValueError("memory_mask must be bool with shape [batch, slots]")
        else:
            memory_mask = memory_mask.to(memory.device)
        if not memory_mask.any(dim=1).all():
            raise ValueError("each item must have at least one readable memory slot")

        if write_candidate is None:
            write_candidate = query
        if write_candidate.shape != (batch, self.width):
            raise ValueError("write_candidate must have shape [batch, width]")
        if not torch.isfinite(write_candidate).all():
            raise ValueError("write_candidate contains non-finite values")

        role = self.role_embedding(role_ids.to(query.device))
        q = self.query_key(torch.cat((self.query_norm(query), role), dim=-1))
        mem = self.memory_norm(memory)
        keys = self.memory_key(mem)
        values = self.memory_value(mem)
        scores = torch.einsum("bd,bnd->bn", q, keys) / math.sqrt(self.width)
        scores = scores.masked_fill(~memory_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        retrieved = torch.einsum("bn,bnd->bd", weights, values)

        gate = torch.sigmoid(self.write_gate(torch.cat(
            (role, retrieved, write_candidate), dim=-1
        )))
        write_input = torch.cat((role, write_candidate), dim=-1)
        slot_scores = torch.einsum(
            "bd,bnd->bn", self.memory_key(write_candidate + role), keys
        ) / math.sqrt(self.width)
        slot_scores = slot_scores.masked_fill(~memory_mask, torch.finfo(slot_scores.dtype).min)
        write_index = slot_scores.argmax(dim=-1)
        selected = memory[torch.arange(batch, device=memory.device), write_index]
        updated = self.write_cell(write_input, selected)
        updated = gate * updated + (1.0 - gate) * selected
        next_memory = memory.clone()
        next_memory[torch.arange(batch, device=memory.device), write_index] = updated

        halt_probability = torch.sigmoid(self.halt(torch.cat(
            (query, role, retrieved), dim=-1
        ))).squeeze(-1)
        return {
            "retrieved": retrieved,
            "retrieval_weights": weights,
            "next_memory": next_memory,
            "write_gate": gate.squeeze(-1),
            "write_index": write_index,
            "halt_probability": halt_probability,
        }
