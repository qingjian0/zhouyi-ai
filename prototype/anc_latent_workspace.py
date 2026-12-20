"""Shared latent workspace for native ANC specialist collaboration.

This module exchanges continuous representations rather than serializing
specialist messages to text. It is a trainable workspace primitive, not a
claim that independent specialist policies or AGI have been implemented.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class ANCLatentWorkspace(nn.Module):
    """Iteratively fuse masked specialist states into a shared slot memory."""

    def __init__(self, width: int, slots: int = 4, rounds: int = 2) -> None:
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width < 8:
            raise ValueError("width must be an integer >= 8")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError("slots must be a positive integer")
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        self.width, self.slots, self.rounds = width, slots, rounds
        self.agent_norm = nn.LayerNorm(width)
        self.slot_norm = nn.LayerNorm(width)
        self.agent_key = nn.Linear(width, width, bias=False)
        self.slot_query = nn.Linear(width, width, bias=False)
        self.agent_value = nn.Linear(width, width, bias=False)
        self.slot_update = nn.GRUCell(width, width)
        self.agent_update = nn.GRUCell(width, width)
        self.initial_slots = nn.Parameter(torch.empty(slots, width))
        nn.init.normal_(self.initial_slots, std=width ** -0.5)

    def forward(self, agent_states: Tensor, agent_mask: Tensor | None = None) -> dict[str, Tensor]:
        if agent_states.ndim != 3 or agent_states.shape[-1] != self.width:
            raise ValueError("agent_states must have shape [batch, agents, width]")
        batch, agents, _ = agent_states.shape
        if agents < 1:
            raise ValueError("at least one specialist state is required")
        if not torch.isfinite(agent_states).all():
            raise ValueError("agent_states contain non-finite values")
        if agent_mask is None:
            agent_mask = torch.ones((batch, agents), dtype=torch.bool, device=agent_states.device)
        elif agent_mask.shape != (batch, agents) or agent_mask.dtype != torch.bool:
            raise ValueError("agent_mask must be bool with shape [batch, agents]")
        else:
            agent_mask = agent_mask.to(agent_states.device)
        if not agent_mask.any(dim=1).all():
            raise ValueError("each batch item must contain at least one active specialist")

        agents_state = self.agent_norm(agent_states)
        slots = self.initial_slots.unsqueeze(0).expand(batch, -1, -1)
        keys = self.agent_key(agents_state)
        values = self.agent_value(agents_state)
        scale = math.sqrt(self.width)
        mask = agent_mask[:, None, :]

        for _ in range(self.rounds):
            query = self.slot_query(self.slot_norm(slots))
            scores = torch.matmul(query, keys.transpose(1, 2)) / scale
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1)
            context = torch.matmul(weights, values)
            slots = self.slot_update(
                context.reshape(-1, self.width), slots.reshape(-1, self.width)
            ).reshape(batch, self.slots, self.width)

        # Specialists receive the common workspace summary, retaining their
        # local state through a gated recurrent update.
        slot_summary = slots.mean(dim=1, keepdim=True)
        updated_agents = self.agent_update(
            slot_summary.expand(-1, agents, -1).reshape(-1, self.width),
            agents_state.reshape(-1, self.width),
        ).reshape(batch, agents, self.width)
        updated_agents = updated_agents * agent_mask.unsqueeze(-1).to(updated_agents.dtype)
        return {
            "workspace": slots,
            "agents": updated_agents,
            "attention": weights,
            "active_agents": agent_mask.sum(dim=1),
        }
