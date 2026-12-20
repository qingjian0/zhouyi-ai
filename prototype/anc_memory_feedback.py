"""Outcome-driven policy-gradient utilities for ANC latent memory actions.

Rewards are supplied by an external task evaluator. This module trains the
write/continue policy from delayed episode outcomes; it does not fabricate a
task environment or benchmark result.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

_EPS = 1e-6


def _probability(value: Tensor, name: str) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 1:
        raise ValueError(f"{name} must be a rank-1 tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    if ((value < 0) | (value > 1)).any():
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def sample_memory_actions(
    write_probability: Tensor,
    halt_probability: Tensor,
    *,
    generator: torch.Generator | None = None,
    deterministic: bool = False,
) -> dict[str, Tensor]:
    """Sample Bernoulli write/stop decisions from policy probabilities."""
    write_probability = _probability(write_probability, "write_probability")
    halt_probability = _probability(halt_probability, "halt_probability")
    if write_probability.shape != halt_probability.shape:
        raise ValueError("write and halt probabilities must have matching shapes")
    if write_probability.device != halt_probability.device:
        raise ValueError("write and halt probabilities must share a device")
    if deterministic:
        write = write_probability >= 0.5
        halt = halt_probability >= 0.5
    else:
        write = torch.rand(
            write_probability.shape, device=write_probability.device,
            dtype=write_probability.dtype, generator=generator,
        ) < write_probability
        halt = torch.rand(
            halt_probability.shape, device=halt_probability.device,
            dtype=halt_probability.dtype, generator=generator,
        ) < halt_probability
    return {"write_action": write, "halt_action": halt}


def apply_memory_actions(
    old_memory: Tensor, proposed_memory: Tensor, write_action: Tensor
) -> Tensor:
    """Commit proposed per-example memory only when the sampled write action fires."""
    if old_memory.shape != proposed_memory.shape or old_memory.ndim < 2:
        raise ValueError("old and proposed memory must have matching batched shapes")
    if write_action.shape != (old_memory.shape[0],) or write_action.dtype != torch.bool:
        raise ValueError("write_action must be bool with shape [batch]")
    return torch.where(write_action.to(old_memory.device).view(
        old_memory.shape[0], *([1] * (old_memory.ndim - 1))
    ), proposed_memory, old_memory)


def memory_policy_gradient_loss(
    write_probability: Tensor,
    halt_probability: Tensor,
    write_action: Tensor,
    halt_action: Tensor,
    episode_reward: Tensor,
    baseline: Tensor | float,
    *,
    entropy_coefficient: float = 0.01,
) -> tuple[Tensor, dict[str, Tensor]]:
    """REINFORCE objective using delayed episode reward and a detached baseline."""
    write_probability = _probability(write_probability, "write_probability")
    halt_probability = _probability(halt_probability, "halt_probability")
    batch = write_probability.shape[0]
    if halt_probability.shape != (batch,):
        raise ValueError("halt_probability must match write_probability")
    for action, name in ((write_action, "write_action"), (halt_action, "halt_action")):
        if action.shape != (batch,) or action.dtype != torch.bool:
            raise ValueError(f"{name} must be bool with shape [batch]")
    if episode_reward.shape != (batch,) or not torch.isfinite(episode_reward).all():
        raise ValueError("episode_reward must be finite with shape [batch]")
    base = torch.as_tensor(
        baseline, dtype=episode_reward.dtype, device=episode_reward.device
    )
    if base.ndim > 1 or (base.ndim == 1 and base.shape != (batch,)):
        raise ValueError("baseline must be scalar or have shape [batch]")
    if not torch.isfinite(base).all():
        raise ValueError("baseline must be finite")
    if entropy_coefficient < 0:
        raise ValueError("entropy_coefficient must be non-negative")

    wp = write_probability.clamp(_EPS, 1.0 - _EPS)
    hp = halt_probability.clamp(_EPS, 1.0 - _EPS)
    wa, ha = write_action.to(wp.dtype), halt_action.to(hp.dtype)
    log_prob = (
        wa * wp.log() + (1 - wa) * torch.log1p(-wp)
        + ha * hp.log() + (1 - ha) * torch.log1p(-hp)
    )
    entropy = (
        -(wp * wp.log() + (1 - wp) * torch.log1p(-wp))
        -(hp * hp.log() + (1 - hp) * torch.log1p(-hp))
    )
    advantage = (episode_reward - base).detach()
    policy_loss = -(log_prob * advantage).mean()
    entropy_mean = entropy.mean()
    loss = policy_loss - entropy_coefficient * entropy_mean
    return loss, {
        "policy_loss": policy_loss.detach(),
        "entropy": entropy_mean.detach(),
        "mean_reward": episode_reward.mean().detach(),
        "mean_advantage": advantage.mean().detach(),
    }


def train_memory_policy_step(
    policy: nn.Module,
    optimizer: torch.optim.Optimizer,
    query: Tensor,
    role_ids: Tensor,
    memory: Tensor,
    episode_reward: Tensor,
    baseline: Tensor | float,
    *,
    memory_mask: Tensor | None = None,
    write_candidate: Tensor | None = None,
    entropy_coefficient: float = 0.01,
    max_grad_norm: float = 1.0,
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """One delayed-outcome policy update; the caller supplies measured rewards."""
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    outputs = policy(
        query, role_ids, memory, memory_mask=memory_mask,
        write_candidate=write_candidate,
    )
    actions = sample_memory_actions(
        outputs["write_gate"], outputs["halt_probability"], generator=generator
    )
    loss, metrics = memory_policy_gradient_loss(
        outputs["write_gate"], outputs["halt_probability"],
        actions["write_action"], actions["halt_action"], episode_reward,
        baseline, entropy_coefficient=entropy_coefficient,
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
    optimizer.step()
    return {
        **metrics,
        "loss": loss.detach(),
        "grad_norm": torch.as_tensor(grad_norm).detach(),
        "write_rate": actions["write_action"].float().mean().detach(),
        "halt_rate": actions["halt_action"].float().mean().detach(),
        "next_memory": apply_memory_actions(
            memory, outputs["next_memory"], actions["write_action"]
        ).detach(),
    }
