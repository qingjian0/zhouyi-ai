"""ANC latent optimal-control primitive.

A finite-horizon differentiable LQR planner over a contractive latent state
transition. The transition operator is spectrally normalized to guarantee
open-loop contraction; bounded controls then steer the latent error toward a
goal. This is an architectural research primitive, not a trained reasoner.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ANCLatentOptimalController(nn.Module):
    def __init__(
        self, state_width: int, control_width: int | None = None,
        horizon: int = 8, max_action: float = 1.0,
        contraction_limit: float = 0.95,
    ) -> None:
        super().__init__()
        control_width = state_width if control_width is None else control_width
        for name, value, minimum in (
            ("state_width", state_width, 1),
            ("control_width", control_width, 1),
            ("horizon", horizon, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(max_action) or max_action <= 0:
            raise ValueError("max_action must be finite and positive")
        if not math.isfinite(contraction_limit) or not 0 < contraction_limit < 1:
            raise ValueError("contraction_limit must be in (0, 1)")
        self.state_width = state_width
        self.control_width = control_width
        self.horizon = horizon
        self.max_action = float(max_action)
        self.contraction_limit = float(contraction_limit)
        self.raw_transition = nn.Parameter(torch.eye(state_width))
        self.control_map = nn.Parameter(torch.zeros(state_width, control_width))
        with torch.no_grad():
            common = min(state_width, control_width)
            self.control_map[:common, :common] = 0.25 * torch.eye(common)
        self.log_state_cost = nn.Parameter(torch.zeros(state_width))
        self.log_terminal_cost = nn.Parameter(torch.zeros(state_width))
        self.log_control_cost = nn.Parameter(torch.full((control_width,), -2.0))

    def _matrices(self):
        norm = torch.linalg.matrix_norm(self.raw_transition, ord=2)
        scale = self.contraction_limit / norm.clamp_min(self.contraction_limit)
        transition = self.raw_transition * scale
        q = torch.diag(F.softplus(self.log_state_cost) + 1e-4)
        q_terminal = torch.diag(F.softplus(self.log_terminal_cost) + 1e-4)
        r = torch.diag(F.softplus(self.log_control_cost) + 1e-4)
        return transition, self.control_map, q, q_terminal, r, norm

    def forward(self, state: Tensor, goal: Tensor) -> dict[str, Tensor | dict]:
        expected = (state.shape[0], self.state_width) if state.ndim == 2 else None
        if expected is None or state.shape != expected or goal.shape != expected:
            raise ValueError("state and goal must have matching [batch, state_width] shapes")
        if state.device != goal.device or state.dtype != goal.dtype:
            raise ValueError("state and goal must share device and dtype")
        if not torch.isfinite(state).all() or not torch.isfinite(goal).all():
            raise ValueError("state and goal must be finite")
        a, b, q, q_terminal, r, raw_norm = self._matrices()
        # Backward Riccati sweep; solve S K = B' P A without explicit inverse.
        p = q_terminal
        gains = [None] * self.horizon
        for t in range(self.horizon - 1, -1, -1):
            s = r + b.transpose(0, 1) @ p @ b
            rhs = b.transpose(0, 1) @ p @ a
            gain = torch.linalg.solve(s, rhs)
            gains[t] = gain
            p = q + a.transpose(0, 1) @ p @ a - a.transpose(0, 1) @ p @ b @ gain
            p = 0.5 * (p + p.transpose(0, 1))
        error = state - goal
        predicted, actions = [], []
        total_cost = state.new_zeros(())
        for gain in gains:
            action = -error @ gain.transpose(0, 1)
            action = self.max_action * torch.tanh(action / self.max_action)
            error = error @ a.transpose(0, 1) + action @ b.transpose(0, 1)
            predicted.append(goal + error)
            actions.append(action)
            total_cost = total_cost + (
                torch.einsum("bi,ij,bj->", error, q, error)
                + torch.einsum("bi,ij,bj->", action, r, action)
            ) / state.shape[0]
        predicted_states = torch.stack(predicted, dim=0)
        action_sequence = torch.stack(actions, dim=0)
        terminal_error = torch.linalg.vector_norm(error, dim=-1).mean()
        return {
            "predicted_states": predicted_states,
            "actions": action_sequence,
            "terminal_error": terminal_error,
            "planning_cost": total_cost,
            "certificate": {
                "open_loop_contraction_bound": self.contraction_limit,
                "raw_transition_spectral_norm": raw_norm.detach(),
                "stability_certified": True,
                "horizon": self.horizon,
                "bounded_action": True,
            },
        }
