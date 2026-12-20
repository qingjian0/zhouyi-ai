"""ANC-Ω implicit nonlinear dynamics: first executable research slice.

This module implements a contractive fixed-point cell with an a-posteriori
forward error certificate and a deterministic explicit fallback. Gradients
are exact for the finite algorithm actually executed (unrolled Picard or the
explicit fallback); this is not yet an implicit-function gradient certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ANCConfig:
    width: int
    alpha: float = 0.5
    max_iterations: int = 96
    tolerance: float = 1e-5
    fallback_alpha: float = 0.25

    def validate(self) -> None:
        if isinstance(self.width, bool) or not isinstance(self.width, int) or self.width < 1:
            raise ValueError("width must be a positive integer")
        for name, value in (("alpha", self.alpha), ("tolerance", self.tolerance),
                            ("fallback_alpha", self.fallback_alpha)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")


class ANCImplicitCell(nn.Module):
    """Single-scale implicit recurrent cell with certified/fallback execution.

    Fixed-point equation:
        z* = s + alpha * tanh(A z* + B x + D m + C c + b)

    Since tanh is 1-Lipschitz, q = alpha * ||A||_2 < 1 is a global
    contraction certificate. For an approximate iterate z_K, the residual
    gives ||z_K-z*||_2 <= ||z_K-F(z_K)||_2 / (1-q).

    If contraction or the requested residual bound cannot be certified, the
    cell returns a deterministic explicit update from the prior state. This
    fallback is an exact evaluation of its declared explicit map, not a claim
    that the implicit fixed point was solved.
    """

    def __init__(self, config: ANCConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        w = config.width
        self.state_map = nn.Linear(w, w, bias=False)
        self.input_map = nn.Linear(w, w, bias=False)
        self.memory_map = nn.Linear(w, w, bias=False)
        self.context_map = nn.Linear(w, w, bias=True)
        nn.init.orthogonal_(self.state_map.weight)
        with torch.no_grad():
            self.state_map.weight.mul_(0.15 / math.sqrt(w))
        for layer in (self.input_map, self.memory_map, self.context_map):
            nn.init.xavier_uniform_(layer.weight)

    def _validate_tensor(self, name: str, value: Tensor, reference: Tensor) -> None:
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.shape != reference.shape:
            raise ValueError(f"{name} must have shape {tuple(reference.shape)}")
        if value.device != reference.device or value.dtype != reference.dtype:
            raise ValueError(f"{name} must match state device and dtype")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must contain only finite values")

    def forward(
        self,
        state: Tensor,
        x: Tensor,
        memory: Tensor | None = None,
        context: Tensor | None = None,
    ) -> dict[str, Any]:
        if state.ndim != 2 or state.shape[-1] != self.config.width:
            raise ValueError("state must have shape [batch, width]")
        self._validate_tensor("x", x, state)
        if memory is None:
            memory = torch.zeros_like(state)
        if context is None:
            context = torch.zeros_like(state)
        self._validate_tensor("memory", memory, state)
        self._validate_tensor("context", context, state)
        if not bool(torch.isfinite(state).all()):
            raise ValueError("state must contain only finite values")

        drive = self.input_map(x) + self.memory_map(memory) + self.context_map(context)
        alpha = self.config.alpha

        def fixed_map(z: Tensor) -> Tensor:
            return state + alpha * torch.tanh(self.state_map(z) + drive)

        q = alpha * float(torch.linalg.matrix_norm(self.state_map.weight.detach(), ord=2).cpu())
        z = state
        iterations = 0
        adaptive_early_stop = False
        for iterations in range(1, self.config.max_iterations + 1):
            previous = z
            z = fixed_map(z)
            if q < 1.0:
                step_delta = torch.linalg.vector_norm(z - previous, ord=2, dim=-1)
                # For a contraction, ||z_k-z*|| <= q/(1-q)||z_k-z_{k-1}||.
                step_error_bound = (q / (1.0 - q)) * step_delta
                if bool(torch.all(step_error_bound <= self.config.tolerance)):
                    adaptive_early_stop = True
                    break

        residual_per_item = torch.linalg.vector_norm(z - fixed_map(z), ord=2, dim=-1)
        if q < 1.0:
            error_bound_per_item = residual_per_item / max(1.0 - q, torch.finfo(state.dtype).eps)
            certified = bool(torch.all(error_bound_per_item <= self.config.tolerance))
        else:
            error_bound_per_item = torch.full_like(residual_per_item, float("inf"))
            certified = False

        if certified:
            output = z
            execution = "contractive_fixed_point"
            gradient_mode = "exact_autograd_of_finite_picard_iterations"
            fallback_used = False
        else:
            output = state + self.config.fallback_alpha * torch.tanh(
                self.state_map(state) + drive
            )
            execution = "explicit_fallback"
            gradient_mode = "exact_autograd_of_explicit_fallback"
            fallback_used = True

        report = {
            "execution": execution,
            "certified": certified,
            "contraction_upper_bound": q,
            "residual_l2_max": float(residual_per_item.detach().max().cpu()),
            "forward_error_bound_l2_max": float(error_bound_per_item.detach().max().cpu()),
            "iterations": iterations,
            "adaptive_early_stop": adaptive_early_stop,
            "fallback_used": fallback_used,
            "gradient_mode": gradient_mode,
            "implicit_gradient_certified": False,
        }
        return {"state": output, "report": report}
