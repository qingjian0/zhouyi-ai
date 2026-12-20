"""Safeguarded fixed-point solvers for ANC-Ω research comparisons.

Newton steps are accepted only when a deterministic backtracking search
reduces the fixed-point residual. A failed Newton step falls back to Picard.
The optional contraction bound turns the final residual into a forward
fixed-point error bound; without it, convergence is numerical, not certified.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class SolverReport:
    method: str
    iterations: int
    residual_l2: float
    converged: bool
    certified: bool
    contraction_upper_bound: float | None
    forward_error_bound_l2: float | None
    newton_steps: int
    picard_fallback_steps: int
    line_search_backtracks: int


def solve_fixed_point(
    fixed_map: Callable[[Tensor], Tensor],
    initial: Tensor,
    *,
    method: str = "newton",
    tolerance: float = 1e-9,
    max_iterations: int = 64,
    contraction_upper_bound: float | None = None,
    max_backtracks: int = 12,
) -> tuple[Tensor, SolverReport]:
    """Solve z=F(z) using Picard or safeguarded dense Newton iterations."""
    if method not in {"picard", "newton"}:
        raise ValueError("method must be 'picard' or 'newton'")
    if not isinstance(initial, Tensor) or not torch.isfinite(initial).all():
        raise ValueError("initial must be a finite tensor")
    if tolerance <= 0 or max_iterations < 1 or max_backtracks < 0:
        raise ValueError("invalid solver budget or tolerance")
    if contraction_upper_bound is not None and not (0.0 <= contraction_upper_bound < 1.0):
        raise ValueError("contraction_upper_bound must be in [0, 1)")

    z = initial.detach().clone()
    newton_steps = 0
    fallback_steps = 0
    backtracks = 0
    converged = False

    def residual_at(value: Tensor) -> Tensor:
        mapped = fixed_map(value)
        if mapped.shape != value.shape or not torch.isfinite(mapped).all():
            raise FloatingPointError("fixed_map returned invalid values")
        return mapped - value

    for iteration in range(1, max_iterations + 1):
        residual = residual_at(z)
        residual_norm = torch.linalg.vector_norm(residual)
        if float(residual_norm) <= tolerance:
            converged = True
            break

        accepted = False
        if method == "newton":
            def residual_function(value: Tensor) -> Tensor:
                return fixed_map(value) - value

            jacobian = torch.autograd.functional.jacobian(
                residual_function, z.requires_grad_(True), vectorize=True,
            ).reshape(z.numel(), z.numel())
            system = torch.eye(z.numel(), dtype=z.dtype, device=z.device) - (
                jacobian + torch.eye(z.numel(), dtype=z.dtype, device=z.device)
            )
            # Equivalent to (I - dF/dz) delta = F(z)-z.
            try:
                delta = torch.linalg.solve(system, residual.reshape(-1)).reshape_as(z)
                for backtrack in range(max_backtracks + 1):
                    scale = 0.5 ** backtrack
                    candidate = z + scale * delta
                    candidate_norm = torch.linalg.vector_norm(residual_at(candidate))
                    if torch.isfinite(candidate_norm) and float(candidate_norm) < float(residual_norm):
                        z = candidate.detach()
                        newton_steps += 1
                        backtracks += backtrack
                        accepted = True
                        break
            except RuntimeError:
                accepted = False

        if not accepted:
            candidate = fixed_map(z).detach()
            candidate_norm = torch.linalg.vector_norm(residual_at(candidate))
            if float(candidate_norm) < float(residual_norm):
                z = candidate
                fallback_steps += 1
            else:
                # Keep the best known iterate and terminate deterministically.
                break

    final_residual = torch.linalg.vector_norm(residual_at(z))
    residual_value = float(final_residual)
    converged = converged or residual_value <= tolerance
    if contraction_upper_bound is not None:
        error_bound = residual_value / (1.0 - contraction_upper_bound)
        certified = error_bound <= tolerance
    else:
        error_bound = None
        certified = False

    report = SolverReport(
        method=method,
        iterations=iteration,
        residual_l2=residual_value,
        converged=converged,
        certified=certified,
        contraction_upper_bound=contraction_upper_bound,
        forward_error_bound_l2=error_bound,
        newton_steps=newton_steps,
        picard_fallback_steps=fallback_steps,
        line_search_backtracks=backtracks,
    )
    return z, report
