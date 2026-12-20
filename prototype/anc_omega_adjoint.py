"""Contractive fixed-point adjoint solver with an a-posteriori error bound.

For z*=F(z*,x), implicit differentiation requires (I-J^T)v=g, J=dF/dz.
If ||J||_2 <= q < 1, the Neumann map v -> g+J^T v is contractive and
||v-v*||_2 <= ||v-J^T v-g||_2/(1-q).

This module certifies the adjoint vector only. It does not certify parameter
gradient error, forward fixed-point error propagation into J, or roundoff.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable, Any
import torch
from torch import Tensor


@dataclass(frozen=True)
class AdjointConfig:
    max_iterations: int = 256
    tolerance: float = 1e-6

    def validate(self) -> None:
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int):
            raise ValueError("max_iterations must be an integer")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if isinstance(self.tolerance, bool) or not isinstance(self.tolerance, (int, float)):
            raise ValueError("tolerance must be numeric")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")


def solve_contractive_adjoint(
    jacobian_transpose_vector_product: Callable[[Tensor], Tensor],
    grad_output: Tensor,
    *,
    contraction_upper_bound: float,
    config: AdjointConfig = AdjointConfig(),
) -> dict[str, Any]:
    """Solve (I-J^T)v=g using Neumann iteration and certify its residual.

    The caller must supply a valid upper bound on ||J||_2 at the exact fixed
    point. An estimate makes the result conditional, not a proof certificate.
    """
    config.validate()
    if not isinstance(grad_output, Tensor) or grad_output.numel() == 0:
        raise TypeError("grad_output must be a non-empty torch.Tensor")
    if not bool(torch.isfinite(grad_output).all()):
        raise ValueError("grad_output must contain only finite values")
    q = float(contraction_upper_bound)
    if not math.isfinite(q) or q < 0:
        raise ValueError("contraction_upper_bound must be finite and non-negative")

    rhs = grad_output.detach()
    if q >= 1.0:
        return {"adjoint": rhs.clone(), "report": {
            "certified": False, "reason": "noncontractive_bound",
            "contraction_upper_bound": q, "residual_l2": float("inf"),
            "adjoint_error_bound_l2": float("inf"), "iterations": 0,
            "parameter_gradient_error_certified": False,
            "floating_point_roundoff_certified": False,
        }}

    def apply(value: Tensor) -> Tensor:
        product = jacobian_transpose_vector_product(value)
        if not isinstance(product, Tensor) or product.shape != rhs.shape:
            raise ValueError("J^T vector product must return a tensor matching grad_output")
        if product.device != rhs.device or product.dtype != rhs.dtype:
            raise ValueError("J^T vector product must match grad_output device and dtype")
        if not bool(torch.isfinite(product).all()):
            raise ValueError("J^T vector product must be finite")
        return product.detach()

    value = rhs.clone()
    iterations = 0
    for iterations in range(1, config.max_iterations + 1):
        value = rhs + apply(value)
        residual = value - apply(value) - rhs
        residual_norm = float(torch.linalg.vector_norm(residual.reshape(-1), ord=2).cpu())
        error_bound = residual_norm / (1.0 - q)
        if error_bound <= config.tolerance:
            break

    residual = value - apply(value) - rhs
    residual_norm = float(torch.linalg.vector_norm(residual.reshape(-1), ord=2).cpu())
    error_bound = residual_norm / (1.0 - q)
    certified = error_bound <= config.tolerance
    return {"adjoint": value, "report": {
        "certified": certified,
        "reason": "residual_tolerance_met" if certified else "iteration_budget_exhausted",
        "contraction_upper_bound": q, "residual_l2": residual_norm,
        "adjoint_error_bound_l2": error_bound, "iterations": iterations,
        "parameter_gradient_error_certified": False,
        "floating_point_roundoff_certified": False,
    }}
