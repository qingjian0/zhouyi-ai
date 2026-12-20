"""Residual-certified adjoint solve for contractive implicit layers.

The certificate is conditional on the supplied equilibrium state and a valid
operator-norm upper bound q >= ||dF/dz||_2 < 1. It certifies the linear
adjoint solve and bounds each parameter VJP error using an exact Frobenius
Jacobian norm. It does not include error caused by an approximate equilibrium
state or floating-point roundoff.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Mapping

import torch
from torch import Tensor


@dataclass(frozen=True)
class AdjointCertificate:
    certified: bool
    iterations: int
    contraction_upper_bound: float
    residual_l2: float
    adjoint_error_bound_l2: float
    parameter_gradient_error_bounds: dict[str, float]
    certification_scope: str = "conditional_on_supplied_equilibrium_and_q_bound"


def certified_implicit_vjp(
    fixed_map: Callable[[Tensor, Mapping[str, Tensor]], Tensor],
    equilibrium: Tensor,
    parameters: Mapping[str, Tensor],
    grad_output: Tensor,
    *,
    contraction_upper_bound: float,
    tolerance: float = 1e-7,
    max_iterations: int = 512,
) -> tuple[dict[str, Tensor], Tensor, AdjointCertificate]:
    """Compute parameter VJPs through z*=F(z*,theta) with an adjoint certificate.

    Solves (I-J^T)v=g by Neumann iteration v[n+1]=g+J^T v[n].
    If ||J||_2 <= q < 1, the adjoint error is bounded by
    ||v-F_adj(v)||_2/(1-q). For each parameter block theta_i, the VJP error
    is at most ||dF/dtheta_i||_F times that adjoint error. The Frobenius
    sensitivity is computed explicitly, not estimated stochastically.
    """
    if not isinstance(equilibrium, Tensor) or not isinstance(grad_output, Tensor):
        raise TypeError("equilibrium and grad_output must be tensors")
    if equilibrium.shape != grad_output.shape:
        raise ValueError("grad_output must match equilibrium shape")
    if equilibrium.device != grad_output.device or equilibrium.dtype != grad_output.dtype:
        raise ValueError("grad_output must match equilibrium device and dtype")
    if not torch.isfinite(equilibrium).all() or not torch.isfinite(grad_output).all():
        raise ValueError("equilibrium and grad_output must be finite")
    if isinstance(contraction_upper_bound, bool) or not isinstance(contraction_upper_bound, (int, float)):
        raise ValueError("contraction_upper_bound must be numeric")
    if not math.isfinite(contraction_upper_bound) or not (0.0 <= contraction_upper_bound < 1.0):
        raise ValueError("contraction_upper_bound must be finite and in [0, 1)")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError("tolerance must be numeric")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not parameters:
        raise ValueError("at least one parameter block is required")
    for name, value in parameters.items():
        if not isinstance(name, str) or not isinstance(value, Tensor):
            raise TypeError("parameters must map names to tensors")
        if not value.requires_grad:
            raise ValueError(f"parameter {name} must require gradients")
        if value.device != equilibrium.device or value.dtype != equilibrium.dtype:
            raise ValueError(f"parameter {name} must match equilibrium device and dtype")

    z = equilibrium.detach().requires_grad_(True)
    output = fixed_map(z, parameters)
    if output.shape != z.shape:
        raise ValueError("fixed_map output must match equilibrium shape")
    if output.device != z.device or output.dtype != z.dtype:
        raise ValueError("fixed_map output must match equilibrium device and dtype")
    if not torch.isfinite(output).all():
        raise ValueError("fixed_map output must be finite")

    def jt_vector(vector: Tensor) -> Tensor:
        return torch.autograd.grad(
            output, z, grad_outputs=vector, retain_graph=True,
            create_graph=False, allow_unused=False,
        )[0]

    v = grad_output.detach().clone()
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        next_v = grad_output + jt_vector(v)
        if not torch.isfinite(next_v).all():
            raise FloatingPointError("non-finite adjoint iterate")
        v = next_v
        residual = v - grad_output - jt_vector(v)
        error_bound = torch.linalg.vector_norm(residual) / (1.0 - contraction_upper_bound)
        if float(error_bound.detach()) <= tolerance:
            break

    residual = v - grad_output - jt_vector(v)
    residual_norm = float(torch.linalg.vector_norm(residual).detach())
    adjoint_bound_tensor = torch.linalg.vector_norm(residual) / (1.0 - contraction_upper_bound)
    adjoint_bound = float(adjoint_bound_tensor.detach())
    certified = adjoint_bound <= tolerance

    names = list(parameters)
    grads = torch.autograd.grad(
        output, tuple(parameters[name] for name in names),
        grad_outputs=v, retain_graph=False, allow_unused=False,
    )
    parameter_grads = dict(zip(names, grads))

    # Exact blockwise Frobenius sensitivity ||dF/dtheta_i||_F. This diagnostic
    # is intentionally explicit and can be expensive for large parameter sets.
    sensitivity_bounds: dict[str, float] = {}
    detached_parameters = {name: value.detach() for name, value in parameters.items()}
    for name, parameter in detached_parameters.items():
        def parameterized_map(candidate: Tensor, *, block_name: str = name) -> Tensor:
            candidate_parameters = dict(detached_parameters)
            candidate_parameters[block_name] = candidate
            return fixed_map(equilibrium.detach(), candidate_parameters)

        jacobian = torch.autograd.functional.jacobian(
            parameterized_map, parameter, vectorize=True, create_graph=False,
        )
        sensitivity_bounds[name] = float(torch.linalg.vector_norm(jacobian).detach())

    parameter_error_bounds = {
        name: sensitivity_bounds[name] * adjoint_bound for name in names
    }
    certificate = AdjointCertificate(
        certified=certified,
        iterations=iterations,
        contraction_upper_bound=float(contraction_upper_bound),
        residual_l2=residual_norm,
        adjoint_error_bound_l2=adjoint_bound,
        parameter_gradient_error_bounds=parameter_error_bounds,
    )
    return parameter_grads, v.detach(), certificate
