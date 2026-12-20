"""ANC-Ω numerical core: certified contraction and implicit-adjoint primitives.

This dependency-free prototype is a solver substrate, not a trained language model.
Certificates require a proven operator-norm contraction bound q < 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


class ANCError(ValueError):
    pass


@dataclass(frozen=True)
class FixedPointResult:
    state: tuple[float, ...]
    residual_norm: float
    error_bound: float
    iterations: int
    contraction_bound: float
    certified: bool


@dataclass(frozen=True)
class AdjointResult:
    adjoint: tuple[float, ...]
    residual_norm: float
    adjoint_error_bound: float
    gradient: tuple[float, ...]
    gradient_error_bound: float
    certified: bool


@dataclass(frozen=True)
class RootResult:
    state: tuple[float, ...]
    residual_norm: float
    iterations: int
    converged: bool
    method: str


def _vec(values: Vector, name: str) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    if not out or not all(math.isfinite(v) for v in out):
        raise ANCError(f"{name} must be a non-empty finite vector")
    return out


def _mat(values: Matrix, rows: int, cols: int, name: str) -> tuple[tuple[float, ...], ...]:
    out = tuple(tuple(float(v) for v in row) for row in values)
    if len(out) != rows or any(len(row) != cols for row in out):
        raise ANCError(f"{name} must have shape ({rows}, {cols})")
    if not all(math.isfinite(v) for row in out for v in row):
        raise ANCError(f"{name} must be finite")
    return out


def _norm(x: Vector) -> float:
    return math.sqrt(sum(v * v for v in x))


def _sub(a: Vector, b: Vector) -> tuple[float, ...]:
    if len(a) != len(b):
        raise ANCError("vector dimensions differ")
    return tuple(x - y for x, y in zip(a, b))


def _mv(a: Matrix, x: Vector) -> tuple[float, ...]:
    if not a or any(len(row) != len(x) for row in a):
        raise ANCError("matrix/vector dimensions differ")
    return tuple(sum(v * z for v, z in zip(row, x)) for row in a)


def _tr(a: Matrix) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(a[i][j] for i in range(len(a))) for j in range(len(a[0])))


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def _solve(a: Matrix, b: Vector) -> tuple[float, ...]:
    """Partial-pivoting dense solve; a small-state correctness oracle."""
    n = len(b)
    if n == 0 or len(a) != n or any(len(row) != n for row in a):
        raise ANCError("linear system must be square and dimension-matched")
    m = [list(row) + [float(rhs)] for row, rhs in zip(a, b)]
    threshold = 1e-14 * max(1.0, max(abs(v) for row in a for v in row))
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) <= threshold:
            raise ANCError("linear system is singular or rank deficient")
        m[col], m[pivot] = m[pivot], m[col]
        p = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= p
        for r in range(n):
            if r != col:
                factor = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= factor * m[col][j]
    out = tuple(m[i][n] for i in range(n))
    if not all(math.isfinite(v) for v in out):
        raise ANCError("linear solve produced non-finite values")
    return out


def solve_contractive_fixed_point(
    phi: Callable[[tuple[float, ...]], Vector],
    initial: Vector,
    *,
    contraction_bound: float,
    tolerance: float = 1e-8,
    max_iterations: int = 10_000,
) -> FixedPointResult:
    """Return h with ||h-h*|| <= ||h-phi(h)||/(1-q), conditional on q."""
    x = _vec(initial, "initial")
    if not math.isfinite(contraction_bound) or not 0 <= contraction_bound < 1:
        raise ANCError("contraction_bound must be finite and in [0, 1)")
    if not math.isfinite(tolerance) or tolerance <= 0 or type(max_iterations) is not int or max_iterations < 1:
        raise ANCError("tolerance and max_iterations must be positive")
    for iteration in range(1, max_iterations + 1):
        y = _vec(phi(x), "phi(state)")
        if len(y) != len(x):
            raise ANCError("phi must preserve state dimension")
        residual = _norm(_sub(y, x))
        bound = residual / (1.0 - contraction_bound)
        if bound <= tolerance:
            return FixedPointResult(y, residual, bound, iteration, contraction_bound, True)
        x = y
    y = _vec(phi(x), "phi(state)")
    residual = _norm(_sub(y, x))
    return FixedPointResult(y, residual, residual / (1.0 - contraction_bound),
                            max_iterations, contraction_bound, False)


def solve_implicit_adjoint(
    state_jacobian: Matrix,
    parameter_jacobian: Matrix,
    loss_state_gradient: Vector,
    *,
    contraction_bound: float,
    tolerance: float = 1e-10,
) -> AdjointResult:
    """Solve (I-J_h)^T lambda=g and bound adjoint and parameter-gradient error."""
    g = _vec(loss_state_gradient, "loss_state_gradient")
    n = len(g)
    jh = _mat(state_jacobian, n, n, "state_jacobian")
    if not math.isfinite(contraction_bound) or not 0 <= contraction_bound < 1:
        raise ANCError("contraction_bound must be finite and in [0, 1)")
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ANCError("tolerance must be finite and positive")
    raw_jp = tuple(tuple(float(v) for v in row) for row in parameter_jacobian)
    if len(raw_jp) != n or not raw_jp or not raw_jp[0]:
        raise ANCError("parameter_jacobian must have state_dim rows and >=1 columns")
    jp = _mat(raw_jp, n, len(raw_jp[0]), "parameter_jacobian")
    a = tuple(tuple((1.0 if i == j else 0.0) - jh[i][j] for j in range(n)) for i in range(n))
    at = _tr(a)
    lam = _solve(at, g)
    residual = _norm(_sub(g, _mv(at, lam)))
    lam_bound = residual / (1.0 - contraction_bound)
    grad = _mv(_tr(jp), lam)
    jp_fro = math.sqrt(sum(v * v for row in jp for v in row))
    grad_bound = jp_fro * lam_bound
    certified = residual <= tolerance and lam_bound <= tolerance and grad_bound <= tolerance
    return AdjointResult(lam, residual, lam_bound, grad, grad_bound, certified)


def unrolled_reverse_gradient(
    state_jacobians: Sequence[Matrix],
    parameter_jacobians: Sequence[Matrix],
    terminal_loss_gradient: Vector,
) -> tuple[float, ...]:
    """Exact reverse gradient of the supplied finite K-step recurrence."""
    if not state_jacobians or len(state_jacobians) != len(parameter_jacobians):
        raise ANCError("matching non-empty state/parameter Jacobian sequences required")
    adj = _vec(terminal_loss_gradient, "terminal_loss_gradient")
    first = tuple(tuple(float(v) for v in row) for row in parameter_jacobians[0])
    if not first or not first[0]:
        raise ANCError("parameter Jacobians must be non-empty")
    p = len(first[0])
    total = [0.0] * p
    for raw_h, raw_p in zip(reversed(state_jacobians), reversed(parameter_jacobians)):
        n = len(adj)
        jh = _mat(raw_h, n, n, "state_jacobian")
        jp = _mat(raw_p, n, p, "parameter_jacobian")
        total = [x + y for x, y in zip(total, _mv(_tr(jp), adj))]
        adj = _mv(_tr(jh), adj)
    return tuple(total)


def _residual(fn: Callable[[tuple[float, ...]], Vector], x: tuple[float, ...]) -> tuple[float, ...]:
    f = _vec(fn(x), "residual")
    if len(f) != len(x):
        raise ANCError("residual dimension must match state")
    return f


def solve_newton(
    residual_fn: Callable[[tuple[float, ...]], Vector],
    jacobian_fn: Callable[[tuple[float, ...]], Matrix],
    initial: Vector,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> RootResult:
    """Damped Newton root solve; residual convergence is not an error certificate."""
    x = _vec(initial, "initial")
    if tolerance <= 0 or max_iterations < 1:
        raise ANCError("tolerance and max_iterations must be positive")
    iterations = 0
    for i in range(max_iterations + 1):
        iterations = i
        f = _residual(residual_fn, x)
        norm = _norm(f)
        if norm <= tolerance:
            return RootResult(x, norm, i, True, "newton")
        if i == max_iterations:
            break
        j = _mat(jacobian_fn(x), len(x), len(x), "jacobian")
        step = _solve(j, tuple(-v for v in f))
        alpha, accepted = 1.0, False
        for _ in range(24):
            trial = tuple(a + alpha * b for a, b in zip(x, step))
            if _norm(_residual(residual_fn, trial)) < norm:
                x, accepted = trial, True
                break
            alpha *= 0.5
        if not accepted:
            break
    norm = _norm(_residual(residual_fn, x))
    return RootResult(x, norm, iterations, norm <= tolerance, "newton")


def solve_broyden(
    residual_fn: Callable[[tuple[float, ...]], Vector],
    initial_jacobian: Matrix,
    initial: Vector,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> RootResult:
    """Good-Broyden Jacobian update with backtracking; not a convergence certificate."""
    x = _vec(initial, "initial")
    n = len(x)
    b = [list(row) for row in _mat(initial_jacobian, n, n, "initial_jacobian")]
    f = _residual(residual_fn, x)
    iterations = 0
    for i in range(max_iterations + 1):
        iterations = i
        norm = _norm(f)
        if norm <= tolerance:
            return RootResult(x, norm, i, True, "broyden")
        if i == max_iterations:
            break
        step = _solve(b, tuple(-v for v in f))
        alpha, accepted = 1.0, False
        for _ in range(24):
            trial = tuple(a + alpha * s for a, s in zip(x, step))
            trial_f = _residual(residual_fn, trial)
            if _norm(trial_f) < norm:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        s = tuple(t - a for t, a in zip(trial, x))
        correction = _sub(trial_f, f)
        bs = _mv(b, s)
        correction = _sub(correction, bs)
        denom = _dot(s, s)
        if denom > 1e-30:
            b = [[b[r][c] + correction[r] * s[c] / denom for c in range(n)] for r in range(n)]
        x, f = trial, trial_f
    norm = _norm(f)
    return RootResult(x, norm, iterations, norm <= tolerance, "broyden")
