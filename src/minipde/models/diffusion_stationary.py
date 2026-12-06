"""Finite-volume-type finite differences for stationary 1-D diffusion."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags

from minipde.boundary_conditions import DiffusionProblem
from minipde.linear_solvers import solve_linear_system
from minipde.mesh import uniform_grid


@dataclass(frozen=True)
class DiffusionResult:
    x: np.ndarray
    u: np.ndarray
    matrix: object
    rhs: np.ndarray


def _grid(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("x must be a one-dimensional grid with at least three nodes")
    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain only finite values")
    dx = np.diff(x)
    if np.any(dx <= 0) or not np.allclose(dx, dx[0], rtol=1e-12, atol=1e-14):
        raise ValueError("a strictly increasing uniform grid is required")
    return x, float(dx[0])


def _evaluate(values, x: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(values(x), dtype=float)
    if out.shape != x.shape or not np.all(np.isfinite(out)):
        raise ValueError(f"{name}(x) must return finite values with shape {x.shape}")
    return out


def interface_conductivity(k: np.ndarray, method: str = "harmonic") -> np.ndarray:
    """Return positive interface values k[ i+1/2 ], i=0,...,N-2."""
    k = np.asarray(k, dtype=float)
    if k.ndim != 1 or k.size < 2 or np.any(~np.isfinite(k)) or np.any(k <= 0):
        raise ValueError("conductivity must be a finite positive one-dimensional array")
    if method == "arithmetic":
        return 0.5 * (k[:-1] + k[1:])
    if method == "harmonic":
        return 2.0 * k[:-1] * k[1:] / (k[:-1] + k[1:])
    raise ValueError("interface method must be 'harmonic' or 'arithmetic'")


def assemble_diffusion_stationary(
    x: np.ndarray,
    problem: DiffusionProblem,
    *,
    sparse: bool = True,
    interface_method: str = "harmonic",
) -> tuple[object, np.ndarray]:
    """Assemble -d(k du/dx)/dx=q with Dirichlet left and Robin right."""
    x, h = _grid(x)
    k = _evaluate(problem.conductivity, x, "conductivity")
    if np.any(k <= 0):
        raise ValueError("conductivity must be positive")
    q = _evaluate(problem.source, x, "source")
    ki = interface_conductivity(k, interface_method)
    n = x.size

    if sparse:
        main = np.zeros(n)
        lower = np.zeros(n - 1)
        upper = np.zeros(n - 1)
        main[1:-1] = (ki[:-1] + ki[1:]) / (h * h)
        lower[:] = -ki[:] / (h * h)
        upper[:] = -ki[:] / (h * h)
        A = diags((lower, main, upper), offsets=(-1, 0, 1), format="csr")
        A = A.tolil()
        A[0, :] = 0.0
        A[0, 0] = 1.0
        A[-1, :] = 0.0
        A[-1, n - 3] = -k[-1] / (2.0 * h)
        A[-1, n - 2] = 2.0 * k[-1] / h
        A[-1, -1] = -3.0 * k[-1] / (2.0 * h) - problem.robin.h
        A = A.tocsr()
    else:
        A = np.zeros((n, n), dtype=float)
        A[0, 0] = 1.0
        for i in range(1, n - 1):
            A[i, i - 1] = -ki[i - 1] / (h * h)
            A[i, i] = (ki[i - 1] + ki[i]) / (h * h)
            A[i, i + 1] = -ki[i] / (h * h)
        A[-1, n - 3] = -k[-1] / (2.0 * h)
        A[-1, n - 2] = 2.0 * k[-1] / h
        A[-1, -1] = -3.0 * k[-1] / (2.0 * h) - problem.robin.h

    b = q.copy()
    b[0] = problem.left_temperature
    b[-1] = -problem.robin.h * problem.robin.ambient_temperature
    return A, b


def solve_diffusion_stationary(
    x: np.ndarray,
    problem: DiffusionProblem,
    *,
    method: str = "sparse_direct",
    interface_method: str = "harmonic",
) -> DiffusionResult:
    A, b = assemble_diffusion_stationary(
        x, problem, sparse=(method != "dense_direct"), interface_method=interface_method
    )
    solved = solve_linear_system(A, b, method=method)
    if not solved.converged:
        raise RuntimeError("linear diffusion solver did not converge")
    return DiffusionResult(np.asarray(x, dtype=float), solved.x, A, b)


def residual_norm(result: DiffusionResult | object, u=None, b=None) -> float:
    if isinstance(result, DiffusionResult):
        residual = result.matrix @ result.u - result.rhs
    else:
        if u is None or b is None:
            raise TypeError("residual_norm(A, u, b) requires u and b")
        residual = np.asarray(result @ np.asarray(u)) - np.asarray(b)
    return float(np.linalg.norm(residual, ord=np.inf))


def discrete_l2_error(x: np.ndarray, numerical: np.ndarray, exact: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    numerical = np.asarray(numerical, dtype=float)
    exact = np.asarray(exact, dtype=float)
    if x.ndim != 1 or numerical.shape != x.shape or exact.shape != x.shape:
        raise ValueError("compatible one-dimensional arrays are required")
    h = float(np.diff(x)[0])
    return float(np.sqrt(h * np.sum((numerical - exact) ** 2)))


def global_balance_defect(
    x: np.ndarray,
    u: np.ndarray,
    problem: DiffusionProblem,
) -> float:
    """Defect of k(0)u'(0)+[-k(L)u'(L)]-integral_0^L q dx."""
    x = np.asarray(x, dtype=float)
    u = np.asarray(u, dtype=float)
    x, h = _grid(x)
    k = _evaluate(problem.conductivity, x, "conductivity")
    q = _evaluate(problem.source, x, "source")

    du_left = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * h)
    du_right = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (2.0 * h)
    left_plus_right_flux = k[0] * du_left - k[-1] * du_right
    integrated_source = float(np.trapezoid(q, x))
    return float(abs(left_plus_right_flux - integrated_source))