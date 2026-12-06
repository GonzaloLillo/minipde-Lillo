import numpy as np
import pytest

from minipde import (
    DiffusionProblem,
    RobinCondition,
    assemble_diffusion_stationary,
    discrete_l2_error,
    interface_conductivity,
    residual_norm,
    solve_diffusion_stationary,
    uniform_grid,
)


L = 1.0
H = 2.0


def exact(x):
    x = np.asarray(x, dtype=float)
    return 1.0 + 0.2 * x + 0.1 * np.sin(np.pi * x)


def exact_derivative(x):
    x = np.asarray(x, dtype=float)
    return 0.2 + 0.1 * np.pi * np.cos(np.pi * x)


def conductivity(x):
    x = np.asarray(x, dtype=float)
    return 1.0 + 0.5 * x


def source(x):
    x = np.asarray(x, dtype=float)
    k = conductivity(x)
    kp = 0.5
    up = exact_derivative(x)
    upp = -0.1 * np.pi**2 * np.sin(np.pi * x)
    return -(kp * up + k * upp)


def manufactured_problem():
    u_l = exact(0.0)
    u_r = exact(L)
    du_r = exact_derivative(L)
    u_inf = u_r + conductivity(np.array([L]))[0] * du_r / H
    return DiffusionProblem(
        length=L,
        conductivity=conductivity,
        source=source,
        left_temperature=u_l,
        robin=RobinCondition(h=H, ambient_temperature=float(u_inf)),
        u_exact=exact,
    )


def test_interface_conductivity_is_positive_and_harmonic():
    k = np.array([1.0, 3.0, 5.0])
    assert interface_conductivity(k, "harmonic") == pytest.approx([1.5, 3.75])
    assert interface_conductivity(k, "arithmetic") == pytest.approx([2.0, 4.0])


def test_dirichlet_and_robin_assembly():
    x = uniform_grid(0.0, L, 21)
    problem = manufactured_problem()
    A, b = assemble_diffusion_stationary(x, problem)

    assert A[0, 0] == 1.0
    assert np.count_nonzero(A[0].toarray()) == 1

    h = x[1] - x[0]
    k_right = conductivity(np.array([L]))[0]
    row = A[-1].toarray().ravel()
    assert row[-3] == pytest.approx(-k_right / (2.0 * h))
    assert row[-2] == pytest.approx(2.0 * k_right / h)
    assert row[-1] == pytest.approx(-3.0 * k_right / (2.0 * h) - H)
    assert b[-1] == pytest.approx(-H * problem.robin.ambient_temperature)


def test_manufactured_solution_converges_and_has_small_residual():
    problem = manufactured_problem()
    errors = []

    for n in (21, 41, 81, 161):
        x = uniform_grid(0.0, L, n)
        result = solve_diffusion_stationary(x, problem)
        errors.append(discrete_l2_error(x, result.u, exact(x)))
        assert residual_norm(result) < 2e-10

    errors = np.asarray(errors)
    orders = np.log(errors[:-1] / errors[1:]) / np.log(2.0)
    assert np.all(orders > 1.8)