"""Reproducible study for Activity 1: stationary diffusion."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from minipde import (
    DiffusionProblem,
    RobinCondition,
    discrete_l2_error,
    global_balance_defect,
    residual_norm,
    solve_diffusion_stationary,
    uniform_grid,
)


L = 1.0
H = 2.0


def manufactured_solution(x):
    x = np.asarray(x, dtype=float)
    return 1.0 + 0.2 * x + 0.1 * np.sin(np.pi * x)


def manufactured_derivative(x):
    x = np.asarray(x, dtype=float)
    return 0.2 + 0.1 * np.pi * np.cos(np.pi * x)


def variable_k(x):
    x = np.asarray(x, dtype=float)
    return 1.0 + 0.5 * x


def manufactured_source(x):
    x = np.asarray(x, dtype=float)
    k_prime = 0.5
    u_prime = manufactured_derivative(x)
    u_second = -0.1 * np.pi**2 * np.sin(np.pi * x)
    return -(k_prime * u_prime + variable_k(x) * u_second)


def make_manufactured_problem():
    u_right = manufactured_solution(L)
    du_right = manufactured_derivative(L)
    u_infinity = u_right + variable_k(np.array([L]))[0] * du_right / H
    return DiffusionProblem(
        length=L,
        conductivity=variable_k,
        source=manufactured_source,
        left_temperature=manufactured_solution(0.0),
        robin=RobinCondition(H, float(u_infinity)),
        u_exact=manufactured_solution,
    )


def physical_problem():
    def k(x):
        return 1.0 + 2.0 * x

    def q(x):
        return 10.0 * np.sin(np.pi * x)

    return DiffusionProblem(
        length=L,
        conductivity=k,
        source=q,
        left_temperature=1.0,
        robin=RobinCondition(1.5, 0.0),
    )


def write_table(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("N,h,error_inf,error_l2,p,residual,balance\n")
        for row in rows:
            handle.write(",".join(f"{value:.16e}" for value in row) + "\n")


def main():
    root = Path(__file__).resolve().parents[1]
    figures = root / "figures"
    reports = root / "reports"
    figures.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    manufactured = make_manufactured_problem()
    rows = []
    h_values = []
    inf_errors = []
    l2_errors = []
    previous_inf = None
    previous_h = None

    for n in (21, 41, 81, 161):
        x = uniform_grid(0.0, L, n)
        h = x[1] - x[0]
        result = solve_diffusion_stationary(x, manufactured)
        exact = manufactured_solution(x)
        inf_error = float(np.max(np.abs(result.u - exact)))
        l2_error = discrete_l2_error(x, result.u, exact)
        p = np.nan if previous_inf is None else np.log(previous_inf / inf_error) / np.log(previous_h / h)
        residual = residual_norm(result)
        balance = global_balance_defect(x, result.u, manufactured)
        rows.append((n, h, inf_error, l2_error, p, residual, balance))
        h_values.append(h)
        inf_errors.append(inf_error)
        l2_errors.append(l2_error)
        previous_inf = inf_error
        previous_h = h

    write_table(reports / "actividad1_convergence.csv", rows)

    finest_x = uniform_grid(0.0, L, 161)
    finest = solve_diffusion_stationary(finest_x, manufactured)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(finest_x, finest.u, "o-", markevery=8, label="Solución numérica")
    ax.plot(finest_x, manufactured_solution(finest_x), "-", label="Solución exacta")
    ax.set(xlabel="Posición x (m)", ylabel="Temperatura u (K)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "actividad1_manufacturada.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(h_values, inf_errors, "o-", label=r"$L_\infty$")
    ax.loglog(h_values, l2_errors, "s-", label=r"$L_2$")
    reference = inf_errors[0] * (np.asarray(h_values) / h_values[0]) ** 2
    ax.loglog(h_values, reference, "--", label=r"$h^2$")
    ax.set(xlabel="Paso de malla h (m)", ylabel="Error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "actividad1_convergencia.png", dpi=200)
    plt.close(fig)

    physical = physical_problem()
    x = uniform_grid(0.0, L, 161)
    result = solve_diffusion_stationary(x, physical)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, result.u, label="Perfil físico")
    ax.set(xlabel="Posición x (m)", ylabel="Temperatura u (K)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "actividad1_fisico.png", dpi=200)
    plt.close(fig)

    print("Tabla de convergencia:")
    print("N,h,error_inf,error_l2,p,residual,balance")
    for row in rows:
        print(",".join(f"{value:.6e}" for value in row))


if __name__ == "__main__":
    main()