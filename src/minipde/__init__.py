from minipde.mesh import uniform_grid
from minipde.operators import first_derivative, second_derivative
from minipde.poisson import assemble_poisson_1d, solve_poisson_1d, residual_norm
from minipde.linear_solvers import SolverResult, solve_linear_system, thomas
from minipde.verification import max_error, relative_residual, observed_order
from minipde.nonlinear_solvers import NonlinearResult, finite_difference_jacobian, newton_scalar, newton_system
from minipde.boundary_conditions import RobinCondition, DiffusionProblem
from minipde.models.diffusion_stationary import (
    DiffusionResult,
    assemble_diffusion_stationary,
    interface_conductivity,
    solve_diffusion_stationary,
    residual_norm,
    discrete_l2_error,
    global_balance_defect,
)

__all__=["uniform_grid","first_derivative","second_derivative","max_error","observed_order","assemble_poisson_1d","solve_poisson_1d","residual_norm","SolverResult","solve_linear_system","thomas","relative_residual","NonlinearResult","finite_difference_jacobian","newton_scalar","newton_system","RobinCondition","DiffusionProblem","DiffusionResult","assemble_diffusion_stationary","interface_conductivity","solve_diffusion_stationary","discrete_l2_error","global_balance_defect"]
