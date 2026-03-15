"""
ODE Solver Framework.

Provides protocol-based ODE (Ordinary Differential Equation) solvers for
Initial Value Problems (IVPs) of the form:

    dy/dt = f(t, y),    y(t₀) = y₀

Components:
- Protocols: ODESolver, StiffODESolver
- Results: ODEResult, ODEConfig
- Factory: get_ode_solver, get_available_ode_solvers, recommend_ode_solver

Methods:
- Explicit (non-stiff): euler, rk4, rk23, rk45, dop853
- Implicit (stiff): bdf, radau, lsoda

Example:
    >>> from quantpricer.numerics.ode import get_ode_solver, ODEConfig
    >>> import numpy as np
    >>>
    >>> # Solve dy/dt = -y, y(0) = 1
    >>> solver = get_ode_solver("rk45")
    >>> result = solver.solve(
    ...     func=lambda t, y: -y,
    ...     t_span=(0, 5),
    ...     y0=np.array([1.0]),
    ... )
    >>> print(f"y(5) = {result.y_final[0]:.6f}")  # ~exp(-5)

For stiff problems:
    >>> solver = get_ode_solver("bdf")
    >>> result = solver.solve(stiff_ode, (0, 1), y0)
"""

# Types and configuration
from quantpricer.numerics.ode.types import (
    ODEMethod,
    ODEResult,
    ODEConfig,
)

# Protocols
from quantpricer.numerics.ode.protocols import (
    ODESolver,
    StiffODESolver,
    AdaptiveODESolver,
    ODEFunction,
    JacobianFunction,
    EventFunction,
)

# Factory functions
from quantpricer.numerics.ode.factory import (
    get_ode_solver,
    get_available_ode_solvers,
    get_ode_solver_class,
    recommend_ode_solver,
    list_ode_solver_aliases,
    register_ode_solver,
)

# Explicit methods (must import to trigger registration)
from quantpricer.numerics.ode.methods import (
    BaseODESolver,
    EulerSolver,
    RK4Solver,
    RK23Solver,
    RK45Solver,
    DOP853Solver,
)

# Implicit methods (must import to trigger registration)
from quantpricer.numerics.ode.implicit import (
    BDFSolver,
    RadauSolver,
    LSODASolver,
)

__all__ = [
    # Types
    "ODEMethod",
    "ODEResult",
    "ODEConfig",
    # Protocols
    "ODESolver",
    "StiffODESolver",
    "AdaptiveODESolver",
    "ODEFunction",
    "JacobianFunction",
    "EventFunction",
    # Factory
    "get_ode_solver",
    "get_available_ode_solvers",
    "get_ode_solver_class",
    "recommend_ode_solver",
    "list_ode_solver_aliases",
    "register_ode_solver",
    # Base class
    "BaseODESolver",
    # Explicit solvers
    "EulerSolver",
    "RK4Solver",
    "RK23Solver",
    "RK45Solver",
    "DOP853Solver",
    # Implicit solvers
    "BDFSolver",
    "RadauSolver",
    "LSODASolver",
]
