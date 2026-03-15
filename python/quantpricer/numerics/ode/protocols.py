"""
ODE solver protocols.

Defines the ODESolver protocol for duck-typed ODE solving, enabling
flexible swapping of solver implementations.
"""

from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np

from quantpricer.numerics.ode.types import ODEResult


# Type aliases for ODE functions
ODEFunction = Callable[[float, np.ndarray], np.ndarray]
"""Right-hand side function f(t, y) returning dy/dt."""

JacobianFunction = Callable[[float, np.ndarray], np.ndarray]
"""Jacobian function J(t, y) returning df/dy as a 2D array."""

EventFunction = Callable[[float, np.ndarray], float]
"""Event function g(t, y) where g=0 defines an event."""


@runtime_checkable
class ODESolver(Protocol):
    """
    Protocol for ODE Initial Value Problem solvers.

    Any class implementing this protocol can solve:
        dy/dt = f(t, y),    y(t₀) = y₀

    This enables swapping implementations based on:
    - Problem stiffness (explicit vs implicit)
    - Accuracy requirements (order)
    - Performance needs (adaptive vs fixed step)

    Example:
        >>> solver: ODESolver = get_ode_solver("rk45")
        >>> result = solver.solve(
        ...     func=lambda t, y: -y,  # dy/dt = -y
        ...     t_span=(0, 5),
        ...     y0=np.array([1.0]),
        ... )
        >>> result.y_final  # ~exp(-5) ≈ 0.0067
    """

    @property
    def name(self) -> str:
        """Human-readable name of this solver."""
        ...

    @property
    def order(self) -> int:
        """Order of accuracy of this method."""
        ...

    @property
    def is_implicit(self) -> bool:
        """Whether this is an implicit method (suitable for stiff problems)."""
        ...

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        """
        Solve the ODE initial value problem.

        Args:
            func: Right-hand side f(t, y) returning dy/dt
            t_span: (t_start, t_end) integration interval
            y0: Initial condition y(t_start), shape (n,) for n-dimensional system
            t_eval: Times at which to store solution (None for solver-chosen)
            jacobian: Optional Jacobian df/dy for implicit methods
            **kwargs: Method-specific options

        Returns:
            ODEResult with solution trajectory
        """
        ...


@runtime_checkable
class StiffODESolver(ODESolver, Protocol):
    """
    Extended protocol for stiff ODE solvers.

    Adds explicit Jacobian support for better performance on stiff problems.
    """

    def solve_with_jacobian(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        jacobian: JacobianFunction,
        t_eval: Optional[np.ndarray] = None,
        **kwargs,
    ) -> ODEResult:
        """
        Solve with explicit Jacobian for better performance on stiff problems.

        Args:
            func: Right-hand side f(t, y)
            t_span: Integration interval
            y0: Initial condition
            jacobian: Jacobian function df/dy
            t_eval: Output times
            **kwargs: Additional options

        Returns:
            ODEResult with solution
        """
        ...


@runtime_checkable
class AdaptiveODESolver(ODESolver, Protocol):
    """
    Extended protocol for adaptive step-size solvers.

    Provides access to step size history and error estimates.
    """

    def solve_with_diagnostics(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        **kwargs,
    ) -> tuple[ODEResult, dict]:
        """
        Solve with additional diagnostic information.

        Args:
            func: Right-hand side f(t, y)
            t_span: Integration interval
            y0: Initial condition
            t_eval: Output times
            **kwargs: Additional options

        Returns:
            Tuple of (ODEResult, diagnostics dict with step sizes, errors, etc.)
        """
        ...
