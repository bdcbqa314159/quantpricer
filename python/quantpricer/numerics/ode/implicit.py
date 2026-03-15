"""
Implicit ODE solver implementations.

Provides implicit (stiff) ODE solvers:
- BDFSolver: Backward Differentiation Formula (variable order 1-5)
- RadauSolver: Radau IIA 5th order implicit
- LSODASolver: Auto-switching between Adams and BDF
"""

from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp

from quantpricer.numerics.ode.types import ODEResult, ODEConfig
from quantpricer.numerics.ode.protocols import ODEFunction, JacobianFunction
from quantpricer.numerics.ode.factory import register_ode_solver
from quantpricer.numerics.ode.methods import BaseODESolver


@register_ode_solver("bdf", "Backward Differentiation Formula", aliases=["stiff"])
class BDFSolver(BaseODESolver):
    """
    Implicit BDF (Backward Differentiation Formula) method.

    A family of implicit multistep methods ideal for stiff problems.
    Uses variable order (1-5) and variable step size.

    Order: 1-5 (adaptive)
    Stability: A-stable (order 1-2), A(α)-stable (order 3-5)

    Use for: Stiff ODEs, chemical kinetics, mean-reverting processes.

    Note: Providing an analytical Jacobian significantly improves performance.

    Example:
        >>> solver = BDFSolver()
        >>> # Stiff problem: dr/dt = 100*(0.05 - r)
        >>> result = solver.solve(
        ...     lambda t, r: 100 * (0.05 - r),
        ...     (0, 1),
        ...     np.array([0.10]),
        ... )
    """

    @property
    def name(self) -> str:
        return "bdf"

    @property
    def order(self) -> int:
        return 5  # Variable, max 5

    @property
    def is_implicit(self) -> bool:
        return True

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        result = solve_ivp(
            func,
            t_span,
            np.atleast_1d(y0),
            method="BDF",
            t_eval=t_eval,
            jac=jacobian,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)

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
        Solve with explicit Jacobian for better performance.

        For stiff problems, providing the analytical Jacobian can
        significantly reduce computation time.
        """
        return self.solve(func, t_span, y0, t_eval, jacobian, **kwargs)


@register_ode_solver("radau", "Radau IIA 5th order implicit", aliases=["radau5"])
class RadauSolver(BaseODESolver):
    """
    Implicit Radau IIA method of order 5.

    A collocation method that is L-stable, making it excellent for
    very stiff problems where BDF might struggle.

    Order: 5
    Stability: L-stable (handles stiff decay without oscillation)

    Use for: Very stiff problems, DAEs, problems with fast transients.

    Note: More expensive per step than BDF but more robust for very stiff problems.

    Example:
        >>> solver = RadauSolver()
        >>> # Very stiff: dr/dt = 1000*(0.05 - r)
        >>> result = solver.solve(
        ...     lambda t, r: 1000 * (0.05 - r),
        ...     (0, 0.1),
        ...     np.array([0.10]),
        ... )
    """

    @property
    def name(self) -> str:
        return "radau"

    @property
    def order(self) -> int:
        return 5

    @property
    def is_implicit(self) -> bool:
        return True

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        result = solve_ivp(
            func,
            t_span,
            np.atleast_1d(y0),
            method="Radau",
            t_eval=t_eval,
            jac=jacobian,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)

    def solve_with_jacobian(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        jacobian: JacobianFunction,
        t_eval: Optional[np.ndarray] = None,
        **kwargs,
    ) -> ODEResult:
        """Solve with explicit Jacobian."""
        return self.solve(func, t_span, y0, t_eval, jacobian, **kwargs)


@register_ode_solver("lsoda", "LSODA auto-switching", aliases=["auto"])
class LSODASolver(BaseODESolver):
    """
    LSODA: Automatic stiff/non-stiff switching.

    Automatically detects stiffness and switches between Adams (non-stiff)
    and BDF (stiff) methods. Good when stiffness is unknown or varies.

    Order: Variable (Adams 1-12, BDF 1-5)
    Stability: Adapts to problem

    Use for: Unknown stiffness, problems with varying character,
    initial exploration of problem behavior.

    Example:
        >>> solver = LSODASolver()
        >>> # Unknown if stiff - let LSODA figure it out
        >>> result = solver.solve(my_ode, (0, 10), y0)
    """

    @property
    def name(self) -> str:
        return "lsoda"

    @property
    def order(self) -> int:
        return 5  # Variable, depends on detected stiffness

    @property
    def is_implicit(self) -> bool:
        return True  # Can use implicit BDF when stiff

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        result = solve_ivp(
            func,
            t_span,
            np.atleast_1d(y0),
            method="LSODA",
            t_eval=t_eval,
            jac=jacobian,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)
