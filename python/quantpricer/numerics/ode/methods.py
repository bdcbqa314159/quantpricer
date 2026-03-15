"""
Explicit ODE solver implementations.

Provides explicit (non-stiff) ODE solvers:
- EulerSolver: 1st order, fixed step
- RK4Solver: 4th order, fixed step
- RK23Solver: Adaptive 2-3 order (Bogacki-Shampine)
- RK45Solver: Adaptive 4-5 order (Dormand-Prince)
- DOP853Solver: Adaptive 8th order
"""

from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np
from scipy.integrate import solve_ivp

from quantpricer.numerics.ode.types import ODEResult, ODEConfig
from quantpricer.numerics.ode.protocols import ODEFunction, JacobianFunction
from quantpricer.numerics.ode.factory import register_ode_solver


class BaseODESolver:
    """Base class for ODE solvers with common functionality."""

    def __init__(self, config: Optional[ODEConfig] = None, **kwargs):
        self.config = config or ODEConfig()
        # Store any extra kwargs for subclass use
        self._extra_kwargs = kwargs

    def _to_result(self, scipy_result) -> ODEResult:
        """Convert scipy OdeResult to our ODEResult."""
        y = scipy_result.y.T if scipy_result.y.ndim > 1 else scipy_result.y

        # Handle scalar case
        if y.ndim > 1 and y.shape[1] == 1:
            y = y[:, 0]

        return ODEResult(
            t=scipy_result.t,
            y=y,
            success=scipy_result.success,
            message=scipy_result.message,
            n_evals=scipy_result.nfev,
            n_jacobian_evals=getattr(scipy_result, "njev", None),
        )


@register_ode_solver("euler", "Explicit Euler (1st order)", aliases=["forward_euler"])
class EulerSolver(BaseODESolver):
    """
    Explicit Euler method.

    The simplest ODE solver::

        y_{n+1} = y_n + h * f(t_n, y_n)

    Order: 1

    Stability: Conditional (h < 2/``|λ|`` for dy/dt = λy)

    Use for: Teaching, baseline comparisons, very smooth problems.
    Not recommended for production use due to low accuracy.

    Example::

        >>> solver = EulerSolver(n_steps=1000)
        >>> result = solver.solve(lambda t, y: -y, (0, 5), np.array([1.0]))
    """

    def __init__(
        self,
        config: Optional[ODEConfig] = None,
        n_steps: int = 100,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.n_steps = n_steps

    @property
    def name(self) -> str:
        return "euler"

    @property
    def order(self) -> int:
        return 1

    @property
    def is_implicit(self) -> bool:
        return False

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        t0, tf = t_span
        y0 = np.atleast_1d(np.asarray(y0, dtype=float))
        n_dims = len(y0)

        if t_eval is None:
            t_eval = np.linspace(t0, tf, self.n_steps + 1)

        n_points = len(t_eval)
        y = np.zeros((n_points, n_dims))
        y[0] = y0

        n_evals = 0
        for i in range(n_points - 1):
            h = t_eval[i + 1] - t_eval[i]
            y[i + 1] = y[i] + h * np.asarray(func(t_eval[i], y[i]))
            n_evals += 1

        # Squeeze if scalar
        if n_dims == 1:
            y = y[:, 0]

        return ODEResult(
            t=t_eval,
            y=y,
            success=True,
            message="Integration successful",
            n_evals=n_evals,
            n_steps=n_points - 1,
        )


@register_ode_solver("rk4", "Classic Runge-Kutta 4th order", aliases=["runge_kutta_4"])
class RK4Solver(BaseODESolver):
    """
    Classic 4th-order Runge-Kutta method.

    The workhorse of fixed-step ODE solvers:
        k1 = f(t_n, y_n)
        k2 = f(t_n + h/2, y_n + h*k1/2)
        k3 = f(t_n + h/2, y_n + h*k2/2)
        k4 = f(t_n + h, y_n + h*k3)
        y_{n+1} = y_n + h*(k1 + 2*k2 + 2*k3 + k4)/6

    Order: 4
    Stability: Conditional
    Function evaluations per step: 4

    Use for: Fixed step problems, moderate accuracy, well-behaved ODEs.

    Example:
        >>> solver = RK4Solver(n_steps=500)
        >>> result = solver.solve(lambda t, y: -y, (0, 5), np.array([1.0]))
    """

    def __init__(
        self,
        config: Optional[ODEConfig] = None,
        n_steps: int = 100,
        **kwargs,
    ):
        super().__init__(config, **kwargs)
        self.n_steps = n_steps

    @property
    def name(self) -> str:
        return "rk4"

    @property
    def order(self) -> int:
        return 4

    @property
    def is_implicit(self) -> bool:
        return False

    def solve(
        self,
        func: ODEFunction,
        t_span: tuple[float, float],
        y0: np.ndarray,
        t_eval: Optional[np.ndarray] = None,
        jacobian: Optional[JacobianFunction] = None,
        **kwargs,
    ) -> ODEResult:
        t0, tf = t_span
        y0 = np.atleast_1d(np.asarray(y0, dtype=float))
        n_dims = len(y0)

        if t_eval is None:
            t_eval = np.linspace(t0, tf, self.n_steps + 1)

        n_points = len(t_eval)
        y = np.zeros((n_points, n_dims))
        y[0] = y0

        n_evals = 0
        for i in range(n_points - 1):
            t = t_eval[i]
            h = t_eval[i + 1] - t
            yi = y[i]

            k1 = np.asarray(func(t, yi))
            k2 = np.asarray(func(t + h / 2, yi + h * k1 / 2))
            k3 = np.asarray(func(t + h / 2, yi + h * k2 / 2))
            k4 = np.asarray(func(t + h, yi + h * k3))

            y[i + 1] = yi + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            n_evals += 4

        # Squeeze if scalar
        if n_dims == 1:
            y = y[:, 0]

        return ODEResult(
            t=t_eval,
            y=y,
            success=True,
            message="Integration successful",
            n_evals=n_evals,
            n_steps=n_points - 1,
        )


@register_ode_solver("rk23", "Bogacki-Shampine RK23 (adaptive)", aliases=["bs23"])
class RK23Solver(BaseODESolver):
    """
    Bogacki-Shampine adaptive RK23 method.

    An adaptive method with embedded 2nd and 3rd order formulas.
    Lower order than RK45 but faster per step.

    Order: 2-3 (adaptive)
    Stability: Conditional (adaptive stepping handles this)

    Use for: Fast integration with moderate accuracy, non-stiff problems.

    Example:
        >>> solver = RK23Solver(config=ODEConfig(rtol=1e-4))
        >>> result = solver.solve(lambda t, y: -y, (0, 5), np.array([1.0]))
    """

    @property
    def name(self) -> str:
        return "rk23"

    @property
    def order(self) -> int:
        return 3

    @property
    def is_implicit(self) -> bool:
        return False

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
            method="RK23",
            t_eval=t_eval,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)


@register_ode_solver(
    "rk45", "Dormand-Prince RK45 (adaptive)", aliases=["dopri5", "ode45"]
)
class RK45Solver(BaseODESolver):
    """
    Dormand-Prince adaptive RK45 method.

    The default choice for non-stiff problems. Uses embedded 4th and 5th order
    formulas for automatic step size control.

    Order: 4-5 (adaptive)
    Stability: Conditional (but adaptive stepping handles this)

    Use for: General purpose, non-stiff problems, production code.

    Example:
        >>> solver = RK45Solver()
        >>> result = solver.solve(lambda t, y: -y, (0, 5), np.array([1.0]))
    """

    @property
    def name(self) -> str:
        return "rk45"

    @property
    def order(self) -> int:
        return 5

    @property
    def is_implicit(self) -> bool:
        return False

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
            method="RK45",
            t_eval=t_eval,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)


@register_ode_solver("dop853", "8th order Dormand-Prince", aliases=["ode853"])
class DOP853Solver(BaseODESolver):
    """
    8th order Dormand-Prince method with adaptive stepping.

    High-order method for problems requiring very high accuracy.
    Uses 12 function evaluations per step but can take larger steps.

    Order: 8
    Stability: Conditional (adaptive)

    Use for: High accuracy requirements, smooth solutions, validation.

    Example:
        >>> solver = DOP853Solver(config=ODEConfig.high_accuracy())
        >>> result = solver.solve(lambda t, y: -y, (0, 5), np.array([1.0]))
    """

    @property
    def name(self) -> str:
        return "dop853"

    @property
    def order(self) -> int:
        return 8

    @property
    def is_implicit(self) -> bool:
        return False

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
            method="DOP853",
            t_eval=t_eval,
            rtol=self.config.rtol,
            atol=self.config.atol,
            max_step=self.config.max_step,
            first_step=self.config.first_step,
            dense_output=self.config.dense_output,
        )
        return self._to_result(result)
