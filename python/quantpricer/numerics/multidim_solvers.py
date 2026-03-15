"""
Multi-Dimensional Root Finding Solvers.

Provides solvers for systems of nonlinear equations F(x) = 0 where x ∈ ℝⁿ.

These solvers are essential for:
- Calibrating multi-factor models (e.g., Hull-White 2F, LMM)
- Solving coupled PDEs via Newton iteration
- Finding equilibrium in multi-asset models
- Implied parameter extraction from multiple instruments

Supported Methods:
- Newton-Krylov: For large systems, uses Krylov subspace methods for linear solves
- Broyden: Quasi-Newton method, updates Jacobian approximation
- Anderson: Acceleration for fixed-point iteration
- Hybrid Powell: Combines Newton with dogleg trust-region

Usage:
    >>> solver = get_multidim_solver('newton_krylov')
    >>> def F(x):
    ...     return np.array([x[0]**2 + x[1] - 1, x[0] + x[1]**2 - 1])
    >>> result = solver.solve(F, x0=np.array([0.5, 0.5]))
    >>> result.x  # Solution

References:
    - Kelley, C.T. (1995). "Iterative Methods for Linear and Nonlinear Equations"
    - Nocedal & Wright (2006). "Numerical Optimization", Chapter 11
    - scipy.optimize documentation
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from scipy.optimize import (
    newton_krylov,
    broyden1,
    broyden2,
    anderson,
    fsolve,
)

from quantpricer.numerics.registry import (
    register_multidim_solver,
    get_multidim_solver_class,
    get_available_multidim_solvers as registry_get_available_multidim_solvers,
)


# =============================================================================
# Result and Configuration Classes
# =============================================================================


@dataclass
class MultiDimSolverResult:
    """
    Result from multi-dimensional root-finding solver.

    Attributes:
        x: The computed solution vector
        residual: Final residual F(x)
        converged: Whether the solver converged
        iterations: Number of iterations used
        function_calls: Number of function evaluations
        jacobian_calls: Number of Jacobian evaluations (if applicable)
        message: Status message from solver
    """
    x: NDArray[np.float64]
    residual: NDArray[np.float64]
    converged: bool = True
    iterations: Optional[int] = None
    function_calls: Optional[int] = None
    jacobian_calls: Optional[int] = None
    message: str = ""

    @property
    def residual_norm(self) -> float:
        """L2 norm of the residual."""
        return float(np.linalg.norm(self.residual))

    def __repr__(self) -> str:
        parts = [f"x={self.x}"]
        parts.append(f"residual_norm={self.residual_norm:.2e}")
        if self.iterations is not None:
            parts.append(f"iterations={self.iterations}")
        if not self.converged:
            parts.append("converged=False")
        return f"MultiDimSolverResult({', '.join(parts)})"


class MultiDimSolverMethod(Enum):
    """Available multi-dimensional solver methods."""
    NEWTON_KRYLOV = "newton_krylov"
    BROYDEN1 = "broyden1"
    BROYDEN2 = "broyden2"
    ANDERSON = "anderson"
    HYBR = "hybr"  # Powell hybrid from fsolve


@dataclass
class MultiDimSolverConfig:
    """
    Configuration for multi-dimensional solvers.

    Args:
        tol: Tolerance for convergence (residual norm)
        max_iter: Maximum iterations
        line_search: Line search method for Newton-type methods
        verbose: Print convergence info
    """
    tol: float = 1e-8
    max_iter: int = 100
    line_search: str = "armijo"
    verbose: bool = False


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class MultiDimSolver(Protocol):
    """
    Protocol for multi-dimensional root-finding solvers.

    Any class implementing this protocol can find roots of vector-valued
    functions F: ℝⁿ → ℝⁿ.

    Example:
        >>> solver: MultiDimSolver = NewtonKrylovSolver(tol=1e-10)
        >>> def F(x):
        ...     return np.array([x[0]**2 - x[1], x[0] + x[1] - 2])
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
        >>> result.x  # [1, 1]
    """

    @property
    def name(self) -> str:
        """Human-readable name of this solver."""
        ...

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        """
        Find root of vector-valued function.

        Args:
            func: Function F(x) to find root of, where F: ℝⁿ → ℝⁿ
            x0: Initial guess
            jac: Optional Jacobian function J(x) = ∂F/∂x
            **kwargs: Additional method-specific arguments

        Returns:
            MultiDimSolverResult with solution and convergence info
        """
        ...


# =============================================================================
# Base Class
# =============================================================================


class BaseMultiDimSolver(ABC):
    """
    Abstract base class for multi-dimensional solvers.

    Provides common functionality and interface for all solver implementations.
    """

    def __init__(self, config: Optional[MultiDimSolverConfig] = None):
        self.config = config or MultiDimSolverConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        """Find root of func."""
        pass

    @property
    def requires_jacobian(self) -> bool:
        """Whether this solver requires the Jacobian."""
        return False

    @property
    def is_quasi_newton(self) -> bool:
        """Whether this solver uses quasi-Newton updates."""
        return False


# =============================================================================
# Solver Implementations
# =============================================================================


@register_multidim_solver(
    "newton_krylov",
    description="Newton-Krylov solver for large nonlinear systems",
    aliases=["nk", "krylov"],
    category="newton",
)
class NewtonKrylovSolver(BaseMultiDimSolver):
    """
    Newton-Krylov solver for systems of nonlinear equations.

    Uses Newton's method with Krylov subspace methods (GMRES, BiCGSTAB, etc.)
    to solve the linear system at each iteration. Ideal for large systems
    where forming/storing the full Jacobian is impractical.

    The Jacobian-vector product is approximated via finite differences,
    so no explicit Jacobian is needed.

    Example:
        >>> solver = NewtonKrylovSolver(tol=1e-10)
        >>> def F(x):
        ...     return np.array([x[0]**2 + x[1] - 3, x[0] + x[1]**2 - 3])
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 100,
        inner_tol: float = 1e-6,
        method: str = "lgmres",
        config: Optional[MultiDimSolverConfig] = None,
    ):
        """
        Initialize Newton-Krylov solver.

        Args:
            tol: Tolerance for residual norm
            max_iter: Maximum outer iterations
            inner_tol: Tolerance for inner Krylov solver
            method: Inner Krylov method ('lgmres', 'gmres', 'bicgstab', 'cgs', 'minres')
            config: Optional solver configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.inner_tol = inner_tol
        self.method = method

    @property
    def name(self) -> str:
        return "Newton-Krylov"

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        callback_info = {"iterations": 0}

        def callback(x, f):
            callback_info["iterations"] += 1

        try:
            x = newton_krylov(
                func,
                x0,
                method=self.method,
                f_tol=self.tol,
                maxiter=self.max_iter,
                inner_maxiter=100,
                callback=callback,
                **kwargs,
            )
            residual = func(x)
            converged = np.linalg.norm(residual) < self.tol
            return MultiDimSolverResult(
                x=x,
                residual=residual,
                converged=converged,
                iterations=callback_info["iterations"],
                message="Converged" if converged else "Max iterations reached",
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            return MultiDimSolverResult(
                x=x0,
                residual=func(x0),
                converged=False,
                message=str(e),
            )


@register_multidim_solver(
    "broyden1",
    description="Broyden's first method (good Broyden)",
    aliases=["broyden", "good_broyden"],
    category="quasi_newton",
)
class Broyden1Solver(BaseMultiDimSolver):
    """
    Broyden's first method ("good Broyden") for nonlinear systems.

    A quasi-Newton method that approximates the Jacobian using
    rank-1 updates. More efficient than Newton when Jacobian
    evaluation is expensive.

    The "good Broyden" updates the Jacobian approximation directly.

    Example:
        >>> solver = Broyden1Solver(tol=1e-10)
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: Optional[float] = None,
        config: Optional[MultiDimSolverConfig] = None,
    ):
        """
        Initialize Broyden1 solver.

        Args:
            tol: Tolerance for residual norm
            max_iter: Maximum iterations
            alpha: Initial Jacobian approximation scale (None = auto)
            config: Optional solver configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.alpha = alpha

    @property
    def name(self) -> str:
        return "Broyden (Good)"

    @property
    def is_quasi_newton(self) -> bool:
        return True

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        callback_info = {"iterations": 0}

        def callback(x, f):
            callback_info["iterations"] += 1

        try:
            x = broyden1(
                func,
                x0,
                f_tol=self.tol,
                maxiter=self.max_iter,
                alpha=self.alpha,
                callback=callback,
                **kwargs,
            )
            residual = func(x)
            converged = np.linalg.norm(residual) < self.tol
            return MultiDimSolverResult(
                x=x,
                residual=residual,
                converged=converged,
                iterations=callback_info["iterations"],
                message="Converged" if converged else "Max iterations reached",
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            return MultiDimSolverResult(
                x=x0,
                residual=func(x0),
                converged=False,
                message=str(e),
            )


@register_multidim_solver(
    "broyden2",
    description="Broyden's second method (bad Broyden)",
    aliases=["bad_broyden"],
    category="quasi_newton",
)
class Broyden2Solver(BaseMultiDimSolver):
    """
    Broyden's second method ("bad Broyden") for nonlinear systems.

    A quasi-Newton method that updates the inverse Jacobian approximation
    directly, avoiding matrix inversion at each step.

    Despite the name, "bad Broyden" can be more stable for certain problems.

    Example:
        >>> solver = Broyden2Solver(tol=1e-10)
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 100,
        alpha: Optional[float] = None,
        config: Optional[MultiDimSolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.alpha = alpha

    @property
    def name(self) -> str:
        return "Broyden (Bad)"

    @property
    def is_quasi_newton(self) -> bool:
        return True

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        callback_info = {"iterations": 0}

        def callback(x, f):
            callback_info["iterations"] += 1

        try:
            x = broyden2(
                func,
                x0,
                f_tol=self.tol,
                maxiter=self.max_iter,
                alpha=self.alpha,
                callback=callback,
                **kwargs,
            )
            residual = func(x)
            converged = np.linalg.norm(residual) < self.tol
            return MultiDimSolverResult(
                x=x,
                residual=residual,
                converged=converged,
                iterations=callback_info["iterations"],
                message="Converged" if converged else "Max iterations reached",
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            return MultiDimSolverResult(
                x=x0,
                residual=func(x0),
                converged=False,
                message=str(e),
            )


@register_multidim_solver(
    "anderson",
    description="Anderson acceleration for fixed-point iteration",
    aliases=["anderson_mixing"],
    category="acceleration",
)
class AndersonSolver(BaseMultiDimSolver):
    """
    Anderson acceleration for solving nonlinear systems.

    Accelerates fixed-point iteration x_{n+1} = G(x_n) by using
    information from previous iterates. Particularly effective for
    problems arising from discretized PDEs and self-consistent field methods.

    Note: Expects the function in the form F(x) = 0, internally
    converts to fixed-point form.

    Example:
        >>> solver = AndersonSolver(tol=1e-10)
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 100,
        m: int = 5,
        alpha: Optional[float] = None,
        config: Optional[MultiDimSolverConfig] = None,
    ):
        """
        Initialize Anderson solver.

        Args:
            tol: Tolerance for residual norm
            max_iter: Maximum iterations
            m: Number of previous iterates to use for mixing
            alpha: Mixing parameter (None = auto)
            config: Optional solver configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.m = m
        self.alpha = alpha

    @property
    def name(self) -> str:
        return "Anderson Acceleration"

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        callback_info = {"iterations": 0}

        def callback(x, f):
            callback_info["iterations"] += 1

        try:
            x = anderson(
                func,
                x0,
                f_tol=self.tol,
                maxiter=self.max_iter,
                M=self.m,
                alpha=self.alpha,
                callback=callback,
                **kwargs,
            )
            residual = func(x)
            converged = np.linalg.norm(residual) < self.tol
            return MultiDimSolverResult(
                x=x,
                residual=residual,
                converged=converged,
                iterations=callback_info["iterations"],
                message="Converged" if converged else "Max iterations reached",
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
            return MultiDimSolverResult(
                x=x0,
                residual=func(x0),
                converged=False,
                message=str(e),
            )


@register_multidim_solver(
    "hybr",
    description="Powell hybrid method (dogleg trust-region)",
    aliases=["powell", "fsolve", "hybrid"],
    category="trust_region",
)
class HybridPowellSolver(BaseMultiDimSolver):
    """
    Powell's hybrid method for nonlinear systems.

    Combines Newton's method with a dogleg trust-region approach,
    making it robust for difficult problems. Uses MINPACK's hybrd
    algorithm via scipy.optimize.fsolve.

    This is often the most reliable general-purpose solver for
    small to medium systems.

    Example:
        >>> solver = HybridPowellSolver(tol=1e-10)
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 100,
        band: Optional[tuple[int, int]] = None,
        config: Optional[MultiDimSolverConfig] = None,
    ):
        """
        Initialize Hybrid Powell solver.

        Args:
            tol: Tolerance for residual norm
            max_iter: Maximum function evaluations (not iterations)
            band: Bandwidth of Jacobian (ml, mu) for banded problems
            config: Optional solver configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.band = band

    @property
    def name(self) -> str:
        return "Powell Hybrid"

    def solve(
        self,
        func: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        jac: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
        **kwargs,
    ) -> MultiDimSolverResult:
        try:
            x, info, ier, mesg = fsolve(
                func,
                x0,
                fprime=jac,
                full_output=True,
                xtol=self.tol,
                maxfev=self.max_iter,
                band=self.band,
                **kwargs,
            )
            residual = info["fvec"]
            converged = ier == 1
            return MultiDimSolverResult(
                x=x,
                residual=residual,
                converged=converged,
                function_calls=info.get("nfev"),
                jacobian_calls=info.get("njev"),
                message=mesg,
            )
        except (RuntimeError, ValueError, np.linalg.LinAlgError, TypeError) as e:
            return MultiDimSolverResult(
                x=x0,
                residual=func(x0),
                converged=False,
                message=str(e),
            )


# =============================================================================
# Factory Functions
# =============================================================================


def get_multidim_solver(
    method: str = "hybr",
    **kwargs,
) -> BaseMultiDimSolver:
    """
    Factory function to get a multi-dimensional solver by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods. New solvers registered via @register_multidim_solver
    are automatically available here.

    Args:
        method: Solver name (e.g., 'hybr', 'newton_krylov', 'broyden1')
                or any registered method name/alias
        **kwargs: Additional arguments for the solver

    Returns:
        MultiDimSolver instance

    Example:
        >>> solver = get_multidim_solver('newton_krylov', tol=1e-10)
        >>> def F(x):
        ...     return np.array([x[0]**2 - x[1], x[0] + x[1] - 2])
        >>> result = solver.solve(F, np.array([1.0, 1.0]))
        >>>
        >>> # List available solvers
        >>> from quantpricer.numerics.registry import get_available_multidim_solvers
        >>> get_available_multidim_solvers()
    """
    cls = get_multidim_solver_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_multidim_solvers()
    raise ValueError(f"Unknown multi-dim solver: {method}. Available: {available}")


def get_available_multidim_solvers() -> list[str]:
    """Return list of all available multi-dimensional solver names."""
    return registry_get_available_multidim_solvers()
