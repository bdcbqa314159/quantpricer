"""
Root Finding Solvers Interface.

Provides a unified protocol-based interface for numerical root-finding,
allowing flexible swapping of different methods (Brent, Newton, bisection,
secant, etc.).

Design Philosophy:
- Protocol-based for duck typing and flexibility
- Implementations wrap scipy and pure-Python methods
- Consistent return types across implementations
- Configurable via NumericsConfig

Supported Methods:
- Brent: Robust bracketing method combining bisection/secant/IQI
- Newton: Fast quadratic convergence with derivative
- Secant: Newton-like without explicit derivative
- Bisection: Most robust, always converges if bracketed
- Ridder: Bracketing method with superlinear convergence

Usage:
    >>> solver = get_solver('brent')
    >>> result = solver.solve(lambda x: x**2 - 2, 0, 2)
    >>> result.root  # ~1.414

References:
    - Numerical Recipes, Press et al.
    - Brent, R. (1973). "Algorithms for Minimization without Derivatives"
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol, runtime_checkable
import math

from scipy.optimize import brentq, newton, ridder

from quantpricer.numerics.registry import (
    register_solver,
    get_solver_class,
    get_available_solvers as registry_get_available_solvers,
)


# =============================================================================
# Result and Configuration Classes
# =============================================================================


@dataclass
class SolverResult:
    """
    Result from root-finding solver.

    Attributes:
        root: The computed root value
        converged: Whether the solver converged
        iterations: Number of iterations used
        function_calls: Number of function evaluations
        error: Estimated error (if available)
    """
    root: float
    converged: bool = True
    iterations: Optional[int] = None
    function_calls: Optional[int] = None
    error: Optional[float] = None

    def __repr__(self) -> str:
        parts = [f"root={self.root:.10g}"]
        if self.iterations is not None:
            parts.append(f"iterations={self.iterations}")
        if not self.converged:
            parts.append("converged=False")
        return f"SolverResult({', '.join(parts)})"


class SolverMethod(Enum):
    """Available solver methods."""
    BRENT = "brent"
    NEWTON = "newton"
    SECANT = "secant"
    BISECTION = "bisection"
    RIDDER = "ridder"


@dataclass
class SolverConfig:
    """
    Configuration for root-finding solvers.

    Args:
        default_tol: Default tolerance for convergence
        max_iter: Maximum iterations
        bracket_first: Whether to find bracket before solving
    """
    default_tol: float = 1e-10
    max_iter: int = 100
    bracket_first: bool = False


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class Solver(Protocol):
    """
    Protocol for root-finding solvers.

    Any class implementing this protocol can find roots of scalar functions.
    This enables swapping implementations based on:
    - Whether brackets are available
    - Derivative availability
    - Robustness vs speed tradeoffs

    Example:
        >>> solver: Solver = BrentSolver(tol=1e-12)
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
        >>> result.root  # ~1.414
    """

    @property
    def name(self) -> str:
        """Human-readable name of this solver."""
        ...

    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        """
        Find root of func in interval [a, b].

        Args:
            func: Function to find root of
            a: Lower bound or initial guess
            b: Upper bound (for bracketing methods)
            **kwargs: Additional method-specific arguments

        Returns:
            SolverResult with root and convergence info
        """
        ...


# =============================================================================
# Base Class
# =============================================================================


class BaseSolver(ABC):
    """
    Abstract base class for solvers.

    Provides common functionality and interface for all solver implementations.
    """

    def __init__(self, config: Optional[SolverConfig] = None):
        self.config = config or SolverConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        """Find root of func."""
        pass

    @property
    def requires_bracket(self) -> bool:
        """Whether this solver requires a bracketing interval."""
        return True

    @property
    def requires_derivative(self) -> bool:
        """Whether this solver requires the derivative."""
        return False


# =============================================================================
# Solver Implementations
# =============================================================================


@register_solver(
    "brent",
    description="Brent's method - robust bracketing with superlinear convergence",
    aliases=["brentq"],
    category="bracketing",
)
class BrentSolver(BaseSolver):
    """
    Brent's method root finder.

    Combines bisection, secant, and inverse quadratic interpolation.
    Guaranteed to converge if root is bracketed.
    Typically achieves superlinear convergence.

    Example:
        >>> solver = BrentSolver(tol=1e-12)
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 100,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Brent's Method"

    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        try:
            root, result = brentq(
                func, a, b,
                xtol=self.tol,
                maxiter=self.max_iter,
                full_output=True,
            )
            return SolverResult(
                root=root,
                converged=result.converged,
                iterations=result.iterations,
                function_calls=result.function_calls,
            )
        except ValueError as e:
            # Root not bracketed
            return SolverResult(root=float('nan'), converged=False, error=str(e))


@register_solver(
    "newton",
    description="Newton-Raphson - fast quadratic convergence with derivative",
    aliases=["newton_raphson"],
    category="open",
)
class NewtonSolver(BaseSolver):
    """
    Newton-Raphson root finder.

    Uses derivative for quadratic convergence near root.
    Requires good initial guess; may diverge otherwise.

    If no derivative provided, falls back to secant method.

    Example:
        >>> solver = NewtonSolver(tol=1e-12)
        >>> result = solver.solve(lambda x: x**2 - 2, 1.5, fprime=lambda x: 2*x)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 50,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Newton-Raphson"

    @property
    def requires_bracket(self) -> bool:
        return False

    @property
    def requires_derivative(self) -> bool:
        return True

    def solve(
        self,
        func: Callable[[float], float],
        x0: float,
        x1: float = None,  # Ignored for Newton
        fprime: Callable[[float], float] = None,
        **kwargs,
    ) -> SolverResult:
        try:
            root = newton(
                func, x0,
                fprime=fprime,
                tol=self.tol,
                maxiter=self.max_iter,
            )
            # Verify convergence
            residual = abs(func(root))
            converged = residual < self.tol
            return SolverResult(
                root=root,
                converged=converged,
                error=residual,
            )
        except (RuntimeError, ValueError):
            return SolverResult(root=float('nan'), converged=False)


@register_solver(
    "secant",
    description="Secant method - Newton-like without explicit derivative",
    category="open",
)
class SecantSolver(BaseSolver):
    """
    Secant method root finder.

    Like Newton but approximates derivative from two points.
    Superlinear convergence (order ~1.618).

    Example:
        >>> solver = SecantSolver()
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 50,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Secant Method"

    @property
    def requires_bracket(self) -> bool:
        return False

    def solve(
        self,
        func: Callable[[float], float],
        x0: float,
        x1: float,
        **kwargs,
    ) -> SolverResult:
        # Secant method implementation
        f0 = func(x0)
        f1 = func(x1)
        n_calls = 2

        for i in range(self.max_iter):
            # Use relative tolerance for zero denominator check
            denom = f1 - f0
            rel_tol = 1e-14 * max(abs(f1), abs(f0), 1.0)
            if abs(denom) < rel_tol:
                # Avoid division by near-zero; check for stagnation
                if abs(x1 - x0) < 1e-14 * max(abs(x1), abs(x0), 1.0):
                    # Stagnation detected
                    return SolverResult(
                        root=x1,
                        converged=abs(f1) < self.tol,
                        iterations=i + 1,
                        function_calls=n_calls,
                        error="Stagnation: x values converged" if abs(f1) >= self.tol else None,
                    )
                break

            x2 = x1 - f1 * (x1 - x0) / denom
            f2 = func(x2)
            n_calls += 1

            if abs(f2) < self.tol or abs(x2 - x1) < self.tol:
                return SolverResult(
                    root=x2,
                    converged=True,
                    iterations=i + 1,
                    function_calls=n_calls,
                )

            x0, f0 = x1, f1
            x1, f1 = x2, f2

        return SolverResult(
            root=x1,
            converged=False,
            iterations=self.max_iter,
            function_calls=n_calls,
        )


@register_solver(
    "bisection",
    description="Bisection - most robust, always converges if bracketed",
    aliases=["bisect"],
    category="bracketing",
)
class BisectionSolver(BaseSolver):
    """
    Bisection method root finder.

    Most robust method - always converges if root is bracketed.
    Linear convergence (gains 1 bit per iteration).

    Example:
        >>> solver = BisectionSolver()
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 100,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Bisection"

    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        fa = func(a)
        fb = func(b)
        n_calls = 2

        if fa * fb > 0:
            return SolverResult(
                root=float('nan'),
                converged=False,
                error=f"Root not bracketed: f({a})={fa}, f({b})={fb}",
            )

        for i in range(self.max_iter):
            mid = (a + b) / 2
            fmid = func(mid)
            n_calls += 1

            if abs(fmid) < self.tol or (b - a) / 2 < self.tol:
                return SolverResult(
                    root=mid,
                    converged=True,
                    iterations=i + 1,
                    function_calls=n_calls,
                )

            if fa * fmid < 0:
                b = mid
                fb = fmid
            else:
                a = mid
                fa = fmid

        return SolverResult(
            root=(a + b) / 2,
            converged=False,
            iterations=self.max_iter,
            function_calls=n_calls,
        )


@register_solver(
    "ridder",
    description="Ridder's method - bracketing with superlinear convergence",
    category="bracketing",
)
class RidderSolver(BaseSolver):
    """
    Ridder's method root finder.

    Bracketing method with quadratic convergence.
    More robust than secant, faster than bisection.

    Example:
        >>> solver = RidderSolver()
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 100,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Ridder's Method"

    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        try:
            root = ridder(
                func, a, b,
                xtol=self.tol,
                maxiter=self.max_iter,
            )
            residual = abs(func(root))
            return SolverResult(
                root=root,
                converged=residual < self.tol * 100,
                error=residual,
            )
        except ValueError as e:
            return SolverResult(root=float('nan'), converged=False, error=str(e))


# =============================================================================
# Additional Solver Implementations
# =============================================================================


@register_solver(
    "muller",
    description="Muller's method - quadratic interpolation, finds complex roots",
    category="open",
)
class MullerSolver(BaseSolver):
    """
    Muller's method root finder.

    Uses quadratic interpolation through three points to find roots.
    Can find complex roots even when starting from real initial values.
    Converges with order ~1.84.

    Particularly useful for:
    - Polynomial roots
    - Problems where complex roots are expected
    - When Brent/Newton are not suitable

    Example:
        >>> solver = MullerSolver(tol=1e-10)
        >>> result = solver.solve(lambda x: x**3 - 1, 0.5, 1.5)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 100,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Muller's Method"

    @property
    def requires_bracket(self) -> bool:
        return False

    def solve(
        self,
        func: Callable[[float], float],
        x0: float,
        x1: float,
        x2: float = None,
        **kwargs,
    ) -> SolverResult:
        # Initialize three points
        if x2 is None:
            x2 = (x0 + x1) / 2

        # Ensure we have three distinct points
        pts = sorted([x0, x1, x2])
        x0, x1, x2 = pts[0], pts[1], pts[2]

        f0, f1, f2 = func(x0), func(x1), func(x2)
        n_calls = 3

        for i in range(self.max_iter):
            # Compute divided differences
            h0 = x1 - x0
            h1 = x2 - x1
            d0 = (f1 - f0) / h0 if abs(h0) > 1e-15 else 0
            d1 = (f2 - f1) / h1 if abs(h1) > 1e-15 else 0

            a = (d1 - d0) / (h1 + h0) if abs(h1 + h0) > 1e-15 else 0
            b = a * h1 + d1
            c = f2

            # Quadratic formula with numerical stability
            discriminant = b * b - 4 * a * c

            if discriminant >= 0:
                sqrt_disc = math.sqrt(discriminant)
                if abs(b + sqrt_disc) > abs(b - sqrt_disc):
                    denom = b + sqrt_disc
                else:
                    denom = b - sqrt_disc

                if abs(denom) < 1e-14 * max(abs(b), 1.0):
                    # Fallback to bisection step when denominator too small
                    x3 = (x0 + x2) / 2
                else:
                    x3 = x2 - 2 * c / denom
            else:
                # Complex roots detected - quadratic has no real roots.
                # Instead of using sqrt_disc=0 (which gives vertex, not a root),
                # fall back to a bisection-like step using the midpoint of the
                # interval containing the root. This maintains progress toward
                # the real root that must exist between x0 and x2.
                x3 = (x0 + x2) / 2

            f3 = func(x3)
            n_calls += 1

            # Check convergence
            if abs(f3) < self.tol or abs(x3 - x2) < self.tol:
                return SolverResult(
                    root=x3,
                    converged=True,
                    iterations=i + 1,
                    function_calls=n_calls,
                    error=abs(f3),
                )

            # Shift points
            x0, x1, x2 = x1, x2, x3
            f0, f1, f2 = f1, f2, f3

        return SolverResult(
            root=x2,
            converged=False,
            iterations=self.max_iter,
            function_calls=n_calls,
            error=abs(f2),
        )


@register_solver(
    "halley",
    description="Halley's method - cubic convergence with second derivative",
    category="open",
)
class HalleySolver(BaseSolver):
    """
    Halley's method root finder.

    Uses both first and second derivatives for cubic convergence.
    Faster than Newton when second derivative is available and cheap.

    The iteration is:
        x_{n+1} = x_n - (2 f(x_n) f'(x_n)) / (2 f'(x_n)^2 - f(x_n) f''(x_n))

    Example:
        >>> solver = HalleySolver(tol=1e-12)
        >>> result = solver.solve(
        ...     lambda x: x**3 - 2,
        ...     x0=1.0,
        ...     fprime=lambda x: 3*x**2,
        ...     fprime2=lambda x: 6*x,
        ... )
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 50,
        config: Optional[SolverConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Halley's Method"

    @property
    def requires_bracket(self) -> bool:
        return False

    @property
    def requires_derivative(self) -> bool:
        return True

    def solve(
        self,
        func: Callable[[float], float],
        x0: float,
        x1: float = None,  # Ignored
        fprime: Callable[[float], float] = None,
        fprime2: Callable[[float], float] = None,
        **kwargs,
    ) -> SolverResult:
        if fprime is None:
            return SolverResult(
                root=float('nan'),
                converged=False,
                error="Halley's method requires fprime",
            )

        x = x0
        n_calls = 0

        for i in range(self.max_iter):
            f = func(x)
            fp = fprime(x)
            n_calls += 2

            if fprime2 is not None:
                fpp = fprime2(x)
                n_calls += 1
            else:
                # Approximate second derivative with adaptive step size
                # Use cube root of machine epsilon for optimal finite difference
                eps_cbrt = 6e-6  # ~(machine_epsilon)^(1/3)
                h = eps_cbrt * max(abs(x), 1.0)
                fp_plus = fprime(x + h)
                fp_minus = fprime(x - h)
                n_calls += 2
                # Check for numerical issues in fprime
                if not (math.isfinite(fp_plus) and math.isfinite(fp_minus)):
                    fpp = 0.0  # Fall back to Newton step via fpp=0
                else:
                    fpp = (fp_plus - fp_minus) / (2 * h)

            # Check convergence
            if abs(f) < self.tol:
                return SolverResult(
                    root=x,
                    converged=True,
                    iterations=i + 1,
                    function_calls=n_calls,
                    error=abs(f),
                )

            # Halley's formula
            denom = 2 * fp * fp - f * fpp
            if abs(denom) < 1e-15:
                # Fall back to Newton step
                if abs(fp) > 1e-15:
                    x = x - f / fp
                else:
                    return SolverResult(
                        root=x,
                        converged=False,
                        iterations=i + 1,
                        function_calls=n_calls,
                        error="Zero derivative encountered",
                    )
            else:
                x = x - (2 * f * fp) / denom

        return SolverResult(
            root=x,
            converged=False,
            iterations=self.max_iter,
            function_calls=n_calls,
            error=abs(func(x)),
        )


@register_solver(
    "itp",
    description="ITP method - optimal worst-case bracketing",
    aliases=["interpolate_truncate_project"],
    category="bracketing",
)
class ITPSolver(BaseSolver):
    """
    Interpolate-Truncate-Project (ITP) method root finder.

    A bracketing method with optimal worst-case performance.
    Combines the reliability of bisection with the speed of
    interpolation methods.

    Key properties:
    - Guaranteed worst-case of bisection (n = ceil(log2((b-a)/tol)) + n0)
    - Often achieves superlinear convergence
    - More robust than Brent for difficult functions

    Reference:
        Oliveira & Takahashi (2020). "An Enhancement of the Bisection Method
        Average Performance Preserving Minmax Optimality"

    Example:
        >>> solver = ITPSolver(tol=1e-10)
        >>> result = solver.solve(lambda x: x**3 - x - 2, 1, 2)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_iter: int = 100,
        k1: float = 0.1,
        k2: float = 2.0,
        n0: int = 1,
        config: Optional[SolverConfig] = None,
    ):
        """
        Initialize ITP solver.

        Args:
            tol: Tolerance for convergence
            max_iter: Maximum iterations
            k1: First ITP parameter (controls interpolation)
            k2: Second ITP parameter (must be >= 1)
            n0: Slack parameter for worst-case guarantee
            config: Optional solver configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.k1 = k1
        self.k2 = max(k2, 1.01)  # Ensure k2 > 1 with safe margin
        self.n0 = n0

    @property
    def name(self) -> str:
        return "ITP Method"

    def solve(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        **kwargs,
    ) -> SolverResult:
        # Ensure a < b
        if a > b:
            a, b = b, a

        fa = func(a)
        fb = func(b)
        n_calls = 2

        # Check if root is bracketed
        if fa * fb > 0:
            return SolverResult(
                root=float('nan'),
                converged=False,
                error=f"Root not bracketed: f({a})={fa}, f({b})={fb}",
            )

        # Ensure f(a) < 0 < f(b)
        if fa > 0:
            a, b = b, a
            fa, fb = fb, fa

        # Calculate n_half (theoretical max iterations)
        n_half = max(1, int(math.ceil(math.log2((b - a) / (2 * self.tol)))))
        n_max = n_half + self.n0

        # Warn if max_iter limits accuracy
        actual_max = min(self.max_iter, n_max)
        iter_limited = self.max_iter < n_max

        for j in range(actual_max):
            # Interpolation step (regula falsi)
            x_f = (fb * a - fa * b) / (fb - fa)

            # Bisection point
            x_half = (a + b) / 2

            # Truncation step
            sigma = 1 if x_half > x_f else -1
            delta = self.k1 * abs(b - a) ** self.k2

            if delta <= abs(x_half - x_f):
                x_t = x_f + sigma * delta
            else:
                x_t = x_half

            # Projection step
            r = max(self.tol * (2 ** (n_max - j)) - (b - a) / 2, 0)

            if abs(x_t - x_half) <= r:
                x_itp = x_t
            else:
                x_itp = x_half - sigma * r

            # Evaluate at new point
            y_itp = func(x_itp)
            n_calls += 1

            # Update bracket
            if y_itp > 0:
                b = x_itp
                fb = y_itp
            elif y_itp < 0:
                a = x_itp
                fa = y_itp
            else:
                # Exact root found
                return SolverResult(
                    root=x_itp,
                    converged=True,
                    iterations=j + 1,
                    function_calls=n_calls,
                    error=0.0,
                )

            # Check convergence
            if (b - a) < 2 * self.tol:
                root = (a + b) / 2
                return SolverResult(
                    root=root,
                    converged=True,
                    iterations=j + 1,
                    function_calls=n_calls,
                    error=abs(func(root)),
                )

        root = (a + b) / 2
        error_msg = abs(b - a)
        if iter_limited:
            error_msg = f"max_iter ({self.max_iter}) limits accuracy; need {n_max} iterations for tolerance"
        return SolverResult(
            root=root,
            converged=False,
            iterations=actual_max,
            function_calls=n_calls,
            error=error_msg,
        )


# =============================================================================
# Factory Functions
# =============================================================================


def get_solver(
    method: str = "brent",
    **kwargs,
) -> BaseSolver:
    """
    Factory function to get a solver by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods. New solvers registered via @register_solver
    are automatically available here.

    Args:
        method: Solver name (e.g., 'brent', 'newton', 'bisection')
                or any registered method name/alias
        **kwargs: Additional arguments for the solver

    Returns:
        Solver instance

    Example:
        >>> solver = get_solver('brent', tol=1e-12)
        >>> result = solver.solve(lambda x: x**2 - 2, 1, 2)
        >>>
        >>> # List available solvers
        >>> from quantpricer.numerics.registry import get_available_solvers
        >>> get_available_solvers()
    """
    cls = get_solver_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_solvers()
    raise ValueError(f"Unknown solver: {method}. Available: {available}")
