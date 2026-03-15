"""
Numerical Differentiation Interface.

Provides a unified protocol-based interface for numerical differentiation,
allowing flexible swapping of different methods (finite difference, complex step,
automatic differentiation, etc.).

Design Philosophy:
- Protocol-based for duck typing and flexibility
- Implementations are stateless where possible
- Configuration passed at construction time
- Consistent return types across implementations

Supported Methods:
- Finite Difference: Forward, backward, central differences
- Complex Step: Machine precision accuracy for analytic functions
- Automatic Differentiation: JAX-based forward/reverse mode
- Symbolic: Sympy-based (for exact derivatives when possible)

Example:
    >>> # Swap implementations easily
    >>> diff = CentralDifference(h=1e-6)
    >>> df = diff.derivative(lambda x: x**2, 3.0)  # ~6.0
    >>>
    >>> # Or use complex step for better accuracy
    >>> diff = ComplexStepDifferentiator()
    >>> df = diff.derivative(lambda x: x**2, 3.0)  # Exactly 6.0
    >>>
    >>> # Or use JAX for automatic differentiation
    >>> diff = AADDifferentiator()
    >>> df = diff.derivative(lambda x: x**2, 3.0)

References:
    - Numerical Recipes, Press et al.
    - Squire & Trapp (1998). "Using Complex Variables to Estimate Derivatives"
    - Griewank & Walther (2008). "Evaluating Derivatives"
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol, Union, runtime_checkable
import warnings

import numpy as np

from quantpricer.numerics.registry import (
    register_differentiator,
    get_differentiator_class,
    get_available_differentiators as registry_get_available_differentiators,
)


# =============================================================================
# Enums and Configuration
# =============================================================================


class DifferenceScheme(Enum):
    """Finite difference schemes."""
    FORWARD = "forward"     # f(x+h) - f(x)
    BACKWARD = "backward"   # f(x) - f(x-h)
    CENTRAL = "central"     # f(x+h) - f(x-h)


class DerivativeOrder(Enum):
    """Supported derivative orders."""
    FIRST = 1
    SECOND = 2
    THIRD = 3
    FOURTH = 4


@dataclass
class DifferentiatorConfig:
    """
    Configuration for numerical differentiation.

    Args:
        default_h: Default step size for finite differences
        relative_h: If True, h is relative to x (h_actual = h * max(abs(x), 1))
        verify_accuracy: If True, estimate accuracy and warn if poor
        fallback_enabled: If True, fall back to simpler methods on failure
    """
    default_h: float = 1e-8
    relative_h: bool = True
    verify_accuracy: bool = False
    fallback_enabled: bool = True


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class Differentiator(Protocol):
    """
    Protocol for numerical differentiation.

    Any class implementing this protocol can compute derivatives of functions.
    This enables swapping implementations based on:
    - Accuracy requirements
    - Performance constraints
    - Function characteristics (smooth, noisy, complex-valued)

    Example:
        >>> def price_option(spot: float) -> float:
        ...     # Black-Scholes pricing logic
        ...     return price
        >>>
        >>> diff: Differentiator = CentralDifference()
        >>> delta = diff.derivative(price_option, spot)
        >>> gamma = diff.derivative(price_option, spot, order=2)
    """

    @property
    def name(self) -> str:
        """Human-readable name of this differentiator."""
        ...

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """
        Compute the derivative of func at x.

        Args:
            func: Scalar function f: R -> R
            x: Point at which to evaluate derivative
            order: Derivative order (1=first, 2=second, etc.)

        Returns:
            Approximate value of d^n f/dx^n at x
        """
        ...

    def gradient(
        self,
        func: Callable[..., float],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the gradient of func at x.

        Args:
            func: Scalar function f: R^n -> R
            x: Point at which to evaluate gradient (1D array)

        Returns:
            Gradient vector [df/dx_1, df/dx_2, ..., df/dx_n]
        """
        ...


@runtime_checkable
class VectorDifferentiator(Protocol):
    """
    Extended protocol for vector-valued differentiation.

    Supports Jacobian and Hessian computations.
    """

    def jacobian(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the Jacobian matrix of func at x.

        Args:
            func: Vector function f: R^n -> R^m
            x: Point at which to evaluate Jacobian

        Returns:
            Jacobian matrix J[i,j] = df_i/dx_j
        """
        ...

    def hessian(
        self,
        func: Callable[[np.ndarray], float],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute the Hessian matrix of func at x.

        Args:
            func: Scalar function f: R^n -> R
            x: Point at which to evaluate Hessian

        Returns:
            Hessian matrix H[i,j] = d²f/dx_i dx_j
        """
        ...


# =============================================================================
# Base Implementation
# =============================================================================


class BaseDifferentiator(ABC):
    """
    Abstract base class for differentiators.

    Provides common functionality and default implementations
    for optional protocol methods.
    """

    def __init__(self, config: Optional[DifferentiatorConfig] = None):
        self.config = config or DifferentiatorConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """Compute derivative."""
        pass

    def gradient(
        self,
        func: Callable[..., float],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Default gradient implementation using partial derivatives.

        Computes gradient by differentiating along each dimension.
        """
        x = np.asarray(x, dtype=float)
        n = len(x)
        grad = np.zeros(n)

        for i in range(n):
            def partial(xi: float) -> float:
                x_copy = x.copy()
                x_copy[i] = xi
                return func(*x_copy)

            grad[i] = self.derivative(partial, x[i])

        return grad

    def jacobian(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Default Jacobian implementation.

        Computes Jacobian column by column.
        """
        x = np.asarray(x, dtype=float)
        f0 = np.asarray(func(x))
        n = len(x)
        m = len(f0)

        jac = np.zeros((m, n))

        for j in range(n):
            def column_func(xj: float) -> np.ndarray:
                x_copy = x.copy()
                x_copy[j] = xj
                return func(x_copy)

            # Compute derivative of each output
            for i in range(m):
                def scalar_func(xj: float) -> float:
                    return column_func(xj)[i]
                jac[i, j] = self.derivative(scalar_func, x[j])

        return jac

    def hessian(
        self,
        func: Callable[[np.ndarray], float],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Default Hessian implementation using second derivatives.

        Uses a larger step size than first derivatives since h² appears
        in the denominator, which amplifies numerical errors.
        """
        x = np.asarray(x, dtype=float)
        n = len(x)
        hess = np.zeros((n, n))

        # Use larger step size for Hessian (h² in denominator requires ~sqrt of first-deriv h)
        h = max(1e-4, self._get_step_size(1.0) ** 0.5)
        f0 = func(x)  # Pre-compute center value

        for i in range(n):
            for j in range(i, n):
                if i == j:
                    # Diagonal: d²f/dx_i² using central difference
                    x_plus = x.copy()
                    x_plus[i] += h
                    x_minus = x.copy()
                    x_minus[i] -= h
                    hess[i, i] = (func(x_plus) - 2*f0 + func(x_minus)) / (h * h)
                else:
                    # Off-diagonal: d²f/dx_i dx_j using mixed partial
                    # (f(x+h_i+h_j) - f(x+h_i-h_j) - f(x-h_i+h_j) + f(x-h_i-h_j)) / (4*h_i*h_j)
                    x_pp = x.copy()
                    x_pp[i] += h
                    x_pp[j] += h

                    x_pm = x.copy()
                    x_pm[i] += h
                    x_pm[j] -= h

                    x_mp = x.copy()
                    x_mp[i] -= h
                    x_mp[j] += h

                    x_mm = x.copy()
                    x_mm[i] -= h
                    x_mm[j] -= h

                    hess[i, j] = (func(x_pp) - func(x_pm) - func(x_mp) + func(x_mm)) / (4 * h * h)
                    hess[j, i] = hess[i, j]  # Symmetric

        return hess

    def _get_step_size(self, x: float) -> float:
        """Compute appropriate step size."""
        h = self.config.default_h
        if self.config.relative_h:
            h = h * max(abs(x), 1.0)
        return h


# =============================================================================
# Finite Difference Implementations
# =============================================================================


@register_differentiator(
    "forward",
    description="Forward difference - O(h) accuracy, fast one-sided",
    aliases=["fwd"],
    category="finite_difference",
)
class ForwardDifference(BaseDifferentiator):
    """
    Forward difference differentiation.

    f'(x) ≈ (f(x+h) - f(x)) / h

    First-order accurate: error O(h).
    Simple but less accurate than central difference.

    Use when:
    - Function is only defined on one side
    - Speed is more important than accuracy
    """

    def __init__(
        self,
        h: float = 1e-8,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h = h

    @property
    def name(self) -> str:
        return "Forward Difference"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        h = self._get_step_size(x) if self.h is None else self.h

        if order == 1:
            return (func(x + h) - func(x)) / h
        elif order == 2:
            # f''(x) ≈ (f(x+2h) - 2f(x+h) + f(x)) / h²
            return (func(x + 2*h) - 2*func(x + h) + func(x)) / (h * h)
        elif order == 3:
            return (func(x + 3*h) - 3*func(x + 2*h) + 3*func(x + h) - func(x)) / (h ** 3)
        elif order == 4:
            return (func(x + 4*h) - 4*func(x + 3*h) + 6*func(x + 2*h)
                    - 4*func(x + h) + func(x)) / (h ** 4)
        else:
            raise ValueError(f"Order {order} not supported (max 4)")


@register_differentiator(
    "backward",
    description="Backward difference - O(h) accuracy, one-sided",
    aliases=["bwd"],
    category="finite_difference",
)
class BackwardDifference(BaseDifferentiator):
    """
    Backward difference differentiation.

    f'(x) ≈ (f(x) - f(x-h)) / h

    First-order accurate: error O(h).
    Mirror of forward difference.
    """

    def __init__(
        self,
        h: float = 1e-8,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h = h

    @property
    def name(self) -> str:
        return "Backward Difference"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        h = self._get_step_size(x) if self.h is None else self.h

        if order == 1:
            return (func(x) - func(x - h)) / h
        elif order == 2:
            return (func(x) - 2*func(x - h) + func(x - 2*h)) / (h * h)
        elif order == 3:
            return (func(x) - 3*func(x - h) + 3*func(x - 2*h) - func(x - 3*h)) / (h ** 3)
        elif order == 4:
            return (func(x) - 4*func(x - h) + 6*func(x - 2*h)
                    - 4*func(x - 3*h) + func(x - 4*h)) / (h ** 4)
        else:
            raise ValueError(f"Order {order} not supported (max 4)")


@register_differentiator(
    "central",
    description="Central difference - O(h²) accuracy, symmetric",
    aliases=["center", "symmetric"],
    category="finite_difference",
)
class CentralDifference(BaseDifferentiator):
    """
    Central difference differentiation.

    f'(x) ≈ (f(x+h) - f(x-h)) / (2h)

    Second-order accurate: error O(h²).
    The default choice for most applications.

    Advantages:
    - More accurate than forward/backward for same h
    - Symmetric, cancels odd-order error terms

    Example:
        >>> diff = CentralDifference(h=1e-6)
        >>> diff.derivative(np.sin, 0.0)  # Should be ~1.0 (cos(0))
    """

    def __init__(
        self,
        h: float = 1e-6,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h = h

    @property
    def name(self) -> str:
        return "Central Difference"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        h = self._get_step_size(x) if self.h is None else self.h

        if order == 1:
            return (func(x + h) - func(x - h)) / (2 * h)
        elif order == 2:
            # f''(x) ≈ (f(x+h) - 2f(x) + f(x-h)) / h²
            return (func(x + h) - 2*func(x) + func(x - h)) / (h * h)
        elif order == 3:
            # Higher-order stencil for third derivative
            return (func(x + 2*h) - 2*func(x + h) + 2*func(x - h) - func(x - 2*h)) / (2 * h ** 3)
        elif order == 4:
            return (func(x + 2*h) - 4*func(x + h) + 6*func(x)
                    - 4*func(x - h) + func(x - 2*h)) / (h ** 4)
        else:
            raise ValueError(f"Order {order} not supported (max 4)")


@register_differentiator(
    "high_order",
    description="High-order finite difference - very accurate for smooth functions",
    category="finite_difference",
)
class HighOrderFiniteDifference(BaseDifferentiator):
    """
    High-order accurate finite difference.

    Uses wider stencils for higher accuracy.
    Fourth-order accurate: error O(h⁴).

    More function evaluations but dramatically better accuracy
    for smooth functions.
    """

    def __init__(
        self,
        h: float = 1e-4,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h = h

    @property
    def name(self) -> str:
        return "High-Order Finite Difference"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        h = self._get_step_size(x) if self.h is None else self.h

        if order == 1:
            # 5-point stencil, O(h⁴)
            # f'(x) ≈ (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)
            return (-func(x + 2*h) + 8*func(x + h) - 8*func(x - h) + func(x - 2*h)) / (12 * h)
        elif order == 2:
            # 5-point stencil for second derivative, O(h⁴)
            # f''(x) ≈ (-f(x+2h) + 16f(x+h) - 30f(x) + 16f(x-h) - f(x-2h)) / (12h²)
            return (-func(x + 2*h) + 16*func(x + h) - 30*func(x)
                    + 16*func(x - h) - func(x - 2*h)) / (12 * h * h)
        else:
            # Fall back to central difference for higher orders
            return CentralDifference(h).derivative(func, x, order)


# =============================================================================
# Complex Step Differentiation
# =============================================================================


@register_differentiator(
    "complex",
    description="Complex step - machine precision, O(h²) without cancellation",
    aliases=["complex_step", "cs"],
    category="high_precision",
)
class ComplexStepDifferentiator(BaseDifferentiator):
    """
    Complex step differentiation.

    f'(x) = Im[f(x + ih)] / h

    For analytic functions, this achieves machine precision accuracy
    without subtractive cancellation errors that plague finite differences.

    Key insight: Taylor series in complex plane gives
    f(x + ih) = f(x) + ih*f'(x) - h²*f''(x)/2 - ...
    Im[f(x + ih)] = h*f'(x) - h³*f'''(x)/6 + ...
    Im[f(x + ih)] / h = f'(x) + O(h²)

    With small h (e.g., 1e-20), the error term vanishes without
    numerical cancellation issues.

    Requirements:
    - Function must accept complex inputs
    - Function must be analytic (complex differentiable)

    Example:
        >>> diff = ComplexStepDifferentiator()
        >>> diff.derivative(lambda x: x**3, 2.0)  # Exact: 12.0
    """

    def __init__(
        self,
        h: float = 1e-20,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h = h

    @property
    def name(self) -> str:
        return "Complex Step"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        if order != 1:
            # Complex step only works for first derivative directly
            # For higher orders, we can chain or fall back
            if self.config.fallback_enabled:
                return CentralDifference().derivative(func, x, order)
            raise ValueError("Complex step only supports first-order derivatives directly")

        h = self.h
        try:
            z = complex(x, h)
            fz = func(z)
            return fz.imag / h
        except (TypeError, ValueError):
            # Function doesn't support complex, fall back
            if self.config.fallback_enabled:
                warnings.warn("Function doesn't support complex inputs, falling back to central difference")
                return CentralDifference().derivative(func, x, order)
            raise TypeError("Function must accept complex inputs for complex step differentiation")


# =============================================================================
# Automatic Differentiation (JAX-based)
# =============================================================================


@register_differentiator(
    "aad",
    description="Automatic adjoint differentiation - exact derivatives via JAX",
    aliases=["auto", "jax", "autodiff"],
    category="exact",
)
class AADDifferentiator(BaseDifferentiator):
    """
    Automatic differentiation using JAX.

    Provides exact derivatives (to machine precision) by tracing
    the computational graph and applying the chain rule automatically.

    Advantages:
    - Exact derivatives, not approximations
    - Efficient for many derivatives at once (reverse mode)
    - Works with complex functions

    Requires JAX: pip install jax jaxlib

    Example:
        >>> diff = AADDifferentiator()
        >>> diff.derivative(lambda x: x**2 * np.sin(x), 1.0)
    """

    def __init__(
        self,
        use_jit: bool = True,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.use_jit = use_jit
        self._jax_available = self._check_jax()
        self._warned_jax_fallback = False
        # Cache for JIT-compiled derivative functions: (func_id, order) -> compiled_func
        self._jit_cache: dict = {}

    def _check_jax(self) -> bool:
        """Check if JAX is available."""
        try:
            import jax
            import jax.numpy as jnp
            return True
        except ImportError:
            return False

    @property
    def name(self) -> str:
        return "Automatic Differentiation (JAX)"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        if not self._jax_available:
            if self.config.fallback_enabled:
                if not self._warned_jax_fallback:
                    warnings.warn("JAX not available, falling back to central difference")
                    self._warned_jax_fallback = True
                return CentralDifference().derivative(func, x, order)
            raise ImportError("JAX not available. Install with: pip install jax jaxlib")

        import jax
        import jax.numpy as jnp

        # Wrap function for JAX - use jax-compatible operations
        def jax_func(xval):
            # Don't convert to float - let JAX handle the tracer
            return func(xval)

        # Check cache for JIT-compiled derivative function
        # Use function id and order as cache key
        cache_key = (id(func), order)

        if self.use_jit and cache_key in self._jit_cache:
            deriv_func = self._jit_cache[cache_key]
        else:
            # Compute derivative of specified order
            deriv_func = jax_func
            for _ in range(order):
                deriv_func = jax.grad(deriv_func)

            if self.use_jit:
                deriv_func = jax.jit(deriv_func)
                # Cache the JIT-compiled function for reuse
                self._jit_cache[cache_key] = deriv_func

        result = deriv_func(jnp.array(x, dtype=jnp.float64))
        return float(result)

    def gradient(
        self,
        func: Callable[..., float],
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Compute gradient using JAX reverse mode.

        This is highly efficient - computes all partial derivatives
        in one backward pass at ~3x cost of forward evaluation.
        """
        if not self._jax_available:
            return super().gradient(func, x)

        import jax
        import jax.numpy as jnp

        def jax_func(xval):
            return func(*xval)

        grad_func = jax.grad(jax_func)
        if self.use_jit:
            grad_func = jax.jit(grad_func)

        result = grad_func(jnp.array(x))
        return np.array(result)

    def hessian(
        self,
        func: Callable[[np.ndarray], float],
        x: np.ndarray,
    ) -> np.ndarray:
        """Compute Hessian using JAX."""
        if not self._jax_available:
            return super().hessian(func, x)

        import jax
        import jax.numpy as jnp

        def jax_func(xval):
            return func(np.array(xval))

        hess_func = jax.hessian(jax_func)
        if self.use_jit:
            hess_func = jax.jit(hess_func)

        result = hess_func(jnp.array(x))
        return np.array(result)


# =============================================================================
# Richardson Extrapolation
# =============================================================================


@register_differentiator(
    "richardson",
    description="Richardson extrapolation - higher order accuracy",
    category="extrapolation",
)
class RichardsonExtrapolation(BaseDifferentiator):
    """
    Richardson extrapolation for improved accuracy.

    Combines estimates at different step sizes to cancel
    leading error terms and achieve higher-order accuracy.

    Using step sizes h and h/2:
    f'(x) ≈ (4*D(h/2) - D(h)) / 3  [O(h⁴) from O(h²)]

    Can be applied recursively for even higher accuracy.

    Example:
        >>> diff = RichardsonExtrapolation(base_differentiator=CentralDifference())
        >>> diff.derivative(np.exp, 0.0)  # Should be ~1.0
    """

    def __init__(
        self,
        base_differentiator: Optional[BaseDifferentiator] = None,
        levels: int = 2,
        h: float = 1e-4,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.base = base_differentiator or CentralDifference(h=h)
        self.levels = levels
        self.h = h

    @property
    def name(self) -> str:
        return f"Richardson Extrapolation ({self.levels} levels)"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """
        Compute derivative using Richardson extrapolation.
        """
        h = self._get_step_size(x) if self.h is None else self.h

        # Build table of estimates at different h values
        # R[i][j] = Richardson table entry
        n = self.levels + 1
        R = [[0.0] * n for _ in range(n)]

        # First column: direct estimates at h, h/2, h/4, ...
        # Reuse base differentiator by temporarily modifying its step size
        # to avoid creating new instances (performance optimization)
        original_h = getattr(self.base, 'h', None)
        for i in range(n):
            step = h / (2 ** i)
            self.base.h = step
            R[i][0] = self.base.derivative(func, x, order)

        # Restore original step size
        if original_h is not None:
            self.base.h = original_h

        # Fill in Richardson table
        for j in range(1, n):
            for i in range(j, n):
                factor = 4 ** j
                R[i][j] = (factor * R[i][j-1] - R[i-1][j-1]) / (factor - 1)

        return R[n-1][n-1]


# =============================================================================
# Adaptive Differentiator
# =============================================================================


@register_differentiator(
    "adaptive",
    description="Adaptive step size - automatic error control",
    category="adaptive",
)
class AdaptiveDifferentiator(BaseDifferentiator):
    """
    Adaptive step size differentiation.

    Automatically selects step size by comparing estimates
    at different h values and ensuring convergence.

    Useful when the optimal step size is unknown or varies
    across the domain.
    """

    def __init__(
        self,
        h_initial: float = 1e-4,
        tol: float = 1e-10,
        max_iterations: int = 10,
        config: Optional[DifferentiatorConfig] = None,
    ):
        super().__init__(config)
        self.h_initial = h_initial
        self.tol = tol
        self.max_iterations = max_iterations

    @property
    def name(self) -> str:
        return "Adaptive Differentiator"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        h = self.h_initial
        diff = CentralDifference(h=h)
        prev_estimate = diff.derivative(func, x, order)

        for _ in range(self.max_iterations):
            h /= 2
            diff = CentralDifference(h=h)
            estimate = diff.derivative(func, x, order)

            # Check convergence
            if abs(estimate - prev_estimate) < self.tol * max(abs(estimate), 1.0):
                return estimate

            prev_estimate = estimate

        # Use Richardson extrapolation on final estimates (adaptive method didn't converge)
        import warnings
        warnings.warn(
            f"AdaptiveDifferentiator did not converge after {self.max_iterations} iterations; "
            "falling back to Richardson extrapolation",
            RuntimeWarning,
            stacklevel=2,
        )
        return RichardsonExtrapolation(levels=2, h=h).derivative(func, x, order)


# =============================================================================
# Distributional Derivatives (Schwartz Theory)
# =============================================================================


@runtime_checkable
class MollifierKernel(Protocol):
    """
    Protocol for mollifier kernels used in distributional differentiation.

    A mollifier is a smooth approximation to the Dirac delta function.
    Its derivative is used to compute distributional derivatives of
    non-smooth functions.
    """

    def __call__(self, x: float) -> float:
        """Evaluate the kernel at x."""
        ...

    def derivative(self, x: float) -> float:
        """Evaluate the kernel derivative at x."""
        ...

    @property
    def support(self) -> tuple[float, float]:
        """Return the support interval (may be (-inf, inf) for infinite support)."""
        ...


@dataclass
class GaussianKernel:
    """
    Gaussian mollifier kernel.

    η(x) = exp(-x²/(2σ²)) / (σ√(2π))

    Properties:
    - Infinitely smooth
    - Infinite support (but decays rapidly)
    - Normalized: ∫η(x)dx = 1
    """
    sigma: float = 1.0

    def __call__(self, x: float) -> float:
        return np.exp(-x**2 / (2 * self.sigma**2)) / (self.sigma * np.sqrt(2 * np.pi))

    def derivative(self, x: float) -> float:
        return -x / self.sigma**2 * self(x)

    @property
    def support(self) -> tuple[float, float]:
        return (-np.inf, np.inf)


@dataclass
class BumpKernel:
    """
    Smooth bump function with compact support.

    η(x) = C * exp(-1/(1-x²)) for ``|x|`` < 1, else 0

    Properties:
        - Infinitely smooth (C∞)
        - Compact support [-1, 1]
        - Ideal for localized computations
    """
    _normalization: float = 0.0  # Computed lazily

    def __post_init__(self):
        # Compute normalization constant
        from scipy.integrate import quad
        unnorm = lambda x: np.exp(-1 / (1 - x**2)) if abs(x) < 1 else 0.0
        self._normalization, _ = quad(unnorm, -1, 1)

    def __call__(self, x: float) -> float:
        if abs(x) >= 1:
            return 0.0
        return np.exp(-1 / (1 - x**2)) / self._normalization

    def derivative(self, x: float) -> float:
        if abs(x) >= 1:
            return 0.0
        return -2 * x / (1 - x**2)**2 * self(x)

    @property
    def support(self) -> tuple[float, float]:
        return (-1.0, 1.0)


@dataclass
class RaisedCosineKernel:
    """
    Raised cosine mollifier kernel.

    η(x) = (1 + cos(πx)) / 2 for ``|x|`` < 1, else 0

    Properties:
        - Smooth (C¹)
        - Compact support [-1, 1]
        - Simple and fast to evaluate
    """

    def __call__(self, x: float) -> float:
        if abs(x) >= 1:
            return 0.0
        return (1 + np.cos(np.pi * x)) / 2

    def derivative(self, x: float) -> float:
        if abs(x) >= 1:
            return 0.0
        return -np.pi * np.sin(np.pi * x) / 2

    @property
    def support(self) -> tuple[float, float]:
        return (-1.0, 1.0)


def get_mollifier_kernel(name: str, **kwargs) -> MollifierKernel:
    """Factory function to get a mollifier kernel by name."""
    kernels = {
        "gaussian": GaussianKernel,
        "bump": BumpKernel,
        "raised_cosine": RaisedCosineKernel,
        "cosine": RaisedCosineKernel,
    }
    if name not in kernels:
        raise ValueError(f"Unknown kernel: {name}. Available: {list(kernels.keys())}")
    return kernels[name](**kwargs)


@register_differentiator(
    "mollifier",
    description="Distributional derivative via mollification - handles non-smooth functions",
    aliases=["distributional", "smooth"],
    category="distributional",
)
class MollifierDifferentiator(BaseDifferentiator):
    """
    Distributional derivative via mollification (Schwartz theory).

    Computes derivatives of non-smooth functions by convolving with a
    smooth mollifier kernel. The derivative is computed as:

        f'(x) ≈ ∫ f(y) * η'_ε(x-y) dy

    where η_ε(x) = (1/ε) * η(x/ε) is a scaled mollifier.

    This handles functions that are not classically differentiable:
    - Option payoffs with kinks (call/put at strike)
    - Digital options (Heaviside function)
    - Barrier options (discontinuities)

    Example:
        >>> diff = MollifierDifferentiator(epsilon=0.5, kernel="gaussian")
        >>> # Delta of a call option at the strike
        >>> payoff = lambda S: max(S - 100, 0)
        >>> delta = diff.derivative(payoff, 100)  # ~0.5 (smooth Heaviside)

        >>> # Compare with central difference (unreliable at kink)
        >>> cd = CentralDifference()
        >>> cd.derivative(payoff, 100)  # Depends on step size, unreliable
    """

    def __init__(
        self,
        epsilon: float = 0.1,
        kernel: Union[str, MollifierKernel] = "gaussian",
        n_points: int = 64,
        config: Optional[DifferentiatorConfig] = None,
    ):
        """
        Initialize mollifier differentiator.

        Args:
            epsilon: Smoothing parameter (smaller = more localized but less smooth)
            kernel: Mollifier kernel name or instance ("gaussian", "bump", "raised_cosine")
            n_points: Number of quadrature points for convolution integral
            config: Optional differentiator configuration
        """
        super().__init__(config)
        self.epsilon = epsilon
        self.n_points = n_points

        if isinstance(kernel, str):
            self._kernel = get_mollifier_kernel(kernel)
        else:
            self._kernel = kernel

    @property
    def name(self) -> str:
        kernel_name = type(self._kernel).__name__.replace("Kernel", "")
        return f"Mollifier ({kernel_name}, ε={self.epsilon})"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """
        Compute the distributional derivative at x.

        Uses the convolution formula:
        f^(n)(x) ≈ ∫ f(y) * η^(n)_ε(x-y) dy

        For first derivative:
        f'(x) ≈ (1/ε²) ∫ f(y) * η'((x-y)/ε) dy

        Args:
            func: Function to differentiate (may be non-smooth)
            x: Point at which to evaluate derivative
            order: Derivative order (1 or 2 supported)

        Returns:
            Distributional derivative value
        """
        if order > 2:
            raise NotImplementedError("Orders > 2 not yet implemented for mollifier")

        # Determine integration bounds based on kernel support
        support = self._kernel.support
        if np.isinf(support[0]) or np.isinf(support[1]):
            # For infinite support, use 5 sigma rule
            width = 5.0 * self.epsilon
        else:
            width = self.epsilon * max(abs(support[0]), abs(support[1]))

        a, b = x - width, x + width

        # Use Gauss-Legendre quadrature for the convolution integral
        from scipy.special import roots_legendre
        nodes, weights = roots_legendre(self.n_points)

        # Transform nodes from [-1, 1] to [a, b]
        mid = (b + a) / 2
        half_length = (b - a) / 2
        y_points = mid + half_length * nodes

        # Compute convolution: ∫ f(y) * η'_ε(x-y) dy
        # η'_ε(z) = (1/ε²) * η'(z/ε)
        total = 0.0
        for i, y in enumerate(y_points):
            z = (x - y) / self.epsilon
            if order == 1:
                kernel_deriv = self._kernel.derivative(z) / self.epsilon**2
            else:  # order == 2
                # Second derivative of kernel (computed numerically)
                h = 1e-5
                k1 = self._kernel.derivative(z - h)
                k2 = self._kernel.derivative(z + h)
                kernel_second_deriv = (k2 - k1) / (2 * h)
                kernel_deriv = kernel_second_deriv / self.epsilon**3

            total += weights[i] * func(y) * kernel_deriv

        return half_length * total


@register_differentiator(
    "weak",
    description="Weak derivative via integration by parts - uses test functions",
    category="distributional",
)
class WeakDerivativeDifferentiator(BaseDifferentiator):
    """
    Weak derivative via integration by parts.

    Computes the weak derivative using the definition:
        ∫ f'(x) φ(x) dx = -∫ f(x) φ'(x) dx

    where φ is a localized test function (bump function) centered at the point.

    The weak derivative at x₀ is approximated by choosing a test function
    φ centered at x₀ and solving for f'(x₀) from the integral relation.

    Example:
        >>> diff = WeakDerivativeDifferentiator(support_width=0.1)
        >>> heaviside = lambda x: 1.0 if x > 0 else 0.0
        >>> # Returns smooth approximation at x=0
        >>> diff.derivative(heaviside, 0.0)
    """

    def __init__(
        self,
        support_width: float = 0.1,
        n_points: int = 64,
        config: Optional[DifferentiatorConfig] = None,
    ):
        """
        Initialize weak derivative differentiator.

        Args:
            support_width: Width of the test function support
            n_points: Number of quadrature points for integration
            config: Optional differentiator configuration
        """
        super().__init__(config)
        self.support_width = support_width
        self.n_points = n_points
        self._test_func = BumpKernel()

    @property
    def name(self) -> str:
        return f"Weak Derivative (width={self.support_width})"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """
        Compute the weak derivative at x.

        Uses integration by parts:
        ⟨f', φ⟩ = -⟨f, φ'⟩

        The test function φ is a bump function scaled to have support
        [x - w, x + w] where w is the support_width.

        Args:
            func: Function to differentiate
            x: Point at which to evaluate derivative
            order: Derivative order

        Returns:
            Weak derivative value
        """
        if order != 1:
            raise NotImplementedError("Only first order weak derivative implemented")

        w = self.support_width
        a, b = x - w, x + w

        # Scaled test function: φ(y) = η((y-x)/w) / w
        # Its derivative: φ'(y) = η'((y-x)/w) / w²
        def test_func_deriv(y: float) -> float:
            z = (y - x) / w
            if abs(z) >= 1:
                return 0.0
            return self._test_func.derivative(z) / w**2

        # Compute ∫ f(y) φ'(y) dy using quadrature
        from scipy.special import roots_legendre
        nodes, weights = roots_legendre(self.n_points)

        mid = (b + a) / 2
        half_length = (b - a) / 2
        y_points = mid + half_length * nodes

        integral = 0.0
        for i, y in enumerate(y_points):
            integral += weights[i] * func(y) * test_func_deriv(y)
        integral *= half_length

        # ⟨f', φ⟩ = -⟨f, φ'⟩, and ⟨f', φ⟩ ≈ f'(x) * ∫φ = f'(x) * 1
        # So f'(x) ≈ -∫f(y)φ'(y)dy
        return -integral


@register_differentiator(
    "regularized",
    description="Tikhonov-regularized differentiation for noisy data",
    category="distributional",
)
class RegularizedDifferentiator(BaseDifferentiator):
    """
    Tikhonov-regularized differentiation for noisy functions.

    When function evaluations are noisy (e.g., Monte Carlo prices),
    standard finite differences amplify the noise. Regularization
    trades off bias for reduced variance.

    Uses a smoothed finite difference:
    f'(x) ≈ (1/n) Σᵢ [f(x+hᵢ) - f(x-hᵢ)] / (2hᵢ)

    with weights that penalize small step sizes.

    Example:
        >>> # Noisy function (e.g., Monte Carlo output)
        >>> def noisy_price(S):
        ...     return true_price(S) + np.random.normal(0, 0.01)
        >>>
        >>> diff = RegularizedDifferentiator(regularization=0.01)
        >>> delta = diff.derivative(noisy_price, 100)  # More stable
    """

    def __init__(
        self,
        regularization: float = 1e-4,
        n_estimates: int = 5,
        h_base: float = 1e-3,
        config: Optional[DifferentiatorConfig] = None,
    ):
        """
        Initialize regularized differentiator.

        Args:
            regularization: Regularization strength (larger = more smoothing)
            n_estimates: Number of step sizes to average
            h_base: Base step size
            config: Optional differentiator configuration
        """
        super().__init__(config)
        self.regularization = regularization
        self.n_estimates = n_estimates
        self.h_base = h_base

    @property
    def name(self) -> str:
        return f"Regularized (λ={self.regularization})"

    def derivative(
        self,
        func: Callable[[float], float],
        x: float,
        order: int = 1,
    ) -> float:
        """
        Compute regularized derivative.

        Averages central difference estimates at multiple step sizes,
        with weights that favor larger step sizes (less noisy).

        Args:
            func: Function to differentiate (may be noisy)
            x: Point at which to evaluate derivative
            order: Derivative order

        Returns:
            Regularized derivative estimate
        """
        if order != 1:
            raise NotImplementedError("Only first order regularized derivative implemented")

        # Generate step sizes: h_base, h_base*2, h_base*4, ...
        step_sizes = [self.h_base * (2**i) for i in range(self.n_estimates)]

        # Compute estimates and weights
        estimates = []
        weights = []

        for h in step_sizes:
            # Central difference estimate
            est = (func(x + h) - func(x - h)) / (2 * h)
            estimates.append(est)

            # Weight: larger h gets more weight (less noise)
            # Regularization term penalizes small h
            w = 1.0 / (1.0 + self.regularization / h**2)
            weights.append(w)

        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]

        # Weighted average
        return sum(w * e for w, e in zip(weights, estimates))


# =============================================================================
# Factory Functions
# =============================================================================


def get_differentiator(
    method: str = "central",
    **kwargs,
) -> BaseDifferentiator:
    """
    Factory function to get a differentiator by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods. New differentiators registered via
    @register_differentiator are automatically available here.

    Args:
        method: Differentiator name (e.g., 'central', 'complex', 'aad')
                or any registered method name/alias
        **kwargs: Additional arguments for the differentiator

    Returns:
        Differentiator instance

    Example:
        >>> diff = get_differentiator('central', h=1e-6)
        >>> diff.derivative(np.sin, 0.0)
        >>>
        >>> # List available differentiators
        >>> from quantpricer.numerics.registry import get_available_differentiators
        >>> get_available_differentiators()
    """
    cls = get_differentiator_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_differentiators()
    raise ValueError(f"Unknown method: {method}. Available: {available}")


def numerical_derivative(
    func: Callable[[float], float],
    x: float,
    order: int = 1,
    method: str = "central",
    **kwargs,
) -> float:
    """
    Convenience function to compute a derivative.

    Args:
        func: Function to differentiate
        x: Point at which to evaluate
        order: Derivative order
        method: Differentiation method
        **kwargs: Additional arguments for the differentiator

    Returns:
        Derivative value

    Example:
        >>> numerical_derivative(np.sin, np.pi/4, method='central')
    """
    diff = get_differentiator(method, **kwargs)
    return diff.derivative(func, x, order)


def numerical_gradient(
    func: Callable[..., float],
    x: np.ndarray,
    method: str = "central",
    **kwargs,
) -> np.ndarray:
    """
    Convenience function to compute a gradient.

    Args:
        func: Function to differentiate (f: R^n -> R)
        x: Point at which to evaluate
        method: Differentiation method
        **kwargs: Additional arguments for the differentiator

    Returns:
        Gradient vector
    """
    diff = get_differentiator(method, **kwargs)
    return diff.gradient(func, x)
