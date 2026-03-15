"""
Integration types, result classes, and protocols.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class IntegrationResult:
    """
    Result from numerical integration.

    Attributes:
        value: Computed integral value
        error: Estimated error (if available)
        n_evals: Number of function evaluations used
        converged: Whether the method converged to tolerance
        info: Additional method-specific information
    """

    value: float
    error: Optional[float] = None
    n_evals: Optional[int] = None
    converged: bool = True
    info: Optional[dict] = None

    def __repr__(self) -> str:
        parts = [f"value={self.value:.6g}"]
        if self.error is not None:
            parts.append(f"error={self.error:.2e}")
        if self.n_evals is not None:
            parts.append(f"n_evals={self.n_evals}")
        return f"IntegrationResult({', '.join(parts)})"


class IntegrationMethod(Enum):
    """Available integration methods."""

    GAUSS_LEGENDRE = "gauss_legendre"
    GAUSS_LAGUERRE = "gauss_laguerre"
    GAUSS_HERMITE = "gauss_hermite"
    SIMPSON = "simpson"
    TRAPEZOIDAL = "trapezoidal"
    MONTE_CARLO = "monte_carlo"
    ADAPTIVE = "adaptive"
    ROMBERG = "romberg"


@dataclass
class IntegratorConfig:
    """
    Configuration for numerical integration.

    Args:
        default_tol: Default tolerance for adaptive methods
        max_evals: Maximum function evaluations
        min_points: Minimum number of quadrature points
        verify_convergence: If True, check for convergence
    """

    default_tol: float = 1e-10
    max_evals: int = 1000
    min_points: int = 16
    verify_convergence: bool = True


@runtime_checkable
class Integrator(Protocol):
    """
    Protocol for numerical integration.

    Any class implementing this protocol can compute definite integrals.
    This enables swapping implementations based on:
    - Integrand characteristics (smooth, singular, oscillatory)
    - Domain type (finite, semi-infinite, infinite)
    - Accuracy requirements
    - Dimensionality

    Example:
        >>> integrator: Integrator = GaussLegendreIntegrator(n_points=64)
        >>> result = integrator.integrate(lambda x: np.exp(-x**2), -5, 5)
    """

    @property
    def name(self) -> str:
        """Human-readable name of this integrator."""
        ...

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """
        Compute the definite integral of func from a to b.

        Args:
            func: Function to integrate f: R -> R
            a: Lower limit
            b: Upper limit

        Returns:
            IntegrationResult with value and optional error estimate
        """
        ...


@runtime_checkable
class SemiInfiniteIntegrator(Protocol):
    """Extended protocol for semi-infinite integrals."""

    def integrate_to_infinity(
        self,
        func: Callable[[float], float],
        a: float,
    ) -> IntegrationResult:
        """
        Integrate from a to infinity.

        Args:
            func: Function to integrate
            a: Lower limit

        Returns:
            IntegrationResult
        """
        ...

    def integrate_from_negative_infinity(
        self,
        func: Callable[[float], float],
        b: float,
    ) -> IntegrationResult:
        """
        Integrate from -infinity to b.

        Args:
            func: Function to integrate
            b: Upper limit

        Returns:
            IntegrationResult
        """
        ...


@runtime_checkable
class MultiDimensionalIntegrator(Protocol):
    """Protocol for multi-dimensional integration."""

    def integrate_nd(
        self,
        func: Callable[[np.ndarray], float],
        bounds: list[tuple[float, float]],
    ) -> IntegrationResult:
        """
        Integrate over a hypercube.

        Args:
            func: Function f: R^n -> R
            bounds: List of (lower, upper) bounds for each dimension

        Returns:
            IntegrationResult
        """
        ...


class BaseIntegrator(ABC):
    """
    Abstract base class for integrators.

    Provides common functionality and default implementations.
    """

    def __init__(self, config: Optional[IntegratorConfig] = None):
        self.config = config or IntegratorConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """Compute integral."""
        pass

    def integrate_to_infinity(
        self,
        func: Callable[[float], float],
        a: float,
    ) -> IntegrationResult:
        """
        Default implementation for semi-infinite integrals.

        Uses transformation x = a + t/(1-t) to map [0,1) -> [a, inf).
        """

        def transformed(t: float) -> float:
            # Guard against t very close to 1.0 to prevent numerical instability
            denom = 1 - t
            if denom < 1e-14:
                return 0.0
            x = a + t / denom
            jacobian = 1 / denom ** 2
            return func(x) * jacobian

        return self.integrate(transformed, 0.0, 1.0 - 1e-10)

    def integrate_from_negative_infinity(
        self,
        func: Callable[[float], float],
        b: float,
    ) -> IntegrationResult:
        """
        Default implementation for integrals from -infinity.

        Uses transformation x = b - t/(1-t).
        """

        def transformed(t: float) -> float:
            # Guard against t very close to 1.0 to prevent numerical instability
            denom = 1 - t
            if denom < 1e-14:
                return 0.0
            x = b - t / denom
            jacobian = 1 / denom ** 2
            return func(x) * jacobian

        return self.integrate(transformed, 0.0, 1.0 - 1e-10)
