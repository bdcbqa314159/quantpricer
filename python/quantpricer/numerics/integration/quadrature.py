"""
Quadrature rules and basic integration methods.
"""

import math
from typing import Callable, Optional

import numpy as np
from scipy.special import roots_legendre, roots_laguerre

from quantpricer.numerics.integration.types import IntegrationResult


class _GaussLegendreQuadrature:
    """
    Gauss-Legendre quadrature for finite intervals.

    Optimal for smooth integrands on finite intervals.
    Exact for polynomials of degree 2n-1 with n points.

    Example:
        >>> gl = _GaussLegendreQuadrature(n=32)
        >>> gl.integrate(lambda x: np.exp(-x**2), -1, 1)
    """

    def __init__(self, n: int = 64):
        """
        Initialize Gauss-Legendre quadrature.

        Args:
            n: Number of quadrature points
        """
        self.n = n
        # Get nodes and weights on [-1, 1]
        self.nodes, self.weights = roots_legendre(n)

    def integrate(
        self,
        func: Callable[[float], float],
        a: float = -1,
        b: float = 1,
    ) -> float:
        """
        Integrate function over [a, b].

        Args:
            func: Function to integrate
            a: Lower limit
            b: Upper limit

        Returns:
            Integral value
        """
        # Transform from [-1, 1] to [a, b]
        mid = (b + a) / 2
        half_length = (b - a) / 2

        # Transformed nodes
        x = mid + half_length * self.nodes

        # Apply function and weights
        values = np.array([func(xi) for xi in x])
        return half_length * np.sum(self.weights * values)


class _GaussLaguerreQuadrature:
    """
    Gauss-Laguerre quadrature for semi-infinite intervals.

    Optimal for integrands of form f(x) * exp(-x) on [0, inf).

    Useful for option pricing with exponential decay.

    Example:
        >>> gl = _GaussLaguerreQuadrature(n=32)
        >>> # Integrate x^2 * exp(-x) from 0 to inf
        >>> gl.integrate(lambda x: x**2)  # Should be 2 (Gamma(3))
    """

    def __init__(self, n: int = 64):
        """
        Initialize Gauss-Laguerre quadrature.

        Args:
            n: Number of quadrature points
        """
        self.n = n
        self.nodes, self.weights = roots_laguerre(n)

    def integrate(
        self,
        func: Callable[[float], float],
        scale: float = 1.0,
    ) -> float:
        """
        Integrate func(x) * exp(-x/scale) over [0, inf).

        Uses the standard Laguerre quadrature rule:
        ∫f(x)*exp(-x)dx ≈ Σ w_i * f(x_i)

        With scaling: ∫f(x)*exp(-x/scale)dx = scale * ∫f(scale*u)*exp(-u)du

        Args:
            func: Function to integrate (without exp(-x) factor)
            scale: Scaling factor for x (default 1.0)

        Returns:
            Integral value
        """
        # Transform nodes for scaling: x = scale * u
        x = scale * self.nodes
        values = np.array([func(xi) for xi in x])
        return scale * np.sum(self.weights * values)


class _GaussHermiteQuadrature:
    """
    Gauss-Hermite quadrature for Gaussian-weighted integrals.

    Optimal for integrands of form f(x) * exp(-x^2) on (-inf, inf).

    Essential for normal distribution expectations.

    Example:
        >>> gh = _GaussHermiteQuadrature(n=32)
        >>> # E[X^2] where X ~ N(0, 1)
        >>> gh.integrate(lambda x: x**2) * (1/np.sqrt(np.pi))  # Should be 0.5
    """

    def __init__(self, n: int = 64):
        """
        Initialize Gauss-Hermite quadrature.

        Args:
            n: Number of quadrature points
        """
        from scipy.special import roots_hermite

        self.n = n
        self.nodes, self.weights = roots_hermite(n)

    def integrate(self, func: Callable[[float], float]) -> float:
        """
        Integrate func(x) * exp(-x^2) over (-inf, inf).

        Args:
            func: Function to integrate (without exp(-x^2) factor)

        Returns:
            Integral value
        """
        values = np.array([func(xi) for xi in self.nodes])
        return np.sum(self.weights * values)

    def expectation_normal(
        self,
        func: Callable[[float], float],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> float:
        """
        Compute E[f(X)] where X ~ N(mean, std^2).

        Args:
            func: Function to compute expectation of
            mean: Mean of normal distribution
            std: Standard deviation

        Returns:
            Expected value E[f(X)]
        """
        # Transform: X = mean + std * sqrt(2) * z where z is Hermite node
        sqrt2 = math.sqrt(2)
        sqrt_pi = math.sqrt(math.pi)

        def transformed(z):
            x = mean + std * sqrt2 * z
            return func(x)

        # Normalize by 1/sqrt(pi)
        values = np.array([transformed(zi) for zi in self.nodes])
        return np.sum(self.weights * values) / sqrt_pi


def simpson_rule(
    func: Callable[[float], float],
    a: float,
    b: float,
    n: int = 100,
) -> float:
    """
    Simpson's rule for numerical integration.

    Composite Simpson's rule for when scipy is overkill.

    Args:
        func: Function to integrate
        a: Lower limit
        b: Upper limit
        n: Number of intervals (must be even)

    Returns:
        Integral approximation
    """
    if n % 2 == 1:
        n += 1

    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.array([func(xi) for xi in x])

    # Simpson's weights: 1, 4, 2, 4, 2, ..., 4, 1
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4  # Odd indices
    weights[2:-1:2] = 2  # Even indices

    return h / 3 * np.sum(weights * y)


def trapezoidal_rule(
    func: Callable[[float], float],
    a: float,
    b: float,
    n: int = 100,
) -> float:
    """
    Trapezoidal rule for numerical integration.

    Simple and robust, especially good for periodic functions.

    Args:
        func: Function to integrate
        a: Lower limit
        b: Upper limit
        n: Number of intervals

    Returns:
        Integral approximation
    """
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = np.array([func(xi) for xi in x])

    # Trapezoidal weights: 0.5, 1, 1, ..., 1, 0.5
    weights = np.ones(n + 1)
    weights[0] = 0.5
    weights[-1] = 0.5

    return h * np.sum(weights * y)


def monte_carlo_integrate(
    func: Callable[[float], float],
    a: float,
    b: float,
    n_samples: int = 10000,
    seed: Optional[int] = None,
) -> IntegrationResult:
    """
    Monte Carlo integration.

    Useful for high-dimensional integrals where deterministic
    methods fail due to curse of dimensionality.

    Args:
        func: Function to integrate
        a: Lower limit
        b: Upper limit
        n_samples: Number of random samples
        seed: Random seed for reproducibility

    Returns:
        IntegrationResult with value and standard error
    """
    rng = np.random.default_rng(seed)

    # Uniform samples on [a, b]
    x = rng.uniform(a, b, n_samples)
    values = np.array([func(xi) for xi in x])

    # Monte Carlo estimate
    mean = np.mean(values)
    value = (b - a) * mean

    # Standard error
    std = np.std(values, ddof=1)
    error = (b - a) * std / math.sqrt(n_samples)

    return IntegrationResult(value=value, error=error, n_evals=n_samples)
