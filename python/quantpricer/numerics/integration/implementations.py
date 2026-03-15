"""
Integrator implementations registered with the numerics registry.
"""

import math
from typing import Callable, Optional

import numpy as np
from scipy.integrate import quad, fixed_quad

from quantpricer.numerics.registry import register_integrator
from quantpricer.numerics.integration.types import (
    IntegrationResult,
    IntegratorConfig,
    BaseIntegrator,
)
from quantpricer.numerics.integration.quadrature import (
    _GaussLegendreQuadrature,
    _GaussLaguerreQuadrature,
    _GaussHermiteQuadrature,
    simpson_rule,
    trapezoidal_rule,
    monte_carlo_integrate,
)


@register_integrator(
    "gauss_legendre",
    description="Gauss-Legendre quadrature - optimal for smooth functions",
    aliases=["gauss", "gl"],
    category="quadrature",
)
class GaussLegendreIntegrator(BaseIntegrator):
    """
    Gauss-Legendre integrator implementing the Integrator protocol.

    Optimal for smooth integrands on finite intervals.
    Exact for polynomials of degree 2n-1 with n points.

    Example:
        >>> integrator = GaussLegendreIntegrator(n_points=64)
        >>> result = integrator.integrate(lambda x: x**2, 0, 1)
        >>> result.value  # ~0.333
    """

    def __init__(
        self,
        n_points: int = 64,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_points = n_points
        self._quadrature = _GaussLegendreQuadrature(n=n_points)

    @property
    def name(self) -> str:
        return f"Gauss-Legendre ({self.n_points} points)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        value = self._quadrature.integrate(func, a, b)
        return IntegrationResult(value=value, n_evals=self.n_points)


@register_integrator(
    "gauss_laguerre",
    description="Gauss-Laguerre quadrature - optimal for semi-infinite integrals with exponential decay",
    aliases=["laguerre", "gla"],
    category="quadrature",
)
class GaussLaguerreIntegrator(BaseIntegrator):
    """
    Gauss-Laguerre integrator for semi-infinite integrals.

    Optimal for integrands of form f(x) * exp(-x) on [0, inf).
    Useful for option pricing with exponential decay.

    Example:
        >>> integrator = GaussLaguerreIntegrator(n_points=32)
        >>> # Integrate x^2 * exp(-x) from 0 to inf
        >>> result = integrator.integrate_weighted(lambda x: x**2)
        >>> result.value  # Should be 2 (Gamma(3))
    """

    def __init__(
        self,
        n_points: int = 64,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_points = n_points
        self._quadrature = _GaussLaguerreQuadrature(n=n_points)

    @property
    def name(self) -> str:
        return f"Gauss-Laguerre ({self.n_points} points)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """
        Standard integrate interface for finite intervals.

        For semi-infinite integrals, use integrate_weighted() or integrate_to_infinity().
        For finite [a, b], prefer GaussLegendreIntegrator.
        """
        if b == np.inf or b > 1e10:
            return self.integrate_to_infinity(func, a)
        # For finite intervals, this is not the optimal method
        # Fall back to a shifted semi-infinite integration
        return self.integrate_to_infinity(func, a)

    def integrate_weighted(
        self,
        func: Callable[[float], float],
        scale: float = 1.0,
    ) -> IntegrationResult:
        """
        Integrate f(x) * exp(-x/scale) over [0, inf).

        This is the natural form for Gauss-Laguerre quadrature.

        Args:
            func: Function to integrate (without exp(-x) factor)
            scale: Scaling factor for x

        Returns:
            IntegrationResult
        """
        value = self._quadrature.integrate(func, scale=scale)
        return IntegrationResult(value=value, n_evals=self.n_points)

    def integrate_to_infinity(
        self,
        func: Callable[[float], float],
        a: float = 0.0,
    ) -> IntegrationResult:
        """
        Integrate f(x) from a to infinity (without exponential weight).

        Transforms the integral to use Laguerre quadrature:
        ∫f(x)dx = ∫[f(x)*exp(x)]*exp(-x)dx

        Args:
            func: Function to integrate
            a: Lower limit (default 0)

        Returns:
            IntegrationResult
        """
        if a == 0:
            # ∫_0^∞ f(x)dx = ∫_0^∞ [f(x)*exp(x)]*exp(-x)dx
            def weighted_func(x):
                # Cap exponent at 700 to prevent overflow (exp(700) ≈ 1e304)
                exp_x = np.exp(np.minimum(x, 700.0))
                return func(x) * exp_x

            value = self._quadrature.integrate(weighted_func, scale=1.0)
        else:
            # Shift: ∫_a^∞ f(x)dx = ∫_0^∞ f(t+a)dt
            # = ∫_0^∞ [f(t+a)*exp(t)]*exp(-t)dt
            def shifted_func(t):
                # Cap exponent at 700 to prevent overflow
                exp_t = np.exp(np.minimum(t, 700.0))
                return func(t + a) * exp_t

            value = self._quadrature.integrate(shifted_func, scale=1.0)

        return IntegrationResult(value=value, n_evals=self.n_points)


@register_integrator(
    "gauss_hermite",
    description="Gauss-Hermite quadrature - optimal for Gaussian-weighted integrals",
    aliases=["hermite", "gh"],
    category="quadrature",
)
class GaussHermiteIntegrator(BaseIntegrator):
    """
    Gauss-Hermite integrator for Gaussian-weighted integrals.

    Optimal for integrands of form f(x) * exp(-x^2) on (-inf, inf).
    Essential for normal distribution expectations in finance.

    Example:
        >>> integrator = GaussHermiteIntegrator(n_points=32)
        >>> # E[X^2] where X ~ N(0, 1)
        >>> result = integrator.expectation_normal(lambda x: x**2, mean=0, std=1)
        >>> result.value  # Should be 1.0 (variance of standard normal)
    """

    def __init__(
        self,
        n_points: int = 64,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_points = n_points
        self._quadrature = _GaussHermiteQuadrature(n=n_points)

    @property
    def name(self) -> str:
        return f"Gauss-Hermite ({self.n_points} points)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """
        Standard integrate interface for finite intervals.

        For Gaussian-weighted integrals, use integrate_weighted() or expectation_normal().
        This method approximates finite integrals via truncation.
        """
        if a == -np.inf and b == np.inf:
            return self.integrate_weighted(func)
        # For finite intervals, this is not optimal
        # Use Gauss-Legendre instead for [a, b]
        # Here we approximate by assuming the function is negligible outside [a, b]
        def truncated(x):
            if a <= x <= b:
                # Cap exponent at 700 to prevent overflow
                return func(x) * np.exp(np.minimum(x * x, 700.0))
            return 0.0

        value = self._quadrature.integrate(truncated)
        return IntegrationResult(value=value, n_evals=self.n_points)

    def integrate_weighted(
        self,
        func: Callable[[float], float],
    ) -> IntegrationResult:
        """
        Integrate f(x) * exp(-x^2) over (-inf, inf).

        This is the natural form for Gauss-Hermite quadrature.

        Args:
            func: Function to integrate (without exp(-x^2) factor)

        Returns:
            IntegrationResult
        """
        value = self._quadrature.integrate(func)
        return IntegrationResult(value=value, n_evals=self.n_points)

    def expectation_normal(
        self,
        func: Callable[[float], float],
        mean: float = 0.0,
        std: float = 1.0,
    ) -> IntegrationResult:
        """
        Compute E[f(X)] where X ~ N(mean, std^2).

        This is the most common use case in quantitative finance.

        Args:
            func: Function to compute expectation of
            mean: Mean of normal distribution
            std: Standard deviation

        Returns:
            IntegrationResult with expected value
        """
        value = self._quadrature.expectation_normal(func, mean=mean, std=std)
        return IntegrationResult(value=value, n_evals=self.n_points)


@register_integrator(
    "simpson",
    description="Simpson's rule - simple and effective composite rule",
    category="composite",
)
class SimpsonIntegrator(BaseIntegrator):
    """
    Simpson's rule integrator implementing the Integrator protocol.

    Simple composite rule, fourth-order accurate for smooth functions.

    Example:
        >>> integrator = SimpsonIntegrator(n_intervals=100)
        >>> result = integrator.integrate(lambda x: x**2, 0, 1)
    """

    def __init__(
        self,
        n_intervals: int = 100,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        # Ensure even number of intervals
        self.n_intervals = n_intervals if n_intervals % 2 == 0 else n_intervals + 1

    @property
    def name(self) -> str:
        return f"Simpson's Rule ({self.n_intervals} intervals)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        value = simpson_rule(func, a, b, n=self.n_intervals)
        return IntegrationResult(value=value, n_evals=self.n_intervals + 1)


@register_integrator(
    "trapezoidal",
    description="Trapezoidal rule - robust, excellent for periodic functions",
    aliases=["trapezoid"],
    category="composite",
)
class TrapezoidalIntegrator(BaseIntegrator):
    """
    Trapezoidal rule integrator implementing the Integrator protocol.

    Simple and robust, especially good for periodic functions.

    Example:
        >>> integrator = TrapezoidalIntegrator(n_intervals=100)
        >>> result = integrator.integrate(np.sin, 0, 2*np.pi)  # ~0
    """

    def __init__(
        self,
        n_intervals: int = 100,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_intervals = n_intervals

    @property
    def name(self) -> str:
        return f"Trapezoidal Rule ({self.n_intervals} intervals)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        value = trapezoidal_rule(func, a, b, n=self.n_intervals)
        return IntegrationResult(value=value, n_evals=self.n_intervals + 1)


@register_integrator(
    "monte_carlo",
    description="Monte Carlo integration - handles high dimensions",
    aliases=["mc"],
    category="stochastic",
)
class MonteCarloIntegrator(BaseIntegrator):
    """
    Monte Carlo integrator implementing the Integrator protocol.

    Useful for high-dimensional integrals where deterministic
    methods fail due to curse of dimensionality.

    Error decreases as O(1/sqrt(n_samples)).

    Example:
        >>> integrator = MonteCarloIntegrator(n_samples=100000)
        >>> result = integrator.integrate(lambda x: x**2, 0, 1)
    """

    def __init__(
        self,
        n_samples: int = 10000,
        seed: Optional[int] = None,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_samples = n_samples
        self.seed = seed

    @property
    def name(self) -> str:
        return f"Monte Carlo ({self.n_samples} samples)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        return monte_carlo_integrate(func, a, b, self.n_samples, self.seed)

    def integrate_nd(
        self,
        func: Callable[[np.ndarray], float],
        bounds: list[tuple[float, float]],
    ) -> IntegrationResult:
        """
        Multi-dimensional Monte Carlo integration.

        Args:
            func: Function f: R^n -> R
            bounds: List of (lower, upper) bounds for each dimension

        Returns:
            IntegrationResult
        """
        rng = np.random.default_rng(self.seed)
        n_dims = len(bounds)

        # Generate samples in hypercube
        samples = np.zeros((self.n_samples, n_dims))
        volume = 1.0
        for i, (lo, hi) in enumerate(bounds):
            samples[:, i] = rng.uniform(lo, hi, self.n_samples)
            volume *= hi - lo

        # Evaluate function
        values = np.array([func(samples[j, :]) for j in range(self.n_samples)])

        # Monte Carlo estimate
        mean = np.mean(values)
        value = volume * mean

        # Standard error
        std = np.std(values, ddof=1)
        error = volume * std / math.sqrt(self.n_samples)

        return IntegrationResult(value=value, error=error, n_evals=self.n_samples)


@register_integrator(
    "adaptive",
    description="Adaptive quadrature - automatic refinement for difficult integrands",
    aliases=["quad"],
    category="adaptive",
)
class AdaptiveIntegrator(BaseIntegrator):
    """
    Adaptive quadrature integrator implementing the Integrator protocol.

    Uses scipy's QUADPACK routines for automatic step size selection.
    Handles singularities and difficult integrands.

    Example:
        >>> integrator = AdaptiveIntegrator(tol=1e-12)
        >>> result = integrator.integrate(lambda x: 1/np.sqrt(x), 0, 1)
    """

    def __init__(
        self,
        tol: float = 1e-10,
        max_subdivisions: int = 50,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_subdivisions = max_subdivisions

    @property
    def name(self) -> str:
        return f"Adaptive (tol={self.tol:.0e})"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        try:
            value, error, info_dict = quad(
                func,
                a,
                b,
                epsabs=self.tol,
                epsrel=self.tol,
                limit=self.max_subdivisions,
                full_output=True,
            )
            n_evals = info_dict.get("neval", None)
            return IntegrationResult(value=value, error=error, n_evals=n_evals)
        except (TypeError, ValueError):
            # Fall back to basic quad if full_output causes issues
            # (e.g., older scipy versions or unexpected return format)
            value, error = quad(func, a, b, epsabs=self.tol, epsrel=self.tol)
            return IntegrationResult(value=value, error=error)

    def integrate_to_infinity(
        self,
        func: Callable[[float], float],
        a: float,
    ) -> IntegrationResult:
        """Integrate from a to infinity using scipy's infinite integral."""
        value, error = quad(func, a, np.inf, epsabs=self.tol, epsrel=self.tol)
        return IntegrationResult(value=value, error=error)

    def integrate_from_negative_infinity(
        self,
        func: Callable[[float], float],
        b: float,
    ) -> IntegrationResult:
        """Integrate from -infinity to b using scipy's infinite integral."""
        value, error = quad(func, -np.inf, b, epsabs=self.tol, epsrel=self.tol)
        return IntegrationResult(value=value, error=error)


@register_integrator(
    "romberg",
    description="Romberg integration - Richardson extrapolation for high accuracy",
    category="adaptive",
)
class RombergIntegrator(BaseIntegrator):
    """
    Romberg integration using Richardson extrapolation.

    Combines trapezoidal rule estimates at different step sizes
    to achieve higher accuracy.

    Particularly effective for smooth, analytic integrands.

    Example:
        >>> integrator = RombergIntegrator(max_steps=10)
        >>> result = integrator.integrate(np.exp, 0, 1)
    """

    def __init__(
        self,
        max_steps: int = 10,
        tol: float = 1e-12,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.max_steps = max_steps
        self.tol = tol

    @property
    def name(self) -> str:
        return f"Romberg (max_steps={self.max_steps})"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """Romberg integration using Richardson extrapolation."""
        # Romberg table
        R = np.zeros((self.max_steps, self.max_steps))

        # Initial trapezoidal estimate
        h = b - a
        R[0, 0] = 0.5 * h * (func(a) + func(b))
        n_evals = 2

        for i in range(1, self.max_steps):
            # Refined trapezoidal estimate
            h = h / 2
            n = 2 ** (i - 1)
            midpoints = a + h * (2 * np.arange(n) + 1)
            sum_midpoints = sum(func(x) for x in midpoints)
            R[i, 0] = 0.5 * R[i - 1, 0] + h * sum_midpoints
            n_evals += n

            # Richardson extrapolation
            for j in range(1, i + 1):
                factor = 4**j
                R[i, j] = (factor * R[i, j - 1] - R[i - 1, j - 1]) / (factor - 1)

            # Check convergence
            if i > 0 and abs(R[i, i] - R[i - 1, i - 1]) < self.tol:
                return IntegrationResult(
                    value=R[i, i],
                    error=abs(R[i, i] - R[i, i - 1]),
                    n_evals=n_evals,
                    converged=True,
                )

        return IntegrationResult(
            value=R[self.max_steps - 1, self.max_steps - 1],
            error=abs(
                R[self.max_steps - 1, self.max_steps - 1]
                - R[self.max_steps - 1, self.max_steps - 2]
            ),
            n_evals=n_evals,
            converged=False,
        )


@register_integrator(
    "gauss_kronrod",
    description="Gauss-Kronrod quadrature - embedded error estimate",
    aliases=["gk"],
    category="quadrature",
)
class GaussKronrodIntegrator(BaseIntegrator):
    """
    Gauss-Kronrod integrator for finite intervals.

    Uses embedded Gauss-Kronrod rules to provide error estimates.
    This is the basis for many adaptive quadrature schemes.

    The Kronrod extension adds points to a Gauss rule to estimate error.

    Example:
        >>> integrator = GaussKronrodIntegrator(n_gauss=15)
        >>> result = integrator.integrate(lambda x: x**3, 0, 1)
    """

    def __init__(
        self,
        n_gauss: int = 15,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.n_gauss = n_gauss
        # Kronrod rule uses 2n+1 points
        self.n_kronrod = 2 * n_gauss + 1

    @property
    def name(self) -> str:
        return f"Gauss-Kronrod ({self.n_gauss}/{self.n_kronrod})"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        """Use scipy's fixed_quad for Gauss rule, estimate error with more points."""
        # Gauss estimate
        gauss_val, _ = fixed_quad(func, a, b, n=self.n_gauss)

        # Kronrod estimate (higher-order Gauss)
        kronrod_val, _ = fixed_quad(func, a, b, n=self.n_kronrod)

        # Error estimate
        error = abs(kronrod_val - gauss_val)

        return IntegrationResult(
            value=kronrod_val,
            error=error,
            n_evals=self.n_gauss + self.n_kronrod,
        )


@register_integrator(
    "composite",
    description="Composite integrator - splits interval for difficult integrands",
    category="composite",
)
class CompositeIntegrator(BaseIntegrator):
    """
    Composite integrator that splits the interval.

    Useful when the integrand has known features at certain points
    or when different methods work better in different regions.

    Example:
        >>> integrator = CompositeIntegrator(
        ...     base_integrator=GaussLegendreIntegrator(),
        ...     split_points=[0.5],
        ... )
        >>> result = integrator.integrate(func, 0, 1)
    """

    def __init__(
        self,
        base_integrator: Optional[BaseIntegrator] = None,
        split_points: Optional[list[float]] = None,
        n_intervals: int = 10,
        config: Optional[IntegratorConfig] = None,
    ):
        super().__init__(config)
        self.base = base_integrator or GaussLegendreIntegrator()
        self.split_points = split_points
        self.n_intervals = n_intervals

    @property
    def name(self) -> str:
        if self.split_points:
            return f"Composite ({len(self.split_points)+1} panels)"
        return f"Composite ({self.n_intervals} intervals)"

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
    ) -> IntegrationResult:
        if self.split_points:
            points = sorted([a] + [p for p in self.split_points if a < p < b] + [b])
        else:
            points = list(np.linspace(a, b, self.n_intervals + 1))

        total_value = 0.0
        total_error = 0.0
        total_evals = 0

        for i in range(len(points) - 1):
            result = self.base.integrate(func, points[i], points[i + 1])
            total_value += result.value
            if result.error is not None:
                total_error += result.error
            if result.n_evals is not None:
                total_evals += result.n_evals

        return IntegrationResult(
            value=total_value,
            error=total_error if total_error > 0 else None,
            n_evals=total_evals if total_evals > 0 else None,
        )
