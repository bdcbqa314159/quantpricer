"""
Numerical methods configuration for pricing.

This module provides a lightweight configuration class for selecting
numerical methods in pricing contexts.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class NumericsConfig:
    """
    Configuration for numerical methods used in pricing.

    This allows flexible swapping of differentiation, integration, solving,
    and optimization methods at the pricing level, enabling:

    - Different accuracy/speed tradeoffs
    - Method comparison and validation
    - Consistent configuration across pricers

    Parameters:
        differentiator: Method for numerical differentiation. Options:
            central, forward, backward, complex, aad, richardson, adaptive, high_order.
        integrator: Method for numerical integration. Options:
            gauss_legendre, simpson, trapezoidal, monte_carlo, adaptive, romberg,
            gauss_kronrod, composite.
        solver: Method for root-finding. Options:
            brent, newton, secant, bisection, ridder.
        optimizer: Method for optimization. Options:
            nelder_mead, powell, bfgs, lbfgsb, slsqp, levenberg_marquardt,
            differential_evolution.
        diff_step: Step size for finite differences (None = auto).
        int_points: Number of integration points (None = method default).
        tolerance: Tolerance for adaptive methods.
        max_iterations: Maximum iterations for solvers/optimizers.

    Example:
        >>> # High-precision configuration
        >>> config = NumericsConfig(
        ...     differentiator='complex',  # Machine precision
        ...     integrator='gauss_kronrod',  # Adaptive with error estimate
        ...     solver='brent',  # Robust root-finding
        ...     optimizer='lbfgsb',  # Efficient bounded optimization
        ...     tolerance=1e-12
        ... )
        >>>
        >>> # Fast configuration for real-time pricing
        >>> fast_config = NumericsConfig(
        ...     differentiator='forward',  # Fewer function evaluations
        ...     integrator='simpson',  # Simple but fast
        ...     solver='newton',  # Fast convergence
        ...     optimizer='nelder_mead',  # Derivative-free
        ...     int_points=32
        ... )
    """

    differentiator: str = "central"
    integrator: str = "gauss_legendre"
    solver: str = "brent"
    optimizer: str = "bfgs"
    diff_step: Optional[float] = None
    int_points: Optional[int] = None
    tolerance: float = 1e-10
    max_iterations: int = 100

    def get_differentiator(self):
        """
        Get configured differentiator instance.

        Returns:
            Differentiator implementation based on configuration.
        """
        from quantpricer.numerics import get_differentiator

        kwargs = {}
        if self.diff_step is not None:
            kwargs["h"] = self.diff_step
        if self.differentiator in ("richardson", "adaptive"):
            kwargs["tolerance"] = self.tolerance

        return get_differentiator(self.differentiator, **kwargs)

    def get_integrator(self):
        """
        Get configured integrator instance.

        Returns:
            Integrator implementation based on configuration.
        """
        from quantpricer.numerics import get_integrator

        kwargs = {}

        # Map int_points to the correct parameter name for each integrator
        if self.int_points is not None:
            if self.integrator == "gauss_legendre":
                kwargs["n_points"] = self.int_points
            elif self.integrator in ("simpson", "trapezoidal", "composite"):
                kwargs["n_intervals"] = self.int_points
            elif self.integrator == "monte_carlo":
                kwargs["n_samples"] = self.int_points
            elif self.integrator == "gauss_kronrod":
                kwargs["n_gauss"] = min(self.int_points, 30)  # Max 30 for GK
            elif self.integrator == "romberg":
                kwargs["max_steps"] = min(self.int_points // 10, 15)  # Reasonable range

        # Add tolerance for adaptive methods
        if self.integrator in ("adaptive", "romberg", "gauss_kronrod"):
            kwargs["tol"] = self.tolerance

        return get_integrator(self.integrator, **kwargs)

    def get_solver(self):
        """
        Get configured solver instance.

        Returns:
            Solver implementation based on configuration.
        """
        from quantpricer.numerics import get_solver

        kwargs = {"tol": self.tolerance, "max_iter": self.max_iterations}
        return get_solver(self.solver, **kwargs)

    def get_optimizer(self):
        """
        Get configured optimizer instance.

        Returns:
            Optimizer implementation based on configuration.
        """
        from quantpricer.numerics import get_optimizer

        kwargs = {"tol": self.tolerance, "max_iter": self.max_iterations}
        return get_optimizer(self.optimizer, **kwargs)


# Default configurations for common use cases
NUMERICS_DEFAULT = NumericsConfig()
NUMERICS_HIGH_PRECISION = NumericsConfig(
    differentiator="complex",
    integrator="gauss_kronrod",
    solver="brent",
    optimizer="lbfgsb",
    tolerance=1e-12,
)
NUMERICS_FAST = NumericsConfig(
    differentiator="forward",
    integrator="simpson",
    solver="newton",
    optimizer="nelder_mead",
    int_points=32,
)
NUMERICS_AAD = NumericsConfig(
    differentiator="aad",
    integrator="gauss_legendre",
    solver="brent",
    optimizer="bfgs",
    int_points=64,
)
NUMERICS_CALIBRATION = NumericsConfig(
    differentiator="central",
    integrator="gauss_legendre",
    solver="brent",
    optimizer="levenberg_marquardt",
    tolerance=1e-8,
    max_iterations=200,
)


__all__ = [
    "NumericsConfig",
    "NUMERICS_DEFAULT",
    "NUMERICS_HIGH_PRECISION",
    "NUMERICS_FAST",
    "NUMERICS_AAD",
    "NUMERICS_CALIBRATION",
]
