"""
Result containers for Monte Carlo simulation.

Provides structured result objects for MC pricing with statistics,
confidence intervals, and variance reduction metrics.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class MonteCarloResult:
    """
    Result from Monte Carlo pricing.

    Contains the estimated value, standard error, and metadata about
    the simulation including variance reduction effectiveness.

    Attributes:
        value: Estimated value (e.g., option price)
        std_error: Standard error of the estimate
        n_paths: Number of paths used in simulation
        elapsed_time: Computation time in seconds
        converged: Whether estimation converged (for adaptive methods)
        confidence_interval: 95% confidence interval (lower, upper)
        variance_reduction_factor: VR effectiveness (>1 means VR helped)
        raw_std_error: Standard error before variance reduction
        metadata: Additional simulation metadata

    Example:
        >>> result = engine.price(payoff, path_gen, T=1.0, df=0.95)
        >>> print(f"Price: {result.value:.4f} +/- {result.std_error:.4f}")
        >>> print(f"95% CI: [{result.confidence_interval[0]:.4f}, {result.confidence_interval[1]:.4f}]")
        >>> print(f"VR factor: {result.variance_reduction_factor:.1f}x")
    """

    value: float
    std_error: float
    n_paths: int
    elapsed_time: float = 0.0
    converged: bool = True
    confidence_interval: Optional[Tuple[float, float]] = None
    variance_reduction_factor: float = 1.0
    raw_std_error: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Compute confidence interval if not provided."""
        if self.confidence_interval is None and self.std_error > 0:
            self.confidence_interval = (
                self.value - 1.96 * self.std_error,
                self.value + 1.96 * self.std_error,
            )

    @property
    def relative_error(self) -> float:
        """
        Relative standard error (std_error / abs(value)).

        Useful for assessing precision relative to the price.
        Returns inf if value is zero.
        """
        if abs(self.value) < 1e-15:
            return float("inf")
        return self.std_error / abs(self.value)

    @property
    def paths_per_second(self) -> float:
        """Throughput: paths simulated per second."""
        if self.elapsed_time <= 0:
            return float("inf")
        return self.n_paths / self.elapsed_time

    def summary(self) -> str:
        """Human-readable summary of results."""
        ci = self.confidence_interval or (float("nan"), float("nan"))
        lines = [
            f"Value:      {self.value:.6f}",
            f"Std Error:  {self.std_error:.6f} ({self.relative_error * 100:.2f}%)",
            f"95% CI:     [{ci[0]:.6f}, {ci[1]:.6f}]",
            f"Paths:      {self.n_paths:,}",
            f"Time:       {self.elapsed_time:.3f}s ({self.paths_per_second:,.0f} paths/s)",
        ]

        if self.variance_reduction_factor > 1.01:
            lines.append(f"VR Factor:  {self.variance_reduction_factor:.2f}x")

        if not self.converged:
            lines.append("WARNING: Did not converge")

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "value": self.value,
            "std_error": self.std_error,
            "n_paths": self.n_paths,
            "elapsed_time": self.elapsed_time,
            "converged": self.converged,
            "confidence_interval": self.confidence_interval,
            "variance_reduction_factor": self.variance_reduction_factor,
            "raw_std_error": self.raw_std_error,
            "relative_error": self.relative_error,
            **self.metadata,
        }


@dataclass
class GreeksResult:
    """
    Greeks computed via Monte Carlo.

    Attributes:
        delta: First derivative w.r.t. spot
        gamma: Second derivative w.r.t. spot
        vega: Derivative w.r.t. volatility
        theta: Derivative w.r.t. time
        rho: Derivative w.r.t. interest rate
        std_errors: Standard errors for each Greek
    """

    delta: float = 0.0
    gamma: float = 0.0
    vega: float = 0.0
    theta: float = 0.0
    rho: float = 0.0
    std_errors: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }


@dataclass
class AmericanMCResult(MonteCarloResult):
    """
    Result from American/Bermudan option Monte Carlo pricing.

    Extends MonteCarloResult with early exercise analysis.

    Attributes:
        exercise_boundary: Estimated exercise boundary at each date
        continuation_values: Continuation values at exercise dates
        exercise_probabilities: Probability of exercise at each date
        optimal_exercise_date: Most likely exercise date
    """

    exercise_boundary: Optional[np.ndarray] = None
    continuation_values: Optional[np.ndarray] = None
    exercise_probabilities: Optional[np.ndarray] = None
    optimal_exercise_date: Optional[float] = None

    def early_exercise_premium(self, european_value: float) -> float:
        """
        Calculate early exercise premium.

        Args:
            european_value: Value of equivalent European option

        Returns:
            Early exercise premium (American - European)
        """
        return self.value - european_value
