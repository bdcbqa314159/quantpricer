"""
Core type definitions used across quantpricer modules.

This module contains fundamental dataclasses and type definitions that are
used by multiple modules. Placing them here avoids circular dependencies
between numerics, models, and engine modules.

Contents:
- SimulationConfig: Monte Carlo simulation configuration
- SimulationPaths: Container for simulated paths
- VarianceReductionMethod: Variance reduction techniques enum
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


class VarianceReductionMethod(Enum):
    """Variance reduction techniques for Monte Carlo."""
    NONE = "none"
    ANTITHETIC = "antithetic"
    CONTROL_VARIATE = "control_variate"
    IMPORTANCE_SAMPLING = "importance_sampling"
    STRATIFIED = "stratified"


@dataclass
class SimulationConfig:
    """
    Configuration for Monte Carlo simulation.

    Attributes:
        n_paths: Number of simulation paths
        n_steps: Number of time steps (default 252 for daily)
        seed: Random seed for reproducibility
        variance_reduction: Variance reduction method
        antithetic: Shorthand for antithetic variates
    """

    n_paths: int = 10000
    n_steps: int = 252  # Daily steps for 1 year
    seed: Optional[int] = None
    variance_reduction: VarianceReductionMethod = VarianceReductionMethod.NONE
    antithetic: bool = False

    def __post_init__(self):
        if self.antithetic:
            self.variance_reduction = VarianceReductionMethod.ANTITHETIC


@dataclass
class SimulationPaths:
    """
    Container for simulated paths with analysis methods.

    This is a fundamental data structure used across:
    - numerics.monte_carlo (path generation)
    - models (model-specific simulations)
    - engine.pricing (Monte Carlo pricing)

    Attributes:
        paths: Array of shape (n_paths, n_steps) or (n_paths, n_steps, n_assets)
        times: Array of time points
        spot: Initial spot price(s)
        model_name: Name of the model used for simulation
        config: Simulation configuration
        metadata: Additional metadata
    """

    paths: np.ndarray
    times: np.ndarray
    spot: Union[float, np.ndarray]
    model_name: str = ""
    config: Optional[SimulationConfig] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    weights: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.weights is not None:
            if self.weights.shape[0] != self.paths.shape[0]:
                raise ValueError(
                    f"weights length {self.weights.shape[0]} != "
                    f"n_paths {self.paths.shape[0]}"
                )

    @property
    def n_paths(self) -> int:
        """Number of simulated paths."""
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return self.paths.shape[1]

    @property
    def n_assets(self) -> int:
        """Number of assets (1 for single asset)."""
        if self.paths.ndim == 3:
            return self.paths.shape[2]
        return 1

    @property
    def terminal_values(self) -> np.ndarray:
        """Terminal values across all paths."""
        return self.paths[:, -1]

    @property
    def horizon(self) -> float:
        """Simulation horizon in years."""
        return float(self.times[-1])

    @property
    def dt(self) -> float:
        """Time step size."""
        if len(self.times) > 1:
            return float(self.times[1] - self.times[0])
        return 0.0

    def mean_path(self) -> np.ndarray:
        """Average value across paths at each time."""
        if self.weights is not None:
            return np.average(self.paths, axis=0, weights=self.weights)
        return np.mean(self.paths, axis=0)

    def std_path(self) -> np.ndarray:
        """Standard deviation across paths at each time."""
        if self.weights is not None:
            mean = np.average(self.paths, axis=0, weights=self.weights)
            variance = np.average(
                (self.paths - mean) ** 2, axis=0, weights=self.weights
            )
            return np.sqrt(variance)
        return np.std(self.paths, axis=0)

    def percentile_path(self, percentile: float) -> np.ndarray:
        """Percentile path (e.g., 5th, 95th)."""
        if self.weights is not None:
            n_steps = self.paths.shape[1]
            result = np.zeros(n_steps)
            for t in range(n_steps):
                col = self.paths[:, t]
                sorted_idx = np.argsort(col)
                sorted_vals = col[sorted_idx]
                sorted_weights = self.weights[sorted_idx]
                cum_weights = np.cumsum(sorted_weights)
                cum_weights /= cum_weights[-1]
                idx = np.searchsorted(cum_weights, percentile / 100.0)
                idx = min(idx, len(sorted_vals) - 1)
                result[t] = sorted_vals[idx]
            return result
        return np.percentile(self.paths, percentile, axis=0)

    def confidence_interval(
        self, level: float = 0.95
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Confidence interval bounds at each time.

        Args:
            level: Confidence level (default 95%)

        Returns:
            (lower_bound, upper_bound) arrays
        """
        alpha = (1 - level) / 2
        lower = np.percentile(self.paths, alpha * 100, axis=0)
        upper = np.percentile(self.paths, (1 - alpha) * 100, axis=0)
        return lower, upper

    def value_at_time(self, t: float) -> np.ndarray:
        """
        Get value distribution at specific time.

        Args:
            t: Time in years

        Returns:
            Array of values across all paths at time t
        """
        idx = np.searchsorted(self.times, t)
        idx = min(idx, self.n_steps - 1)
        return self.paths[:, idx]

    def returns(self, log: bool = True) -> np.ndarray:
        """
        Calculate returns from paths.

        Args:
            log: If True, compute log returns; else simple returns

        Returns:
            Array of shape (n_paths, n_steps-1)
        """
        if log:
            return np.diff(np.log(self.paths), axis=1)
        else:
            return np.diff(self.paths, axis=1) / self.paths[:, :-1]

    def realized_volatility(self, annualize: bool = True) -> np.ndarray:
        """
        Calculate realized volatility for each path.

        Args:
            annualize: If True, annualize the volatility

        Returns:
            Array of realized volatilities
        """
        log_returns = self.returns(log=True)
        vol = np.std(log_returns, axis=1)
        if annualize and self.dt > 0:
            vol = vol * np.sqrt(1.0 / self.dt)
        return vol

    def max_drawdown(self) -> np.ndarray:
        """
        Calculate maximum drawdown for each path.

        Returns:
            Array of maximum drawdowns (as positive fractions)
        """
        # Running maximum
        running_max = np.maximum.accumulate(self.paths, axis=1)
        # Drawdown at each point
        drawdowns = (running_max - self.paths) / running_max
        # Maximum drawdown per path
        return np.max(drawdowns, axis=1)

    def statistics(self) -> Dict[str, float]:
        """
        Summary statistics for terminal distribution.

        Returns:
            Dictionary with mean, std, min, max, percentiles
        """
        terminal = self.terminal_values
        if terminal.ndim > 1:
            terminal = terminal[:, 0]  # First asset if multi-asset

        if self.weights is not None:
            w = self.weights
            mean = float(np.average(terminal, weights=w))
            variance = float(np.average((terminal - mean) ** 2, weights=w))
            std = float(np.sqrt(variance))
        else:
            mean = float(np.mean(terminal))
            std = float(np.std(terminal))

        return {
            "mean": mean,
            "std": std,
            "min": float(np.min(terminal)),
            "max": float(np.max(terminal)),
            "median": float(np.median(terminal)),
            "skewness": float(
                np.mean(((terminal - np.mean(terminal)) / np.std(terminal)) ** 3)
            ),
            "kurtosis": float(
                np.mean(((terminal - np.mean(terminal)) / np.std(terminal)) ** 4) - 3
            ),
            "p1": float(np.percentile(terminal, 1)),
            "p5": float(np.percentile(terminal, 5)),
            "p25": float(np.percentile(terminal, 25)),
            "p75": float(np.percentile(terminal, 75)),
            "p95": float(np.percentile(terminal, 95)),
            "p99": float(np.percentile(terminal, 99)),
        }


__all__ = [
    "VarianceReductionMethod",
    "SimulationConfig",
    "SimulationPaths",
]
