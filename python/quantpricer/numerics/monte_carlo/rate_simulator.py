"""
Rate Simulation Engine
======================

High-level Monte Carlo simulation interface for interest rate models.

Provides:
- RateSimulator: Wrapper for rate path generation
- RateSimulationResult: Results container with statistical analysis

Example:
    >>> from quantpricer.numerics.monte_carlo import RateSimulator
    >>> from quantpricer.models.analytical import create_vasicek_model
    >>> model = create_vasicek_model(kappa=0.15, theta=0.04)
    >>> simulator = RateSimulator(model)
    >>> result = simulator.simulate(horizon_years=5.0, n_paths=1000)
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple, Any
import numpy as np


@dataclass
class RateSimulator:
    """
    High-level interface for rate simulation and analysis.

    Wraps any short-rate model to provide:
    - Monte Carlo simulation
    - Zero-coupon bond pricing
    - Caplet pricing

    Example:
        >>> from quantpricer.models.analytical import create_vasicek_model
        >>> model = create_vasicek_model(kappa=0.15, theta=0.04)
        >>> simulator = RateSimulator(model)
        >>> result = simulator.simulate(horizon_years=5.0, n_paths=1000)
        >>> print(result.statistics())
    """
    model: Any  # Any short-rate model with simulate_paths method

    def simulate(
        self,
        horizon_years: float,
        dt: float = 1/252,
        n_paths: int = 1000,
        seed: Optional[int] = None,
    ) -> "RateSimulationResult":
        """
        Run Monte Carlo simulation.

        Args:
            horizon_years: Simulation horizon in years
            dt: Time step (default daily = 1/252)
            n_paths: Number of paths
            seed: Random seed for reproducibility

        Returns:
            RateSimulationResult with paths and statistics
        """
        paths = self.model.simulate_paths(horizon_years, dt, n_paths, seed)
        # Use linspace to ensure times array exactly matches path shape
        n_steps = paths.shape[1]
        times = np.linspace(0, horizon_years, n_steps)

        # Extract parameters from model if available
        model_params = {}
        if hasattr(self.model, 'sigma'):
            model_params['sigma'] = self.model.sigma
        if hasattr(self.model, 'kappa'):
            model_params['kappa'] = self.model.kappa
        if hasattr(self.model, 'theta'):
            model_params['theta'] = self.model.theta
        if hasattr(self.model, 'r0'):
            model_params['r0'] = self.model.r0

        return RateSimulationResult(
            paths=paths,
            times=times,
            model_type=type(self.model).__name__,
            params=model_params,
        )

    def price_zero_bond_mc(
        self,
        T: float,
        n_paths: int = 10000,
        dt: float = 1/252,
        seed: Optional[int] = None,
    ) -> Tuple[float, float]:
        """
        Price zero-coupon bond via Monte Carlo.

        Args:
            T: Bond maturity in years
            n_paths: Number of paths
            dt: Time step
            seed: Random seed

        Returns:
            (price, std_error)
        """
        paths = self.model.simulate_paths(T, dt, n_paths, seed)

        # Integrate rates for discount factor
        integrated_rates = np.trapezoid(paths, dx=dt, axis=1)
        discount_factors = np.exp(-integrated_rates)

        price = np.mean(discount_factors)
        std_error = np.std(discount_factors) / np.sqrt(n_paths)

        return price, std_error

    def price_caplet(
        self,
        T_start: float,
        T_end: float,
        strike: float,
        notional: float = 1_000_000,
        n_paths: int = 10000,
        seed: Optional[int] = None,
    ) -> float:
        """
        Price interest rate caplet via Monte Carlo.

        Caplet payoff: max(r - K, 0) * tau * N * discount

        Args:
            T_start: Caplet start time
            T_end: Caplet end time
            strike: Cap strike rate
            notional: Notional amount
            n_paths: Number of paths
            seed: Random seed

        Returns:
            Caplet price
        """
        dt = 1/252
        paths = self.model.simulate_paths(T_end, dt, n_paths, seed)

        # Get rate at T_start (with bounds checking)
        idx_start = min(int(T_start / dt), paths.shape[1] - 1)
        rates_at_start = paths[:, idx_start]

        # Caplet payoff
        tau = T_end - T_start
        payoffs = np.maximum(rates_at_start - strike, 0) * tau * notional

        # Discount to today (with bounds checking)
        idx_end = min(int(T_end / dt) + 1, paths.shape[1])
        integrated_rates = np.trapezoid(paths[:, :idx_end], dx=dt, axis=1)
        discount_factors = np.exp(-integrated_rates)

        pv = payoffs * discount_factors

        return np.mean(pv)

    def price_floorlet(
        self,
        T_start: float,
        T_end: float,
        strike: float,
        notional: float = 1_000_000,
        n_paths: int = 10000,
        seed: Optional[int] = None,
    ) -> float:
        """
        Price interest rate floorlet via Monte Carlo.

        Floorlet payoff: max(K - r, 0) * tau * N * discount

        Args:
            T_start: Floorlet start time
            T_end: Floorlet end time
            strike: Floor strike rate
            notional: Notional amount
            n_paths: Number of paths
            seed: Random seed

        Returns:
            Floorlet price
        """
        dt = 1/252
        paths = self.model.simulate_paths(T_end, dt, n_paths, seed)

        # Get rate at T_start (with bounds checking)
        idx_start = min(int(T_start / dt), paths.shape[1] - 1)
        rates_at_start = paths[:, idx_start]

        tau = T_end - T_start
        payoffs = np.maximum(strike - rates_at_start, 0) * tau * notional

        # Discount to today (with bounds checking)
        idx_end = min(int(T_end / dt) + 1, paths.shape[1])
        integrated_rates = np.trapezoid(paths[:, :idx_end], dx=dt, axis=1)
        discount_factors = np.exp(-integrated_rates)

        pv = payoffs * discount_factors

        return np.mean(pv)


@dataclass
class RateSimulationResult:
    """
    Results from rate simulation.

    Contains paths, times, and statistical analysis methods.
    """
    paths: np.ndarray
    times: np.ndarray
    model_type: str
    params: Dict[str, float]

    @property
    def n_paths(self) -> int:
        """Number of simulated paths."""
        return self.paths.shape[0]

    @property
    def n_steps(self) -> int:
        """Number of time steps."""
        return self.paths.shape[1]

    @property
    def terminal_rates(self) -> np.ndarray:
        """Rates at simulation end."""
        return self.paths[:, -1]

    def mean_path(self) -> np.ndarray:
        """Average rate across paths at each time."""
        return np.mean(self.paths, axis=0)

    def std_path(self) -> np.ndarray:
        """Standard deviation across paths at each time."""
        return np.std(self.paths, axis=0)

    def percentile_path(self, percentile: float) -> np.ndarray:
        """Percentile path (e.g., 5th, 95th)."""
        return np.percentile(self.paths, percentile, axis=0)

    def confidence_interval(self, level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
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

    def rate_at_time(self, t: float) -> np.ndarray:
        """
        Get rate distribution at specific time.

        Args:
            t: Time in years

        Returns:
            Array of rates across all paths at time t
        """
        idx = np.searchsorted(self.times, t)
        idx = min(idx, self.n_steps - 1)
        return self.paths[:, idx]

    def probability_below(self, threshold: float, t: Optional[float] = None) -> float:
        """
        Probability that rate falls below threshold.

        Args:
            threshold: Rate threshold
            t: Time (if None, uses terminal)

        Returns:
            Probability (0 to 1)
        """
        if t is not None:
            rates = self.rate_at_time(t)
        else:
            rates = self.terminal_rates
        return np.mean(rates < threshold)

    def probability_above(self, threshold: float, t: Optional[float] = None) -> float:
        """
        Probability that rate exceeds threshold.

        Args:
            threshold: Rate threshold
            t: Time (if None, uses terminal)

        Returns:
            Probability (0 to 1)
        """
        return 1 - self.probability_below(threshold, t)

    def statistics(self) -> Dict[str, float]:
        """
        Summary statistics for terminal distribution.

        Returns:
            Dictionary with mean, std, min, max, median, skewness, percentiles
        """
        terminal = self.terminal_rates
        return {
            "mean": float(np.mean(terminal)),
            "std": float(np.std(terminal)),
            "min": float(np.min(terminal)),
            "max": float(np.max(terminal)),
            "median": float(np.median(terminal)),
            "skewness": float(np.mean(((terminal - np.mean(terminal)) / np.std(terminal)) ** 3)),
            "p5": float(np.percentile(terminal, 5)),
            "p25": float(np.percentile(terminal, 25)),
            "p75": float(np.percentile(terminal, 75)),
            "p95": float(np.percentile(terminal, 95)),
        }

    def discount_factors(self, dt: Optional[float] = None) -> np.ndarray:
        """
        Calculate discount factors for each path.

        Integrates rate path and computes exp(-integral).

        Args:
            dt: Time step (inferred from times if not provided)

        Returns:
            Array of shape (n_paths,) with terminal discount factors
        """
        if dt is None:
            dt = self.times[1] - self.times[0] if len(self.times) > 1 else 1/252

        integrated = np.trapezoid(self.paths, dx=dt, axis=1)
        return np.exp(-integrated)

    def expected_discount_factor(self, dt: Optional[float] = None) -> float:
        """
        Expected (mean) discount factor across all paths.

        Args:
            dt: Time step

        Returns:
            Expected discount factor
        """
        return float(np.mean(self.discount_factors(dt)))
