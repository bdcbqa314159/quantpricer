"""
Monte Carlo engine implementations.

Provides concrete implementations of the MonteCarloEngine protocol.
"""

import time
from typing import Callable, Optional, TYPE_CHECKING

import numpy as np

from quantpricer.numerics.monte_carlo.config import MonteCarloConfig, VarianceReductionType
from quantpricer.numerics.monte_carlo.results import MonteCarloResult, AmericanMCResult
from quantpricer.numerics.monte_carlo.factory import (
    register_mc_engine,
    get_variance_reduction,
)
from quantpricer.numerics.monte_carlo.protocols import PathGenerator, VarianceReduction

if TYPE_CHECKING:
    from quantpricer.core.types import SimulationPaths


@register_mc_engine("standard", "Standard Monte Carlo with variance reduction")
class StandardMCEngine:
    """
    Standard Monte Carlo pricing engine.

    Supports antithetic variates and pluggable variance reduction.

    Example:
        >>> config = MonteCarloConfig(n_paths=100000, antithetic=True)
        >>> engine = StandardMCEngine(config)
        >>> result = engine.price(payoff, path_gen, T=1.0, discount_factor=0.95)
    """

    def __init__(self, config: MonteCarloConfig):
        """
        Initialize engine with configuration.

        Args:
            config: Monte Carlo configuration
        """
        self._config = config
        self._rng = np.random.default_rng(config.seed)
        self._vr: Optional[VarianceReduction] = None

        # Set up variance reduction if configured
        if config.variance_reduction != VarianceReductionType.NONE:
            try:
                vr_name = config.variance_reduction.value
                vr_params = {}
                if config.control_variate_type:
                    vr_params["control_type"] = config.control_variate_type
                self._vr = get_variance_reduction(vr_name, **vr_params)
            except ValueError:
                # VR technique not registered yet, skip
                pass

    @property
    def config(self) -> MonteCarloConfig:
        """Engine configuration."""
        return self._config

    def price(
        self,
        payoff: Callable[["SimulationPaths"], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> MonteCarloResult:
        """
        Price a derivative using Monte Carlo.

        Args:
            payoff: Function mapping paths to payoffs [n_paths]
            path_generator: Dynamics for path simulation
            T: Time to maturity in years
            discount_factor: Discount factor to apply

        Returns:
            MonteCarloResult with price and statistics
        """
        # Validate inputs
        if T <= 0:
            raise ValueError(f"Time to maturity T must be positive, got {T}")
        if discount_factor <= 0 or discount_factor > 1:
            raise ValueError(
                f"Discount factor must be in (0, 1], got {discount_factor}"
            )

        start = time.perf_counter()

        # Generate paths
        paths = path_generator.generate(
            T=T,
            n_paths=self._config.n_paths,
            n_steps=self._config.n_steps,
            rng=self._rng,
            antithetic=self._config.antithetic,
        )

        # Calculate raw payoffs
        raw_payoffs = payoff(paths)
        if len(raw_payoffs) == 0:
            raise ValueError("Payoff function returned empty array")

        # Apply variance reduction if configured
        if self._vr is not None:
            adjusted_payoffs, vr_factor = self._vr.apply_to_payoffs(
                raw_payoffs, paths, {}
            )
        else:
            adjusted_payoffs = raw_payoffs
            vr_factor = 1.0

        # Compute statistics
        discounted = discount_factor * adjusted_payoffs
        value = float(np.mean(discounted))
        std_error = float(np.std(discounted) / np.sqrt(len(discounted)))

        # Raw std error for VR comparison
        raw_discounted = discount_factor * raw_payoffs
        raw_std_error = float(np.std(raw_discounted) / np.sqrt(len(raw_discounted)))

        elapsed = time.perf_counter() - start

        return MonteCarloResult(
            value=value,
            std_error=std_error,
            n_paths=len(adjusted_payoffs),
            elapsed_time=elapsed,
            variance_reduction_factor=vr_factor,
            raw_std_error=raw_std_error,
            metadata={
                "dynamics": path_generator.dynamics_type,
                "n_steps": self._config.n_steps,
            },
        )

    def price_terminal(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> MonteCarloResult:
        """
        Price a path-independent derivative efficiently.

        Uses only terminal values for efficiency.

        Args:
            payoff: Function mapping terminal values to payoffs
            path_generator: Dynamics for simulation
            T: Time to maturity
            discount_factor: Discount factor

        Returns:
            MonteCarloResult with price and statistics
        """
        # Validate inputs
        if T <= 0:
            raise ValueError(f"Time to maturity T must be positive, got {T}")
        if discount_factor <= 0 or discount_factor > 1:
            raise ValueError(
                f"Discount factor must be in (0, 1], got {discount_factor}"
            )

        start = time.perf_counter()

        # Generate terminal values only
        terminals = path_generator.generate_terminal(
            T=T,
            n_paths=self._config.n_paths,
            rng=self._rng,
            antithetic=self._config.antithetic,
        )

        # Calculate payoffs
        raw_payoffs = payoff(terminals)
        if len(raw_payoffs) == 0:
            raise ValueError("Payoff function returned empty array")

        # Compute statistics
        discounted = discount_factor * raw_payoffs
        value = float(np.mean(discounted))
        std_error = float(np.std(discounted) / np.sqrt(len(discounted)))

        elapsed = time.perf_counter() - start

        return MonteCarloResult(
            value=value,
            std_error=std_error,
            n_paths=len(raw_payoffs),
            elapsed_time=elapsed,
            metadata={
                "dynamics": path_generator.dynamics_type,
                "terminal_only": True,
            },
        )


@register_mc_engine("adaptive", "Adaptive Monte Carlo with target error", aliases=["auto"])
class AdaptiveMCEngine:
    """
    Adaptive Monte Carlo engine.

    Automatically adjusts path count to achieve target standard error.

    Example:
        >>> config = MonteCarloConfig(target_std_error=0.01, batch_size=10000)
        >>> engine = AdaptiveMCEngine(config)
        >>> result = engine.price(payoff, path_gen, T=1.0, discount_factor=0.95)
    """

    def __init__(self, config: MonteCarloConfig):
        """Initialize with configuration."""
        self._config = config
        self._rng = np.random.default_rng(config.seed)

    @property
    def config(self) -> MonteCarloConfig:
        """Engine configuration."""
        return self._config

    def price(
        self,
        payoff: Callable[["SimulationPaths"], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> MonteCarloResult:
        """
        Price with adaptive path count.

        Runs batches until target_std_error is achieved or max_paths reached.
        """
        # Validate inputs
        if T <= 0:
            raise ValueError(f"Time to maturity T must be positive, got {T}")
        if discount_factor <= 0 or discount_factor > 1:
            raise ValueError(
                f"Discount factor must be in (0, 1], got {discount_factor}"
            )

        start = time.perf_counter()

        target_error = self._config.target_std_error
        if target_error is None:
            target_error = 0.01  # Default 1% relative error

        batch_size = self._config.batch_size
        max_paths = self._config.max_paths

        all_payoffs = []
        total_paths = 0
        converged = False
        rel_error = float('inf')
        while total_paths < max_paths:
            # Generate batch
            paths = path_generator.generate(
                T=T,
                n_paths=batch_size,
                n_steps=self._config.n_steps,
                rng=self._rng,
                antithetic=self._config.antithetic,
            )

            batch_payoffs = payoff(paths)
            if len(batch_payoffs) == 0:
                raise ValueError("Payoff function returned empty array")
            all_payoffs.append(batch_payoffs)
            total_paths += len(batch_payoffs)

            # Check convergence
            combined = np.concatenate(all_payoffs)
            discounted = discount_factor * combined
            current_std_error = np.std(discounted) / np.sqrt(len(discounted))
            current_value = np.mean(discounted)

            # Check relative error
            if abs(current_value) > 1e-10:
                rel_error = current_std_error / abs(current_value)
                if rel_error < target_error:
                    converged = True
                    break

        # Warn if max paths reached without converging
        if not converged:
            import warnings
            warnings.warn(
                f"Adaptive MC reached max_paths ({max_paths}) without converging. "
                f"Current relative error: {rel_error:.4f}, target: {target_error:.4f}",
                RuntimeWarning,
                stacklevel=2,
            )

        # Final statistics
        combined = np.concatenate(all_payoffs)
        discounted = discount_factor * combined
        value = float(np.mean(discounted))
        std_error = float(np.std(discounted) / np.sqrt(len(discounted)))

        elapsed = time.perf_counter() - start

        return MonteCarloResult(
            value=value,
            std_error=std_error,
            n_paths=total_paths,
            elapsed_time=elapsed,
            converged=converged,
            metadata={
                "dynamics": path_generator.dynamics_type,
                "n_batches": len(all_payoffs),
                "target_error": target_error,
            },
        )

    def price_terminal(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> MonteCarloResult:
        """Price path-independent with adaptive path count."""
        # Validate inputs
        if T <= 0:
            raise ValueError(f"Time to maturity T must be positive, got {T}")
        if discount_factor <= 0 or discount_factor > 1:
            raise ValueError(
                f"Discount factor must be in (0, 1], got {discount_factor}"
            )

        start = time.perf_counter()

        target_error = self._config.target_std_error or 0.01
        batch_size = self._config.batch_size
        max_paths = self._config.max_paths

        all_payoffs = []
        total_paths = 0
        converged = False
        rel_error = float('inf')
        while total_paths < max_paths:
            terminals = path_generator.generate_terminal(
                T=T,
                n_paths=batch_size,
                rng=self._rng,
                antithetic=self._config.antithetic,
            )

            batch_payoffs = payoff(terminals)
            if len(batch_payoffs) == 0:
                raise ValueError("Payoff function returned empty array")
            all_payoffs.append(batch_payoffs)
            total_paths += len(batch_payoffs)

            combined = np.concatenate(all_payoffs)
            discounted = discount_factor * combined
            current_std_error = np.std(discounted) / np.sqrt(len(discounted))
            current_value = np.mean(discounted)

            if abs(current_value) > 1e-10:
                rel_error = current_std_error / abs(current_value)
                if rel_error < target_error:
                    converged = True
                    break

        combined = np.concatenate(all_payoffs)
        discounted = discount_factor * combined
        value = float(np.mean(discounted))
        std_error = float(np.std(discounted) / np.sqrt(len(discounted)))

        elapsed = time.perf_counter() - start

        return MonteCarloResult(
            value=value,
            std_error=std_error,
            n_paths=total_paths,
            elapsed_time=elapsed,
            converged=converged,
            metadata={
                "dynamics": path_generator.dynamics_type,
                "terminal_only": True,
                "target_error": target_error,
            },
        )
