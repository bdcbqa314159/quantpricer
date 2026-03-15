"""
Multilevel Monte Carlo (MLMC) implementation.

MLMC achieves O(epsilon^-2) complexity for a given accuracy epsilon,
compared to O(epsilon^-3) for standard MC with Euler discretization.
This is achieved by computing corrections between successive refinement
levels rather than computing the full expectation at the finest level.

Theory:
    For a quantity P computed with n_l steps at level l:
    E[P] = E[P_0] + sum_{l=1}^L E[P_l - P_{l-1}]

    The variance at each level decreases with refinement, while cost
    increases. MLMC optimally allocates samples across levels.

References:
    - Giles, M. B. (2008). Multilevel Monte Carlo path simulation.
      Operations Research, 56(3), 607-617.
    - Giles, M. B. (2015). Multilevel Monte Carlo methods.
      Acta Numerica, 24, 259-328.

Example:
    >>> from quantpricer.numerics.monte_carlo.mlmc import MLMC, MLMCConfig
    >>>
    >>> config = MLMCConfig(target_rmse=0.01, min_level=2, max_level=8)
    >>> mlmc = MLMC(config)
    >>>
    >>> def payoff_coarse_fine(paths_coarse, paths_fine):
    ...     return call_payoff(paths_fine) - call_payoff(paths_coarse)
    >>>
    >>> result = mlmc.estimate(payoff_coarse_fine, path_generator, T=1.0)
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from quantpricer.numerics.monte_carlo.protocols import PathGenerator


@dataclass
class MLMCConfig:
    """
    Configuration for Multilevel Monte Carlo.

    Attributes:
        target_rmse: Target root mean squared error
        min_level: Minimum refinement level (2^min_level steps)
        max_level: Maximum refinement level (2^max_level steps)
        refinement_factor: Step refinement between levels (default 2)
        initial_samples: Initial samples per level for variance estimation
        alpha: Weak convergence rate (E[P_l - P] ~ 2^{-alpha*l})
        beta: Variance decay rate (Var[P_l - P_{l-1}] ~ 2^{-beta*l})
        gamma: Cost growth rate (cost_l ~ 2^{gamma*l})
        seed: Random seed for reproducibility
    """

    target_rmse: float = 0.01
    min_level: int = 2
    max_level: int = 10
    refinement_factor: int = 2
    initial_samples: int = 1000
    alpha: Optional[float] = None  # Estimated if not provided
    beta: Optional[float] = None   # Estimated if not provided
    gamma: float = 1.0  # Cost proportional to steps
    seed: Optional[int] = None


@dataclass
class MLMCLevelResult:
    """Result for a single MLMC level."""

    level: int
    n_steps: int
    n_samples: int
    mean: float
    variance: float
    cost: float


@dataclass
class MLMCResult:
    """
    Result of MLMC estimation.

    Attributes:
        value: Estimated expectation
        rmse: Root mean squared error estimate
        std_error: Standard error
        total_cost: Total computational cost
        n_levels: Number of levels used
        level_results: Per-level statistics
        alpha_est: Estimated weak convergence rate
        beta_est: Estimated variance decay rate
        converged: Whether MLMC converged to target accuracy
    """

    value: float
    rmse: float
    std_error: float
    total_cost: float
    n_levels: int
    level_results: List[MLMCLevelResult] = field(default_factory=list)
    alpha_est: Optional[float] = None
    beta_est: Optional[float] = None
    converged: bool = True

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"MLMC Result:",
            f"  Value:      {self.value:.6f}",
            f"  RMSE:       {self.rmse:.6f}",
            f"  Std Error:  {self.std_error:.6f}",
            f"  Levels:     {self.n_levels}",
            f"  Total Cost: {self.total_cost:.0f}",
            f"  Converged:  {self.converged}",
            "",
            "Level Statistics:",
            "  Level  Steps   Samples      Mean      Variance",
        ]
        for lr in self.level_results:
            lines.append(
                f"  {lr.level:5d}  {lr.n_steps:5d}  {lr.n_samples:8d}  "
                f"{lr.mean:10.6f}  {lr.variance:.6e}"
            )
        return "\n".join(lines)


class MLMC:
    """
    Multilevel Monte Carlo estimator.

    Provides optimal sample allocation across refinement levels to
    achieve a target accuracy with minimum computational cost.

    Example:
        >>> mlmc = MLMC(MLMCConfig(target_rmse=0.01))
        >>>
        >>> # Define coupled payoff function
        >>> def payoff_diff(paths_c, paths_f):
        ...     return max(paths_f[-1] - K, 0) - max(paths_c[-1] - K, 0)
        >>>
        >>> result = mlmc.estimate(payoff_diff, gbm_generator, T=1.0)
        >>> print(result.summary())
    """

    def __init__(self, config: Optional[MLMCConfig] = None):
        """
        Initialize MLMC estimator.

        Args:
            config: MLMC configuration (uses defaults if None)
        """
        self.config = config or MLMCConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def estimate(
        self,
        payoff_diff: Callable[[np.ndarray, np.ndarray], np.ndarray],
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float = 1.0,
        payoff_level0: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> MLMCResult:
        """
        Estimate expectation using MLMC.

        Args:
            payoff_diff: Function (paths_coarse, paths_fine) -> payoff differences
                        Should return P_l - P_{l-1} for coupled paths
            path_generator: Path generator implementing PathGenerator protocol
            T: Time horizon
            discount_factor: Discount factor for present value
            payoff_level0: Payoff function for level 0 (if different from diff)
                          If None, uses payoff_diff(None, paths_0)

        Returns:
            MLMCResult with estimate and diagnostics
        """
        # Phase 1: Initial sampling to estimate variance at each level
        level_stats = self._initial_sampling(
            payoff_diff, payoff_level0, path_generator, T
        )

        # Phase 2: Estimate convergence rates
        alpha_est, beta_est = self._estimate_rates(level_stats)

        # Phase 3: Compute optimal sample allocation
        n_samples_per_level = self._optimal_allocation(
            level_stats, alpha_est, beta_est
        )

        # Phase 4: Run full simulation with optimal allocation
        result = self._run_full_simulation(
            payoff_diff,
            payoff_level0,
            path_generator,
            T,
            discount_factor,
            n_samples_per_level,
            alpha_est,
            beta_est,
        )

        return result

    def _initial_sampling(
        self,
        payoff_diff: Callable,
        payoff_level0: Optional[Callable],
        path_generator: "PathGenerator",
        T: float,
    ) -> Dict[int, Dict[str, float]]:
        """
        Run initial sampling to estimate variance at each level.

        Returns dict: level -> {mean, variance, cost}
        """
        config = self.config
        stats = {}

        for level in range(config.min_level, config.max_level + 1):
            n_steps_fine = config.refinement_factor ** level
            n_steps_coarse = n_steps_fine // config.refinement_factor if level > 0 else 0

            # Generate coupled paths
            diffs = self._sample_level(
                level,
                config.initial_samples,
                payoff_diff,
                payoff_level0,
                path_generator,
                T,
                n_steps_coarse,
                n_steps_fine,
            )

            stats[level] = {
                "mean": np.mean(diffs),
                "variance": np.var(diffs),
                "cost": n_steps_fine,  # Cost proportional to fine steps
                "n_steps_fine": n_steps_fine,
                "n_steps_coarse": n_steps_coarse,
            }

            # Check for convergence - if variance is very small, stop
            if level > config.min_level:
                if stats[level]["variance"] < 1e-14:
                    break

        return stats

    def _sample_level(
        self,
        level: int,
        n_samples: int,
        payoff_diff: Callable,
        payoff_level0: Optional[Callable],
        path_generator: "PathGenerator",
        T: float,
        n_steps_coarse: int,
        n_steps_fine: int,
    ) -> np.ndarray:
        """
        Sample payoff differences at a given level.

        Uses coupled path generation for variance reduction.
        """
        if level == 0 or level == self.config.min_level:
            # Level 0: Just compute P_0
            paths_fine = path_generator.generate(
                T, n_samples, n_steps_fine, self._rng, antithetic=False
            )
            if payoff_level0 is not None:
                return payoff_level0(paths_fine.paths)
            else:
                # Use payoff_diff with None for coarse
                return payoff_diff(None, paths_fine.paths)

        # Generate coupled coarse/fine paths
        paths_coarse, paths_fine = self._generate_coupled_paths(
            path_generator, T, n_samples, n_steps_coarse, n_steps_fine
        )

        return payoff_diff(paths_coarse, paths_fine)

    def _generate_coupled_paths(
        self,
        path_generator: "PathGenerator",
        T: float,
        n_samples: int,
        n_steps_coarse: int,
        n_steps_fine: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate coupled coarse and fine paths using same Brownian increments.

        For variance reduction, the coarse path at step k uses the sum
        of the fine Brownian increments over the corresponding fine steps.
        """
        if n_steps_coarse <= 0:
            raise ValueError(f"n_steps_coarse must be positive, got {n_steps_coarse}")
        if n_steps_fine <= 0:
            raise ValueError(f"n_steps_fine must be positive, got {n_steps_fine}")
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")

        ratio = n_steps_fine // n_steps_coarse
        dt_fine = T / n_steps_fine
        dt_coarse = T / n_steps_coarse

        # Get spot and parameters from generator
        S0 = path_generator.spot

        # Generate fine increments
        dW_fine = self._rng.standard_normal((n_samples, n_steps_fine)) * np.sqrt(dt_fine)

        # Aggregate for coarse increments
        dW_coarse = np.zeros((n_samples, n_steps_coarse))
        for k in range(n_steps_coarse):
            dW_coarse[:, k] = np.sum(dW_fine[:, k * ratio : (k + 1) * ratio], axis=1)

        # Generate paths using the increments
        # Assuming GBM-like dynamics for now
        # For more complex dynamics, path_generator should provide coupled generation
        if hasattr(path_generator, "generate_from_increments"):
            paths_fine = path_generator.generate_from_increments(dW_fine, T, n_steps_fine)
            paths_coarse = path_generator.generate_from_increments(
                dW_coarse, T, n_steps_coarse
            )
        else:
            # Fallback: assume GBM-like dynamics
            paths_fine = self._gbm_from_increments(
                S0, path_generator, dW_fine, T, n_steps_fine
            )
            paths_coarse = self._gbm_from_increments(
                S0, path_generator, dW_coarse, T, n_steps_coarse
            )

        return paths_coarse, paths_fine

    def _gbm_from_increments(
        self,
        S0: float,
        path_generator: "PathGenerator",
        dW: np.ndarray,
        T: float,
        n_steps: int,
    ) -> np.ndarray:
        """
        Generate GBM paths from given Brownian increments.

        This is a fallback when path_generator doesn't support coupled generation.
        """
        n_samples = dW.shape[0]
        dt = T / n_steps

        # Try to get parameters from generator
        r = getattr(path_generator, "r", 0.05)
        q = getattr(path_generator, "q", 0.0)
        sigma = getattr(path_generator, "sigma", 0.2)

        drift = (r - q - 0.5 * sigma**2) * dt
        paths = np.zeros((n_samples, n_steps + 1))
        paths[:, 0] = S0

        for t in range(n_steps):
            paths[:, t + 1] = paths[:, t] * np.exp(drift + sigma * dW[:, t])

        return paths

    def _estimate_rates(
        self, level_stats: Dict[int, Dict[str, float]]
    ) -> Tuple[float, float]:
        """
        Estimate weak convergence rate alpha and variance decay rate beta.

        Uses linear regression on log values:
        - log|E[P_l - P_{l-1}]| ~ -alpha * l * log(M)
        - log(Var[P_l - P_{l-1}]) ~ -beta * l * log(M)
        """
        levels = sorted(level_stats.keys())
        if len(levels) < 3:
            # Not enough levels for estimation, use defaults
            return self.config.alpha or 1.0, self.config.beta or 2.0

        # Skip level 0 for rate estimation (it's the base)
        levels = [l for l in levels if l > min(levels)]

        if len(levels) < 2:
            return self.config.alpha or 1.0, self.config.beta or 2.0

        log_M = np.log(self.config.refinement_factor)

        # Estimate alpha from means
        means = np.array([abs(level_stats[l]["mean"]) for l in levels])
        means = np.maximum(means, 1e-15)  # Avoid log(0)
        log_means = np.log(means)
        level_arr = np.array(levels)

        # Linear regression: log|mean| = -alpha * l * log(M) + c
        A = np.vstack([level_arr, np.ones(len(levels))]).T
        alpha_est, _ = np.linalg.lstsq(A, -log_means / log_M, rcond=None)[0]
        alpha_est = max(0.5, min(alpha_est, 2.0))  # Reasonable bounds

        # Estimate beta from variances
        variances = np.array([level_stats[l]["variance"] for l in levels])
        variances = np.maximum(variances, 1e-30)
        log_vars = np.log(variances)

        beta_est, _ = np.linalg.lstsq(A, -log_vars / log_M, rcond=None)[0]
        beta_est = max(1.0, min(beta_est, 4.0))  # Reasonable bounds

        # Use provided values if available
        alpha = self.config.alpha if self.config.alpha is not None else alpha_est
        beta = self.config.beta if self.config.beta is not None else beta_est

        return alpha, beta

    def _optimal_allocation(
        self,
        level_stats: Dict[int, Dict[str, float]],
        alpha: float,
        beta: float,
    ) -> Dict[int, int]:
        """
        Compute optimal sample allocation across levels.

        Optimal N_l proportional to sqrt(V_l / C_l) for fixed total cost,
        where V_l is variance and C_l is cost at level l.
        """
        levels = sorted(level_stats.keys())
        target_var = (self.config.target_rmse ** 2) / 2  # Variance budget

        # Compute optimal proportions
        sqrt_vc = {}
        for l in levels:
            V_l = max(level_stats[l]["variance"], 1e-30)
            C_l = level_stats[l]["cost"]
            sqrt_vc[l] = np.sqrt(V_l * C_l)

        total_sqrt_vc = sum(sqrt_vc.values())

        # Compute N_l
        n_samples = {}
        for l in levels:
            V_l = max(level_stats[l]["variance"], 1e-30)
            C_l = level_stats[l]["cost"]

            # N_l = (sum_l sqrt(V_l * C_l)) * sqrt(V_l / C_l) / target_var
            N_l = total_sqrt_vc * np.sqrt(V_l / C_l) / target_var
            n_samples[l] = max(int(np.ceil(N_l)), self.config.initial_samples)

        return n_samples

    def _run_full_simulation(
        self,
        payoff_diff: Callable,
        payoff_level0: Optional[Callable],
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float,
        n_samples_per_level: Dict[int, int],
        alpha_est: float,
        beta_est: float,
    ) -> MLMCResult:
        """
        Run full MLMC simulation with optimal allocation.
        """
        levels = sorted(n_samples_per_level.keys())
        level_results = []
        total_mean = 0.0
        total_variance = 0.0
        total_cost = 0.0

        for level in levels:
            n_samples = n_samples_per_level[level]
            n_steps_fine = self.config.refinement_factor ** level
            n_steps_coarse = n_steps_fine // self.config.refinement_factor if level > min(levels) else 0

            # Sample this level
            diffs = self._sample_level(
                level,
                n_samples,
                payoff_diff,
                payoff_level0,
                path_generator,
                T,
                n_steps_coarse,
                n_steps_fine,
            )

            mean_l = np.mean(diffs)
            var_l = np.var(diffs)
            cost_l = n_samples * n_steps_fine

            level_results.append(
                MLMCLevelResult(
                    level=level,
                    n_steps=n_steps_fine,
                    n_samples=n_samples,
                    mean=mean_l,
                    variance=var_l,
                    cost=cost_l,
                )
            )

            total_mean += mean_l
            total_variance += var_l / n_samples
            total_cost += cost_l

        # Apply discount factor
        value = discount_factor * total_mean
        std_error = np.sqrt(total_variance)
        rmse = std_error  # Assuming negligible bias at finest level

        # Check convergence
        converged = rmse <= self.config.target_rmse

        return MLMCResult(
            value=value,
            rmse=rmse,
            std_error=std_error,
            total_cost=total_cost,
            n_levels=len(levels),
            level_results=level_results,
            alpha_est=alpha_est,
            beta_est=beta_est,
            converged=converged,
        )

    def estimate_simple(
        self,
        payoff: Callable[[np.ndarray], float],
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float = 1.0,
    ) -> MLMCResult:
        """
        Simplified MLMC interface using automatic differencing.

        The payoff function takes a single paths array and returns
        a scalar. MLMC automatically computes the differences.

        Args:
            payoff: Function paths -> payoff value
            path_generator: Path generator
            T: Time horizon
            discount_factor: Discount factor

        Returns:
            MLMCResult with estimate
        """

        def payoff_level0(paths: np.ndarray) -> np.ndarray:
            """Payoff at level 0."""
            n_samples = paths.shape[0]
            return np.array([payoff(paths[i]) for i in range(n_samples)])

        def payoff_diff(
            paths_coarse: Optional[np.ndarray], paths_fine: np.ndarray
        ) -> np.ndarray:
            """Payoff difference between levels."""
            n_samples = paths_fine.shape[0]
            if paths_coarse is None:
                return payoff_level0(paths_fine)

            diffs = np.zeros(n_samples)
            for i in range(n_samples):
                P_fine = payoff(paths_fine[i])
                P_coarse = payoff(paths_coarse[i])
                diffs[i] = P_fine - P_coarse
            return diffs

        return self.estimate(
            payoff_diff, path_generator, T, discount_factor, payoff_level0
        )


class MLMCPathGenerator:
    """
    Wrapper that adds coupled path generation to any path generator.

    Provides the generate_from_increments method needed for MLMC
    coupled sampling.
    """

    def __init__(self, base_generator: "PathGenerator"):
        """
        Wrap a path generator with MLMC capabilities.

        Args:
            base_generator: Any PathGenerator implementation
        """
        self.base = base_generator

    @property
    def dynamics_type(self) -> str:
        return self.base.dynamics_type

    @property
    def spot(self) -> float:
        return self.base.spot

    def generate(self, *args, **kwargs):
        """Delegate to base generator."""
        return self.base.generate(*args, **kwargs)

    def generate_terminal(self, *args, **kwargs):
        """Delegate to base generator."""
        return self.base.generate_terminal(*args, **kwargs)

    def generate_from_increments(
        self,
        dW: np.ndarray,
        T: float,
        n_steps: int,
    ) -> np.ndarray:
        """
        Generate paths from given Brownian increments.

        Args:
            dW: Brownian increments [n_paths, n_steps]
            T: Time horizon
            n_steps: Number of steps

        Returns:
            Paths array [n_paths, n_steps + 1]
        """
        n_samples = dW.shape[0]
        dt = T / n_steps

        S0 = self.spot
        r = getattr(self.base, "r", 0.05)
        q = getattr(self.base, "q", 0.0)
        sigma = getattr(self.base, "sigma", 0.2)

        drift = (r - q - 0.5 * sigma**2) * dt
        paths = np.zeros((n_samples, n_steps + 1))
        paths[:, 0] = S0

        for t in range(n_steps):
            paths[:, t + 1] = paths[:, t] * np.exp(drift + sigma * dW[:, t])

        return paths


def mlmc_complexity_test(
    payoff_diff: Callable,
    payoff_level0: Callable,
    path_generator: "PathGenerator",
    T: float,
    levels: List[int],
    n_samples: int = 10000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run MLMC complexity test to verify convergence rates.

    Computes variance and mean at each level to verify:

    - ``|E[P_l - P_{l-1}]|`` = O(h_l^alpha) where h_l = T/M^l
    - Var[P_l - P_{l-1}] = O(h_l^beta)

    For Euler discretization of diffusions:
    - Weak order alpha = 1
    - Strong order beta = 1 (so variance beta = 2)

    Args:
        payoff_diff: Payoff difference function
        payoff_level0: Level 0 payoff function
        path_generator: Path generator
        T: Time horizon
        levels: List of levels to test
        n_samples: Samples per level
        seed: Random seed

    Returns:
        Dict with means, variances, and estimated rates
    """
    rng = np.random.default_rng(seed)
    config = MLMCConfig(min_level=min(levels), max_level=max(levels))
    mlmc = MLMC(config)
    mlmc._rng = rng

    results = {"levels": [], "means": [], "variances": [], "costs": []}

    for level in levels:
        n_steps_fine = 2**level
        n_steps_coarse = n_steps_fine // 2 if level > min(levels) else 0

        diffs = mlmc._sample_level(
            level,
            n_samples,
            payoff_diff,
            payoff_level0,
            path_generator,
            T,
            n_steps_coarse,
            n_steps_fine,
        )

        results["levels"].append(level)
        results["means"].append(np.mean(diffs))
        results["variances"].append(np.var(diffs))
        results["costs"].append(n_steps_fine)

    # Estimate rates
    levels_arr = np.array(results["levels"][1:])  # Skip level 0
    if len(levels_arr) >= 2:
        log_means = np.log(np.abs(results["means"][1:]) + 1e-15)
        log_vars = np.log(np.array(results["variances"][1:]) + 1e-30)
        log_h = -levels_arr * np.log(2)  # h_l = T / 2^l

        # Linear regression
        A = np.vstack([log_h, np.ones(len(levels_arr))]).T
        alpha_est, _ = np.linalg.lstsq(A, log_means, rcond=None)[0]
        beta_est, _ = np.linalg.lstsq(A, log_vars, rcond=None)[0]

        results["alpha_est"] = alpha_est
        results["beta_est"] = beta_est
    else:
        results["alpha_est"] = None
        results["beta_est"] = None

    return results
