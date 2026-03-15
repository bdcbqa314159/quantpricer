"""
Bootstrap estimation methods.

Provides bootstrap methods for:
- Standard error estimation
- Confidence interval construction
- Bias estimation

Methods:
- Percentile bootstrap
- BCa (Bias-corrected and accelerated)
- Basic bootstrap
- Block bootstrap (for time series)

All methods implement the BootstrapEstimator protocol.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import BootstrapResult
from quantpricer.numerics.stats.factory import register_bootstrap


@register_bootstrap("percentile", "Percentile bootstrap")
@dataclass
class PercentileBootstrap:
    """
    Percentile bootstrap for confidence intervals.

    The simplest bootstrap CI method - uses quantiles of the
    bootstrap distribution directly.

    CI: [θ*_(α/2), θ*_(1-α/2)]

    where θ* is the bootstrap distribution of the statistic.

    Pros:
    - Simple and fast
    - Works well for symmetric distributions

    Cons:
    - Can be biased for skewed statistics
    - Does not correct for bias

    Example:
        >>> boot = PercentileBootstrap()
        >>> result = boot.estimate(data, np.mean, n_bootstrap=10000)
        >>> print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
    """

    @property
    def name(self) -> str:
        return "percentile"

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
    ) -> BootstrapResult:
        """
        Bootstrap estimation using percentile method.

        Args:
            data: Original sample
            statistic: Function computing the statistic of interest
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI (e.g., 0.95)
            rng: Random number generator for reproducibility

        Returns:
            BootstrapResult with estimate, SE, and CI
        """
        if rng is None:
            rng = np.random.default_rng()

        data = np.asarray(data).flatten()
        n = len(data)

        # Original estimate
        theta_hat = float(statistic(data))

        # Bootstrap resampling
        boot_estimates = np.zeros(n_bootstrap)
        for i in range(n_bootstrap):
            boot_sample = rng.choice(data, size=n, replace=True)
            boot_estimates[i] = statistic(boot_sample)

        # Standard error
        std_error = float(np.std(boot_estimates, ddof=1))

        # Bias
        bias = float(np.mean(boot_estimates) - theta_hat)

        # Percentile CI
        alpha = 1 - confidence_level
        ci_lower = float(np.percentile(boot_estimates, 100 * alpha / 2))
        ci_upper = float(np.percentile(boot_estimates, 100 * (1 - alpha / 2)))

        return BootstrapResult(
            estimate=theta_hat,
            std_error=std_error,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_method="percentile",
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            bootstrap_distribution=boot_estimates,
            bias=bias,
        )


@register_bootstrap("bca", "Bias-corrected and accelerated bootstrap")
@dataclass
class BCABootstrap:
    """
    Bias-corrected and accelerated (BCa) bootstrap.

    Adjusts for bias and skewness in the bootstrap distribution.
    More accurate than percentile method, especially for:
    - Skewed statistics (e.g., ratio estimators)
    - Small samples
    - Statistics with non-constant variance

    The BCa interval uses:
    - z₀: Bias correction factor
    - a: Acceleration factor (adjusts for skewness)

    CI endpoints are at percentiles:
        α₁ = Φ(z₀ + (z₀ + z_α)/(1 - a(z₀ + z_α)))
        α₂ = Φ(z₀ + (z₀ + z_{1-α})/(1 - a(z₀ + z_{1-α})))

    Example:
        >>> boot = BCABootstrap()
        >>> result = boot.estimate(
        ...     data,
        ...     lambda x: np.mean(x) / np.std(x),  # Sharpe ratio
        ...     n_bootstrap=10000
        ... )
    """

    @property
    def name(self) -> str:
        return "bca"

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
    ) -> BootstrapResult:
        """
        Bootstrap estimation using BCa method.

        Args:
            data: Original sample
            statistic: Function computing the statistic of interest
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI
            rng: Random number generator

        Returns:
            BootstrapResult with BCa confidence interval
        """
        if rng is None:
            rng = np.random.default_rng()

        data = np.asarray(data).flatten()
        n = len(data)

        # Original estimate
        theta_hat = float(statistic(data))

        # Bootstrap resampling
        boot_estimates = np.zeros(n_bootstrap)
        for i in range(n_bootstrap):
            boot_sample = rng.choice(data, size=n, replace=True)
            boot_estimates[i] = statistic(boot_sample)

        # Standard error and bias
        std_error = float(np.std(boot_estimates, ddof=1))
        bias = float(np.mean(boot_estimates) - theta_hat)

        # Bias correction factor z0
        # Proportion of bootstrap estimates less than original estimate
        prop_below = np.mean(boot_estimates < theta_hat)
        # Avoid edge cases
        prop_below = np.clip(prop_below, 1e-10, 1 - 1e-10)
        z0 = scipy.stats.norm.ppf(prop_below)

        # Acceleration factor (jackknife estimate)
        jackknife_estimates = np.zeros(n)
        for i in range(n):
            jack_sample = np.delete(data, i)
            jackknife_estimates[i] = statistic(jack_sample)

        jack_mean = np.mean(jackknife_estimates)
        jack_diff = jack_mean - jackknife_estimates

        # Acceleration factor with proper scaling
        sum_sq = np.sum(jack_diff**2)
        if sum_sq > 0:
            # Scale-aware check: use relative tolerance
            denominator = 6 * sum_sq**1.5
            numerator = np.sum(jack_diff**3)
            # Avoid division by zero when all jackknife estimates are nearly identical
            if abs(denominator) > 1e-300:
                a = numerator / denominator
            else:
                a = 0.0
        else:
            # All jackknife estimates identical - acceleration is undefined
            a = 0.0

        # BCa confidence interval
        alpha = 1 - confidence_level
        z_alpha_lower = scipy.stats.norm.ppf(alpha / 2)
        z_alpha_upper = scipy.stats.norm.ppf(1 - alpha / 2)

        # Adjusted percentiles
        def bca_percentile(z_alpha):
            num = z0 + z_alpha
            denom = 1 - a * num
            if abs(denom) < 1e-10:
                return 0.5  # Fallback to median
            adjusted_z = z0 + num / denom
            return scipy.stats.norm.cdf(adjusted_z)

        alpha_lower = bca_percentile(z_alpha_lower)
        alpha_upper = bca_percentile(z_alpha_upper)

        # Ensure valid percentiles
        alpha_lower = np.clip(alpha_lower, 0.001, 0.999)
        alpha_upper = np.clip(alpha_upper, 0.001, 0.999)

        ci_lower = float(np.percentile(boot_estimates, 100 * alpha_lower))
        ci_upper = float(np.percentile(boot_estimates, 100 * alpha_upper))

        return BootstrapResult(
            estimate=theta_hat,
            std_error=std_error,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_method="bca",
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            bootstrap_distribution=boot_estimates,
            bias=bias,
        )


@register_bootstrap("basic", "Basic (reverse percentile) bootstrap")
@dataclass
class BasicBootstrap:
    """
    Basic (reverse percentile) bootstrap.

    Uses the pivotal quantity (θ̂* - θ̂) to construct confidence intervals.

    CI: [2θ̂ - θ*_(1-α/2), 2θ̂ - θ*_(α/2)]

    This method is equivalent to reflecting the percentile interval
    around the point estimate. Better than percentile for bias
    but does not account for skewness.

    Example:
        >>> boot = BasicBootstrap()
        >>> result = boot.estimate(data, np.median)
    """

    @property
    def name(self) -> str:
        return "basic"

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
    ) -> BootstrapResult:
        """
        Bootstrap estimation using basic (reverse percentile) method.

        Args:
            data: Original sample
            statistic: Function computing the statistic
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI
            rng: Random number generator

        Returns:
            BootstrapResult with basic bootstrap CI
        """
        if rng is None:
            rng = np.random.default_rng()

        data = np.asarray(data).flatten()
        n = len(data)

        # Original estimate
        theta_hat = float(statistic(data))

        # Bootstrap resampling
        boot_estimates = np.zeros(n_bootstrap)
        for i in range(n_bootstrap):
            boot_sample = rng.choice(data, size=n, replace=True)
            boot_estimates[i] = statistic(boot_sample)

        # Standard error and bias
        std_error = float(np.std(boot_estimates, ddof=1))
        bias = float(np.mean(boot_estimates) - theta_hat)

        # Basic (reverse percentile) CI
        alpha = 1 - confidence_level
        q_lower = np.percentile(boot_estimates, 100 * (1 - alpha / 2))
        q_upper = np.percentile(boot_estimates, 100 * alpha / 2)

        ci_lower = float(2 * theta_hat - q_lower)
        ci_upper = float(2 * theta_hat - q_upper)

        return BootstrapResult(
            estimate=theta_hat,
            std_error=std_error,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_method="basic",
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            bootstrap_distribution=boot_estimates,
            bias=bias,
        )


@register_bootstrap("block", "Block bootstrap for time series")
@dataclass
class BlockBootstrap:
    """
    Block bootstrap for dependent (time series) data.

    Preserves temporal dependence by resampling blocks of consecutive
    observations rather than individual points.

    Suitable for:
    - Autocorrelated time series
    - GARCH effects in returns
    - Seasonal patterns

    Block size selection:
    - Too small: loses dependence structure
    - Too large: reduces variability, few blocks
    - Rule of thumb: n^(1/3) for weakly dependent data

    Example:
        >>> boot = BlockBootstrap(block_size=20)
        >>> result = boot.estimate(
        ...     returns,
        ...     lambda x: np.mean(x) / np.std(x),  # Sharpe
        ...     n_bootstrap=5000
        ... )
    """

    block_size: int = 10

    @property
    def name(self) -> str:
        return "block"

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
        block_size: Optional[int] = None,
    ) -> BootstrapResult:
        """
        Block bootstrap estimation for time series.

        Args:
            data: Time series data (assumed to be in order)
            statistic: Function computing the statistic
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI
            rng: Random number generator
            block_size: Override default block size

        Returns:
            BootstrapResult with block bootstrap CI
        """
        if rng is None:
            rng = np.random.default_rng()

        data = np.asarray(data).flatten()
        n = len(data)
        block_size = block_size or self.block_size

        if block_size > n:
            raise ValueError(
                f"Block size {block_size} cannot exceed data length {n}"
            )

        # Original estimate
        theta_hat = float(statistic(data))

        # Number of blocks needed to cover the data
        n_blocks = int(np.ceil(n / block_size))

        # Bootstrap resampling with blocks
        boot_estimates = np.zeros(n_bootstrap)
        for i in range(n_bootstrap):
            # Randomly select block starting positions
            max_start = n - block_size + 1
            starts = rng.integers(0, max_start, size=n_blocks)

            # Construct bootstrap sample from blocks
            boot_sample = np.concatenate(
                [data[s : s + block_size] for s in starts]
            )
            # Trim to original length
            boot_sample = boot_sample[:n]

            boot_estimates[i] = statistic(boot_sample)

        # Standard error and bias
        std_error = float(np.std(boot_estimates, ddof=1))
        bias = float(np.mean(boot_estimates) - theta_hat)

        # Percentile CI (could also use BCa adjustment)
        alpha = 1 - confidence_level
        ci_lower = float(np.percentile(boot_estimates, 100 * alpha / 2))
        ci_upper = float(np.percentile(boot_estimates, 100 * (1 - alpha / 2)))

        return BootstrapResult(
            estimate=theta_hat,
            std_error=std_error,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_method=f"block (size={block_size})",
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            bootstrap_distribution=boot_estimates,
            bias=bias,
        )


@register_bootstrap("stationary", "Stationary bootstrap for time series")
@dataclass
class StationaryBootstrap:
    """
    Stationary bootstrap for time series.

    Uses random block lengths from a geometric distribution,
    which produces a stationary bootstrap distribution
    (unlike fixed-block bootstrap).

    The expected block length is 1/p where p is the probability
    of starting a new block.

    Example:
        >>> boot = StationaryBootstrap(expected_block_length=20)
        >>> result = boot.estimate(returns, np.mean)
    """

    expected_block_length: float = 10.0

    @property
    def name(self) -> str:
        return "stationary"

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
        expected_block_length: Optional[float] = None,
    ) -> BootstrapResult:
        """
        Stationary bootstrap estimation.

        Args:
            data: Time series data
            statistic: Function computing the statistic
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI
            rng: Random number generator
            expected_block_length: Override default expected block length

        Returns:
            BootstrapResult with stationary bootstrap CI
        """
        if rng is None:
            rng = np.random.default_rng()

        data = np.asarray(data).flatten()
        n = len(data)
        exp_length = expected_block_length or self.expected_block_length

        # Probability of starting new block
        p = 1.0 / exp_length

        # Original estimate
        theta_hat = float(statistic(data))

        # Bootstrap resampling with random block lengths
        boot_estimates = np.zeros(n_bootstrap)

        for i in range(n_bootstrap):
            boot_sample = np.zeros(n)
            idx = 0
            current_pos = rng.integers(0, n)

            for j in range(n):
                boot_sample[j] = data[current_pos % n]
                current_pos += 1

                # Randomly start new block
                if rng.random() < p:
                    current_pos = rng.integers(0, n)

            boot_estimates[i] = statistic(boot_sample)

        # Standard error and bias
        std_error = float(np.std(boot_estimates, ddof=1))
        bias = float(np.mean(boot_estimates) - theta_hat)

        # Percentile CI
        alpha = 1 - confidence_level
        ci_lower = float(np.percentile(boot_estimates, 100 * alpha / 2))
        ci_upper = float(np.percentile(boot_estimates, 100 * (1 - alpha / 2)))

        return BootstrapResult(
            estimate=theta_hat,
            std_error=std_error,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            ci_method=f"stationary (E[L]={exp_length})",
            confidence_level=confidence_level,
            n_bootstrap=n_bootstrap,
            bootstrap_distribution=boot_estimates,
            bias=bias,
        )


def bootstrap(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    method: str = "percentile",
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    rng: Optional[np.random.Generator] = None,
    **kwargs,
) -> BootstrapResult:
    """
    Convenience function for bootstrap estimation.

    Args:
        data: Sample data
        statistic: Function computing the statistic
        method: Bootstrap method ('percentile', 'bca', 'basic', 'block')
        n_bootstrap: Number of bootstrap resamples
        confidence_level: Confidence level for CI
        rng: Random number generator
        **kwargs: Method-specific arguments

    Returns:
        BootstrapResult with estimate, SE, and CI

    Example:
        >>> from quantpricer.numerics.stats import bootstrap
        >>> result = bootstrap(returns, np.mean, method="bca")
        >>> print(f"Mean: {result.estimate:.4f}, 95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
    """
    from quantpricer.numerics.stats.factory import get_bootstrap

    boot = get_bootstrap(method, **kwargs)
    return boot.estimate(
        data,
        statistic,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        rng=rng,
    )
