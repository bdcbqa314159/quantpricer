"""
Monte Carlo convergence and diagnostics.

Provides tools for:
- Convergence monitoring and early stopping
- Statistical diagnostics (normality, autocorrelation)
- Effective sample size estimation
- Confidence interval analysis
- Convergence rate estimation

Example:
    >>> from quantpricer.numerics.monte_carlo.diagnostics import (
    ...     ConvergenceMonitor, MCDiagnostics
    ... )
    >>>
    >>> monitor = ConvergenceMonitor(target_std_error=0.01)
    >>> while not monitor.has_converged:
    ...     payoffs = simulate_batch()
    ...     monitor.update(payoffs)
    >>> print(monitor.summary())
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats


@dataclass
class ConvergenceStats:
    """
    Statistics for convergence monitoring.

    Attributes:
        n_samples: Total samples processed
        mean: Current mean estimate
        variance: Current variance estimate
        std_error: Standard error of mean
        relative_error: Std error / ``|mean|``
        confidence_interval: 95% CI
    """

    n_samples: int
    mean: float
    variance: float
    std_error: float
    relative_error: float
    confidence_interval: Tuple[float, float]


@dataclass
class DiagnosticsResult:
    """
    Monte Carlo diagnostics results.

    Attributes:
        n_samples: Number of samples analyzed
        mean: Sample mean
        std_error: Standard error
        skewness: Sample skewness
        kurtosis: Sample excess kurtosis
        effective_sample_size: ESS accounting for correlation
        autocorrelation_lag1: First-order autocorrelation
        normality_pvalue: Shapiro-Wilk test p-value (if n < 5000)
        jarque_bera_pvalue: Jarque-Bera test p-value
    """

    n_samples: int
    mean: float
    std_error: float
    skewness: float
    kurtosis: float
    effective_sample_size: float
    autocorrelation_lag1: float
    normality_pvalue: Optional[float]
    jarque_bera_pvalue: float

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            "Monte Carlo Diagnostics:",
            f"  Samples:     {self.n_samples:,}",
            f"  Mean:        {self.mean:.6f}",
            f"  Std Error:   {self.std_error:.6f}",
            f"  Skewness:    {self.skewness:.4f}",
            f"  Kurtosis:    {self.kurtosis:.4f}",
            f"  ESS:         {self.effective_sample_size:.0f}",
            f"  AC(1):       {self.autocorrelation_lag1:.4f}",
        ]
        if self.normality_pvalue is not None:
            lines.append(f"  Normality p: {self.normality_pvalue:.4f}")
        lines.append(f"  JB test p:   {self.jarque_bera_pvalue:.4f}")
        return "\n".join(lines)


class ConvergenceMonitor:
    """
    Monitor Monte Carlo convergence in real-time.

    Uses Welford's online algorithm for stable variance computation.
    Supports early stopping based on target accuracy.

    Example:
        >>> monitor = ConvergenceMonitor(target_std_error=0.01)
        >>> for batch in batches:
        ...     payoffs = compute_payoffs(batch)
        ...     monitor.update(payoffs)
        ...     if monitor.has_converged:
        ...         break
        >>> print(f"Price: {monitor.mean:.4f} +/- {monitor.std_error:.4f}")
    """

    def __init__(
        self,
        target_std_error: Optional[float] = None,
        target_relative_error: Optional[float] = None,
        min_samples: int = 1000,
        max_samples: Optional[int] = None,
        confidence_level: float = 0.95,
    ):
        """
        Initialize convergence monitor.

        Args:
            target_std_error: Target absolute standard error
            target_relative_error: Target relative error (std_error/``|mean|``)
            min_samples: Minimum samples before checking convergence
            max_samples: Maximum samples (stop regardless of convergence)
            confidence_level: Confidence level for intervals
        """
        self.target_std_error = target_std_error
        self.target_relative_error = target_relative_error
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.confidence_level = confidence_level

        # Welford's online statistics
        self._n = 0
        self._mean = 0.0
        self._M2 = 0.0  # Sum of squared deviations

        # History for diagnostics
        self._history: List[ConvergenceStats] = []

    @property
    def n_samples(self) -> int:
        """Number of samples processed."""
        return self._n

    @property
    def mean(self) -> float:
        """Current mean estimate."""
        return self._mean

    @property
    def variance(self) -> float:
        """Current variance estimate."""
        if self._n < 2:
            return 0.0
        return self._M2 / (self._n - 1)

    @property
    def std_error(self) -> float:
        """Current standard error of mean."""
        if self._n < 2:
            return float("inf")
        return np.sqrt(self.variance / self._n)

    @property
    def relative_error(self) -> float:
        """Relative error: std_error / ``|mean|``."""
        if abs(self._mean) < 1e-15:
            return float("inf")
        return self.std_error / abs(self._mean)

    @property
    def confidence_interval(self) -> Tuple[float, float]:
        """Confidence interval for mean."""
        z = stats.norm.ppf((1 + self.confidence_level) / 2)
        margin = z * self.std_error
        return (self._mean - margin, self._mean + margin)

    @property
    def has_converged(self) -> bool:
        """Check if convergence criteria are met."""
        if self._n < self.min_samples:
            return False

        if self.max_samples is not None and self._n >= self.max_samples:
            return True

        if self.target_std_error is not None:
            if self.std_error <= self.target_std_error:
                return True

        if self.target_relative_error is not None:
            if self.relative_error <= self.target_relative_error:
                return True

        return False

    def update(self, values: np.ndarray) -> ConvergenceStats:
        """
        Update with new batch of values.

        Uses Welford's algorithm for numerical stability.

        Args:
            values: Array of new sample values

        Returns:
            Current convergence statistics
        """
        for x in np.atleast_1d(values):
            self._n += 1
            delta = x - self._mean
            self._mean += delta / self._n
            delta2 = x - self._mean
            self._M2 += delta * delta2

        stats_now = ConvergenceStats(
            n_samples=self._n,
            mean=self._mean,
            variance=self.variance,
            std_error=self.std_error,
            relative_error=self.relative_error,
            confidence_interval=self.confidence_interval,
        )

        self._history.append(stats_now)
        return stats_now

    def reset(self):
        """Reset the monitor."""
        self._n = 0
        self._mean = 0.0
        self._M2 = 0.0
        self._history = []

    def get_history(self) -> List[ConvergenceStats]:
        """Get convergence history."""
        return self._history.copy()

    def summary(self) -> str:
        """Human-readable summary."""
        status = "Converged" if self.has_converged else "Not converged"
        ci = self.confidence_interval
        return (
            f"Convergence Monitor ({status}):\n"
            f"  Samples:    {self._n:,}\n"
            f"  Mean:       {self._mean:.6f}\n"
            f"  Std Error:  {self.std_error:.6f}\n"
            f"  Rel Error:  {self.relative_error:.4%}\n"
            f"  {self.confidence_level:.0%} CI:    ({ci[0]:.6f}, {ci[1]:.6f})"
        )


class MCDiagnostics:
    """
    Statistical diagnostics for Monte Carlo samples.

    Provides comprehensive analysis of MC sample quality including:
    - Normality tests (CLT validation)
    - Autocorrelation analysis
    - Effective sample size
    - Moment analysis
    """

    def __init__(self, samples: np.ndarray):
        """
        Initialize diagnostics with samples.

        Args:
            samples: 1D array of MC samples (e.g., payoffs)
        """
        self.samples = np.asarray(samples).flatten()
        self.n = len(self.samples)

    def run_all(self) -> DiagnosticsResult:
        """
        Run all diagnostics.

        Returns:
            DiagnosticsResult with all diagnostic measures
        """
        mean = np.mean(self.samples)
        std = np.std(self.samples, ddof=1)
        std_error = std / np.sqrt(self.n)

        skewness = stats.skew(self.samples)
        kurtosis = stats.kurtosis(self.samples)

        ac1 = self.autocorrelation(lag=1)
        ess = self.effective_sample_size()

        # Normality tests
        normality_p = None
        if self.n <= 5000:
            try:
                _, normality_p = stats.shapiro(self.samples)
            except Exception:
                pass

        jb_stat, jb_p = stats.jarque_bera(self.samples)

        return DiagnosticsResult(
            n_samples=self.n,
            mean=mean,
            std_error=std_error,
            skewness=skewness,
            kurtosis=kurtosis,
            effective_sample_size=ess,
            autocorrelation_lag1=ac1,
            normality_pvalue=normality_p,
            jarque_bera_pvalue=jb_p,
        )

    def autocorrelation(self, lag: int = 1) -> float:
        """
        Compute autocorrelation at given lag.

        Args:
            lag: Lag for autocorrelation

        Returns:
            Autocorrelation coefficient
        """
        if self.n <= lag:
            return 0.0

        mean = np.mean(self.samples)
        var = np.var(self.samples)
        if var < 1e-15:
            return 0.0

        centered = self.samples - mean
        numerator = np.sum(centered[:-lag] * centered[lag:])
        return numerator / ((self.n - lag) * var)

    def effective_sample_size(self) -> float:
        """
        Estimate effective sample size accounting for autocorrelation.

        Uses the formula: ESS = n / (1 + 2 * sum of positive autocorrelations)

        Returns:
            Effective sample size
        """
        if self.n < 10:
            return float(self.n)

        # Compute autocorrelations up to some lag
        max_lag = min(100, self.n // 3)
        ac_sum = 0.0

        for lag in range(1, max_lag):
            ac = self.autocorrelation(lag)
            if ac <= 0:
                break  # Stop at first non-positive AC
            ac_sum += ac

        tau = 1 + 2 * ac_sum
        tau = max(tau, 1.0)  # ESS can't exceed n

        return self.n / tau

    def convergence_rate(self, batch_sizes: Optional[List[int]] = None) -> Dict[str, float]:
        """
        Estimate convergence rate from subsamples.

        Fits std_error ~ n^(-alpha) to estimate alpha.
        For IID samples, alpha should be close to 0.5.

        Args:
            batch_sizes: Sample sizes to test (default: geometric sequence)

        Returns:
            Dict with alpha estimate and R-squared
        """
        if batch_sizes is None:
            max_n = min(self.n, 100000)
            batch_sizes = [int(max_n * 2**(-i)) for i in range(10)]
            batch_sizes = [n for n in batch_sizes if n >= 100]

        if len(batch_sizes) < 3:
            return {"alpha": 0.5, "r_squared": 0.0}

        log_n = []
        log_se = []

        for n in batch_sizes:
            subsample = self.samples[:n]
            se = np.std(subsample, ddof=1) / np.sqrt(n)
            log_n.append(np.log(n))
            log_se.append(np.log(se))

        log_n = np.array(log_n)
        log_se = np.array(log_se)

        # Linear regression: log(se) = -alpha * log(n) + c
        A = np.vstack([log_n, np.ones(len(log_n))]).T
        result = np.linalg.lstsq(A, log_se, rcond=None)
        alpha = -result[0][0]

        # R-squared
        fitted = A @ result[0]
        ss_res = np.sum((log_se - fitted)**2)
        ss_tot = np.sum((log_se - np.mean(log_se))**2)
        r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        return {"alpha": alpha, "r_squared": r_squared}

    def confidence_interval(
        self, confidence_level: float = 0.95, method: str = "normal"
    ) -> Tuple[float, float]:
        """
        Compute confidence interval for the mean.

        Args:
            confidence_level: Confidence level (default 95%)
            method: "normal" (CLT) or "t" (t-distribution)

        Returns:
            Tuple of (lower, upper) bounds
        """
        mean = np.mean(self.samples)
        std_error = np.std(self.samples, ddof=1) / np.sqrt(self.n)

        if method == "t":
            t_val = stats.t.ppf((1 + confidence_level) / 2, df=self.n - 1)
            margin = t_val * std_error
        else:
            z_val = stats.norm.ppf((1 + confidence_level) / 2)
            margin = z_val * std_error

        return (mean - margin, mean + margin)


class ConvergencePlotter:
    """
    Visualization utilities for convergence analysis.

    Creates plots for:
    - Running mean convergence
    - Standard error decay
    - Histogram of samples
    - Autocorrelation function

    Note: Requires matplotlib, which is optional.
    """

    def __init__(self, samples: np.ndarray):
        """
        Initialize plotter with samples.

        Args:
            samples: MC samples to analyze
        """
        self.samples = np.asarray(samples).flatten()
        self.n = len(self.samples)

    def plot_convergence(self, ax=None, show_ci: bool = True):
        """
        Plot running mean convergence.

        Args:
            ax: Matplotlib axis (creates new if None)
            show_ci: Show confidence interval bands
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots()

        # Compute running statistics
        cumsum = np.cumsum(self.samples)
        n_arr = np.arange(1, self.n + 1)
        running_mean = cumsum / n_arr

        ax.plot(n_arr, running_mean, "b-", label="Running mean")

        if show_ci:
            cumsum_sq = np.cumsum(self.samples**2)
            running_var = cumsum_sq / n_arr - running_mean**2
            running_var = np.maximum(running_var, 0)
            running_se = np.sqrt(running_var / n_arr)

            ax.fill_between(
                n_arr,
                running_mean - 1.96 * running_se,
                running_mean + 1.96 * running_se,
                alpha=0.3,
                label="95% CI",
            )

        ax.set_xlabel("Number of samples")
        ax.set_ylabel("Mean estimate")
        ax.legend()
        ax.set_title("Monte Carlo Convergence")

        return ax

    def plot_std_error_decay(self, ax=None):
        """
        Plot standard error decay vs sample size.

        Args:
            ax: Matplotlib axis (creates new if None)
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots()

        # Compute at various sample sizes
        n_points = min(100, self.n // 10)
        sample_sizes = np.unique(np.logspace(2, np.log10(self.n), n_points).astype(int))

        std_errors = []
        for n in sample_sizes:
            se = np.std(self.samples[:n], ddof=1) / np.sqrt(n)
            std_errors.append(se)

        ax.loglog(sample_sizes, std_errors, "b.-", label="Observed")

        # Theoretical 1/sqrt(n) decay
        theoretical = std_errors[0] * np.sqrt(sample_sizes[0] / sample_sizes)
        ax.loglog(sample_sizes, theoretical, "r--", label=r"$O(n^{-1/2})$")

        ax.set_xlabel("Sample size")
        ax.set_ylabel("Standard error")
        ax.legend()
        ax.set_title("Standard Error Decay")

        return ax

    def plot_histogram(self, ax=None, bins: int = 50):
        """
        Plot histogram of samples with normal overlay.

        Args:
            ax: Matplotlib axis
            bins: Number of histogram bins
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots()

        ax.hist(self.samples, bins=bins, density=True, alpha=0.7, label="Samples")

        # Normal overlay
        mean = np.mean(self.samples)
        std = np.std(self.samples)
        x = np.linspace(mean - 4 * std, mean + 4 * std, 100)
        ax.plot(x, stats.norm.pdf(x, mean, std), "r-", lw=2, label="Normal fit")

        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.legend()
        ax.set_title("Sample Distribution")

        return ax

    def plot_acf(self, ax=None, max_lag: int = 50):
        """
        Plot autocorrelation function.

        Args:
            ax: Matplotlib axis
            max_lag: Maximum lag to plot
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib required for plotting")

        if ax is None:
            fig, ax = plt.subplots()

        diag = MCDiagnostics(self.samples)
        lags = list(range(max_lag + 1))
        acf = [1.0] + [diag.autocorrelation(lag) for lag in range(1, max_lag + 1)]

        ax.bar(lags, acf, width=0.8)
        ax.axhline(y=0, color="k", linestyle="-")

        # Significance bands
        sig_level = 1.96 / np.sqrt(self.n)
        ax.axhline(y=sig_level, color="r", linestyle="--", alpha=0.5)
        ax.axhline(y=-sig_level, color="r", linestyle="--", alpha=0.5)

        ax.set_xlabel("Lag")
        ax.set_ylabel("Autocorrelation")
        ax.set_title("Autocorrelation Function")

        return ax
