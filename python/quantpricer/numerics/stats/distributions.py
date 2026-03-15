"""
Distribution fitting framework.

Provides parametric distribution fitting via MLE including:
- Normal, Student-t, Skew-normal
- Lognormal, Exponential, Gamma
- Extreme value: GEV, GPD

All distributions implement the DistributionFitter protocol.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import warnings

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import DistributionFitResult
from quantpricer.numerics.stats.factory import register_distribution


def _clean_data(data: np.ndarray, name: str = "data") -> Tuple[np.ndarray, int]:
    """
    Clean data by removing NaN values, warning if any were removed.

    Args:
        data: Input data array
        name: Name for warning message

    Returns:
        Tuple of (cleaned data, number of NaNs removed)
    """
    data = np.asarray(data).flatten()
    nan_mask = np.isnan(data)
    n_nan = np.sum(nan_mask)

    if n_nan > 0:
        warnings.warn(
            f"Removed {n_nan} NaN values from {name} ({100*n_nan/len(data):.1f}% of data).",
            UserWarning,
        )
        data = data[~nan_mask]

    return data, n_nan


# =============================================================================
# Normal Family
# =============================================================================


@register_distribution(
    "normal", "Normal (Gaussian) distribution", aliases=["gaussian", "norm"]
)
@dataclass
class NormalDistribution:
    """
    Normal (Gaussian) distribution.

    Parameters:
        loc: Mean (μ)
        scale: Standard deviation (σ)

    PDF: f(x) = (1 / σ√(2π)) exp(-(x-μ)² / 2σ²)

    Example:
        >>> dist = NormalDistribution()
        >>> fit = dist.fit(data)
        >>> print(f"Mean: {fit.params['loc']:.4f}, Std: {fit.params['scale']:.4f}")
    """

    @property
    def name(self) -> str:
        return "normal"

    @property
    def n_params(self) -> int:
        return 2

    def fit(self, data: np.ndarray, **kwargs) -> DistributionFitResult:
        """Fit normal distribution to data using MLE."""
        data, _ = _clean_data(data, "normal distribution fit")
        n = len(data)

        loc, scale = scipy.stats.norm.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "norm", args=(loc, scale))

        # Log-likelihood and information criteria
        ll = np.sum(scipy.stats.norm.logpdf(data, loc, scale))
        k = 2  # number of parameters
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="normal",
            params={"loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
        )

    def pdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.norm.pdf(x, loc, scale)

    def cdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.norm.cdf(x, loc, scale)

    def ppf(
        self, q: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.norm.ppf(q, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return rng.normal(loc, scale, n)


@register_distribution(
    "t", "Student's t distribution", aliases=["student_t", "student"]
)
@dataclass
class StudentTDistribution:
    """
    Student's t distribution with location-scale parameterization.

    Parameters:
        df: Degrees of freedom (shape)
        loc: Location parameter
        scale: Scale parameter

    Useful for heavy-tailed financial returns. As df → ∞,
    approaches normal distribution.

    Example:
        >>> dist = StudentTDistribution()
        >>> fit = dist.fit(returns)
        >>> print(f"df: {fit.params['df']:.2f}")
    """

    @property
    def name(self) -> str:
        return "t"

    @property
    def n_params(self) -> int:
        return 3

    def fit(self, data: np.ndarray, **kwargs) -> DistributionFitResult:
        """Fit Student-t distribution to data using MLE."""
        data, _ = _clean_data(data, "Student-t distribution fit")
        n = len(data)

        df, loc, scale = scipy.stats.t.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "t", args=(df, loc, scale))

        # Log-likelihood and information criteria
        ll = np.sum(scipy.stats.t.logpdf(data, df, loc, scale))
        k = 3
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="t",
            params={"df": float(df), "loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
        )

    def pdf(
        self,
        x: np.ndarray,
        df: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.t.pdf(x, df, loc, scale)

    def cdf(
        self,
        x: np.ndarray,
        df: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.t.cdf(x, df, loc, scale)

    def ppf(
        self,
        q: np.ndarray,
        df: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.t.ppf(q, df, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        df: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return scipy.stats.t.rvs(df, loc, scale, size=n, random_state=rng)


# =============================================================================
# Positive-valued Distributions
# =============================================================================


@register_distribution("lognormal", "Log-normal distribution", aliases=["lognorm"])
@dataclass
class LognormalDistribution:
    """
    Log-normal distribution.

    Parameters:
        s: Shape parameter (σ of underlying normal)
        loc: Location parameter (shift)
        scale: Scale parameter (exp(μ) of underlying normal)

    If X ~ N(μ, σ²), then exp(X) ~ Lognormal(s=σ, scale=exp(μ))

    Commonly used for modeling asset prices, sizes, and durations.

    Example:
        >>> dist = LognormalDistribution()
        >>> fit = dist.fit(prices)
    """

    @property
    def name(self) -> str:
        return "lognormal"

    @property
    def n_params(self) -> int:
        return 3

    def fit(
        self, data: np.ndarray, floc: Optional[float] = 0.0, **kwargs
    ) -> DistributionFitResult:
        """Fit lognormal distribution to data."""
        data, _ = _clean_data(data, "lognormal distribution fit")
        n = len(data)

        # Filter out non-positive values
        data = data[data > 0]
        if len(data) < n * 0.9:
            raise ValueError("More than 10% of data is non-positive")
        n = len(data)

        if floc is not None:
            s, loc, scale = scipy.stats.lognorm.fit(data, floc=floc)
        else:
            s, loc, scale = scipy.stats.lognorm.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "lognorm", args=(s, loc, scale))

        # Log-likelihood
        ll = np.sum(scipy.stats.lognorm.logpdf(data, s, loc, scale))
        k = 3 if floc is None else 2
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="lognormal",
            params={"s": float(s), "loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
        )

    def pdf(
        self,
        x: np.ndarray,
        s: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.lognorm.pdf(x, s, loc, scale)

    def cdf(
        self,
        x: np.ndarray,
        s: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.lognorm.cdf(x, s, loc, scale)

    def ppf(
        self,
        q: np.ndarray,
        s: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.lognorm.ppf(q, s, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        s: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return scipy.stats.lognorm.rvs(s, loc, scale, size=n, random_state=rng)


@register_distribution("exponential", "Exponential distribution", aliases=["exp"])
@dataclass
class ExponentialDistribution:
    """
    Exponential distribution.

    Parameters:
        loc: Location parameter (shift)
        scale: Scale parameter (1/λ, where λ is the rate)

    PDF: f(x) = λ exp(-λx) for x >= 0

    Commonly used for modeling waiting times and durations.

    Example:
        >>> dist = ExponentialDistribution()
        >>> fit = dist.fit(durations)
    """

    @property
    def name(self) -> str:
        return "exponential"

    @property
    def n_params(self) -> int:
        return 2

    def fit(
        self, data: np.ndarray, floc: Optional[float] = 0.0, **kwargs
    ) -> DistributionFitResult:
        """Fit exponential distribution to data."""
        data, _ = _clean_data(data, "exponential distribution fit")
        n = len(data)

        if floc is not None:
            loc, scale = scipy.stats.expon.fit(data, floc=floc)
        else:
            loc, scale = scipy.stats.expon.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "expon", args=(loc, scale))

        # Log-likelihood
        ll = np.sum(scipy.stats.expon.logpdf(data, loc, scale))
        k = 2 if floc is None else 1
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="exponential",
            params={"loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
        )

    def pdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.expon.pdf(x, loc, scale)

    def cdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.expon.cdf(x, loc, scale)

    def ppf(
        self, q: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.expon.ppf(q, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return rng.exponential(scale, n) + loc


@register_distribution("gamma", "Gamma distribution")
@dataclass
class GammaDistribution:
    """
    Gamma distribution.

    Parameters:
        a: Shape parameter (α > 0)
        loc: Location parameter
        scale: Scale parameter (β = 1/rate)

    PDF: f(x) = x^(α-1) exp(-x/β) / (β^α Γ(α)) for x >= 0

    Commonly used for modeling waiting times and positive random variables.

    Example:
        >>> dist = GammaDistribution()
        >>> fit = dist.fit(data)
    """

    @property
    def name(self) -> str:
        return "gamma"

    @property
    def n_params(self) -> int:
        return 3

    def fit(
        self, data: np.ndarray, floc: Optional[float] = 0.0, **kwargs
    ) -> DistributionFitResult:
        """Fit gamma distribution to data."""
        data, _ = _clean_data(data, "gamma distribution fit")
        n = len(data)

        if floc is not None:
            a, loc, scale = scipy.stats.gamma.fit(data, floc=floc)
        else:
            a, loc, scale = scipy.stats.gamma.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "gamma", args=(a, loc, scale))

        # Log-likelihood
        ll = np.sum(scipy.stats.gamma.logpdf(data, a, loc, scale))
        k = 3 if floc is None else 2
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="gamma",
            params={"a": float(a), "loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
        )

    def pdf(
        self,
        x: np.ndarray,
        a: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.gamma.pdf(x, a, loc, scale)

    def cdf(
        self,
        x: np.ndarray,
        a: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.gamma.cdf(x, a, loc, scale)

    def ppf(
        self,
        q: np.ndarray,
        a: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.gamma.ppf(q, a, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        a: float = 1.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return scipy.stats.gamma.rvs(a, loc, scale, size=n, random_state=rng)


# =============================================================================
# Extreme Value Distributions
# =============================================================================


@register_distribution("gev", "Generalized Extreme Value distribution")
@dataclass
class GEVDistribution:
    """
    Generalized Extreme Value (GEV) distribution.

    Parameters:
        c: Shape parameter (ξ)
        loc: Location parameter (μ)
        scale: Scale parameter (σ)

    Unifies three extreme value distributions:
        - c = 0: Gumbel (Type I)
        - c > 0: Fréchet (Type II), heavy right tail
        - c < 0: Weibull (Type III), bounded right tail

    Used for modeling block maxima in extreme value theory.

    Example:
        >>> dist = GEVDistribution()
        >>> # Fit to annual maximum returns
        >>> annual_max = returns.groupby(returns.index.year).max()
        >>> fit = dist.fit(annual_max.values)
    """

    @property
    def name(self) -> str:
        return "gev"

    @property
    def n_params(self) -> int:
        return 3

    def fit(self, data: np.ndarray, **kwargs) -> DistributionFitResult:
        """Fit GEV distribution to data."""
        data, _ = _clean_data(data, "GEV distribution fit")
        n = len(data)

        c, loc, scale = scipy.stats.genextreme.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(
            data, "genextreme", args=(c, loc, scale)
        )

        # Log-likelihood
        ll = np.sum(scipy.stats.genextreme.logpdf(data, c, loc, scale))
        k = 3
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        # Determine distribution type
        if abs(c) < 1e-8:
            dist_type = "Gumbel"
        elif c > 0:
            dist_type = "Fréchet"
        else:
            dist_type = "Weibull"

        return DistributionFitResult(
            distribution="gev",
            params={"c": float(c), "loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
            info={"distribution_type": dist_type},
        )

    def pdf(
        self,
        x: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.genextreme.pdf(x, c, loc, scale)

    def cdf(
        self,
        x: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.genextreme.cdf(x, c, loc, scale)

    def ppf(
        self,
        q: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.genextreme.ppf(q, c, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return scipy.stats.genextreme.rvs(c, loc, scale, size=n, random_state=rng)

    def return_level(
        self,
        period: float,
        c: float,
        loc: float,
        scale: float,
    ) -> float:
        """
        Compute return level for a given return period.

        Args:
            period: Return period (e.g., 10 for "10-year event")
            c, loc, scale: GEV parameters

        Returns:
            Return level (value exceeded once per period on average)
        """
        p = 1 - 1 / period
        return float(self.ppf(np.array([p]), c, loc, scale)[0])


@register_distribution("gpd", "Generalized Pareto distribution", aliases=["genpareto"])
@dataclass
class GPDDistribution:
    """
    Generalized Pareto Distribution (GPD).

    Parameters:
        c: Shape parameter (ξ)
        loc: Location parameter (threshold)
        scale: Scale parameter (σ)

    Used in Peaks Over Threshold (POT) method for tail modeling.

    Shape parameter interpretation:
        - c = 0: Exponential tail
        - c > 0: Heavy (Pareto) tail
        - c < 0: Bounded tail

    Example:
        >>> dist = GPDDistribution()
        >>> # Fit to exceedances over threshold
        >>> threshold = np.percentile(losses, 95)
        >>> exceedances = losses[losses > threshold] - threshold
        >>> fit = dist.fit(exceedances)
    """

    @property
    def name(self) -> str:
        return "gpd"

    @property
    def n_params(self) -> int:
        return 3

    def fit(
        self, data: np.ndarray, floc: Optional[float] = 0.0, **kwargs
    ) -> DistributionFitResult:
        """
        Fit GPD to data (typically exceedances over a threshold).

        Args:
            data: Exceedances (values above threshold)
            floc: Fix location parameter (typically 0 for exceedances)
        """
        data, _ = _clean_data(data, "GPD distribution fit")
        n = len(data)

        # Fit with location fixed at 0 (for exceedances)
        if floc is not None:
            c, loc, scale = scipy.stats.genpareto.fit(data, floc=floc)
        else:
            c, loc, scale = scipy.stats.genpareto.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(
            data, "genpareto", args=(c, loc, scale)
        )

        # Log-likelihood
        ll = np.sum(scipy.stats.genpareto.logpdf(data, c, loc, scale))
        k = 3 if floc is None else 2
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        # Determine tail type
        if abs(c) < 1e-8:
            tail_type = "exponential"
        elif c > 0:
            tail_type = "heavy (Pareto)"
        else:
            tail_type = "bounded"

        return DistributionFitResult(
            distribution="gpd",
            params={"c": float(c), "loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
            info={"tail_type": tail_type},
        )

    def pdf(
        self,
        x: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.genpareto.pdf(x, c, loc, scale)

    def cdf(
        self,
        x: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.genpareto.cdf(x, c, loc, scale)

    def ppf(
        self,
        q: np.ndarray,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.genpareto.ppf(q, c, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        c: float = 0.0,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return scipy.stats.genpareto.rvs(c, loc, scale, size=n, random_state=rng)


# =============================================================================
# Bounded Distributions
# =============================================================================


@register_distribution("uniform", "Uniform distribution")
@dataclass
class UniformDistribution:
    """
    Uniform distribution.

    Parameters:
        loc: Lower bound
        scale: Width (upper - lower)

    PDF: f(x) = 1/scale for loc <= x <= loc + scale

    Example:
        >>> dist = UniformDistribution()
        >>> fit = dist.fit(data)
    """

    @property
    def name(self) -> str:
        return "uniform"

    @property
    def n_params(self) -> int:
        return 2

    def fit(self, data: np.ndarray, **kwargs) -> DistributionFitResult:
        """Fit uniform distribution to data."""
        data, _ = _clean_data(data, "uniform distribution fit")
        n = len(data)

        loc, scale = scipy.stats.uniform.fit(data)

        # Goodness of fit
        ks_stat, ks_pval = scipy.stats.kstest(data, "uniform", args=(loc, scale))

        # Log-likelihood
        ll = np.sum(scipy.stats.uniform.logpdf(data, loc, scale))
        k = 2
        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFitResult(
            distribution="uniform",
            params={"loc": float(loc), "scale": float(scale)},
            log_likelihood=float(ll),
            aic=float(aic),
            bic=float(bic),
            ks_statistic=float(ks_stat),
            ks_pvalue=float(ks_pval),
            n=n,
            info={"lower": float(loc), "upper": float(loc + scale)},
        )

    def pdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Probability density function."""
        return scipy.stats.uniform.pdf(x, loc, scale)

    def cdf(
        self, x: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Cumulative distribution function."""
        return scipy.stats.uniform.cdf(x, loc, scale)

    def ppf(
        self, q: np.ndarray, loc: float = 0.0, scale: float = 1.0
    ) -> np.ndarray:
        """Percent point function (inverse CDF)."""
        return scipy.stats.uniform.ppf(q, loc, scale)

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Generate random samples."""
        return rng.uniform(loc, loc + scale, n)


# =============================================================================
# Utility Functions
# =============================================================================


def compare_distributions(
    data: np.ndarray,
    distributions: Optional[list[str]] = None,
) -> Dict[str, DistributionFitResult]:
    """
    Compare multiple distribution fits to data.

    Args:
        data: Sample data
        distributions: List of distribution names to compare
                      (default: normal, t, lognormal)

    Returns:
        Dict mapping distribution name to DistributionFitResult,
        sorted by AIC (best first)

    Example:
        >>> results = compare_distributions(returns, ["normal", "t"])
        >>> for name, fit in results.items():
        ...     print(f"{name}: AIC={fit.aic:.2f}")
    """
    from quantpricer.numerics.stats.factory import get_distribution

    if distributions is None:
        distributions = ["normal", "t"]

    results = {}
    for dist_name in distributions:
        try:
            dist = get_distribution(dist_name)
            fit = dist.fit(data)
            results[dist_name] = fit
        except (ValueError, RuntimeError, TypeError):
            # Skip distributions that fail to fit
            continue

    # Sort by AIC
    results = dict(sorted(results.items(), key=lambda x: x[1].aic))

    return results
