"""
Statistics toolkit types, result classes, and enumerations.

Provides:
- TestResult: Standardized result from hypothesis tests
- DescriptiveStats: Comprehensive descriptive statistics
- DistributionFitResult: Result from distribution fitting
- BootstrapResult: Result from bootstrap estimation
- CorrelationResult: Result from correlation analysis
- Enumerations for test and distribution types
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any

import numpy as np


class TestType(Enum):
    """Available statistical tests."""

    # Normality tests
    SHAPIRO_WILK = "shapiro_wilk"
    JARQUE_BERA = "jarque_bera"
    KOLMOGOROV_SMIRNOV = "ks"
    ANDERSON_DARLING = "anderson"

    # Location tests
    T_TEST_ONE = "t_test_one"
    T_TEST_TWO = "t_test_two"
    T_TEST_PAIRED = "t_test_paired"
    WILCOXON = "wilcoxon"
    MANN_WHITNEY = "mann_whitney"

    # Variance tests
    LEVENE = "levene"
    BARTLETT = "bartlett"
    F_TEST = "f_test"

    # Independence tests
    CHI_SQUARE = "chi_square"
    FISHER_EXACT = "fisher_exact"

    # Time series tests
    ADF = "adf"
    KPSS = "kpss"
    LJUNG_BOX = "ljung_box"


class DistributionType(Enum):
    """Available distribution types for fitting."""

    NORMAL = "normal"
    STUDENT_T = "t"
    SKEW_NORMAL = "skew_normal"
    LOGNORMAL = "lognormal"
    EXPONENTIAL = "exponential"
    GAMMA = "gamma"
    BETA = "beta"
    UNIFORM = "uniform"
    # Extreme value
    GEV = "gev"
    GPD = "gpd"
    # Heavy-tailed
    CAUCHY = "cauchy"
    LEVY = "levy"


class BootstrapMethod(Enum):
    """Available bootstrap methods."""

    PERCENTILE = "percentile"
    BCA = "bca"
    BASIC = "basic"
    BLOCK = "block"


class CorrelationMethod(Enum):
    """Available correlation methods."""

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"


@dataclass
class TestResult:
    """
    Result from a statistical test.

    Attributes:
        statistic: Test statistic value
        p_value: P-value for the test
        reject_null: Whether to reject H0 at given alpha
        alpha: Significance level used
        test_name: Name of the test performed
        null_hypothesis: Description of H0
        effect_size: Optional effect size measure (e.g., Cohen's d)
        confidence_interval: Optional CI for the parameter of interest
        info: Additional test-specific information
    """

    statistic: float
    p_value: float
    reject_null: bool
    alpha: float = 0.05
    test_name: str = ""
    null_hypothesis: str = ""
    effect_size: Optional[float] = None
    confidence_interval: Optional[tuple[float, float]] = None
    info: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        decision = "reject H0" if self.reject_null else "fail to reject H0"
        return (
            f"TestResult({self.test_name}, stat={self.statistic:.4f}, "
            f"p={self.p_value:.4f}, {decision} at α={self.alpha})"
        )


@dataclass
class DescriptiveStats:
    """
    Comprehensive descriptive statistics.

    Attributes:
        n: Number of observations
        mean: Arithmetic mean
        std: Standard deviation (sample, ddof=1)
        variance: Variance (sample, ddof=1)
        skewness: Skewness (3rd standardized moment)
        kurtosis: Excess kurtosis (4th standardized moment - 3)
        min: Minimum value
        max: Maximum value
        median: 50th percentile
        q1: 25th percentile
        q3: 75th percentile
        iqr: Interquartile range (q3 - q1)
        mad: Median absolute deviation
        sem: Standard error of the mean
    """

    n: int
    mean: float
    std: float
    variance: float
    skewness: float
    kurtosis: float
    min: float
    max: float
    median: float
    q1: float
    q3: float
    iqr: float
    mad: float
    sem: float

    @property
    def range(self) -> float:
        """Range of the data (max - min)."""
        return self.max - self.min

    @property
    def cv(self) -> float:
        """Coefficient of variation (std / mean)."""
        # Use near-zero check to avoid spurious large values from floating-point precision
        if abs(self.mean) < 1e-15:
            return float("inf") if self.std > 0 else float("nan")
        return self.std / abs(self.mean)

    def __repr__(self) -> str:
        return (
            f"DescriptiveStats(n={self.n}, mean={self.mean:.4f}, "
            f"std={self.std:.4f}, skew={self.skewness:.4f}, kurt={self.kurtosis:.4f})"
        )


@dataclass
class DistributionFitResult:
    """
    Result from distribution fitting.

    Attributes:
        distribution: Name of the fitted distribution
        params: Fitted parameters (location, scale, shape, etc.)
        log_likelihood: Log-likelihood at MLE
        aic: Akaike Information Criterion
        bic: Bayesian Information Criterion
        ks_statistic: Kolmogorov-Smirnov statistic
        ks_pvalue: KS test p-value for goodness of fit
        n: Number of observations used
        param_std_errors: Standard errors of parameters (if computed)
        info: Additional fitting information
    """

    distribution: str
    params: Dict[str, float]
    log_likelihood: float
    aic: float
    bic: float
    ks_statistic: float
    ks_pvalue: float
    n: int
    param_std_errors: Optional[Dict[str, float]] = None
    info: Optional[Dict[str, Any]] = None

    @property
    def n_params(self) -> int:
        """Number of fitted parameters."""
        return len(self.params)

    def __repr__(self) -> str:
        params_str = ", ".join(f"{k}={v:.4f}" for k, v in self.params.items())
        return (
            f"DistributionFitResult({self.distribution}, {params_str}, "
            f"AIC={self.aic:.2f}, KS p={self.ks_pvalue:.4f})"
        )


@dataclass
class BootstrapResult:
    """
    Result from bootstrap estimation.

    Attributes:
        estimate: Point estimate from original sample
        std_error: Bootstrap standard error
        ci_lower: Lower confidence interval bound
        ci_upper: Upper confidence interval bound
        ci_method: CI method used (percentile, bca, basic, block)
        confidence_level: Confidence level (e.g., 0.95)
        n_bootstrap: Number of bootstrap samples
        bootstrap_distribution: Array of bootstrap estimates (optional)
        bias: Estimated bias (bootstrap mean - original estimate)
    """

    estimate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    ci_method: str
    confidence_level: float
    n_bootstrap: int
    bootstrap_distribution: Optional[np.ndarray] = None
    bias: Optional[float] = None

    @property
    def ci_width(self) -> float:
        """Width of the confidence interval."""
        return self.ci_upper - self.ci_lower

    def __repr__(self) -> str:
        pct = int(self.confidence_level * 100)
        return (
            f"BootstrapResult(est={self.estimate:.4f}, SE={self.std_error:.4f}, "
            f"{pct}% CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}], method={self.ci_method})"
        )


@dataclass
class CorrelationResult:
    """
    Result from correlation analysis.

    Attributes:
        coefficient: Correlation coefficient
        p_value: P-value for H0: rho = 0
        method: Correlation method (pearson, spearman, kendall)
        n: Number of observations
        ci_lower: Lower CI bound for coefficient (if computed)
        ci_upper: Upper CI bound for coefficient (if computed)
        confidence_level: Confidence level for CI
    """

    coefficient: float
    p_value: float
    method: str
    n: int
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    confidence_level: float = 0.95

    def __repr__(self) -> str:
        result = f"CorrelationResult({self.method}, r={self.coefficient:.4f}, p={self.p_value:.4f}, n={self.n}"
        if self.ci_lower is not None and self.ci_upper is not None:
            pct = int(self.confidence_level * 100)
            result += f", {pct}% CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}]"
        return result + ")"


@dataclass
class EVTResult:
    """
    Result from extreme value analysis (EVT).

    Attributes:
        var: Value at Risk at specified confidence
        cvar: Conditional VaR (Expected Shortfall)
        threshold: Threshold used for POT
        n_exceedances: Number of threshold exceedances
        exceedance_rate: Proportion of data exceeding threshold
        shape: GPD/GEV shape parameter (xi)
        scale: GPD/GEV scale parameter (sigma)
        loc: Location parameter (for GEV)
        confidence: Confidence level used for VaR/CVaR
        return_level: Return level for given period (if computed)
        return_period: Return period in observations (if computed)
    """

    var: float
    cvar: float
    threshold: float
    n_exceedances: int
    exceedance_rate: float
    shape: float
    scale: float
    loc: Optional[float] = None
    confidence: float = 0.99
    return_level: Optional[float] = None
    return_period: Optional[float] = None
    info: Optional[Dict[str, Any]] = None

    def __repr__(self) -> str:
        pct = int(self.confidence * 100)
        return (
            f"EVTResult({pct}% VaR={self.var:.4f}, CVaR={self.cvar:.4f}, "
            f"shape={self.shape:.4f}, n_exceed={self.n_exceedances})"
        )
