"""
Statistics toolkit protocols.

Defines runtime-checkable protocols for:
- StatisticalTest: Hypothesis testing interface
- TwoSampleTest: Two-sample testing interface
- DistributionFitter: Distribution fitting and operations
- BootstrapEstimator: Bootstrap estimation methods
- CorrelationEstimator: Correlation estimation methods
"""

from typing import Protocol, Callable, Optional, runtime_checkable

import numpy as np

from quantpricer.numerics.stats.types import (
    TestResult,
    DescriptiveStats,
    DistributionFitResult,
    BootstrapResult,
    CorrelationResult,
)


@runtime_checkable
class StatisticalTest(Protocol):
    """
    Protocol for statistical hypothesis tests.

    Any class implementing this protocol can perform a hypothesis test
    and return a standardized TestResult.

    Example:
        >>> class MyTest:
        ...     @property
        ...     def name(self) -> str:
        ...         return "my_test"
        ...
        ...     @property
        ...     def null_hypothesis(self) -> str:
        ...         return "Data follows assumption X"
        ...
        ...     def test(self, data: np.ndarray, alpha: float = 0.05) -> TestResult:
        ...         # Perform test and return result
        ...         ...
    """

    @property
    def name(self) -> str:
        """Name of the test."""
        ...

    @property
    def null_hypothesis(self) -> str:
        """Description of the null hypothesis."""
        ...

    def test(
        self,
        data: np.ndarray,
        *args,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform the statistical test.

        Args:
            data: Sample data
            alpha: Significance level (default 0.05)
            *args: Test-specific positional arguments
            **kwargs: Test-specific keyword arguments

        Returns:
            TestResult with statistic, p-value, and decision
        """
        ...


@runtime_checkable
class TwoSampleTest(Protocol):
    """
    Protocol for two-sample statistical tests.

    Extends the testing interface for comparing two samples.

    Example:
        >>> class MyTwoSampleTest:
        ...     @property
        ...     def name(self) -> str:
        ...         return "my_two_sample_test"
        ...
        ...     @property
        ...     def null_hypothesis(self) -> str:
        ...         return "Samples come from same distribution"
        ...
        ...     def test(
        ...         self, data1: np.ndarray, data2: np.ndarray, alpha: float = 0.05
        ...     ) -> TestResult:
        ...         ...
    """

    @property
    def name(self) -> str:
        """Name of the test."""
        ...

    @property
    def null_hypothesis(self) -> str:
        """Description of the null hypothesis."""
        ...

    def test(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Test for difference between two samples.

        Args:
            data1: First sample
            data2: Second sample
            alpha: Significance level
            **kwargs: Test-specific arguments

        Returns:
            TestResult with statistic, p-value, and decision
        """
        ...


@runtime_checkable
class DistributionFitter(Protocol):
    """
    Protocol for distribution fitting.

    Fits a parametric distribution to data via MLE and provides
    probability functions.

    Example:
        >>> class MyDistribution:
        ...     @property
        ...     def name(self) -> str:
        ...         return "my_dist"
        ...
        ...     @property
        ...     def n_params(self) -> int:
        ...         return 2
        ...
        ...     def fit(self, data: np.ndarray) -> DistributionFitResult:
        ...         ...
        ...
        ...     def pdf(self, x: np.ndarray, **params) -> np.ndarray:
        ...         ...
        ...
        ...     def cdf(self, x: np.ndarray, **params) -> np.ndarray:
        ...         ...
        ...
        ...     def ppf(self, q: np.ndarray, **params) -> np.ndarray:
        ...         ...
        ...
        ...     def sample(self, n: int, rng: np.random.Generator, **params) -> np.ndarray:
        ...         ...
    """

    @property
    def name(self) -> str:
        """Name of the distribution."""
        ...

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        ...

    def fit(self, data: np.ndarray, **kwargs) -> DistributionFitResult:
        """
        Fit distribution to data using MLE.

        Args:
            data: Sample data
            **kwargs: Fitting options (e.g., fixed parameters)

        Returns:
            DistributionFitResult with parameters and fit metrics
        """
        ...

    def pdf(self, x: np.ndarray, **params) -> np.ndarray:
        """
        Probability density function.

        Args:
            x: Points at which to evaluate PDF
            **params: Distribution parameters

        Returns:
            PDF values at x
        """
        ...

    def cdf(self, x: np.ndarray, **params) -> np.ndarray:
        """
        Cumulative distribution function.

        Args:
            x: Points at which to evaluate CDF
            **params: Distribution parameters

        Returns:
            CDF values at x
        """
        ...

    def ppf(self, q: np.ndarray, **params) -> np.ndarray:
        """
        Percent point function (inverse CDF / quantile function).

        Args:
            q: Probabilities (0 to 1)
            **params: Distribution parameters

        Returns:
            Quantile values
        """
        ...

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        **params,
    ) -> np.ndarray:
        """
        Generate random samples.

        Args:
            n: Number of samples
            rng: Random number generator
            **params: Distribution parameters

        Returns:
            Array of n samples
        """
        ...


@runtime_checkable
class BootstrapEstimator(Protocol):
    """
    Protocol for bootstrap estimation methods.

    Provides bootstrap estimation of statistics and confidence intervals.

    Example:
        >>> class MyBootstrap:
        ...     @property
        ...     def name(self) -> str:
        ...         return "my_bootstrap"
        ...
        ...     def estimate(
        ...         self,
        ...         data: np.ndarray,
        ...         statistic: Callable[[np.ndarray], float],
        ...         n_bootstrap: int = 10000,
        ...         confidence_level: float = 0.95,
        ...         rng: Optional[np.random.Generator] = None,
        ...     ) -> BootstrapResult:
        ...         ...
    """

    @property
    def name(self) -> str:
        """Name of the bootstrap method."""
        ...

    def estimate(
        self,
        data: np.ndarray,
        statistic: Callable[[np.ndarray], float],
        n_bootstrap: int = 10000,
        confidence_level: float = 0.95,
        rng: Optional[np.random.Generator] = None,
    ) -> BootstrapResult:
        """
        Bootstrap estimation of a statistic.

        Args:
            data: Original sample
            statistic: Function computing the statistic of interest
            n_bootstrap: Number of bootstrap resamples
            confidence_level: Confidence level for CI (e.g., 0.95)
            rng: Random number generator for reproducibility

        Returns:
            BootstrapResult with estimate, SE, and CI
        """
        ...


@runtime_checkable
class CorrelationEstimator(Protocol):
    """
    Protocol for correlation estimation methods.

    Provides correlation coefficient estimation between variables.

    Example:
        >>> class MyCorrelation:
        ...     @property
        ...     def name(self) -> str:
        ...         return "my_correlation"
        ...
        ...     def correlation(
        ...         self,
        ...         x: np.ndarray,
        ...         y: np.ndarray,
        ...         **kwargs,
        ...     ) -> CorrelationResult:
        ...         ...
        ...
        ...     def correlation_matrix(
        ...         self,
        ...         data: np.ndarray,
        ...         **kwargs,
        ...     ) -> np.ndarray:
        ...         ...
    """

    @property
    def name(self) -> str:
        """Name of the correlation method."""
        ...

    def correlation(
        self,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> CorrelationResult:
        """
        Compute correlation between two variables.

        Args:
            x: First variable
            y: Second variable
            **kwargs: Method-specific options

        Returns:
            CorrelationResult with coefficient and p-value
        """
        ...

    def correlation_matrix(
        self,
        data: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        Compute correlation matrix for multivariate data.

        Args:
            data: Data matrix, shape (n_obs, n_vars)
            **kwargs: Method-specific options

        Returns:
            Correlation matrix, shape (n_vars, n_vars)
        """
        ...


@runtime_checkable
class DescriptiveStatsCalculator(Protocol):
    """
    Protocol for descriptive statistics calculation.

    Example:
        >>> class MyCalculator:
        ...     def compute(self, data: np.ndarray) -> DescriptiveStats:
        ...         ...
        ...
        ...     def percentiles(
        ...         self, data: np.ndarray, q: list[float]
        ...     ) -> dict[float, float]:
        ...         ...
    """

    def compute(self, data: np.ndarray) -> DescriptiveStats:
        """
        Compute comprehensive descriptive statistics.

        Args:
            data: Sample data (1D array)

        Returns:
            DescriptiveStats with all computed statistics
        """
        ...

    def percentiles(
        self,
        data: np.ndarray,
        q: list[float],
    ) -> dict[float, float]:
        """
        Compute arbitrary percentiles.

        Args:
            data: Sample data
            q: List of percentiles to compute (0-100)

        Returns:
            Dict mapping percentile to value
        """
        ...
