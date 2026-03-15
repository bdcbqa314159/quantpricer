"""
Statistics Toolkit Framework.

Provides protocol-based statistical methods for:
- Descriptive statistics
- Hypothesis testing
- Distribution fitting
- Bootstrap methods
- Correlation estimation
- Extreme value theory

Components:
- Types: TestResult, DescriptiveStats, DistributionFitResult, BootstrapResult
- Protocols: StatisticalTest, DistributionFitter, BootstrapEstimator
- Factory: get_test, get_distribution, get_bootstrap, get_correlation

Example:
    >>> from quantpricer.numerics.stats import describe, get_test
    >>> import numpy as np
    >>>
    >>> # Descriptive statistics
    >>> data = np.random.randn(1000)
    >>> stats = describe(data)
    >>> print(f"Mean: {stats.mean:.4f}, Skew: {stats.skewness:.4f}")
    >>>
    >>> # Hypothesis testing
    >>> test = get_test("shapiro_wilk")
    >>> result = test.test(data)
    >>> print(f"p-value: {result.p_value:.4f}, reject H0: {result.reject_null}")

For distribution fitting:
    >>> from quantpricer.numerics.stats import get_distribution
    >>> dist = get_distribution("normal")
    >>> fit = dist.fit(data)
    >>> print(f"AIC: {fit.aic:.2f}")

For bootstrap estimation:
    >>> from quantpricer.numerics.stats import get_bootstrap, bootstrap
    >>> result = bootstrap(data, np.mean, method="bca")
    >>> print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")

For extreme value analysis:
    >>> from quantpricer.numerics.stats import PeaksOverThreshold
    >>> pot = PeaksOverThreshold(threshold_quantile=0.95)
    >>> result = pot.fit(-returns, confidence=0.99)
    >>> print(f"99% VaR: {result.var:.4f}, CVaR: {result.cvar:.4f}")
"""

# Types and enumerations
from quantpricer.numerics.stats.types import (
    TestType,
    DistributionType,
    BootstrapMethod as BootstrapMethodEnum,
    CorrelationMethod,
    TestResult,
    DescriptiveStats,
    DistributionFitResult,
    BootstrapResult,
    CorrelationResult,
    EVTResult,
)

# Protocols
from quantpricer.numerics.stats.protocols import (
    StatisticalTest,
    TwoSampleTest,
    DistributionFitter,
    BootstrapEstimator,
    CorrelationEstimator,
    DescriptiveStatsCalculator as DescriptiveStatsCalculatorProtocol,
)

# Descriptive statistics
from quantpricer.numerics.stats.descriptive import (
    DescriptiveStatsCalculator,
    describe,
)

# Factory functions
from quantpricer.numerics.stats.factory import (
    # Registration decorators
    register_test,
    register_distribution,
    register_bootstrap,
    register_correlation,
    # Factory functions
    get_test,
    get_distribution,
    get_bootstrap,
    get_correlation,
    # Discovery functions
    get_available_tests,
    get_available_distributions,
    get_available_bootstrap_methods,
    get_available_correlation_methods,
    # Class access
    get_test_class,
    get_distribution_class,
    get_bootstrap_class,
    get_correlation_class,
    # Alias functions
    list_test_aliases,
    list_distribution_aliases,
    list_bootstrap_aliases,
    list_correlation_aliases,
)

# Import implementations to trigger registration
from quantpricer.numerics.stats import hypothesis
from quantpricer.numerics.stats import distributions
from quantpricer.numerics.stats import bootstrap as bootstrap_module
from quantpricer.numerics.stats import correlation as correlation_module

# Convenience functions from implementations
from quantpricer.numerics.stats.bootstrap import bootstrap
from quantpricer.numerics.stats.correlation import (
    correlation,
    covariance_matrix,
    partial_correlation,
)
from quantpricer.numerics.stats.distributions import compare_distributions

# Extreme value theory
from quantpricer.numerics.stats.extreme_value import (
    PeaksOverThreshold,
    BlockMaxima,
    pot_var,
    pot_cvar,
    historical_var,
    historical_cvar,
)

# Expose specific test classes for direct import
from quantpricer.numerics.stats.hypothesis import (
    ShapiroWilkTest,
    JarqueBeraTest,
    AndersonDarlingTest,
    KSNormalTest,
    OneSampleTTest,
    TwoSampleTTest,
    PairedTTest,
    WilcoxonTest,
    MannWhitneyTest,
    LeveneTest,
    BartlettTest,
    FTest,
    ChiSquareTest,
)

# Expose specific distribution classes
from quantpricer.numerics.stats.distributions import (
    NormalDistribution,
    StudentTDistribution,
    LognormalDistribution,
    ExponentialDistribution,
    GammaDistribution,
    GEVDistribution,
    GPDDistribution,
    UniformDistribution,
)

# Expose specific bootstrap classes
from quantpricer.numerics.stats.bootstrap import (
    PercentileBootstrap,
    BCABootstrap,
    BasicBootstrap,
    BlockBootstrap,
    StationaryBootstrap,
)

# Expose specific correlation classes
from quantpricer.numerics.stats.correlation import (
    PearsonCorrelation,
    SpearmanCorrelation,
    KendallCorrelation,
)

# Covariance estimation
from quantpricer.numerics.stats.covariance import (
    ledoit_wolf_shrinkage,
    oracle_approximating_shrinkage,
    shrinkage_to_constant_correlation,
    factor_covariance,
    ewma_covariance,
    ShrinkageResult,
)

__all__ = [
    # Enumerations
    "TestType",
    "DistributionType",
    "BootstrapMethodEnum",
    "CorrelationMethod",
    # Result types
    "TestResult",
    "DescriptiveStats",
    "DistributionFitResult",
    "BootstrapResult",
    "CorrelationResult",
    "EVTResult",
    # Protocols
    "StatisticalTest",
    "TwoSampleTest",
    "DistributionFitter",
    "BootstrapEstimator",
    "CorrelationEstimator",
    "DescriptiveStatsCalculatorProtocol",
    # Descriptive statistics
    "DescriptiveStatsCalculator",
    "describe",
    # Registration decorators
    "register_test",
    "register_distribution",
    "register_bootstrap",
    "register_correlation",
    # Factory functions
    "get_test",
    "get_distribution",
    "get_bootstrap",
    "get_correlation",
    # Discovery functions
    "get_available_tests",
    "get_available_distributions",
    "get_available_bootstrap_methods",
    "get_available_correlation_methods",
    # Class access
    "get_test_class",
    "get_distribution_class",
    "get_bootstrap_class",
    "get_correlation_class",
    # Alias functions
    "list_test_aliases",
    "list_distribution_aliases",
    "list_bootstrap_aliases",
    "list_correlation_aliases",
    # Convenience functions
    "bootstrap",
    "correlation",
    "covariance_matrix",
    "partial_correlation",
    "compare_distributions",
    # Extreme value theory
    "PeaksOverThreshold",
    "BlockMaxima",
    "pot_var",
    "pot_cvar",
    "historical_var",
    "historical_cvar",
    # Test classes
    "ShapiroWilkTest",
    "JarqueBeraTest",
    "AndersonDarlingTest",
    "KSNormalTest",
    "OneSampleTTest",
    "TwoSampleTTest",
    "PairedTTest",
    "WilcoxonTest",
    "MannWhitneyTest",
    "LeveneTest",
    "BartlettTest",
    "FTest",
    "ChiSquareTest",
    # Distribution classes
    "NormalDistribution",
    "StudentTDistribution",
    "LognormalDistribution",
    "ExponentialDistribution",
    "GammaDistribution",
    "GEVDistribution",
    "GPDDistribution",
    "UniformDistribution",
    # Bootstrap classes
    "PercentileBootstrap",
    "BCABootstrap",
    "BasicBootstrap",
    "BlockBootstrap",
    "StationaryBootstrap",
    # Correlation classes
    "PearsonCorrelation",
    "SpearmanCorrelation",
    "KendallCorrelation",
    # Covariance estimation
    "ledoit_wolf_shrinkage",
    "oracle_approximating_shrinkage",
    "shrinkage_to_constant_correlation",
    "factor_covariance",
    "ewma_covariance",
    "ShrinkageResult",
]
