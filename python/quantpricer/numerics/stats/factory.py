"""
Statistics toolkit factory and registry.

Provides factory functions for creating statistical objects by name,
following the established numerics pattern.

Factory functions:
- get_test(): Create hypothesis tests
- get_distribution(): Create distribution fitters
- get_bootstrap(): Create bootstrap estimators
- get_correlation(): Create correlation estimators

Registry decorators:
- @register_test: Register a hypothesis test
- @register_distribution: Register a distribution fitter
- @register_bootstrap: Register a bootstrap method
- @register_correlation: Register a correlation method
"""

from typing import Optional, Type, Dict, List, Any

from quantpricer.numerics.stats.protocols import (
    StatisticalTest,
    TwoSampleTest,
    DistributionFitter,
    BootstrapEstimator,
    CorrelationEstimator,
)


# Registry for statistical tests: name -> (class, description, aliases)
_TEST_REGISTRY: Dict[str, tuple[Type, str, List[str]]] = {}

# Registry for distributions: name -> (class, description, aliases)
_DISTRIBUTION_REGISTRY: Dict[str, tuple[Type, str, List[str]]] = {}

# Registry for bootstrap methods: name -> (class, description, aliases)
_BOOTSTRAP_REGISTRY: Dict[str, tuple[Type, str, List[str]]] = {}

# Registry for correlation methods: name -> (class, description, aliases)
_CORRELATION_REGISTRY: Dict[str, tuple[Type, str, List[str]]] = {}


# =============================================================================
# Registration Decorators
# =============================================================================


def register_test(
    name: str,
    description: str,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator to register a statistical test class.

    Args:
        name: Primary name for the test
        description: Human-readable description
        aliases: Alternative names for the test

    Example:
        >>> @register_test("shapiro_wilk", "Shapiro-Wilk normality test")
        ... class ShapiroWilkTest:
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type) -> Type:
        _TEST_REGISTRY[name] = (cls, description, aliases)
        for alias in aliases:
            _TEST_REGISTRY[alias] = (cls, description, [])
        return cls

    return decorator


def register_distribution(
    name: str,
    description: str,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator to register a distribution fitter class.

    Args:
        name: Primary name for the distribution
        description: Human-readable description
        aliases: Alternative names

    Example:
        >>> @register_distribution("normal", "Normal (Gaussian) distribution")
        ... class NormalDistribution:
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type) -> Type:
        _DISTRIBUTION_REGISTRY[name] = (cls, description, aliases)
        for alias in aliases:
            _DISTRIBUTION_REGISTRY[alias] = (cls, description, [])
        return cls

    return decorator


def register_bootstrap(
    name: str,
    description: str,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator to register a bootstrap method class.

    Args:
        name: Primary name for the method
        description: Human-readable description
        aliases: Alternative names

    Example:
        >>> @register_bootstrap("percentile", "Percentile bootstrap")
        ... class PercentileBootstrap:
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type) -> Type:
        _BOOTSTRAP_REGISTRY[name] = (cls, description, aliases)
        for alias in aliases:
            _BOOTSTRAP_REGISTRY[alias] = (cls, description, [])
        return cls

    return decorator


def register_correlation(
    name: str,
    description: str,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator to register a correlation estimator class.

    Args:
        name: Primary name for the method
        description: Human-readable description
        aliases: Alternative names

    Example:
        >>> @register_correlation("pearson", "Pearson linear correlation")
        ... class PearsonCorrelation:
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type) -> Type:
        _CORRELATION_REGISTRY[name] = (cls, description, aliases)
        for alias in aliases:
            _CORRELATION_REGISTRY[alias] = (cls, description, [])
        return cls

    return decorator


# =============================================================================
# Factory Functions
# =============================================================================


def get_test(name: str, **kwargs) -> StatisticalTest:
    """
    Factory function to create hypothesis test by name.

    Args:
        name: Test name (e.g., "shapiro_wilk", "t_test_one", "jarque_bera")
        **kwargs: Test-specific arguments

    Returns:
        StatisticalTest instance

    Raises:
        ValueError: If test name is not recognized

    Example:
        >>> test = get_test("shapiro_wilk")
        >>> result = test.test(data)
        >>> print(f"p-value: {result.p_value:.4f}")

        >>> # Two-sample test
        >>> test = get_test("t_test_two", equal_var=False)
        >>> result = test.test(sample1, sample2)
    """
    name_lower = name.lower()

    if name_lower not in _TEST_REGISTRY:
        available = get_available_tests()
        raise ValueError(
            f"Unknown test '{name}'. Available: {sorted(available.keys())}"
        )

    test_class, _, _ = _TEST_REGISTRY[name_lower]
    return test_class(**kwargs)


def get_distribution(name: str, **kwargs) -> DistributionFitter:
    """
    Factory function to create distribution fitter by name.

    Args:
        name: Distribution name (e.g., "normal", "t", "gev")
        **kwargs: Distribution-specific arguments

    Returns:
        DistributionFitter instance

    Raises:
        ValueError: If distribution name is not recognized

    Example:
        >>> dist = get_distribution("normal")
        >>> result = dist.fit(data)
        >>> print(f"AIC: {result.aic:.2f}")

        >>> # Sample from fitted distribution
        >>> samples = dist.sample(1000, np.random.default_rng(), **result.params)
    """
    name_lower = name.lower()

    if name_lower not in _DISTRIBUTION_REGISTRY:
        available = get_available_distributions()
        raise ValueError(
            f"Unknown distribution '{name}'. Available: {sorted(available.keys())}"
        )

    dist_class, _, _ = _DISTRIBUTION_REGISTRY[name_lower]
    return dist_class(**kwargs)


def get_bootstrap(name: str = "percentile", **kwargs) -> BootstrapEstimator:
    """
    Factory function to create bootstrap estimator by name.

    Args:
        name: Bootstrap method name (e.g., "percentile", "bca", "block")
        **kwargs: Method-specific arguments

    Returns:
        BootstrapEstimator instance

    Raises:
        ValueError: If method name is not recognized

    Example:
        >>> boot = get_bootstrap("bca")
        >>> result = boot.estimate(data, np.mean, n_bootstrap=10000)
        >>> print(f"95% CI: [{result.ci_lower:.4f}, {result.ci_upper:.4f}]")
    """
    name_lower = name.lower()

    if name_lower not in _BOOTSTRAP_REGISTRY:
        available = get_available_bootstrap_methods()
        raise ValueError(
            f"Unknown bootstrap method '{name}'. "
            f"Available: {sorted(available.keys())}"
        )

    boot_class, _, _ = _BOOTSTRAP_REGISTRY[name_lower]
    return boot_class(**kwargs)


def get_correlation(name: str = "pearson", **kwargs) -> CorrelationEstimator:
    """
    Factory function to create correlation estimator by name.

    Args:
        name: Correlation method name (e.g., "pearson", "spearman", "kendall")
        **kwargs: Method-specific arguments

    Returns:
        CorrelationEstimator instance

    Raises:
        ValueError: If method name is not recognized

    Example:
        >>> corr = get_correlation("spearman")
        >>> result = corr.correlation(x, y)
        >>> print(f"rho = {result.coefficient:.4f}, p = {result.p_value:.4f}")
    """
    name_lower = name.lower()

    if name_lower not in _CORRELATION_REGISTRY:
        available = get_available_correlation_methods()
        raise ValueError(
            f"Unknown correlation method '{name}'. "
            f"Available: {sorted(available.keys())}"
        )

    corr_class, _, _ = _CORRELATION_REGISTRY[name_lower]
    return corr_class(**kwargs)


# =============================================================================
# Discovery Functions
# =============================================================================


def get_available_tests() -> Dict[str, str]:
    """
    Return dictionary of available tests with descriptions.

    Returns:
        Dict mapping test name to description (excludes aliases)

    Example:
        >>> tests = get_available_tests()
        >>> for name, desc in tests.items():
        ...     print(f"{name}: {desc}")
    """
    return _get_available(_TEST_REGISTRY)


def get_available_distributions() -> Dict[str, str]:
    """
    Return dictionary of available distributions with descriptions.

    Returns:
        Dict mapping distribution name to description (excludes aliases)
    """
    return _get_available(_DISTRIBUTION_REGISTRY)


def get_available_bootstrap_methods() -> Dict[str, str]:
    """
    Return dictionary of available bootstrap methods with descriptions.

    Returns:
        Dict mapping method name to description (excludes aliases)
    """
    return _get_available(_BOOTSTRAP_REGISTRY)


def get_available_correlation_methods() -> Dict[str, str]:
    """
    Return dictionary of available correlation methods with descriptions.

    Returns:
        Dict mapping method name to description (excludes aliases)
    """
    return _get_available(_CORRELATION_REGISTRY)


def _get_available(registry: Dict[str, tuple[Type, str, List[str]]]) -> Dict[str, str]:
    """Helper to extract available items from registry."""
    result = {}
    seen_classes = set()

    for name, (cls, desc, aliases) in registry.items():
        if cls in seen_classes:
            continue
        seen_classes.add(cls)
        result[name] = desc

    return result


# =============================================================================
# Class Access Functions
# =============================================================================


def get_test_class(name: str) -> Type:
    """Get the test class for a given name."""
    name_lower = name.lower()
    if name_lower not in _TEST_REGISTRY:
        raise ValueError(f"Unknown test '{name}'")
    return _TEST_REGISTRY[name_lower][0]


def get_distribution_class(name: str) -> Type:
    """Get the distribution class for a given name."""
    name_lower = name.lower()
    if name_lower not in _DISTRIBUTION_REGISTRY:
        raise ValueError(f"Unknown distribution '{name}'")
    return _DISTRIBUTION_REGISTRY[name_lower][0]


def get_bootstrap_class(name: str) -> Type:
    """Get the bootstrap class for a given name."""
    name_lower = name.lower()
    if name_lower not in _BOOTSTRAP_REGISTRY:
        raise ValueError(f"Unknown bootstrap method '{name}'")
    return _BOOTSTRAP_REGISTRY[name_lower][0]


def get_correlation_class(name: str) -> Type:
    """Get the correlation class for a given name."""
    name_lower = name.lower()
    if name_lower not in _CORRELATION_REGISTRY:
        raise ValueError(f"Unknown correlation method '{name}'")
    return _CORRELATION_REGISTRY[name_lower][0]


# =============================================================================
# Alias Functions
# =============================================================================


def list_test_aliases() -> Dict[str, List[str]]:
    """Return dictionary mapping primary test names to their aliases."""
    return _list_aliases(_TEST_REGISTRY)


def list_distribution_aliases() -> Dict[str, List[str]]:
    """Return dictionary mapping primary distribution names to their aliases."""
    return _list_aliases(_DISTRIBUTION_REGISTRY)


def list_bootstrap_aliases() -> Dict[str, List[str]]:
    """Return dictionary mapping primary bootstrap names to their aliases."""
    return _list_aliases(_BOOTSTRAP_REGISTRY)


def list_correlation_aliases() -> Dict[str, List[str]]:
    """Return dictionary mapping primary correlation names to their aliases."""
    return _list_aliases(_CORRELATION_REGISTRY)


def _list_aliases(
    registry: Dict[str, tuple[Type, str, List[str]]]
) -> Dict[str, List[str]]:
    """Helper to extract aliases from registry."""
    result = {}
    seen_classes = set()

    for name, (cls, _, aliases) in registry.items():
        if cls in seen_classes:
            continue
        seen_classes.add(cls)
        if aliases:
            result[name] = aliases

    return result
