"""
Factory functions for Monte Carlo components.

Provides get_* functions for creating path generators, engines,
and variance reduction techniques by name.

Uses the centralized NumericsRegistry for registration.
"""

from typing import Any, Optional, TYPE_CHECKING

import numpy as np

from quantpricer.numerics.monte_carlo.config import MonteCarloConfig, VarianceReductionType
from quantpricer.numerics.monte_carlo.results import MonteCarloResult
from quantpricer.numerics.monte_carlo.protocols import (
    PathGenerator,
    MonteCarloEngine,
    VarianceReduction,
)

# Import registry functions
from quantpricer.numerics.registry import (
    register_path_generator,
    register_mc_engine,
    register_variance_reduction,
    get_path_generator_class,
    get_mc_engine_class,
    get_variance_reduction_class,
    get_available_path_generators as _get_available_path_generators,
    get_available_mc_engines as _get_available_mc_engines,
    get_available_variance_reductions as _get_available_variance_reductions,
)

if TYPE_CHECKING:
    from quantpricer.core.types import SimulationPaths


# Re-export registration decorators
__all__ = [
    "register_path_generator",
    "register_mc_engine",
    "register_variance_reduction",
    "get_path_generator",
    "get_mc_engine",
    "get_variance_reduction",
    "get_available_path_generators",
    "get_available_mc_engines",
    "get_available_variance_reductions",
]


# =============================================================================
# Path Generator Factory
# =============================================================================


def get_path_generator(dynamics: str, **params) -> PathGenerator:
    """
    Get path generator by dynamics type.

    Args:
        dynamics: One of 'gbm', 'heston', 'sabr', 'local_vol',
                  'merton', 'kou', 'bates', 'multi_asset_gbm'
        **params: Dynamics-specific parameters

    Returns:
        PathGenerator implementation

    Raises:
        ValueError: If dynamics type is not recognized

    Example:
        >>> gen = get_path_generator('gbm', spot=100, r=0.05, sigma=0.2)
        >>> gen = get_path_generator('heston',
        ...     spot=100, v0=0.04, kappa=2.0, theta=0.04,
        ...     xi=0.3, rho=-0.7, r=0.05
        ... )
    """
    # Import here to avoid circular imports and to trigger registration
    _ensure_generators_registered()

    cls = get_path_generator_class(dynamics)
    if cls is None:
        available = get_available_path_generators()
        raise ValueError(
            f"Unknown dynamics type: '{dynamics}'. "
            f"Available: {', '.join(available)}"
        )

    return cls(**params)


def get_available_path_generators() -> list:
    """Return list of available path generator names."""
    _ensure_generators_registered()
    return _get_available_path_generators()


# =============================================================================
# MC Engine Factory
# =============================================================================


def get_mc_engine(
    method: str = "standard",
    config: Optional[MonteCarloConfig] = None,
) -> MonteCarloEngine:
    """
    Get Monte Carlo engine by method.

    Args:
        method: One of 'standard', 'adaptive', 'quasi', 'mlmc'
        config: MC configuration (uses defaults if None)

    Returns:
        MonteCarloEngine implementation

    Raises:
        ValueError: If method is not recognized

    Example:
        >>> engine = get_mc_engine('standard', MonteCarloConfig(n_paths=50000))
        >>> result = engine.price(payoff, path_gen, T=1.0, df=0.95)
    """
    _ensure_engines_registered()

    if config is None:
        config = MonteCarloConfig()

    cls = get_mc_engine_class(method)
    if cls is None:
        available = get_available_mc_engines()
        raise ValueError(
            f"Unknown MC engine: '{method}'. "
            f"Available: {', '.join(available)}"
        )

    return cls(config)


def get_available_mc_engines() -> list:
    """Return list of available MC engine names."""
    _ensure_engines_registered()
    return _get_available_mc_engines()


# =============================================================================
# Variance Reduction Factory
# =============================================================================


def get_variance_reduction(technique: str, **params) -> VarianceReduction:
    """
    Get variance reduction technique by name.

    Args:
        technique: One of 'antithetic', 'control_variate',
                   'importance_sampling', 'stratified', 'moment_matching'
        **params: Technique-specific parameters

    Returns:
        VarianceReduction implementation

    Raises:
        ValueError: If technique is not recognized

    Example:
        >>> vr = get_variance_reduction('control_variate',
        ...     control_type='geometric_asian', K=100, r=0.05
        ... )
    """
    _ensure_vr_registered()

    cls = get_variance_reduction_class(technique)
    if cls is None:
        available = get_available_variance_reductions()
        raise ValueError(
            f"Unknown VR technique: '{technique}'. "
            f"Available: {', '.join(available)}"
        )

    return cls(**params)


def get_available_variance_reductions() -> list:
    """Return list of available variance reduction techniques."""
    _ensure_vr_registered()
    return _get_available_variance_reductions()


# =============================================================================
# Registration Triggers
# =============================================================================

_generators_registered = False
_engines_registered = False
_vr_registered = False


def _ensure_generators_registered():
    """Ensure built-in path generators are registered."""
    global _generators_registered
    if _generators_registered:
        return
    _generators_registered = True

    # Import to trigger @register_path_generator decorators
    try:
        from quantpricer.numerics.monte_carlo import generators  # noqa: F401
    except ImportError:
        pass  # Module may not exist yet

    # Also import discretization for HestonQE and Milstein generators
    try:
        from quantpricer.numerics.monte_carlo import discretization  # noqa: F401
    except ImportError:
        pass


def _ensure_engines_registered():
    """Ensure built-in engines are registered."""
    global _engines_registered
    if _engines_registered:
        return
    _engines_registered = True

    # Import to trigger @register_mc_engine decorators
    try:
        from quantpricer.numerics.monte_carlo import engines  # noqa: F401
    except ImportError:
        pass  # Module may not exist yet


def _ensure_vr_registered():
    """Ensure built-in VR techniques are registered."""
    global _vr_registered
    if _vr_registered:
        return
    _vr_registered = True

    # Import to trigger @register_variance_reduction decorators
    try:
        from quantpricer.numerics.monte_carlo import variance_reduction  # noqa: F401
    except ImportError:
        pass  # Module may not exist yet
