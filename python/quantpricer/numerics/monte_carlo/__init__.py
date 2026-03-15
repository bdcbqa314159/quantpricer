"""
Monte Carlo simulation framework with protocol-based design.

This module provides a unified Monte Carlo framework that allows flexible
swapping of path generators, simulation engines, and variance reduction
techniques without changing pricer code.

Components:
- Protocols: PathGenerator, MonteCarloEngine, VarianceReduction
- Results: MonteCarloResult, SimulationPaths (enhanced)
- Config: MonteCarloConfig
- Factory: get_path_generator, get_mc_engine, get_variance_reduction

Example:
    >>> from quantpricer.numerics.monte_carlo import (
    ...     get_mc_engine, get_path_generator, MonteCarloConfig
    ... )
    >>>
    >>> # Configure simulation
    >>> config = MonteCarloConfig(n_paths=100000, antithetic=True)
    >>> engine = get_mc_engine("standard", config)
    >>> path_gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)
    >>>
    >>> # Define payoff
    >>> def european_call(paths):
    ...     return np.maximum(paths.terminal_values() - 100, 0)
    >>>
    >>> # Price
    >>> result = engine.price(european_call, path_gen, T=1.0, discount_factor=0.95)
    >>> print(f"Price: {result.value:.4f} +/- {result.std_error:.4f}")
"""

from quantpricer.numerics.monte_carlo.results import (
    MonteCarloResult,
)

from quantpricer.numerics.monte_carlo.config import (
    MonteCarloConfig,
)

from quantpricer.numerics.monte_carlo.protocols import (
    PathGenerator,
    MonteCarloEngine,
    VarianceReduction,
)

from quantpricer.numerics.monte_carlo.factory import (
    get_path_generator,
    get_mc_engine,
    get_variance_reduction,
    get_available_path_generators,
    get_available_mc_engines,
    get_available_variance_reductions,
)

from quantpricer.numerics.monte_carlo.generators import (
    GBMPathGenerator,
    HestonPathGenerator,
    MultiAssetGBMPathGenerator,
    SABRPathGenerator,
)

from quantpricer.numerics.monte_carlo.engines import (
    StandardMCEngine,
    AdaptiveMCEngine,
)

from quantpricer.numerics.monte_carlo.greeks import (
    GreeksMethod,
    GreeksConfig,
    PathwiseGreeks,
    LikelihoodRatioGreeks,
    FiniteDifferenceGreeks,
    UnifiedMCGreeks,
    get_greeks_engine,
)

from quantpricer.numerics.monte_carlo.results import (
    GreeksResult,
)

from quantpricer.numerics.monte_carlo.variance_reduction import (
    NoVarianceReduction,
    ControlVariateVR,
    MomentMatchingVR,
    StratifiedSamplingVR,
    ImportanceSamplingVR,
    ImportanceSamplingResult,
    CrossEntropyIS,
)

from quantpricer.numerics.monte_carlo.mlmc import (
    MLMC,
    MLMCConfig,
    MLMCResult,
    MLMCLevelResult,
    MLMCPathGenerator,
    mlmc_complexity_test,
)

from quantpricer.numerics.monte_carlo.discretization import (
    DiscretizationScheme,
    EulerMaruyama,
    Milstein,
    LogEuler,
    QEScheme,
    HestonQEPathGenerator,
    MilsteinPathGenerator,
    compare_discretization_schemes,
)

from quantpricer.numerics.monte_carlo.parallel import (
    ParallelConfig,
    ParallelMCEngine,
    BatchProcessor,
    BatchResult,
    jax_available,
)

from quantpricer.numerics.monte_carlo.diagnostics import (
    ConvergenceStats,
    ConvergenceMonitor,
    DiagnosticsResult,
    MCDiagnostics,
    ConvergencePlotter,
)

from quantpricer.numerics.monte_carlo.rate_simulator import (
    RateSimulator,
    RateSimulationResult,
)

from quantpricer.numerics.monte_carlo.lsm import (
    BasisFunctionType,
    LSMConfig,
    LSMResult,
    LSMPricer,
    price_american_option_lsm,
    price_bermudan_option_lsm,
)

# Advanced sampling methods
from quantpricer.numerics.monte_carlo.sampling import (
    latin_hypercube,
    latin_hypercube_centered,
    latin_hypercube_maximin,
    scrambled_sobol,
    rqmc_sobol,
    ImportanceSampler,
    importance_sampling_optimal_shift,
    stratified_sampling,
    ImportanceSamplingResult as AdvancedISResult,
)

__all__ = [
    # Results
    "MonteCarloResult",
    "GreeksResult",
    "ImportanceSamplingResult",
    # Config
    "MonteCarloConfig",
    "GreeksConfig",
    # Protocols
    "PathGenerator",
    "MonteCarloEngine",
    "VarianceReduction",
    # Factory
    "get_path_generator",
    "get_mc_engine",
    "get_variance_reduction",
    "get_greeks_engine",
    # Discovery
    "get_available_path_generators",
    "get_available_mc_engines",
    "get_available_variance_reductions",
    # Path Generators
    "GBMPathGenerator",
    "HestonPathGenerator",
    "MultiAssetGBMPathGenerator",
    "SABRPathGenerator",
    # Engines
    "StandardMCEngine",
    "AdaptiveMCEngine",
    # Greeks
    "GreeksMethod",
    "PathwiseGreeks",
    "LikelihoodRatioGreeks",
    "FiniteDifferenceGreeks",
    "UnifiedMCGreeks",
    # Variance Reduction
    "NoVarianceReduction",
    "ControlVariateVR",
    "MomentMatchingVR",
    "StratifiedSamplingVR",
    "ImportanceSamplingVR",
    "CrossEntropyIS",
    # MLMC
    "MLMC",
    "MLMCConfig",
    "MLMCResult",
    "MLMCLevelResult",
    "MLMCPathGenerator",
    "mlmc_complexity_test",
    # Discretization
    "DiscretizationScheme",
    "EulerMaruyama",
    "Milstein",
    "LogEuler",
    "QEScheme",
    "HestonQEPathGenerator",
    "MilsteinPathGenerator",
    "compare_discretization_schemes",
    # Parallel
    "ParallelConfig",
    "ParallelMCEngine",
    "BatchProcessor",
    "BatchResult",
    "jax_available",
    # Diagnostics
    "ConvergenceStats",
    "ConvergenceMonitor",
    "DiagnosticsResult",
    "MCDiagnostics",
    "ConvergencePlotter",
    # Rate Simulation
    "RateSimulator",
    "RateSimulationResult",
    # LSM (American/Bermudan)
    "BasisFunctionType",
    "LSMConfig",
    "LSMResult",
    "LSMPricer",
    "price_american_option_lsm",
    "price_bermudan_option_lsm",
    # Advanced Sampling
    "latin_hypercube",
    "latin_hypercube_centered",
    "latin_hypercube_maximin",
    "scrambled_sobol",
    "rqmc_sobol",
    "ImportanceSampler",
    "importance_sampling_optimal_shift",
    "stratified_sampling",
]
