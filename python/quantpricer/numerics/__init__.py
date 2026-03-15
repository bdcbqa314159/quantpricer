"""
Numerical methods module.

Provides solvers, integration, differentiation, optimization,
ODE solving, interpolation, state space filtering, and Monte Carlo simulation routines.

Components:
- solvers: Root-finding methods (Brent, Newton, bisection) - protocol-based
- ode: ODE IVP solvers (RK45, BDF, Radau) - protocol-based
- integration: Quadrature and numerical integration - protocol-based
- differentiation: Numerical differentiation - protocol-based
- optimization: Function minimization - protocol-based
- interpolation: PCHIP, Akima, cubic Hermite, multivariate grid
- state_space: Kalman filters (standard, EKF, UKF) and particle filter
- monte_carlo: Path simulation and MC pricing - protocol-based

Note: For yield curve/volatility surface interpolation, see
quantpricer.curves.interpolation which provides specialized methods.

Protocol-Based Design:
All numerical methods use protocols to define interfaces, allowing flexible
swapping of different methods via NumericsConfig:

    >>> from quantpricer.numerics import get_integrator, get_differentiator
    >>> from quantpricer.numerics import get_solver, get_optimizer
    >>>
    >>> # Swap integration methods easily
    >>> integrator = get_integrator('gauss_legendre', n_points=64)
    >>> result = integrator.integrate(lambda x: x**2, 0, 1)
    >>>
    >>> # Swap differentiation methods easily
    >>> diff = get_differentiator('central', h=1e-6)
    >>> derivative = diff.derivative(np.sin, 0.0)
    >>>
    >>> # Swap solver methods
    >>> solver = get_solver('brent')
    >>> root = solver.solve(lambda x: x**2 - 2, 1, 2)
    >>>
    >>> # Swap optimizer methods
    >>> optimizer = get_optimizer('bfgs')
    >>> result = optimizer.minimize(rosenbrock, [0, 0])

Monte Carlo:
    >>> from quantpricer.numerics import get_mc_engine, get_path_generator
    >>> from quantpricer.numerics import MonteCarloConfig
    >>>
    >>> # Configure and create engine
    >>> config = MonteCarloConfig(n_paths=100000, antithetic=True)
    >>> engine = get_mc_engine('standard', config)
    >>> path_gen = get_path_generator('gbm', spot=100, r=0.05, sigma=0.2)
    >>>
    >>> # Price European call
    >>> def call_payoff(paths):
    ...     return np.maximum(paths.terminal_values - 100, 0)
    >>> result = engine.price(call_payoff, path_gen, T=1.0, discount_factor=0.95)
    >>> print(f"Price: {result.value:.4f} +/- {result.std_error:.4f}")
"""

from quantpricer.numerics.solvers import (
    # Result and config
    SolverResult,
    SolverConfig,
    SolverMethod,
    # Protocol
    Solver,
    BaseSolver,
    # Implementations
    BrentSolver,
    NewtonSolver,
    SecantSolver,
    BisectionSolver,
    RidderSolver,
    MullerSolver,
    HalleySolver,
    ITPSolver,
    # Factory
    get_solver,
)

from quantpricer.numerics.multidim_solvers import (
    # Result and config
    MultiDimSolverResult,
    MultiDimSolverConfig,
    MultiDimSolverMethod,
    # Protocol
    MultiDimSolver,
    BaseMultiDimSolver,
    # Implementations
    NewtonKrylovSolver,
    Broyden1Solver,
    Broyden2Solver,
    AndersonSolver,
    HybridPowellSolver,
    # Factory
    get_multidim_solver,
)

from quantpricer.numerics.integration import (
    # Result and config
    IntegrationResult,
    IntegratorConfig,
    IntegrationMethod,
    # Protocol
    Integrator,
    BaseIntegrator,
    # Protocol-compliant implementations
    GaussLegendreIntegrator,
    GaussLaguerreIntegrator,
    GaussHermiteIntegrator,
    SimpsonIntegrator,
    TrapezoidalIntegrator,
    MonteCarloIntegrator,
    AdaptiveIntegrator,
    RombergIntegrator,
    GaussKronrodIntegrator,
    CompositeIntegrator,
    # Factory functions
    get_integrator,
    numerical_integral,
    integrate,
    integrate_semi_infinite,
)

from quantpricer.numerics.differentiation import (
    # Config and enums
    DifferentiatorConfig,
    DifferenceScheme,
    # Protocol
    Differentiator,
    VectorDifferentiator,
    BaseDifferentiator,
    MollifierKernel,
    # Implementations - Classical
    ForwardDifference,
    BackwardDifference,
    CentralDifference,
    HighOrderFiniteDifference,
    ComplexStepDifferentiator,
    AADDifferentiator,
    RichardsonExtrapolation,
    AdaptiveDifferentiator,
    # Implementations - Distributional (Schwartz theory)
    MollifierDifferentiator,
    WeakDerivativeDifferentiator,
    RegularizedDifferentiator,
    GaussianKernel,
    BumpKernel,
    RaisedCosineKernel,
    # Factory functions
    get_differentiator,
    numerical_derivative,
    numerical_gradient,
)

from quantpricer.numerics.optimization import (
    # Result classes
    OptimizationResult,
    LeastSquaresResult,
    OptimizerConfig,
    OptimizerMethod,
    # Protocol
    Optimizer,
    BaseOptimizer,
    # Implementations
    NelderMeadOptimizer,
    PowellOptimizer,
    BFGSOptimizer,
    LBFGSBOptimizer,
    SLSQPOptimizer,
    LevenbergMarquardtOptimizer,
    DifferentialEvolutionOptimizer,
    TrustRegionOptimizer,
    ProximalGradientOptimizer,
    NewtonCGOptimizer,
    ConjugateGradientOptimizer,
    # Factory
    get_optimizer,
)

# Interpolation (general-purpose numerical interpolation)
from quantpricer.numerics.interpolation import (
    # Univariate
    PCHIPInterpolator,
    AkimaInterpolator,
    CubicHermiteInterpolator,
    pchip_interpolate,
    akima_interpolate,
    cubic_hermite_interpolate,
    pchip_interpolator,
    akima_interpolator,
    cubic_hermite_interpolator,
    # Multivariate
    RegularGridInterpolator,
    regular_grid_interpolate,
    bilinear_interpolate,
    bicubic_interpolate,
)

from quantpricer.numerics.global_optimization import (
    # Result and config
    GlobalOptimizationResult,
    GlobalOptimizerConfig,
    GlobalOptimizerMethod,
    # Protocol
    GlobalOptimizer,
    BaseGlobalOptimizer,
    # Implementations
    BasinHoppingOptimizer,
    DualAnnealingOptimizer,
    SHGOOptimizer,
    DirectOptimizer,
    # Factory
    get_global_optimizer,
)

from quantpricer.numerics.config import (
    # Config dataclass
    NumericsConfig,
    # Global config access
    get_numerics_config,
    set_numerics_config,
    reset_numerics_config,
    numerics_config,
    # Config file support
    load_config_from_file,
    save_config_to_file,
    load_config_from_env,
    # Auto-selection
    select_root_finder,
    select_optimizer,
    select_multidim_solver,
    select_global_optimizer,
)

from quantpricer.numerics.diagnostics import (
    # Convergence tracking
    ConvergencePoint,
    ConvergenceHistory,
    ConvergenceTracker,
    # Benchmark problems
    BenchmarkProblem,
    get_benchmark_problems,
    get_root_finding_problems,
    rosenbrock,
    rastrigin,
    sphere,
    ackley,
    # Benchmarking
    BenchmarkResult,
    BenchmarkReport,
    benchmark_solvers,
    benchmark_optimizers,
    # Recommendations
    recommend_solver,
    recommend_optimizer,
    # Logging
    setup_numerics_logging,
    SolverLogger,
)

from quantpricer.numerics.registry import (
    # Decorators for registering new methods
    register_integrator,
    register_differentiator,
    register_solver,
    register_optimizer,
    register_path_generator,
    register_mc_engine,
    register_variance_reduction,
    register_copula,
    # Discovery functions - Integrators
    get_available_integrators,
    get_integrator_descriptions,
    get_integrator_info,
    # Discovery functions - Differentiators
    get_available_differentiators,
    get_differentiator_descriptions,
    get_differentiator_info,
    # Discovery functions - Solvers
    get_available_solvers,
    get_solver_descriptions,
    get_solver_info,
    # Discovery functions - Multi-Dim Solvers
    register_multidim_solver,
    get_available_multidim_solvers,
    get_multidim_solver_descriptions,
    get_multidim_solver_info,
    # Discovery functions - Global Optimizers
    register_global_optimizer,
    get_available_global_optimizers,
    get_global_optimizer_descriptions,
    get_global_optimizer_info,
    # Discovery functions - Optimizers
    get_available_optimizers,
    get_optimizer_descriptions,
    get_optimizer_info,
    # Discovery functions - Path Generators
    get_available_path_generators,
    get_path_generator_descriptions,
    get_path_generator_info,
    # Discovery functions - MC Engines
    get_available_mc_engines,
    get_mc_engine_descriptions,
    get_mc_engine_info,
    # Discovery functions - Variance Reduction
    get_available_variance_reductions,
    get_variance_reduction_descriptions,
    get_variance_reduction_info,
    # Discovery functions - Copulas
    get_available_copulas,
    get_copula_descriptions,
    get_copula_info,
    get_copula_class,
    # Utility
    registry_summary,
)

# Monte Carlo module
from quantpricer.numerics.monte_carlo import (
    # Results
    MonteCarloResult,
    # Config
    MonteCarloConfig,
    # Protocols
    PathGenerator,
    MonteCarloEngine,
    VarianceReduction,
    # Factory
    get_path_generator,
    get_mc_engine,
    get_variance_reduction,
)

# Double barrier analytics
from quantpricer.numerics.double_barrier import (
    DoubleBarrierResult,
    price_double_knockout_call,
    price_double_knockout_put,
    price_double_knockin_call,
    price_double_knockin_put,
    price_double_knockout_geman_yor,
)

# Tree methods module
from quantpricer.numerics.trees import (
    # Type aliases
    PayoffFunc,
    ExerciseFunc,
    BarrierFunc,
    # Enums
    BinomialType,
    TrinomialType,
    ExerciseStyle,
    OptionKind,
    BarrierType,
    # Result dataclasses
    TreeResult,
    LatticeData,
    RateTreeResult,
    # Protocols
    LatticeBuilder,
    TreeSolver,
    RateTreeSolver,
    # Lattice builders
    BinomialLatticeBuilder,
    TrinomialLatticeBuilder,
    get_lattice_builder,
    create_lattice,
    get_available_lattice_builders,
    # Payoff helpers
    call_payoff,
    put_payoff,
    straddle_payoff,
    american_exercise,
    bermudan_exercise,
    barrier_knockout,
)

# Linear algebra module
from quantpricer.numerics.linalg import (
    # Protocol
    LinearAlgebraSolver,
    BaseLinearAlgebra,
    # Result classes
    DecompositionResult,
    SolveResult,
    LinAlgConfig,
    # Implementations
    ScipyLinearAlgebra,
    NumpyLinearAlgebra,
    RobustLinearAlgebra,
    # Factory and configuration
    get_linalg_backend,
    get_default_linalg_backend,
    set_default_linalg_backend,
    linalg_backend,
    # Discovery
    get_available_linalg_backends,
    get_linalg_backend_info,
    # Registration decorator
    register_linalg_backend,
    # Convenience functions
    cholesky,
    solve,
    eigh,
    matrix_exp,
)

# ODE solver module
from quantpricer.numerics.ode import (
    # Types and config
    ODEMethod,
    ODEResult,
    ODEConfig,
    # Protocols
    ODESolver,
    StiffODESolver,
    # Factory
    get_ode_solver,
    get_available_ode_solvers,
    recommend_ode_solver,
    register_ode_solver,
    # Explicit solvers
    EulerSolver,
    RK4Solver,
    RK23Solver,
    RK45Solver,
    DOP853Solver,
    # Implicit solvers
    BDFSolver,
    RadauSolver,
    LSODASolver,
)

# State space models and Kalman filters
from quantpricer.numerics.state_space import (
    # Models
    LinearStateSpace,
    NonlinearStateSpace,
    # Kalman filters
    KalmanFilter,
    SquareRootKalmanFilter,
    ExtendedKalmanFilter,
    UnscentedKalmanFilter,
    ParticleFilter,
    # Results
    KalmanState,
    KalmanResult,
    EKFResult,
    UKFResult,
    ParticleFilterResult,
    # Enums
    ResamplingMethod,
    # Sigma point functions
    sigma_points_merwe,
    sigma_points_julier,
)

# Volatility numerical algorithms (SABR, etc.)
from quantpricer.numerics.volatility import (
    # SABR parameters
    SABRParams,
    ShiftedSABRParams,
    # Core SABR functions
    sabr_implied_vol,
    sabr_atm_vol,
    sabr_smile,
    sabr_normal_vol,
    # Shifted SABR functions
    shifted_sabr_implied_vol,
    shifted_sabr_atm_vol,
    shifted_sabr_smile,
    compute_minimum_shift,
    # Conversion utilities
    shifted_to_normal_vol,
    normal_to_shifted_vol,
    # SABR Calibration
    calibrate_sabr,
    # SVI parameters
    SVIParams,
    # SVI functions
    svi_total_variance,
    svi_implied_vol,
    svi_atm_vol,
    calibrate_svi,
    # Variance interpolation
    interpolate_variance,
    forward_variance,
    forward_volatility,
)

# Pricing configuration
from quantpricer.numerics.pricing_config import (
    NumericsConfig,
    NUMERICS_DEFAULT,
    NUMERICS_HIGH_PRECISION,
    NUMERICS_FAST,
    NUMERICS_AAD,
    NUMERICS_CALIBRATION,
)

# Statistics toolkit module
from quantpricer.numerics.stats import (
    # Types
    TestResult,
    DescriptiveStats,
    DistributionFitResult,
    BootstrapResult,
    CorrelationResult,
    EVTResult,
    # Protocols
    StatisticalTest,
    DistributionFitter,
    BootstrapEstimator,
    CorrelationEstimator,
    # Descriptive statistics
    describe,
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
    # Convenience functions
    bootstrap,
    correlation,
    compare_distributions,
    # EVT
    PeaksOverThreshold,
    BlockMaxima,
    pot_var,
    pot_cvar,
    historical_var,
    historical_cvar,
)

__all__ = [
    # Solvers - Protocol and config
    "SolverResult",
    "SolverConfig",
    "SolverMethod",
    "Solver",
    "BaseSolver",
    # Solvers - Implementations
    "BrentSolver",
    "NewtonSolver",
    "SecantSolver",
    "BisectionSolver",
    "RidderSolver",
    "MullerSolver",
    "HalleySolver",
    "ITPSolver",
    # Solvers - Factory
    "get_solver",
    # Multi-Dim Solvers - Protocol and config
    "MultiDimSolverResult",
    "MultiDimSolverConfig",
    "MultiDimSolverMethod",
    "MultiDimSolver",
    "BaseMultiDimSolver",
    # Multi-Dim Solvers - Implementations
    "NewtonKrylovSolver",
    "Broyden1Solver",
    "Broyden2Solver",
    "AndersonSolver",
    "HybridPowellSolver",
    # Multi-Dim Solvers - Factory
    "get_multidim_solver",
    # Integration - Protocol and config
    "IntegrationResult",
    "IntegratorConfig",
    "IntegrationMethod",
    "Integrator",
    "BaseIntegrator",
    # Integration - Protocol-compliant implementations
    "GaussLegendreIntegrator",
    "GaussLaguerreIntegrator",
    "GaussHermiteIntegrator",
    "SimpsonIntegrator",
    "TrapezoidalIntegrator",
    "MonteCarloIntegrator",
    "AdaptiveIntegrator",
    "RombergIntegrator",
    "GaussKronrodIntegrator",
    "CompositeIntegrator",
    # Integration - Factory
    "get_integrator",
    "numerical_integral",
    "integrate",
    "integrate_semi_infinite",
    # Differentiation - Config
    "DifferentiatorConfig",
    "DifferenceScheme",
    # Differentiation - Protocol
    "Differentiator",
    "VectorDifferentiator",
    "BaseDifferentiator",
    "MollifierKernel",
    # Differentiation - Classical implementations
    "ForwardDifference",
    "BackwardDifference",
    "CentralDifference",
    "HighOrderFiniteDifference",
    "ComplexStepDifferentiator",
    "AADDifferentiator",
    "RichardsonExtrapolation",
    "AdaptiveDifferentiator",
    # Differentiation - Distributional implementations (Schwartz theory)
    "MollifierDifferentiator",
    "WeakDerivativeDifferentiator",
    "RegularizedDifferentiator",
    "GaussianKernel",
    "BumpKernel",
    "RaisedCosineKernel",
    # Differentiation - Factory
    "get_differentiator",
    "numerical_derivative",
    "numerical_gradient",
    # Optimization - Result and config
    "OptimizationResult",
    "LeastSquaresResult",
    "OptimizerConfig",
    "OptimizerMethod",
    # Optimization - Protocol
    "Optimizer",
    "BaseOptimizer",
    # Optimization - Implementations
    "NelderMeadOptimizer",
    "PowellOptimizer",
    "BFGSOptimizer",
    "LBFGSBOptimizer",
    "SLSQPOptimizer",
    "LevenbergMarquardtOptimizer",
    "DifferentialEvolutionOptimizer",
    "TrustRegionOptimizer",
    "ProximalGradientOptimizer",
    "NewtonCGOptimizer",
    "ConjugateGradientOptimizer",
    # Optimization - Factory
    "get_optimizer",
    # Interpolation - Univariate
    "PCHIPInterpolator",
    "AkimaInterpolator",
    "CubicHermiteInterpolator",
    "pchip_interpolate",
    "akima_interpolate",
    "cubic_hermite_interpolate",
    "pchip_interpolator",
    "akima_interpolator",
    "cubic_hermite_interpolator",
    # Interpolation - Multivariate
    "RegularGridInterpolator",
    "regular_grid_interpolate",
    "bilinear_interpolate",
    "bicubic_interpolate",
    # Global Optimization - Protocol and config
    "GlobalOptimizationResult",
    "GlobalOptimizerConfig",
    "GlobalOptimizerMethod",
    "GlobalOptimizer",
    "BaseGlobalOptimizer",
    # Global Optimization - Implementations
    "BasinHoppingOptimizer",
    "DualAnnealingOptimizer",
    "SHGOOptimizer",
    "DirectOptimizer",
    # Global Optimization - Factory
    "get_global_optimizer",
    # Configuration
    "NumericsConfig",
    "get_numerics_config",
    "set_numerics_config",
    "reset_numerics_config",
    "numerics_config",
    "load_config_from_file",
    "save_config_to_file",
    "load_config_from_env",
    # Auto-selection
    "select_root_finder",
    "select_optimizer",
    "select_multidim_solver",
    "select_global_optimizer",
    # Diagnostics - Convergence tracking
    "ConvergencePoint",
    "ConvergenceHistory",
    "ConvergenceTracker",
    # Diagnostics - Benchmark problems
    "BenchmarkProblem",
    "get_benchmark_problems",
    "get_root_finding_problems",
    "rosenbrock",
    "rastrigin",
    "sphere",
    "ackley",
    # Diagnostics - Benchmarking
    "BenchmarkResult",
    "BenchmarkReport",
    "benchmark_solvers",
    "benchmark_optimizers",
    # Diagnostics - Recommendations
    "recommend_solver",
    "recommend_optimizer",
    # Diagnostics - Logging
    "setup_numerics_logging",
    "SolverLogger",
    # Registry - Decorators
    "register_integrator",
    "register_differentiator",
    "register_solver",
    "register_multidim_solver",
    "register_global_optimizer",
    "register_optimizer",
    "register_path_generator",
    "register_mc_engine",
    "register_variance_reduction",
    "register_copula",
    # Registry - Discovery
    "get_available_integrators",
    "get_available_differentiators",
    "get_available_solvers",
    "get_available_multidim_solvers",
    "get_available_global_optimizers",
    "get_available_optimizers",
    "get_available_path_generators",
    "get_available_mc_engines",
    "get_available_variance_reductions",
    "get_available_copulas",
    "get_integrator_descriptions",
    "get_differentiator_descriptions",
    "get_solver_descriptions",
    "get_multidim_solver_descriptions",
    "get_global_optimizer_descriptions",
    "get_optimizer_descriptions",
    "get_path_generator_descriptions",
    "get_mc_engine_descriptions",
    "get_variance_reduction_descriptions",
    "get_copula_descriptions",
    "get_integrator_info",
    "get_differentiator_info",
    "get_solver_info",
    "get_multidim_solver_info",
    "get_global_optimizer_info",
    "get_optimizer_info",
    "get_path_generator_info",
    "get_mc_engine_info",
    "get_variance_reduction_info",
    "get_copula_info",
    "get_copula_class",
    "registry_summary",
    # Monte Carlo
    "MonteCarloResult",
    "MonteCarloConfig",
    "PathGenerator",
    "MonteCarloEngine",
    "VarianceReduction",
    "get_path_generator",
    "get_mc_engine",
    "get_variance_reduction",
    # Double Barrier
    "DoubleBarrierResult",
    "price_double_knockout_call",
    "price_double_knockout_put",
    "price_double_knockin_call",
    "price_double_knockin_put",
    "price_double_knockout_geman_yor",
    # Linear Algebra - Protocol
    "LinearAlgebraSolver",
    "BaseLinearAlgebra",
    # Linear Algebra - Result classes
    "DecompositionResult",
    "SolveResult",
    "LinAlgConfig",
    # Linear Algebra - Implementations
    "ScipyLinearAlgebra",
    "NumpyLinearAlgebra",
    "RobustLinearAlgebra",
    # Linear Algebra - Factory and configuration
    "get_linalg_backend",
    "get_default_linalg_backend",
    "set_default_linalg_backend",
    "linalg_backend",
    # Linear Algebra - Discovery
    "get_available_linalg_backends",
    "get_linalg_backend_info",
    # Linear Algebra - Registration
    "register_linalg_backend",
    # Linear Algebra - Convenience functions
    "cholesky",
    "solve",
    "eigh",
    "matrix_exp",
    # ODE Solvers - Types and config
    "ODEMethod",
    "ODEResult",
    "ODEConfig",
    # ODE Solvers - Protocols
    "ODESolver",
    "StiffODESolver",
    # ODE Solvers - Factory
    "get_ode_solver",
    "get_available_ode_solvers",
    "recommend_ode_solver",
    "register_ode_solver",
    # ODE Solvers - Explicit implementations
    "EulerSolver",
    "RK4Solver",
    "RK23Solver",
    "RK45Solver",
    "DOP853Solver",
    # ODE Solvers - Implicit implementations
    "BDFSolver",
    "RadauSolver",
    "LSODASolver",
    # Tree Methods - Type aliases
    "PayoffFunc",
    "ExerciseFunc",
    "BarrierFunc",
    # Tree Methods - Enums
    "BinomialType",
    "TrinomialType",
    "ExerciseStyle",
    "OptionKind",
    "BarrierType",
    # Tree Methods - Result dataclasses
    "TreeResult",
    "LatticeData",
    "RateTreeResult",
    # Tree Methods - Protocols
    "LatticeBuilder",
    "TreeSolver",
    "RateTreeSolver",
    # Tree Methods - Lattice builders
    "BinomialLatticeBuilder",
    "TrinomialLatticeBuilder",
    "get_lattice_builder",
    "create_lattice",
    "get_available_lattice_builders",
    # Tree Methods - Payoff helpers
    "call_payoff",
    "put_payoff",
    "straddle_payoff",
    "american_exercise",
    "bermudan_exercise",
    "barrier_knockout",
    # Statistics Toolkit - Types
    "TestResult",
    "DescriptiveStats",
    "DistributionFitResult",
    "BootstrapResult",
    "CorrelationResult",
    "EVTResult",
    # Statistics Toolkit - Protocols
    "StatisticalTest",
    "DistributionFitter",
    "BootstrapEstimator",
    "CorrelationEstimator",
    # Statistics Toolkit - Descriptive
    "describe",
    # Statistics Toolkit - Factory
    "get_test",
    "get_distribution",
    "get_bootstrap",
    "get_correlation",
    # Statistics Toolkit - Discovery
    "get_available_tests",
    "get_available_distributions",
    "get_available_bootstrap_methods",
    "get_available_correlation_methods",
    # Statistics Toolkit - Convenience
    "bootstrap",
    "correlation",
    "compare_distributions",
    # Statistics Toolkit - EVT
    "PeaksOverThreshold",
    "BlockMaxima",
    "pot_var",
    "pot_cvar",
    "historical_var",
    "historical_cvar",
    # State Space - Models
    "LinearStateSpace",
    "NonlinearStateSpace",
    # State Space - Filters
    "KalmanFilter",
    "SquareRootKalmanFilter",
    "ExtendedKalmanFilter",
    "UnscentedKalmanFilter",
    "ParticleFilter",
    # State Space - Results
    "KalmanState",
    "KalmanResult",
    "EKFResult",
    "UKFResult",
    "ParticleFilterResult",
    # State Space - Enums
    "ResamplingMethod",
    # State Space - Sigma points
    "sigma_points_merwe",
    "sigma_points_julier",
    # Volatility - SABR parameters
    "SABRParams",
    "ShiftedSABRParams",
    # Volatility - Core SABR functions
    "sabr_implied_vol",
    "sabr_atm_vol",
    "sabr_smile",
    "sabr_normal_vol",
    # Volatility - Shifted SABR functions
    "shifted_sabr_implied_vol",
    "shifted_sabr_atm_vol",
    "shifted_sabr_smile",
    "compute_minimum_shift",
    # Volatility - Conversion utilities
    "shifted_to_normal_vol",
    "normal_to_shifted_vol",
    # Volatility - SABR Calibration
    "calibrate_sabr",
    # Volatility - SVI Parameters
    "SVIParams",
    # Volatility - SVI Functions
    "svi_total_variance",
    "svi_implied_vol",
    "svi_atm_vol",
    "calibrate_svi",
    # Volatility - Variance Interpolation
    "interpolate_variance",
    "forward_variance",
    "forward_volatility",
    # Pricing Configuration
    "NumericsConfig",
    "NUMERICS_DEFAULT",
    "NUMERICS_HIGH_PRECISION",
    "NUMERICS_FAST",
    "NUMERICS_AAD",
    "NUMERICS_CALIBRATION",
]
