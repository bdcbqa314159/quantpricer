"""
Unified Numerics Configuration.

Provides global configuration for all numerical methods in quantpricer,
including default solver/optimizer selection, tolerances, iteration limits,
and auto-selection logic.

Features:
- Global configuration via get_numerics_config() / set_numerics_config()
- Context manager for temporary config changes
- Auto-selection of solvers/optimizers based on problem characteristics
- Configuration file support (YAML/TOML)

Usage:
    >>> from quantpricer.numerics import get_numerics_config, set_numerics_config
    >>> from quantpricer.numerics import numerics_config, select_optimizer
    >>>
    >>> # Get current config
    >>> config = get_numerics_config()
    >>> print(config.default_optimizer)  # 'bfgs'
    >>>
    >>> # Modify config
    >>> config.optim_tol = 1e-10
    >>> set_numerics_config(config)
    >>>
    >>> # Temporary config change
    >>> with numerics_config(optim_tol=1e-12, raise_on_failure=True):
    ...     result = optimizer.minimize(func, x0)
    >>>
    >>> # Auto-select optimizer
    >>> optimizer = select_optimizer(
    ...     x0=np.zeros(100),
    ...     bounds=[(0, 1)] * 100,
    ...     gradient_available=True,
    ... )  # Returns L-BFGS-B for large bounded problem with gradient

References:
    - Numerical Recipes, Press et al.
    - scipy.optimize documentation
"""

from __future__ import annotations

import copy
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray


# =============================================================================
# Configuration Dataclass
# =============================================================================


@dataclass
class NumericsConfig:
    """
    Global numerics configuration.

    Controls default behavior for all numerical methods in quantpricer.

    Attributes:
        default_root_finder: Default scalar root-finding method
        default_multidim_solver: Default multi-dimensional solver
        default_optimizer: Default local optimizer
        default_global_optimizer: Default global optimizer
        default_linalg_backend: Default linear algebra backend

        root_tol: Default tolerance for root-finding
        optim_tol: Default tolerance for optimization
        linalg_rcond: Default reciprocal condition number for linear algebra

        root_max_iter: Default max iterations for root-finding
        optim_max_iter: Default max iterations for optimization
        optim_max_fev: Default max function evaluations for optimization

        auto_select_solver: Enable automatic solver selection
        warn_on_non_convergence: Emit warning on non-convergence
        raise_on_failure: Raise exception on solver failure

        track_convergence_history: Track iteration history
        benchmark_mode: Enable performance timing
    """
    # Default methods
    default_root_finder: str = "brent"
    default_multidim_solver: str = "hybr"
    default_optimizer: str = "bfgs"
    default_global_optimizer: str = "dual_annealing"
    default_linalg_backend: str = "scipy"

    # Tolerances
    root_tol: float = 1e-10
    optim_tol: float = 1e-8
    linalg_rcond: float = 1e-10

    # Iteration limits
    root_max_iter: int = 100
    optim_max_iter: int = 1000
    optim_max_fev: int = 10000

    # Behavior
    auto_select_solver: bool = False
    warn_on_non_convergence: bool = True
    raise_on_failure: bool = False

    # Diagnostics
    track_convergence_history: bool = False
    benchmark_mode: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NumericsConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def copy(self) -> "NumericsConfig":
        """Create a deep copy of this config."""
        return copy.deepcopy(self)


# =============================================================================
# Global Configuration
# =============================================================================

_global_config = NumericsConfig()
_config_lock = threading.RLock()  # Reentrant lock for thread safety


def get_numerics_config() -> NumericsConfig:
    """
    Get the current global numerics configuration.

    Returns a copy to prevent accidental modification.
    Use set_numerics_config() to update the global config.
    This function is thread-safe.

    Returns:
        Copy of the current NumericsConfig

    Example:
        >>> config = get_numerics_config()
        >>> print(config.default_optimizer)
        'bfgs'
    """
    with _config_lock:
        return _global_config.copy()


def set_numerics_config(config: NumericsConfig) -> None:
    """
    Set the global numerics configuration.
    This function is thread-safe.

    Args:
        config: New configuration to use globally

    Example:
        >>> config = get_numerics_config()
        >>> config.optim_tol = 1e-12
        >>> set_numerics_config(config)
    """
    global _global_config
    with _config_lock:
        _global_config = config.copy()


def reset_numerics_config() -> None:
    """Reset the global configuration to defaults. Thread-safe."""
    global _global_config
    with _config_lock:
        _global_config = NumericsConfig()


@contextmanager
def numerics_config(**kwargs) -> Generator[NumericsConfig, None, None]:
    """
    Context manager for temporary configuration changes.

    Any changes made within the context are reverted when exiting.

    Args:
        **kwargs: Configuration parameters to override

    Yields:
        The temporary NumericsConfig

    Example:
        >>> with numerics_config(optim_tol=1e-12, raise_on_failure=True):
        ...     # Uses tighter tolerance and raises on failure
        ...     result = optimizer.minimize(func, x0)
        >>> # Original config restored here
    """
    global _global_config

    with _config_lock:
        original_config = _global_config.copy()

        try:
            # Apply temporary overrides with validation
            temp_config = original_config.copy()
            for key, value in kwargs.items():
                if hasattr(temp_config, key):
                    # Validate parameter values
                    _validate_config_param(key, value)
                    setattr(temp_config, key, value)
                else:
                    raise ValueError(f"Unknown config parameter: {key}")
            _global_config = temp_config
            yield temp_config
        finally:
            _global_config = original_config


def _validate_config_param(key: str, value: Any) -> None:
    """Validate configuration parameter values."""
    # Tolerance parameters must be positive
    if key in ("optim_tol", "solver_tol", "integration_tol", "diff_step"):
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{key} must be a positive number, got {value}")

    # Max iteration parameters must be positive integers
    if key in ("max_iter", "max_fev"):
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{key} must be a positive integer, got {value}")

    # Boolean parameters
    if key in ("raise_on_failure", "warn_on_convergence_failure"):
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean, got {type(value).__name__}")


# =============================================================================
# Configuration File Support
# =============================================================================


def load_config_from_file(path: Union[str, Path]) -> NumericsConfig:
    """
    Load configuration from a YAML or TOML file.

    Args:
        path: Path to configuration file (.yaml, .yml, or .toml)

    Returns:
        NumericsConfig loaded from file

    Example:
        >>> config = load_config_from_file("numerics_config.yaml")
        >>> set_numerics_config(config)
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML config files: pip install pyyaml")

        with open(path) as f:
            data = yaml.safe_load(f)

    elif suffix == ".toml":
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib
            except ImportError:
                raise ImportError(
                    "tomllib (Python 3.11+) or tomli is required for TOML files: pip install tomli"
                )

        with open(path, "rb") as f:
            data = tomllib.load(f)

    else:
        raise ValueError(f"Unsupported config file format: {suffix}")

    return NumericsConfig.from_dict(data)


def save_config_to_file(config: NumericsConfig, path: Union[str, Path]) -> None:
    """
    Save configuration to a YAML or TOML file.

    Args:
        config: Configuration to save
        path: Path to output file (.yaml, .yml, or .toml)

    Example:
        >>> config = get_numerics_config()
        >>> save_config_to_file(config, "my_config.yaml")
    """
    path = Path(path)
    suffix = path.suffix.lower()
    data = config.to_dict()

    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML config files: pip install pyyaml")

        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    elif suffix == ".toml":
        try:
            import tomli_w
        except ImportError:
            raise ImportError("tomli_w is required to write TOML files: pip install tomli-w")

        with open(path, "wb") as f:
            tomli_w.dump(data, f)

    else:
        raise ValueError(f"Unsupported config file format: {suffix}")


def load_config_from_env() -> NumericsConfig:
    """
    Load configuration from environment variables.

    Environment variables are prefixed with ``QUANTPRICER_NUMERICS_``.
    For example: ``QUANTPRICER_NUMERICS_OPTIM_TOL=1e-10``

    Returns:
        NumericsConfig with values from environment

    Example:
        >>> os.environ["QUANTPRICER_NUMERICS_OPTIM_TOL"] = "1e-10"
        >>> config = load_config_from_env()
        >>> config.optim_tol
        1e-10
    """
    config = NumericsConfig()
    prefix = "QUANTPRICER_NUMERICS_"

    type_map = {
        "default_root_finder": str,
        "default_multidim_solver": str,
        "default_optimizer": str,
        "default_global_optimizer": str,
        "default_linalg_backend": str,
        "root_tol": float,
        "optim_tol": float,
        "linalg_rcond": float,
        "root_max_iter": int,
        "optim_max_iter": int,
        "optim_max_fev": int,
        "auto_select_solver": lambda x: x.lower() in ("true", "1", "yes"),
        "warn_on_non_convergence": lambda x: x.lower() in ("true", "1", "yes"),
        "raise_on_failure": lambda x: x.lower() in ("true", "1", "yes"),
        "track_convergence_history": lambda x: x.lower() in ("true", "1", "yes"),
        "benchmark_mode": lambda x: x.lower() in ("true", "1", "yes"),
    }

    for field_name, converter in type_map.items():
        env_name = prefix + field_name.upper()
        if env_name in os.environ:
            value = os.environ[env_name]
            setattr(config, field_name, converter(value))

    return config


# =============================================================================
# Auto-Selection Functions
# =============================================================================


def select_root_finder(
    func: Optional[Callable[[float], float]] = None,
    a: Optional[float] = None,
    b: Optional[float] = None,
    x0: Optional[float] = None,
    derivative_available: bool = False,
    fprime: Optional[Callable[[float], float]] = None,
) -> "BaseSolver":
    """
    Auto-select appropriate root finder based on problem characteristics.

    Decision tree:
    1. Bracket available + no derivative -> Brent (robust, superlinear)
    2. Bracket available + derivative -> Newton with Brent fallback
    3. No bracket + derivative -> Newton
    4. No bracket + no derivative -> Secant

    Args:
        func: Function to find root of (optional, for analysis)
        a: Lower bracket bound (if available)
        b: Upper bracket bound (if available)
        x0: Initial guess (if no bracket)
        derivative_available: Whether derivative is available
        fprime: Derivative function (implies derivative_available=True)

    Returns:
        Appropriate BaseSolver instance

    Example:
        >>> # Bracketed problem without derivative
        >>> solver = select_root_finder(a=0, b=2)  # Returns BrentSolver
        >>>
        >>> # Problem with derivative available
        >>> solver = select_root_finder(x0=1.0, derivative_available=True)  # Returns NewtonSolver
    """
    from quantpricer.numerics.solvers import (
        get_solver,
        BrentSolver,
        NewtonSolver,
        SecantSolver,
    )

    config = get_numerics_config()
    has_bracket = a is not None and b is not None
    has_derivative = derivative_available or fprime is not None

    if has_bracket:
        if has_derivative:
            # Try Newton first, but Brent is safer
            return get_solver("newton", tol=config.root_tol, max_iter=config.root_max_iter)
        else:
            # Brent is the best choice for bracketed problems
            return get_solver("brent", tol=config.root_tol, max_iter=config.root_max_iter)
    else:
        if has_derivative:
            return get_solver("newton", tol=config.root_tol, max_iter=config.root_max_iter)
        else:
            return get_solver("secant", tol=config.root_tol, max_iter=config.root_max_iter)


def _validate_optimizer_features(
    optimizer: "BaseOptimizer",
    has_bounds: bool,
    has_constraints: bool,
) -> None:
    """
    Validate that the optimizer supports required features.

    Args:
        optimizer: The selected optimizer
        has_bounds: Whether bounds are required
        has_constraints: Whether constraints are required

    Raises:
        ValueError: If optimizer doesn't support required features
    """
    import warnings

    # Check bounds support
    if has_bounds:
        supports_bounds = getattr(optimizer, "supports_bounds", False)
        if not supports_bounds:
            warnings.warn(
                f"Optimizer '{optimizer.name}' does not support bounds. "
                "Bounds will be ignored. Consider using L-BFGS-B or SLSQP.",
                RuntimeWarning,
                stacklevel=4,
            )

    # Check constraints support
    if has_constraints:
        supports_constraints = getattr(optimizer, "supports_constraints", False)
        if not supports_constraints:
            warnings.warn(
                f"Optimizer '{optimizer.name}' does not support constraints. "
                "Constraints will be ignored. Consider using SLSQP or trust-constr.",
                RuntimeWarning,
                stacklevel=4,
            )


def select_optimizer(
    func: Optional[Callable[[NDArray[np.float64]], float]] = None,
    x0: Optional[NDArray[np.float64]] = None,
    bounds: Optional[List[Tuple[float, float]]] = None,
    constraints: Optional[List[dict]] = None,
    gradient_available: bool = False,
    hessian_available: bool = False,
    n_params: Optional[int] = None,
    is_least_squares: bool = False,
    is_noisy: bool = False,
    is_multimodal: bool = False,
) -> "BaseOptimizer":
    """
    Auto-select optimizer based on problem characteristics.

    Decision tree:
    1. Multimodal -> Global optimizer (dual_annealing or differential_evolution)
    2. Least squares -> Levenberg-Marquardt
    3. Constraints present -> SLSQP
    4. Noisy function -> Nelder-Mead
    5. Bounds + large dim (>20) -> L-BFGS-B
    6. Bounds + gradient -> L-BFGS-B
    7. Bounds only -> L-BFGS-B
    8. Gradient available -> BFGS
    9. No gradient, smooth -> Powell
    10. Default -> Nelder-Mead

    Args:
        func: Objective function (optional, for analysis)
        x0: Initial guess (used to determine dimensionality)
        bounds: Variable bounds
        constraints: Optimization constraints
        gradient_available: Whether gradient is available
        hessian_available: Whether Hessian is available
        n_params: Number of parameters (if x0 not provided)
        is_least_squares: Whether this is a least-squares problem
        is_noisy: Whether the function is noisy
        is_multimodal: Whether the function has multiple local minima

    Returns:
        Appropriate BaseOptimizer instance

    Example:
        >>> # Large bounded problem with gradient
        >>> optimizer = select_optimizer(
        ...     x0=np.zeros(100),
        ...     bounds=[(0, 1)] * 100,
        ...     gradient_available=True,
        ... )  # Returns LBFGSBOptimizer
        >>>
        >>> # Constrained problem
        >>> optimizer = select_optimizer(
        ...     x0=np.zeros(5),
        ...     constraints=[{'type': 'eq', 'fun': lambda x: sum(x) - 1}],
        ... )  # Returns SLSQPOptimizer
    """
    from quantpricer.numerics.optimization import get_optimizer
    from quantpricer.numerics.global_optimization import get_global_optimizer

    config = get_numerics_config()

    # Determine dimensionality
    if n_params is None:
        if x0 is not None:
            n_params = len(x0)
        else:
            n_params = 1

    has_bounds = bounds is not None and len(bounds) > 0
    has_constraints = constraints is not None and len(constraints) > 0
    is_large = n_params > 20

    # Decision tree
    if is_multimodal:
        # Use global optimizer
        if has_bounds:
            return get_global_optimizer(
                config.default_global_optimizer,
                maxiter=config.optim_max_iter,
            )
        else:
            # Global optimizers need bounds, use differential evolution with wide bounds
            return get_global_optimizer(
                "dual_annealing",
                maxiter=config.optim_max_iter,
            )

    if is_least_squares:
        optimizer = get_optimizer(
            "levenberg_marquardt",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        _validate_optimizer_features(optimizer, has_bounds, has_constraints)
        return optimizer

    if has_constraints:
        optimizer = get_optimizer(
            "slsqp",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        # SLSQP supports constraints by design, no validation needed
        return optimizer

    if is_noisy:
        optimizer = get_optimizer(
            "nelder_mead",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        _validate_optimizer_features(optimizer, has_bounds, has_constraints)
        return optimizer

    if has_bounds:
        # L-BFGS-B is the best choice for bounded problems
        optimizer = get_optimizer(
            "l_bfgs_b",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        # L-BFGS-B supports bounds by design, only validate constraints
        _validate_optimizer_features(optimizer, False, has_constraints)
        return optimizer

    if gradient_available or hessian_available:
        optimizer = get_optimizer(
            "bfgs",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        _validate_optimizer_features(optimizer, has_bounds, has_constraints)
        return optimizer

    if is_large:
        # For large problems without gradient, Powell is often good
        optimizer = get_optimizer(
            "powell",
            tol=config.optim_tol,
            max_iter=config.optim_max_iter,
        )
        _validate_optimizer_features(optimizer, has_bounds, has_constraints)
        return optimizer

    # Default: Nelder-Mead is robust for small problems
    optimizer = get_optimizer(
        "nelder_mead",
        tol=config.optim_tol,
        max_iter=config.optim_max_iter,
    )

    # Validate optimizer supports required features
    _validate_optimizer_features(optimizer, has_bounds, has_constraints)

    return optimizer


def select_multidim_solver(
    func: Optional[Callable[[NDArray[np.float64]], NDArray[np.float64]]] = None,
    x0: Optional[NDArray[np.float64]] = None,
    jacobian_available: bool = False,
    n_equations: Optional[int] = None,
    is_stiff: bool = False,
) -> "BaseMultiDimSolver":
    """
    Auto-select multi-dimensional solver based on problem characteristics.

    Decision tree:
    1. Jacobian available + small system -> Hybrid Powell (fsolve)
    2. Large system (>100) -> Newton-Krylov
    3. Fixed-point form -> Anderson
    4. Default -> Hybrid Powell

    Args:
        func: System of equations F(x) = 0
        x0: Initial guess
        jacobian_available: Whether Jacobian is available
        n_equations: Number of equations
        is_stiff: Whether the system is stiff

    Returns:
        Appropriate BaseMultiDimSolver instance

    Example:
        >>> # Large system
        >>> solver = select_multidim_solver(n_equations=1000)  # Returns NewtonKrylovSolver
    """
    from quantpricer.numerics.multidim_solvers import get_multidim_solver

    config = get_numerics_config()

    # Determine system size
    if n_equations is None:
        if x0 is not None:
            n_equations = len(x0)
        else:
            n_equations = 1

    is_large = n_equations > 100

    if is_large:
        return get_multidim_solver(
            "newton_krylov",
            tol=config.root_tol,
            max_iter=config.root_max_iter,
        )

    if jacobian_available:
        return get_multidim_solver(
            "hybr",
            tol=config.root_tol,
            max_iter=config.root_max_iter,
        )

    # Default: Hybrid Powell is robust
    return get_multidim_solver(
        "hybr",
        tol=config.root_tol,
        max_iter=config.root_max_iter,
    )


def select_global_optimizer(
    func: Optional[Callable[[NDArray[np.float64]], float]] = None,
    bounds: Optional[List[Tuple[float, float]]] = None,
    n_params: Optional[int] = None,
    is_expensive: bool = False,
    is_smooth: bool = True,
    needs_reproducibility: bool = False,
) -> "BaseGlobalOptimizer":
    """
    Auto-select global optimizer based on problem characteristics.

    Decision tree:
    1. Needs reproducibility + smooth -> SHGO (deterministic)
    2. Expensive function -> DIRECT (sample-efficient)
    3. Smooth function -> SHGO
    4. Default -> Dual Annealing

    Args:
        func: Objective function
        bounds: Variable bounds (required for global optimization)
        n_params: Number of parameters
        is_expensive: Whether function evaluation is expensive
        is_smooth: Whether function is smooth
        needs_reproducibility: Whether results must be reproducible

    Returns:
        Appropriate BaseGlobalOptimizer instance

    Example:
        >>> # Expensive black-box function
        >>> optimizer = select_global_optimizer(
        ...     bounds=[(-5, 5)] * 10,
        ...     is_expensive=True,
        ... )  # Returns DirectOptimizer
    """
    from quantpricer.numerics.global_optimization import get_global_optimizer

    config = get_numerics_config()

    if needs_reproducibility:
        if is_smooth:
            return get_global_optimizer("shgo", n=100, iters=3)
        else:
            return get_global_optimizer("direct", maxiter=config.optim_max_iter)

    if is_expensive:
        # DIRECT is more sample-efficient
        return get_global_optimizer("direct", maxiter=config.optim_max_iter)

    if is_smooth:
        return get_global_optimizer("shgo", n=100, iters=3)

    # Default: Dual Annealing is robust
    return get_global_optimizer("dual_annealing", maxiter=config.optim_max_iter)
