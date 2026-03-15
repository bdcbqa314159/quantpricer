"""
QuantPricer Configuration Module.

Centralized configuration management for numerical methods, logging,
performance settings, and environment-specific behavior.

Usage:
    >>> from quantpricer.core.config import get_config, set_config
    >>> cfg = get_config()
    >>> cfg.monte_carlo_paths
    10000
    >>> set_config(monte_carlo_paths=50000, use_jax=True)
"""

from __future__ import annotations

import json
import os
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, Literal, Union
from enum import Enum

from quantpricer.core.exceptions import ConfigurationError


class Environment(str, Enum):
    """Execution environment."""
    PRODUCTION = "production"
    DEVELOPMENT = "development"
    TESTING = "testing"
    BENCHMARK = "benchmark"


class DifferentiationMethod(str, Enum):
    """Method for computing derivatives/Greeks."""
    FINITE_DIFFERENCE = "finite_difference"
    COMPLEX_STEP = "complex_step"
    AAD = "aad"  # Adjoint Algorithmic Differentiation
    SYMBOLIC = "symbolic"


class IntegrationMethod(str, Enum):
    """Numerical integration method."""
    GAUSS_KRONROD = "gauss_kronrod"
    GAUSS_LEGENDRE = "gauss_legendre"
    SIMPSON = "simpson"
    MONTE_CARLO = "monte_carlo"
    ADAPTIVE = "adaptive"


class SolverMethod(str, Enum):
    """Root finding / optimization method."""
    BRENT = "brent"
    NEWTON = "newton"
    SECANT = "secant"
    BISECTION = "bisection"


class OptimizerMethod(str, Enum):
    """Calibration optimizer."""
    LEVENBERG_MARQUARDT = "levenberg_marquardt"
    NELDER_MEAD = "nelder_mead"
    BFGS = "bfgs"
    DIFFERENTIAL_EVOLUTION = "differential_evolution"


@dataclass
class NumericsConfig:
    """Configuration for numerical methods."""

    # Monte Carlo
    monte_carlo_paths: int = 10_000
    monte_carlo_seed: Optional[int] = None
    antithetic_variates: bool = True
    control_variates: bool = True

    # Trees
    tree_steps: int = 100

    # Finite Difference / PDE
    fd_space_steps: int = 100
    fd_time_steps: int = 100

    # Fourier / FFT
    fft_points: int = 4096

    # Greeks
    differentiation_method: DifferentiationMethod = DifferentiationMethod.FINITE_DIFFERENCE
    bump_size: float = 1e-4

    # Integration
    integration_method: IntegrationMethod = IntegrationMethod.GAUSS_KRONROD
    integration_points: int = 64

    # Solvers
    solver_method: SolverMethod = SolverMethod.BRENT
    optimizer_method: OptimizerMethod = OptimizerMethod.LEVENBERG_MARQUARDT

    # Precision
    tolerance: float = 1e-10
    max_iterations: int = 100

    def __post_init__(self):
        if self.monte_carlo_paths < 1:
            raise ConfigurationError("monte_carlo_paths must be >= 1")
        if self.tree_steps < 1:
            raise ConfigurationError("tree_steps must be >= 1")
        if self.tolerance <= 0:
            raise ConfigurationError("tolerance must be > 0")
        if self.max_iterations < 1:
            raise ConfigurationError("max_iterations must be >= 1")
        if self.bump_size <= 0:
            raise ConfigurationError("bump_size must be > 0")


@dataclass
class PerformanceConfig:
    """Configuration for performance optimization."""

    # Acceleration
    use_jax: bool = False
    use_numba: bool = True
    use_multiprocessing: bool = False
    max_workers: Optional[int] = None  # None = CPU count

    # Caching
    cache_enabled: bool = True
    cache_max_size: int = 1000
    cache_ttl_seconds: int = 3600

    # Batching
    batch_size: int = 100
    parallel_scenarios: bool = True

    def __post_init__(self):
        if self.max_workers is not None and self.max_workers < 1:
            raise ConfigurationError("max_workers must be >= 1")
        if self.cache_max_size < 0:
            raise ConfigurationError("cache_max_size must be >= 0")
        if self.cache_ttl_seconds < 0:
            raise ConfigurationError("cache_ttl_seconds must be >= 0")
        if self.batch_size < 1:
            raise ConfigurationError("batch_size must be >= 1")


@dataclass
class LoggingConfig:
    """Configuration for logging."""

    level: str = "WARNING"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_pricing: bool = False
    log_calibration: bool = False
    log_greeks: bool = False
    log_to_file: bool = False
    log_file_path: Optional[str] = None


@dataclass
class ValidationConfig:
    """
    Configuration for validation bounds.

    Override default rate bounds for specific market conditions
    (e.g., extreme negative rates, distressed markets).
    """

    # Rate bound overrides: {rate_type: (min, max)}
    # None means use default bounds
    rate_bound_overrides: Dict[str, tuple] = field(default_factory=dict)

    # Whether to use strict validation (raise errors) or lenient (clip values)
    strict_mode: bool = True

    # Maximum coupon rate (PIK securities can exceed normal bounds)
    max_coupon_rate: float = 0.50  # 50%

    # Allow extreme negative rates (for CHF, EUR, JPY scenarios)
    min_zero_rate: float = -0.05  # -5%

    # Forward rate bounds (wider for curve shapes)
    max_forward_rate: float = 1.00  # 100%


@dataclass
class QuantPricerConfig:
    """
    Global configuration for QuantPricer.

    Provides centralized control over numerical methods, performance
    settings, logging, and environment-specific behavior.

    Examples:
        >>> from quantpricer.core.config import get_config, set_config
        >>> cfg = get_config()
        >>> cfg.numerics.monte_carlo_paths
        10000

        >>> set_config(monte_carlo_paths=50000)
        >>> get_config().numerics.monte_carlo_paths
        50000

        >>> from quantpricer.core.config import configure_for_production
        >>> configure_for_production()
    """

    # Environment
    environment: Environment = Environment.PRODUCTION

    # Sub-configurations
    numerics: NumericsConfig = field(default_factory=NumericsConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    # Version info
    version: str = "0.9.0"

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuantPricerConfig":
        """Create configuration from dictionary."""
        numerics = NumericsConfig(**data.pop("numerics", {}))
        performance = PerformanceConfig(**data.pop("performance", {}))
        logging_cfg = LoggingConfig(**data.pop("logging", {}))
        validation = ValidationConfig(**data.pop("validation", {}))

        if "environment" in data and isinstance(data["environment"], str):
            data["environment"] = Environment(data["environment"])

        return cls(
            numerics=numerics,
            performance=performance,
            logging=logging_cfg,
            validation=validation,
            **data,
        )


# =============================================================================
# Global Configuration Instance
# =============================================================================

_config: QuantPricerConfig = QuantPricerConfig()


def get_config() -> QuantPricerConfig:
    """
    Get the global QuantPricer configuration.

    Returns:
        Current global configuration instance.

    Examples:
        >>> cfg = get_config()
        >>> cfg.numerics.monte_carlo_paths
        10000
    """
    return _config


def set_config(**kwargs) -> None:
    """
    Update global configuration with keyword arguments.

    Supports both flat and nested updates:
    - Flat: set_config(monte_carlo_paths=50000)
    - Nested: set_config(numerics={'monte_carlo_paths': 50000})

    Args:
        **kwargs: Configuration values to update.

    Examples:
        >>> set_config(monte_carlo_paths=50000)
        >>> set_config(use_jax=True, cache_enabled=False)
        >>> set_config(environment='development')
    """
    global _config

    # Handle flat numerics parameters
    numerics_params = {
        'monte_carlo_paths', 'monte_carlo_seed', 'antithetic_variates',
        'control_variates', 'tree_steps', 'fd_space_steps', 'fd_time_steps',
        'fft_points', 'differentiation_method', 'bump_size',
        'integration_method', 'integration_points', 'solver_method',
        'optimizer_method', 'tolerance', 'max_iterations',
    }

    # Handle flat performance parameters
    performance_params = {
        'use_jax', 'use_numba', 'use_multiprocessing', 'max_workers',
        'cache_enabled', 'cache_max_size', 'cache_ttl_seconds',
        'batch_size', 'parallel_scenarios',
    }

    # Handle flat logging parameters
    logging_params = {
        'level', 'format', 'log_pricing', 'log_calibration', 'log_greeks',
        'log_to_file', 'log_file_path',
    }

    for key, value in kwargs.items():
        if key in numerics_params:
            setattr(_config.numerics, key, value)
        elif key in performance_params:
            setattr(_config.performance, key, value)
        elif key in logging_params:
            setattr(_config.logging, key, value)
        elif key == 'environment':
            _config.environment = Environment(value) if isinstance(value, str) else value
        elif key == 'numerics' and isinstance(value, dict):
            for k, v in value.items():
                setattr(_config.numerics, k, v)
        elif key == 'performance' and isinstance(value, dict):
            for k, v in value.items():
                setattr(_config.performance, k, v)
        elif key == 'logging' and isinstance(value, dict):
            for k, v in value.items():
                setattr(_config.logging, k, v)
        else:
            setattr(_config, key, value)


def reset_config() -> None:
    """Reset configuration to defaults."""
    global _config
    _config = QuantPricerConfig()


def configure_from_env() -> None:
    """
    Load configuration from environment variables.

    Environment variables (prefixed with ``QP_``):

    - ``QP_ENVIRONMENT``: production, development, testing
    - ``QP_MC_PATHS``: Monte Carlo paths
    - ``QP_USE_JAX``: true/false
    - ``QP_USE_NUMBA``: true/false
    - ``QP_CACHE_ENABLED``: true/false
    - ``QP_LOG_LEVEL``: DEBUG, INFO, WARNING, ERROR
    """
    env_mapping = {
        'QP_ENVIRONMENT': ('environment', str),
        'QP_MC_PATHS': ('monte_carlo_paths', int),
        'QP_TREE_STEPS': ('tree_steps', int),
        'QP_USE_JAX': ('use_jax', lambda x: x.lower() == 'true'),
        'QP_USE_NUMBA': ('use_numba', lambda x: x.lower() == 'true'),
        'QP_CACHE_ENABLED': ('cache_enabled', lambda x: x.lower() == 'true'),
        'QP_LOG_LEVEL': ('level', str),
        'QP_TOLERANCE': ('tolerance', float),
    }

    for env_var, (config_key, converter) in env_mapping.items():
        value = os.environ.get(env_var)
        if value is not None:
            set_config(**{config_key: converter(value)})


def load_config(path: Union[str, Path]) -> QuantPricerConfig:
    """
    Load configuration from a JSON or YAML file.

    The file format is auto-detected from the extension:
    - ``.json``: JSON format
    - ``.yaml``, ``.yml``: YAML format (requires PyYAML)

    Args:
        path: Path to the configuration file.

    Returns:
        Loaded QuantPricerConfig instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
        ImportError: If YAML is requested but PyYAML is not installed.

    Examples:
        >>> cfg = load_config("config.json")
        >>> cfg = load_config("/etc/quantpricer/prod.yaml")
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML config files. Install with: pip install pyyaml"
            )
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(
            f"Unsupported config file format: {suffix}. Use .json, .yaml, or .yml"
        )

    return QuantPricerConfig.from_dict(data)


def load_config_into_global(path: Union[str, Path]) -> None:
    """
    Load configuration from a file and set it as the global config.

    This is a convenience function combining load_config() and setting
    the global configuration.

    Args:
        path: Path to the configuration file.

    Examples:
        >>> load_config_into_global("config.yaml")
        >>> get_config().numerics.monte_carlo_paths
        50000
    """
    global _config
    _config = load_config(path)


def save_config(
    config: QuantPricerConfig | None = None,
    path: Union[str, Path] | None = None,
    format: str = "json",
) -> str:
    """
    Save configuration to a JSON or YAML string, or to a file.

    Args:
        config: Configuration to save (defaults to global config).
        path: Optional file path to save to. If None, returns string.
        format: Output format: 'json' or 'yaml'.

    Returns:
        Configuration as a string (if path is None).

    Raises:
        ValueError: If format is not supported.
        ImportError: If YAML is requested but PyYAML is not installed.

    Examples:
        >>> # Save global config to string
        >>> json_str = save_config()

        >>> # Save to file
        >>> save_config(path="config.json")

        >>> # Save specific config as YAML
        >>> yaml_str = save_config(config=my_config, format="yaml")
    """
    if config is None:
        config = _config

    data = config.to_dict()

    # Convert enum values to strings for serialization
    if "environment" in data and isinstance(data["environment"], Environment):
        data["environment"] = data["environment"].value

    # Handle nested enums in numerics
    numerics = data.get("numerics", {})
    for key in ["differentiation_method", "integration_method", "solver_method", "optimizer_method"]:
        if key in numerics and isinstance(numerics[key], Enum):
            numerics[key] = numerics[key].value

    format = format.lower()
    if format == "json":
        output = json.dumps(data, indent=2, default=str)
    elif format in ("yaml", "yml"):
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML output. Install with: pip install pyyaml"
            )
        output = yaml.dump(data, default_flow_style=False, sort_keys=False)
    else:
        raise ValueError(f"Unsupported format: {format}. Use 'json' or 'yaml'.")

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(output)

    return output


# =============================================================================
# Preset Configurations
# =============================================================================

def configure_for_production() -> None:
    """
    Configure for production use.

    - High precision numerics
    - Caching enabled
    - Minimal logging
    """
    set_config(
        environment='production',
        monte_carlo_paths=50_000,
        tree_steps=200,
        tolerance=1e-12,
        cache_enabled=True,
        level='WARNING',
        log_pricing=False,
    )


def configure_for_development() -> None:
    """
    Configure for development/debugging.

    - Lower precision for speed
    - Verbose logging
    - Caching disabled for debugging
    """
    set_config(
        environment='development',
        monte_carlo_paths=1_000,
        tree_steps=50,
        tolerance=1e-8,
        cache_enabled=False,
        level='DEBUG',
        log_pricing=True,
    )


def configure_for_testing() -> None:
    """
    Configure for unit testing.

    - Fixed seeds for reproducibility
    - Minimal paths for speed
    - Caching disabled
    """
    set_config(
        environment='testing',
        monte_carlo_paths=1_000,
        monte_carlo_seed=42,
        tree_steps=20,
        tolerance=1e-6,
        cache_enabled=False,
        level='ERROR',
    )


def configure_for_benchmark() -> None:
    """
    Configure for performance benchmarking.

    - High precision
    - All optimizations enabled
    - No logging overhead
    """
    set_config(
        environment='benchmark',
        monte_carlo_paths=100_000,
        tree_steps=500,
        use_jax=True,
        use_numba=True,
        use_multiprocessing=True,
        cache_enabled=True,
        level='ERROR',
        log_pricing=False,
    )


def configure_high_precision() -> None:
    """Configure for maximum numerical precision."""
    set_config(
        monte_carlo_paths=100_000,
        tree_steps=500,
        fd_space_steps=500,
        fd_time_steps=500,
        fft_points=8192,
        tolerance=1e-14,
        max_iterations=500,
    )


def configure_fast() -> None:
    """Configure for maximum speed (lower precision)."""
    set_config(
        monte_carlo_paths=1_000,
        tree_steps=50,
        fd_space_steps=50,
        fd_time_steps=50,
        tolerance=1e-6,
        max_iterations=50,
    )


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Main configuration
    "QuantPricerConfig",
    "NumericsConfig",
    "PerformanceConfig",
    "LoggingConfig",
    "ValidationConfig",
    # Enums
    "Environment",
    "DifferentiationMethod",
    "IntegrationMethod",
    "SolverMethod",
    "OptimizerMethod",
    # Functions
    "get_config",
    "set_config",
    "reset_config",
    "configure_from_env",
    # File loading/saving
    "load_config",
    "load_config_into_global",
    "save_config",
    # Presets
    "configure_for_production",
    "configure_for_development",
    "configure_for_testing",
    "configure_for_benchmark",
    "configure_high_precision",
    "configure_fast",
]
