"""Tests for quantpricer.core.config module."""

import json
import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

from quantpricer.core.config import (
    # Main configuration
    QuantPricerConfig,
    NumericsConfig,
    PerformanceConfig,
    LoggingConfig,
    # Enums
    Environment,
    DifferentiationMethod,
    IntegrationMethod,
    SolverMethod,
    OptimizerMethod,
    # Functions
    get_config,
    set_config,
    reset_config,
    configure_from_env,
    # File loading/saving
    load_config,
    load_config_into_global,
    save_config,
    # Presets
    configure_for_production,
    configure_for_development,
    configure_for_testing,
    configure_for_benchmark,
    configure_high_precision,
    configure_fast,
)


class TestEnvironmentEnum:
    """Tests for Environment enum."""

    def test_values(self):
        """Test enum values exist."""
        assert Environment.PRODUCTION.value == "production"
        assert Environment.DEVELOPMENT.value == "development"
        assert Environment.TESTING.value == "testing"
        assert Environment.BENCHMARK.value == "benchmark"

    def test_from_string(self):
        """Test creating enum from string."""
        assert Environment("production") == Environment.PRODUCTION
        assert Environment("development") == Environment.DEVELOPMENT


class TestDifferentiationMethodEnum:
    """Tests for DifferentiationMethod enum."""

    def test_values(self):
        """Test enum values."""
        assert DifferentiationMethod.FINITE_DIFFERENCE.value == "finite_difference"
        assert DifferentiationMethod.COMPLEX_STEP.value == "complex_step"
        assert DifferentiationMethod.AAD.value == "aad"
        assert DifferentiationMethod.SYMBOLIC.value == "symbolic"


class TestIntegrationMethodEnum:
    """Tests for IntegrationMethod enum."""

    def test_values(self):
        """Test enum values."""
        assert IntegrationMethod.GAUSS_KRONROD.value == "gauss_kronrod"
        assert IntegrationMethod.MONTE_CARLO.value == "monte_carlo"
        assert IntegrationMethod.ADAPTIVE.value == "adaptive"


class TestSolverMethodEnum:
    """Tests for SolverMethod enum."""

    def test_values(self):
        """Test enum values."""
        assert SolverMethod.BRENT.value == "brent"
        assert SolverMethod.NEWTON.value == "newton"
        assert SolverMethod.BISECTION.value == "bisection"


class TestOptimizerMethodEnum:
    """Tests for OptimizerMethod enum."""

    def test_values(self):
        """Test enum values."""
        assert OptimizerMethod.LEVENBERG_MARQUARDT.value == "levenberg_marquardt"
        assert OptimizerMethod.BFGS.value == "bfgs"
        assert OptimizerMethod.DIFFERENTIAL_EVOLUTION.value == "differential_evolution"


class TestNumericsConfig:
    """Tests for NumericsConfig dataclass."""

    def test_defaults(self):
        """Test default values."""
        cfg = NumericsConfig()
        assert cfg.monte_carlo_paths == 10_000
        assert cfg.monte_carlo_seed is None
        assert cfg.antithetic_variates is True
        assert cfg.control_variates is True
        assert cfg.tree_steps == 100
        assert cfg.tolerance == 1e-10

    def test_custom_values(self):
        """Test custom values."""
        cfg = NumericsConfig(
            monte_carlo_paths=50_000,
            monte_carlo_seed=42,
            tree_steps=200,
        )
        assert cfg.monte_carlo_paths == 50_000
        assert cfg.monte_carlo_seed == 42
        assert cfg.tree_steps == 200

    def test_differentiation_method_default(self):
        """Test default differentiation method."""
        cfg = NumericsConfig()
        assert cfg.differentiation_method == DifferentiationMethod.FINITE_DIFFERENCE

    def test_integration_method_default(self):
        """Test default integration method."""
        cfg = NumericsConfig()
        assert cfg.integration_method == IntegrationMethod.GAUSS_KRONROD


class TestPerformanceConfig:
    """Tests for PerformanceConfig dataclass."""

    def test_defaults(self):
        """Test default values."""
        cfg = PerformanceConfig()
        assert cfg.use_jax is False
        assert cfg.use_numba is True
        assert cfg.use_multiprocessing is False
        assert cfg.max_workers is None
        assert cfg.cache_enabled is True
        assert cfg.cache_max_size == 1000
        assert cfg.cache_ttl_seconds == 3600
        assert cfg.batch_size == 100

    def test_custom_values(self):
        """Test custom values."""
        cfg = PerformanceConfig(
            use_jax=True,
            max_workers=4,
            cache_max_size=5000,
        )
        assert cfg.use_jax is True
        assert cfg.max_workers == 4
        assert cfg.cache_max_size == 5000


class TestLoggingConfig:
    """Tests for LoggingConfig dataclass."""

    def test_defaults(self):
        """Test default values."""
        cfg = LoggingConfig()
        assert cfg.level == "WARNING"
        assert cfg.log_pricing is False
        assert cfg.log_calibration is False
        assert cfg.log_to_file is False
        assert cfg.log_file_path is None

    def test_custom_values(self):
        """Test custom values."""
        cfg = LoggingConfig(
            level="DEBUG",
            log_pricing=True,
            log_to_file=True,
            log_file_path="/tmp/test.log",
        )
        assert cfg.level == "DEBUG"
        assert cfg.log_pricing is True
        assert cfg.log_file_path == "/tmp/test.log"


class TestQuantPricerConfig:
    """Tests for QuantPricerConfig dataclass."""

    def test_defaults(self):
        """Test default values."""
        cfg = QuantPricerConfig()
        assert cfg.environment == Environment.PRODUCTION
        assert isinstance(cfg.numerics, NumericsConfig)
        assert isinstance(cfg.performance, PerformanceConfig)
        assert isinstance(cfg.logging, LoggingConfig)

    def test_to_dict(self):
        """Test conversion to dictionary."""
        cfg = QuantPricerConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "environment" in d
        assert "numerics" in d
        assert "performance" in d
        assert "logging" in d
        assert d["numerics"]["monte_carlo_paths"] == 10_000

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "environment": "development",
            "numerics": {"monte_carlo_paths": 5000},
            "performance": {"use_jax": True},
            "logging": {"level": "DEBUG"},
        }
        cfg = QuantPricerConfig.from_dict(data)
        assert cfg.environment == Environment.DEVELOPMENT
        assert cfg.numerics.monte_carlo_paths == 5000
        assert cfg.performance.use_jax is True
        assert cfg.logging.level == "DEBUG"

    def test_roundtrip(self):
        """Test to_dict/from_dict roundtrip."""
        cfg1 = QuantPricerConfig()
        cfg1.numerics.monte_carlo_paths = 25000
        cfg1.performance.use_jax = True

        d = cfg1.to_dict()
        cfg2 = QuantPricerConfig.from_dict(d)

        assert cfg2.numerics.monte_carlo_paths == 25000
        assert cfg2.performance.use_jax is True


class TestGetConfig:
    """Tests for get_config function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_returns_config(self):
        """Test that get_config returns a QuantPricerConfig."""
        cfg = get_config()
        assert isinstance(cfg, QuantPricerConfig)

    def test_returns_same_instance(self):
        """Test that get_config returns the same instance."""
        cfg1 = get_config()
        cfg2 = get_config()
        assert cfg1 is cfg2


class TestSetConfig:
    """Tests for set_config function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_set_numerics_flat(self):
        """Test setting numerics parameters with flat kwargs."""
        set_config(monte_carlo_paths=50000)
        cfg = get_config()
        assert cfg.numerics.monte_carlo_paths == 50000

    def test_set_performance_flat(self):
        """Test setting performance parameters with flat kwargs."""
        set_config(use_jax=True, cache_enabled=False)
        cfg = get_config()
        assert cfg.performance.use_jax is True
        assert cfg.performance.cache_enabled is False

    def test_set_logging_flat(self):
        """Test setting logging parameters with flat kwargs."""
        set_config(level="DEBUG", log_pricing=True)
        cfg = get_config()
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.log_pricing is True

    def test_set_environment_string(self):
        """Test setting environment with string."""
        set_config(environment="development")
        cfg = get_config()
        assert cfg.environment == Environment.DEVELOPMENT

    def test_set_environment_enum(self):
        """Test setting environment with enum."""
        set_config(environment=Environment.TESTING)
        cfg = get_config()
        assert cfg.environment == Environment.TESTING

    def test_set_nested_dict(self):
        """Test setting with nested dictionary."""
        set_config(numerics={"monte_carlo_paths": 75000, "tree_steps": 150})
        cfg = get_config()
        assert cfg.numerics.monte_carlo_paths == 75000
        assert cfg.numerics.tree_steps == 150

    def test_set_multiple_params(self):
        """Test setting multiple parameters at once."""
        set_config(
            monte_carlo_paths=30000,
            use_jax=True,
            level="INFO",
        )
        cfg = get_config()
        assert cfg.numerics.monte_carlo_paths == 30000
        assert cfg.performance.use_jax is True
        assert cfg.logging.level == "INFO"


class TestResetConfig:
    """Tests for reset_config function."""

    def test_reset_to_defaults(self):
        """Test that reset_config restores defaults."""
        set_config(monte_carlo_paths=99999, use_jax=True)
        cfg = get_config()
        assert cfg.numerics.monte_carlo_paths == 99999

        reset_config()
        cfg = get_config()
        assert cfg.numerics.monte_carlo_paths == 10_000
        assert cfg.performance.use_jax is False


class TestConfigureFromEnv:
    """Tests for configure_from_env function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_mc_paths_from_env(self):
        """Test loading MC paths from environment."""
        with patch.dict(os.environ, {"QP_MC_PATHS": "25000"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.numerics.monte_carlo_paths == 25000

    def test_use_jax_from_env(self):
        """Test loading use_jax from environment."""
        with patch.dict(os.environ, {"QP_USE_JAX": "true"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.performance.use_jax is True

    def test_use_jax_false_from_env(self):
        """Test loading use_jax=false from environment."""
        with patch.dict(os.environ, {"QP_USE_JAX": "false"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.performance.use_jax is False

    def test_cache_enabled_from_env(self):
        """Test loading cache_enabled from environment."""
        with patch.dict(os.environ, {"QP_CACHE_ENABLED": "false"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.performance.cache_enabled is False

    def test_log_level_from_env(self):
        """Test loading log level from environment."""
        with patch.dict(os.environ, {"QP_LOG_LEVEL": "DEBUG"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.logging.level == "DEBUG"

    def test_environment_from_env(self):
        """Test loading environment from environment variable."""
        with patch.dict(os.environ, {"QP_ENVIRONMENT": "testing"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.environment == Environment.TESTING

    def test_multiple_env_vars(self):
        """Test loading multiple environment variables."""
        env_vars = {
            "QP_MC_PATHS": "5000",
            "QP_USE_NUMBA": "false",
            "QP_LOG_LEVEL": "ERROR",
        }
        with patch.dict(os.environ, env_vars):
            configure_from_env()
            cfg = get_config()
            assert cfg.numerics.monte_carlo_paths == 5000
            assert cfg.performance.use_numba is False
            assert cfg.logging.level == "ERROR"


class TestConfigureForProduction:
    """Tests for configure_for_production preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_production_settings(self):
        """Test production preset values."""
        configure_for_production()
        cfg = get_config()

        assert cfg.environment == Environment.PRODUCTION
        assert cfg.numerics.monte_carlo_paths == 50_000
        assert cfg.numerics.tree_steps == 200
        assert cfg.numerics.tolerance == 1e-12
        assert cfg.performance.cache_enabled is True
        assert cfg.logging.level == "WARNING"
        assert cfg.logging.log_pricing is False


class TestConfigureForDevelopment:
    """Tests for configure_for_development preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_development_settings(self):
        """Test development preset values."""
        configure_for_development()
        cfg = get_config()

        assert cfg.environment == Environment.DEVELOPMENT
        assert cfg.numerics.monte_carlo_paths == 1_000
        assert cfg.numerics.tree_steps == 50
        assert cfg.performance.cache_enabled is False
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.log_pricing is True


class TestConfigureForTesting:
    """Tests for configure_for_testing preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_testing_settings(self):
        """Test testing preset values."""
        configure_for_testing()
        cfg = get_config()

        assert cfg.environment == Environment.TESTING
        assert cfg.numerics.monte_carlo_paths == 1_000
        assert cfg.numerics.monte_carlo_seed == 42
        assert cfg.numerics.tree_steps == 20
        assert cfg.performance.cache_enabled is False
        assert cfg.logging.level == "ERROR"


class TestConfigureForBenchmark:
    """Tests for configure_for_benchmark preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_benchmark_settings(self):
        """Test benchmark preset values."""
        configure_for_benchmark()
        cfg = get_config()

        assert cfg.environment == Environment.BENCHMARK
        assert cfg.numerics.monte_carlo_paths == 100_000
        assert cfg.numerics.tree_steps == 500
        assert cfg.performance.use_jax is True
        assert cfg.performance.use_numba is True
        assert cfg.performance.use_multiprocessing is True
        assert cfg.performance.cache_enabled is True


class TestConfigureHighPrecision:
    """Tests for configure_high_precision preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_high_precision_settings(self):
        """Test high precision preset values."""
        configure_high_precision()
        cfg = get_config()

        assert cfg.numerics.monte_carlo_paths == 100_000
        assert cfg.numerics.tree_steps == 500
        assert cfg.numerics.fd_space_steps == 500
        assert cfg.numerics.fft_points == 8192
        assert cfg.numerics.tolerance == 1e-14
        assert cfg.numerics.max_iterations == 500


class TestConfigureFast:
    """Tests for configure_fast preset."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_fast_settings(self):
        """Test fast preset values."""
        configure_fast()
        cfg = get_config()

        assert cfg.numerics.monte_carlo_paths == 1_000
        assert cfg.numerics.tree_steps == 50
        assert cfg.numerics.fd_space_steps == 50
        assert cfg.numerics.tolerance == 1e-6
        assert cfg.numerics.max_iterations == 50


class TestLoadConfig:
    """Tests for load_config function."""

    def test_load_json_config(self):
        """Test loading configuration from JSON file."""
        config_data = {
            "environment": "testing",
            "numerics": {"monte_carlo_paths": 5000, "tree_steps": 25},
            "performance": {"use_jax": True, "cache_enabled": False},
            "logging": {"level": "DEBUG"},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(config_data, f)
            temp_path = f.name

        try:
            cfg = load_config(temp_path)
            assert cfg.environment == Environment.TESTING
            assert cfg.numerics.monte_carlo_paths == 5000
            assert cfg.numerics.tree_steps == 25
            assert cfg.performance.use_jax is True
            assert cfg.performance.cache_enabled is False
            assert cfg.logging.level == "DEBUG"
        finally:
            os.unlink(temp_path)

    def test_load_config_file_not_found(self):
        """Test that load_config raises FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.json")

    def test_load_config_unsupported_format(self):
        """Test that load_config raises ValueError for unsupported format."""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".xml", delete=False
        ) as f:
            f.write("<config></config>")
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Unsupported config file format"):
                load_config(temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_config_with_path_object(self):
        """Test loading configuration using Path object."""
        config_data = {"numerics": {"monte_carlo_paths": 7500}}

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(config_data, f)
            temp_path = Path(f.name)

        try:
            cfg = load_config(temp_path)
            assert cfg.numerics.monte_carlo_paths == 7500
        finally:
            os.unlink(temp_path)


class TestLoadConfigIntoGlobal:
    """Tests for load_config_into_global function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_load_into_global(self):
        """Test loading config file directly into global config."""
        config_data = {
            "numerics": {"monte_carlo_paths": 12345},
            "performance": {"use_numba": False},
        }

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(config_data, f)
            temp_path = f.name

        try:
            load_config_into_global(temp_path)
            cfg = get_config()
            assert cfg.numerics.monte_carlo_paths == 12345
            assert cfg.performance.use_numba is False
        finally:
            os.unlink(temp_path)
            reset_config()


class TestSaveConfig:
    """Tests for save_config function."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_save_config_to_json_string(self):
        """Test saving configuration to JSON string."""
        set_config(monte_carlo_paths=25000, use_jax=True)
        json_str = save_config(format="json")

        data = json.loads(json_str)
        assert data["numerics"]["monte_carlo_paths"] == 25000
        assert data["performance"]["use_jax"] is True

    def test_save_config_to_file(self):
        """Test saving configuration to JSON file."""
        set_config(monte_carlo_paths=30000)

        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = Path(tmpdir) / "config.json"
            save_config(path=file_path)

            assert file_path.exists()
            with open(file_path) as f:
                data = json.load(f)
            assert data["numerics"]["monte_carlo_paths"] == 30000

    def test_save_specific_config(self):
        """Test saving a specific config object (not global)."""
        custom_config = QuantPricerConfig(
            numerics=NumericsConfig(monte_carlo_paths=99999)
        )

        json_str = save_config(config=custom_config, format="json")
        data = json.loads(json_str)
        assert data["numerics"]["monte_carlo_paths"] == 99999

    def test_save_config_unsupported_format(self):
        """Test that save_config raises ValueError for unsupported format."""
        with pytest.raises(ValueError, match="Unsupported format"):
            save_config(format="xml")

    def test_save_and_load_roundtrip(self):
        """Test that save and load produce equivalent configs."""
        set_config(
            monte_carlo_paths=42000,
            tree_steps=150,
            use_jax=True,
            cache_enabled=False,
            level="INFO",
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            temp_path = f.name

        try:
            save_config(path=temp_path)
            loaded_cfg = load_config(temp_path)

            assert loaded_cfg.numerics.monte_carlo_paths == 42000
            assert loaded_cfg.numerics.tree_steps == 150
            assert loaded_cfg.performance.use_jax is True
            assert loaded_cfg.performance.cache_enabled is False
            assert loaded_cfg.logging.level == "INFO"
        finally:
            os.unlink(temp_path)

    def test_save_creates_parent_directories(self):
        """Test that save_config creates parent directories if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = Path(tmpdir) / "subdir" / "deep" / "config.json"
            save_config(path=nested_path)

            assert nested_path.exists()


class TestSetConfigNestedDicts:
    """Tests for set_config with nested dictionaries."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_set_performance_nested_dict(self):
        """Test setting performance config with nested dict."""
        set_config(performance={"use_jax": True, "cache_max_size": 5000})
        cfg = get_config()
        assert cfg.performance.use_jax is True
        assert cfg.performance.cache_max_size == 5000

    def test_set_logging_nested_dict(self):
        """Test setting logging config with nested dict."""
        set_config(logging={"level": "DEBUG", "log_pricing": True})
        cfg = get_config()
        assert cfg.logging.level == "DEBUG"
        assert cfg.logging.log_pricing is True

    def test_set_unknown_attribute(self):
        """Test setting unknown attribute falls through to setattr."""
        set_config(custom_attribute="custom_value")
        cfg = get_config()
        assert getattr(cfg, "custom_attribute", None) == "custom_value"


class TestYamlConfig:
    """Tests for YAML configuration loading and saving."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_load_yaml_config(self):
        """Test loading configuration from YAML file."""
        pytest.importorskip("yaml")

        yaml_content = """
environment: testing
numerics:
  monte_carlo_paths: 8000
  tree_steps: 75
performance:
  use_jax: true
  cache_enabled: false
logging:
  level: INFO
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            cfg = load_config(temp_path)
            assert cfg.environment == Environment.TESTING
            assert cfg.numerics.monte_carlo_paths == 8000
            assert cfg.numerics.tree_steps == 75
            assert cfg.performance.use_jax is True
            assert cfg.performance.cache_enabled is False
            assert cfg.logging.level == "INFO"
        finally:
            os.unlink(temp_path)

    def test_load_yml_extension(self):
        """Test loading from .yml extension."""
        pytest.importorskip("yaml")

        yaml_content = """
numerics:
  monte_carlo_paths: 9000
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yml", delete=False
        ) as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            cfg = load_config(temp_path)
            assert cfg.numerics.monte_carlo_paths == 9000
        finally:
            os.unlink(temp_path)

    def test_save_yaml_config(self):
        """Test saving configuration to YAML format."""
        pytest.importorskip("yaml")
        import yaml

        set_config(monte_carlo_paths=15000, use_jax=True)
        yaml_str = save_config(format="yaml")

        data = yaml.safe_load(yaml_str)
        assert data["numerics"]["monte_carlo_paths"] == 15000
        assert data["performance"]["use_jax"] is True

    def test_save_yml_format(self):
        """Test saving with 'yml' format string."""
        pytest.importorskip("yaml")
        import yaml

        set_config(monte_carlo_paths=16000)
        yaml_str = save_config(format="yml")

        data = yaml.safe_load(yaml_str)
        assert data["numerics"]["monte_carlo_paths"] == 16000

    def test_save_config_enum_serialization(self):
        """Test that enums are properly serialized when saving."""
        set_config(environment=Environment.PRODUCTION)
        cfg = get_config()
        cfg.numerics.differentiation_method = DifferentiationMethod.AAD

        json_str = save_config(config=cfg, format="json")
        data = json.loads(json_str)

        # Environment should be string
        assert data["environment"] == "production"
        # Differentiation method should be string
        assert data["numerics"]["differentiation_method"] == "aad"


class TestConfigureFromEnvAdditional:
    """Additional tests for configure_from_env."""

    def setup_method(self):
        """Reset config before each test."""
        reset_config()

    def test_tree_steps_from_env(self):
        """Test loading tree steps from environment."""
        with patch.dict(os.environ, {"QP_TREE_STEPS": "150"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.numerics.tree_steps == 150

    def test_tolerance_from_env(self):
        """Test loading tolerance from environment."""
        with patch.dict(os.environ, {"QP_TOLERANCE": "1e-12"}):
            configure_from_env()
            cfg = get_config()
            assert cfg.numerics.tolerance == 1e-12


class TestConfigYAMLImportError:
    """Tests for YAML import error paths (lines 375-377, 460-461)."""

    def setup_method(self):
        reset_config()

    def test_load_yaml_without_pyyaml_raises(self):
        """Test loading YAML config raises ImportError if PyYAML not installed (lines 375-377)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("numerics:\n  tolerance: 1e-12\n")
            path = f.name

        try:
            with patch.dict('sys.modules', {'yaml': None}):
                with pytest.raises(ImportError, match="PyYAML"):
                    load_config(path)
        finally:
            os.unlink(path)

    def test_save_yaml_without_pyyaml_raises(self):
        """Test saving YAML config raises ImportError if PyYAML not installed (lines 460-461)."""
        with patch.dict('sys.modules', {'yaml': None}):
            with pytest.raises(ImportError, match="PyYAML"):
                save_config(format="yaml")


class TestNumericsConfigValidation:
    """Tests for NumericsConfig __post_init__ validation."""

    def test_valid_defaults_pass(self):
        """Test that default values pass validation."""
        cfg = NumericsConfig()
        assert cfg.monte_carlo_paths == 10_000

    def test_monte_carlo_paths_zero_raises(self):
        """Test monte_carlo_paths=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="monte_carlo_paths"):
            NumericsConfig(monte_carlo_paths=0)

    def test_monte_carlo_paths_negative_raises(self):
        """Test monte_carlo_paths=-1 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="monte_carlo_paths"):
            NumericsConfig(monte_carlo_paths=-1)

    def test_tree_steps_zero_raises(self):
        """Test tree_steps=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="tree_steps"):
            NumericsConfig(tree_steps=0)

    def test_tolerance_zero_raises(self):
        """Test tolerance=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="tolerance"):
            NumericsConfig(tolerance=0)

    def test_tolerance_negative_raises(self):
        """Test tolerance=-1e-10 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="tolerance"):
            NumericsConfig(tolerance=-1e-10)

    def test_max_iterations_zero_raises(self):
        """Test max_iterations=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="max_iterations"):
            NumericsConfig(max_iterations=0)

    def test_bump_size_zero_raises(self):
        """Test bump_size=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="bump_size"):
            NumericsConfig(bump_size=0)


class TestPerformanceConfigValidation:
    """Tests for PerformanceConfig __post_init__ validation."""

    def test_valid_defaults_pass(self):
        """Test that default values pass validation."""
        cfg = PerformanceConfig()
        assert cfg.max_workers is None

    def test_max_workers_none_valid(self):
        """Test max_workers=None is valid (auto-detect)."""
        cfg = PerformanceConfig(max_workers=None)
        assert cfg.max_workers is None

    def test_max_workers_zero_raises(self):
        """Test max_workers=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="max_workers"):
            PerformanceConfig(max_workers=0)

    def test_max_workers_negative_raises(self):
        """Test max_workers=-1 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="max_workers"):
            PerformanceConfig(max_workers=-1)

    def test_cache_max_size_negative_raises(self):
        """Test cache_max_size=-1 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="cache_max_size"):
            PerformanceConfig(cache_max_size=-1)

    def test_cache_ttl_seconds_negative_raises(self):
        """Test cache_ttl_seconds=-1 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="cache_ttl_seconds"):
            PerformanceConfig(cache_ttl_seconds=-1)

    def test_batch_size_zero_raises(self):
        """Test batch_size=0 raises ConfigurationError."""
        from quantpricer.core.exceptions import ConfigurationError
        with pytest.raises(ConfigurationError, match="batch_size"):
            PerformanceConfig(batch_size=0)

    def test_cache_max_size_zero_valid(self):
        """Test cache_max_size=0 is valid (disabled)."""
        cfg = PerformanceConfig(cache_max_size=0)
        assert cfg.cache_max_size == 0

    def test_cache_ttl_seconds_zero_valid(self):
        """Test cache_ttl_seconds=0 is valid (no TTL)."""
        cfg = PerformanceConfig(cache_ttl_seconds=0)
        assert cfg.cache_ttl_seconds == 0


class TestSaveConfigEnumBranches:
    """Tests for save_config enum conversion branches (445->449, 451->450)."""

    def test_save_config_no_environment_key(self):
        """Test save_config when data has no 'environment' key (445->449)."""
        # Create a mock config whose to_dict returns data without 'environment'
        class MinimalConfig:
            def to_dict(self):
                return {"numerics": {}, "performance": {}}

        result = save_config(config=MinimalConfig(), format="json")
        assert isinstance(result, str)

    def test_save_config_numerics_without_enum_keys(self):
        """Test save_config when numerics keys are absent (451->450)."""
        # Create a config whose to_dict returns numerics without enum fields
        class MinimalConfig:
            def to_dict(self):
                return {
                    "environment": "production",  # already a string, not Enum
                    "numerics": {"tolerance": 1e-10},  # no enum keys
                }

        result = save_config(config=MinimalConfig(), format="json")
        data = json.loads(result)
        assert data["environment"] == "production"
        assert data["numerics"]["tolerance"] == 1e-10
