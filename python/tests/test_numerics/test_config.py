"""
Tests for numerics configuration modules.

Tests NumericsConfig, MonteCarloConfig, and pricing configuration.
"""

import os
import tempfile
import numpy as np
import pytest
import warnings

from quantpricer.numerics.config import (
    NumericsConfig,
    get_numerics_config,
    set_numerics_config,
    reset_numerics_config,
    numerics_config,
    load_config_from_env,
    load_config_from_file,
    save_config_to_file,
    select_root_finder,
    select_optimizer,
    select_multidim_solver,
    select_global_optimizer,
    _validate_optimizer_features,
)
from quantpricer.numerics.monte_carlo.config import (
    MonteCarloConfig,
    VarianceReductionType,
    LSMBasisType,
    QuasiSequenceType,
)
from quantpricer.numerics.pricing_config import (
    NumericsConfig as PricingNumericsConfig,
    NUMERICS_DEFAULT,
    NUMERICS_HIGH_PRECISION,
    NUMERICS_FAST,
    NUMERICS_AAD,
    NUMERICS_CALIBRATION,
)


# =============================================================================
# Tests for config.py - NumericsConfig
# =============================================================================


class TestNumericsConfig:
    """Tests for NumericsConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = NumericsConfig()

        assert config.default_root_finder == "brent"
        assert config.default_optimizer == "bfgs"
        assert config.root_tol == 1e-10
        assert config.optim_tol == 1e-8
        assert config.root_max_iter == 100
        assert config.optim_max_iter == 1000
        assert config.auto_select_solver is False
        assert config.warn_on_non_convergence is True

    def test_custom_values(self):
        """Test custom configuration values."""
        config = NumericsConfig(
            default_root_finder="newton",
            optim_tol=1e-12,
            raise_on_failure=True,
        )

        assert config.default_root_finder == "newton"
        assert config.optim_tol == 1e-12
        assert config.raise_on_failure is True

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = NumericsConfig(optim_tol=1e-12)
        d = config.to_dict()

        assert isinstance(d, dict)
        assert d["optim_tol"] == 1e-12
        assert "default_root_finder" in d

    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {"optim_tol": 1e-12, "root_max_iter": 200, "extra_field": "ignored"}
        config = NumericsConfig.from_dict(d)

        assert config.optim_tol == 1e-12
        assert config.root_max_iter == 200
        assert not hasattr(config, "extra_field")

    def test_copy(self):
        """Test config copy."""
        config1 = NumericsConfig(optim_tol=1e-12)
        config2 = config1.copy()

        assert config2.optim_tol == 1e-12
        # Modify copy - original unchanged
        config2.optim_tol = 1e-8
        assert config1.optim_tol == 1e-12


class TestGlobalConfig:
    """Tests for global configuration management."""

    def setup_method(self):
        """Reset config before each test."""
        reset_numerics_config()

    def teardown_method(self):
        """Reset config after each test."""
        reset_numerics_config()

    def test_get_numerics_config(self):
        """Test getting global config."""
        config = get_numerics_config()
        assert isinstance(config, NumericsConfig)

    def test_set_numerics_config(self):
        """Test setting global config."""
        new_config = NumericsConfig(optim_tol=1e-12)
        set_numerics_config(new_config)

        config = get_numerics_config()
        assert config.optim_tol == 1e-12

    def test_reset_numerics_config(self):
        """Test resetting to defaults."""
        set_numerics_config(NumericsConfig(optim_tol=1e-12))
        reset_numerics_config()

        config = get_numerics_config()
        assert config.optim_tol == 1e-8  # Default value

    def test_get_returns_copy(self):
        """Test that get returns a copy, not the original."""
        config1 = get_numerics_config()
        config1.optim_tol = 1e-12

        config2 = get_numerics_config()
        assert config2.optim_tol == 1e-8  # Original unchanged


class TestNumericsConfigContext:
    """Tests for numerics_config context manager."""

    def setup_method(self):
        """Reset config before each test."""
        reset_numerics_config()

    def teardown_method(self):
        """Reset config after each test."""
        reset_numerics_config()

    def test_context_manager_basic(self):
        """Test basic context manager usage."""
        original = get_numerics_config().optim_tol

        with numerics_config(optim_tol=1e-12) as config:
            assert config.optim_tol == 1e-12
            assert get_numerics_config().optim_tol == 1e-12

        # Restored after context
        assert get_numerics_config().optim_tol == original

    def test_context_manager_multiple_params(self):
        """Test context with multiple parameters."""
        with numerics_config(optim_tol=1e-12, raise_on_failure=True) as config:
            assert config.optim_tol == 1e-12
            assert config.raise_on_failure is True

    def test_context_manager_unknown_param_raises(self):
        """Test unknown parameter raises error."""
        with pytest.raises(ValueError, match="Unknown config parameter"):
            with numerics_config(unknown_param=42):
                pass

    def test_context_manager_restores_on_exception(self):
        """Test config is restored even on exception."""
        original = get_numerics_config().optim_tol

        try:
            with numerics_config(optim_tol=1e-12):
                raise ValueError("Test error")
        except ValueError:
            pass

        assert get_numerics_config().optim_tol == original


class TestConfigFile:
    """Tests for config file loading/saving."""

    def test_save_load_yaml(self):
        """Test saving and loading YAML config."""
        pytest.importorskip("yaml")

        config = NumericsConfig(optim_tol=1e-12, root_max_iter=200)

        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            path = f.name

        try:
            save_config_to_file(config, path)
            loaded = load_config_from_file(path)

            assert loaded.optim_tol == 1e-12
            assert loaded.root_max_iter == 200
        finally:
            os.unlink(path)

    def test_save_load_yml_extension(self):
        """Test .yml extension works."""
        pytest.importorskip("yaml")

        config = NumericsConfig(optim_tol=1e-10)

        with tempfile.NamedTemporaryFile(suffix=".yml", delete=False) as f:
            path = f.name

        try:
            save_config_to_file(config, path)
            loaded = load_config_from_file(path)
            assert loaded.optim_tol == 1e-10
        finally:
            os.unlink(path)

    def test_unsupported_format_raises(self):
        """Test unsupported format raises error."""
        with pytest.raises(ValueError, match="Unsupported config file format"):
            load_config_from_file("config.json")

        config = NumericsConfig()
        with pytest.raises(ValueError, match="Unsupported config file format"):
            save_config_to_file(config, "config.json")


class TestLoadConfigFromEnv:
    """Tests for loading config from environment."""

    def setup_method(self):
        """Store original env vars."""
        self.original_env = os.environ.copy()

    def teardown_method(self):
        """Restore original env vars."""
        # Remove any test vars
        for key in list(os.environ.keys()):
            if key.startswith("QUANTPRICER_NUMERICS_"):
                del os.environ[key]

    def test_load_string_value(self):
        """Test loading string value from env."""
        os.environ["QUANTPRICER_NUMERICS_DEFAULT_OPTIMIZER"] = "powell"
        config = load_config_from_env()
        assert config.default_optimizer == "powell"

    def test_load_float_value(self):
        """Test loading float value from env."""
        os.environ["QUANTPRICER_NUMERICS_OPTIM_TOL"] = "1e-12"
        config = load_config_from_env()
        assert config.optim_tol == 1e-12

    def test_load_int_value(self):
        """Test loading int value from env."""
        os.environ["QUANTPRICER_NUMERICS_ROOT_MAX_ITER"] = "500"
        config = load_config_from_env()
        assert config.root_max_iter == 500

    def test_load_bool_true(self):
        """Test loading boolean true from env."""
        os.environ["QUANTPRICER_NUMERICS_RAISE_ON_FAILURE"] = "true"
        config = load_config_from_env()
        assert config.raise_on_failure is True

    def test_load_bool_false(self):
        """Test loading boolean false from env."""
        os.environ["QUANTPRICER_NUMERICS_RAISE_ON_FAILURE"] = "false"
        config = load_config_from_env()
        assert config.raise_on_failure is False

    def test_bool_value_variants(self):
        """Test boolean value variants."""
        for val in ("1", "yes", "True", "YES"):
            os.environ["QUANTPRICER_NUMERICS_BENCHMARK_MODE"] = val
            config = load_config_from_env()
            assert config.benchmark_mode is True


# =============================================================================
# Tests for auto-selection functions
# =============================================================================


class TestSelectRootFinder:
    """Tests for select_root_finder function."""

    def test_bracketed_no_derivative(self):
        """Test bracketed problem without derivative."""
        solver = select_root_finder(a=0, b=2)
        assert "brent" in solver.name.lower()

    def test_bracketed_with_derivative(self):
        """Test bracketed problem with derivative."""
        solver = select_root_finder(a=0, b=2, derivative_available=True)
        assert "newton" in solver.name.lower()

    def test_no_bracket_with_derivative(self):
        """Test no bracket with derivative."""
        solver = select_root_finder(x0=1.0, derivative_available=True)
        assert "newton" in solver.name.lower()

    def test_no_bracket_no_derivative(self):
        """Test no bracket without derivative."""
        solver = select_root_finder(x0=1.0)
        assert "secant" in solver.name.lower()

    def test_fprime_implies_derivative(self):
        """Test fprime parameter implies derivative."""
        solver = select_root_finder(x0=1.0, fprime=lambda x: 2*x)
        assert "newton" in solver.name.lower()


class TestSelectOptimizer:
    """Tests for select_optimizer function."""

    def test_bounded_problem(self):
        """Test bounded optimization problem."""
        optimizer = select_optimizer(
            x0=np.zeros(10),
            bounds=[(0, 1)] * 10,
        )
        assert "bfgs" in optimizer.name.lower() or "l_bfgs" in optimizer.name.lower()

    def test_constrained_problem(self):
        """Test constrained optimization problem."""
        optimizer = select_optimizer(
            x0=np.zeros(5),
            constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1}],
        )
        assert "slsqp" in optimizer.name.lower()

    def test_least_squares(self):
        """Test least squares problem."""
        optimizer = select_optimizer(is_least_squares=True)
        assert "levenberg" in optimizer.name.lower() or "lm" in optimizer.name.lower()

    def test_noisy_function(self):
        """Test noisy function."""
        optimizer = select_optimizer(is_noisy=True)
        assert "nelder" in optimizer.name.lower()

    def test_gradient_available(self):
        """Test with gradient available."""
        optimizer = select_optimizer(gradient_available=True)
        assert "bfgs" in optimizer.name.lower()

    def test_large_problem_no_gradient(self):
        """Test large problem without gradient."""
        optimizer = select_optimizer(n_params=50)
        assert "powell" in optimizer.name.lower()

    def test_default_nelder_mead(self):
        """Test default is Nelder-Mead."""
        optimizer = select_optimizer(n_params=5)
        assert "nelder" in optimizer.name.lower()

    def test_multimodal_with_bounds(self):
        """Test multimodal problem with bounds."""
        optimizer = select_optimizer(
            bounds=[(-5, 5)] * 5,
            is_multimodal=True,
        )
        # Should return a global optimizer
        assert hasattr(optimizer, "minimize")


class TestSelectMultidimSolver:
    """Tests for select_multidim_solver function."""

    def test_small_system(self):
        """Test small system."""
        solver = select_multidim_solver(n_equations=10)
        assert "hybr" in solver.name.lower()

    def test_large_system(self):
        """Test large system uses Newton-Krylov."""
        solver = select_multidim_solver(n_equations=200)
        assert "krylov" in solver.name.lower()

    def test_with_jacobian(self):
        """Test with Jacobian available."""
        solver = select_multidim_solver(
            n_equations=10,
            jacobian_available=True,
        )
        assert "hybr" in solver.name.lower()


class TestSelectGlobalOptimizer:
    """Tests for select_global_optimizer function."""

    def test_reproducible_smooth(self):
        """Test reproducible smooth problem."""
        optimizer = select_global_optimizer(
            bounds=[(-5, 5)] * 5,
            needs_reproducibility=True,
            is_smooth=True,
        )
        assert "shgo" in optimizer.name.lower()

    def test_reproducible_nonsmooth(self):
        """Test reproducible non-smooth problem."""
        optimizer = select_global_optimizer(
            bounds=[(-5, 5)] * 5,
            needs_reproducibility=True,
            is_smooth=False,
        )
        assert "direct" in optimizer.name.lower()

    def test_expensive_function(self):
        """Test expensive function evaluation."""
        optimizer = select_global_optimizer(
            bounds=[(-5, 5)] * 5,
            is_expensive=True,
        )
        assert "direct" in optimizer.name.lower()

    def test_smooth_function(self):
        """Test smooth function."""
        optimizer = select_global_optimizer(
            bounds=[(-5, 5)] * 5,
            is_smooth=True,
        )
        assert "shgo" in optimizer.name.lower()

    def test_default_optimizer(self):
        """Test default global optimizer."""
        optimizer = select_global_optimizer(
            bounds=[(-5, 5)] * 5,
        )
        # Default should be a valid global optimizer (SHGO for smooth, dual annealing otherwise)
        assert hasattr(optimizer, "minimize")


class TestValidateOptimizerFeatures:
    """Tests for _validate_optimizer_features function."""

    def test_warns_on_unsupported_bounds(self):
        """Test warning when bounds not supported."""
        from quantpricer.numerics.optimization import get_optimizer

        # Get an optimizer that doesn't support bounds
        optimizer = get_optimizer("nelder_mead")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _validate_optimizer_features(optimizer, has_bounds=True, has_constraints=False)

            # Should warn about bounds
            bound_warnings = [x for x in w if "bounds" in str(x.message).lower()]
            assert len(bound_warnings) >= 1


# =============================================================================
# Tests for monte_carlo/config.py
# =============================================================================


class TestMonteCarloConfig:
    """Tests for MonteCarloConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = MonteCarloConfig()

        assert config.n_paths == 100_000
        assert config.n_steps == 252
        assert config.seed is None
        assert config.antithetic is True
        assert config.variance_reduction == VarianceReductionType.NONE

    def test_custom_values(self):
        """Test custom configuration values."""
        config = MonteCarloConfig(
            n_paths=50000,
            n_steps=100,
            seed=42,
            antithetic=False,
        )

        assert config.n_paths == 50000
        assert config.n_steps == 100
        assert config.seed == 42
        assert config.antithetic is False

    def test_validation_negative_paths(self):
        """Test validation rejects negative paths."""
        with pytest.raises(ValueError, match="n_paths must be positive"):
            MonteCarloConfig(n_paths=-1)

    def test_validation_zero_steps(self):
        """Test validation rejects zero steps."""
        with pytest.raises(ValueError, match="n_steps must be positive"):
            MonteCarloConfig(n_steps=0)

    def test_validation_negative_basis(self):
        """Test validation rejects negative basis count."""
        with pytest.raises(ValueError, match="lsm_n_basis must be positive"):
            MonteCarloConfig(lsm_n_basis=-1)

    def test_string_enum_conversion(self):
        """Test string to enum conversion."""
        config = MonteCarloConfig(variance_reduction="antithetic")
        assert config.variance_reduction == VarianceReductionType.ANTITHETIC

    def test_with_paths(self):
        """Test with_paths method."""
        config = MonteCarloConfig(n_paths=10000)
        new_config = config.with_paths(50000)

        assert new_config.n_paths == 50000
        assert config.n_paths == 10000  # Original unchanged

    def test_with_steps(self):
        """Test with_steps method."""
        config = MonteCarloConfig(n_steps=100)
        new_config = config.with_steps(252)

        assert new_config.n_steps == 252
        assert config.n_steps == 100

    def test_with_seed(self):
        """Test with_seed method."""
        config = MonteCarloConfig()
        new_config = config.with_seed(42)

        assert new_config.seed == 42
        assert config.seed is None

    def test_with_variance_reduction(self):
        """Test with_variance_reduction method."""
        config = MonteCarloConfig()
        new_config = config.with_variance_reduction(
            VarianceReductionType.CONTROL_VARIATE,
            control_variate_type="geometric_asian",
        )

        assert new_config.variance_reduction == VarianceReductionType.CONTROL_VARIATE
        assert new_config.control_variate_type == "geometric_asian"

    def test_for_european(self):
        """Test for_european method."""
        config = MonteCarloConfig(n_steps=252)
        european_config = config.for_european()

        assert european_config.n_steps == 1

    def test_for_path_dependent(self):
        """Test for_path_dependent method."""
        config = MonteCarloConfig(n_steps=252)
        path_config = config.for_path_dependent(n_steps=50)

        assert path_config.n_steps == 50

    def test_for_path_dependent_default(self):
        """Test for_path_dependent with default steps."""
        config = MonteCarloConfig(n_steps=100)
        path_config = config.for_path_dependent()

        assert path_config.n_steps == 100

    def test_for_american(self):
        """Test for_american method."""
        config = MonteCarloConfig()
        american_config = config.for_american(
            n_exercise_dates=50,
            basis=LSMBasisType.HERMITE,
            n_basis=6,
        )

        assert american_config.n_steps == 50
        assert american_config.lsm_basis == LSMBasisType.HERMITE
        assert american_config.lsm_n_basis == 6

    def test_summary(self):
        """Test summary method."""
        config = MonteCarloConfig(
            n_paths=100000,
            n_steps=252,
            seed=42,
            antithetic=True,
            variance_reduction=VarianceReductionType.CONTROL_VARIATE,
            control_variate_type="delta",
            use_quasi_mc=True,
            parallel=True,
            n_workers=4,
        )

        summary = config.summary()

        assert "100,000" in summary
        assert "252" in summary
        assert "42" in summary
        assert "Antithetic" in summary
        assert "control_variate" in summary
        assert "delta" in summary
        assert "sobol" in summary
        assert "4 workers" in summary


class TestVarianceReductionType:
    """Tests for VarianceReductionType enum."""

    def test_values(self):
        """Test enum values."""
        assert VarianceReductionType.NONE.value == "none"
        assert VarianceReductionType.ANTITHETIC.value == "antithetic"
        assert VarianceReductionType.CONTROL_VARIATE.value == "control_variate"


class TestLSMBasisType:
    """Tests for LSMBasisType enum."""

    def test_values(self):
        """Test enum values."""
        assert LSMBasisType.POLYNOMIAL.value == "polynomial"
        assert LSMBasisType.LAGUERRE.value == "laguerre"
        assert LSMBasisType.HERMITE.value == "hermite"
        assert LSMBasisType.CHEBYSHEV.value == "chebyshev"


class TestQuasiSequenceType:
    """Tests for QuasiSequenceType enum."""

    def test_values(self):
        """Test enum values."""
        assert QuasiSequenceType.SOBOL.value == "sobol"
        assert QuasiSequenceType.HALTON.value == "halton"


# =============================================================================
# Tests for pricing_config.py
# =============================================================================


class TestPricingNumericsConfig:
    """Tests for pricing NumericsConfig."""

    def test_default_values(self):
        """Test default configuration values."""
        config = PricingNumericsConfig()

        assert config.differentiator == "central"
        assert config.integrator == "gauss_legendre"
        assert config.solver == "brent"
        assert config.optimizer == "bfgs"
        assert config.tolerance == 1e-10
        assert config.max_iterations == 100

    def test_custom_values(self):
        """Test custom configuration values."""
        config = PricingNumericsConfig(
            differentiator="complex",
            integrator="simpson",
            tolerance=1e-12,
        )

        assert config.differentiator == "complex"
        assert config.integrator == "simpson"
        assert config.tolerance == 1e-12

    def test_get_differentiator(self):
        """Test get_differentiator method."""
        config = PricingNumericsConfig(differentiator="central")
        diff = config.get_differentiator()
        assert diff is not None

    def test_get_differentiator_with_step(self):
        """Test get_differentiator with custom step."""
        config = PricingNumericsConfig(
            differentiator="forward",
            diff_step=1e-6,
        )
        diff = config.get_differentiator()
        assert diff is not None

    def test_get_integrator(self):
        """Test get_integrator method."""
        config = PricingNumericsConfig(integrator="gauss_legendre")
        integ = config.get_integrator()
        assert integ is not None

    def test_get_integrator_with_points(self):
        """Test get_integrator with custom points."""
        config = PricingNumericsConfig(
            integrator="simpson",
            int_points=32,
        )
        integ = config.get_integrator()
        assert integ is not None

    def test_get_solver(self):
        """Test get_solver method."""
        config = PricingNumericsConfig(solver="brent")
        solver = config.get_solver()
        assert solver is not None

    def test_get_optimizer(self):
        """Test get_optimizer method."""
        config = PricingNumericsConfig(optimizer="bfgs")
        opt = config.get_optimizer()
        assert opt is not None


class TestPredefinedConfigs:
    """Tests for predefined configuration constants."""

    def test_numerics_default(self):
        """Test default configuration."""
        assert NUMERICS_DEFAULT.differentiator == "central"
        assert NUMERICS_DEFAULT.integrator == "gauss_legendre"

    def test_numerics_high_precision(self):
        """Test high precision configuration."""
        assert NUMERICS_HIGH_PRECISION.differentiator == "complex"
        assert NUMERICS_HIGH_PRECISION.tolerance == 1e-12

    def test_numerics_fast(self):
        """Test fast configuration."""
        assert NUMERICS_FAST.differentiator == "forward"
        assert NUMERICS_FAST.int_points == 32

    def test_numerics_aad(self):
        """Test AAD configuration."""
        assert NUMERICS_AAD.differentiator == "aad"
        assert NUMERICS_AAD.int_points == 64

    def test_numerics_calibration(self):
        """Test calibration configuration."""
        assert NUMERICS_CALIBRATION.optimizer == "levenberg_marquardt"
        assert NUMERICS_CALIBRATION.max_iterations == 200


class TestConfigEdgeCases:
    """Edge case tests for config module."""

    @pytest.fixture(autouse=True)
    def reset_config(self):
        """Reset config before and after each test."""
        reset_numerics_config()
        yield
        reset_numerics_config()

    def test_select_optimizer_multimodal_no_bounds(self):
        """Test multimodal problem without bounds uses dual annealing."""
        optimizer = select_optimizer(is_multimodal=True)
        # Should return a global optimizer (dual_annealing)
        assert hasattr(optimizer, "minimize")

    def test_select_optimizer_hessian_available(self):
        """Test selecting optimizer with Hessian available."""
        optimizer = select_optimizer(hessian_available=True)
        assert "bfgs" in optimizer.name.lower()

    def test_validate_optimizer_features_constraints_warning(self):
        """Test warning when constraints not supported."""
        from quantpricer.numerics.optimization import get_optimizer

        # Get an optimizer that doesn't support constraints
        optimizer = get_optimizer("bfgs")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _validate_optimizer_features(optimizer, has_bounds=False, has_constraints=True)

            # Should warn about constraints
            constraint_warnings = [x for x in w if "constraints" in str(x.message).lower()]
            assert len(constraint_warnings) >= 1

    def test_validate_optimizer_features_no_warnings_when_supported(self):
        """Test no warnings when features are supported."""
        from quantpricer.numerics.optimization import get_optimizer

        # L-BFGS-B supports bounds
        optimizer = get_optimizer("l_bfgs_b")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _validate_optimizer_features(optimizer, has_bounds=True, has_constraints=False)

            # Should not warn about bounds (L-BFGS-B supports them)
            bound_warnings = [x for x in w if "bounds" in str(x.message).lower()]
            assert len(bound_warnings) == 0

    def test_config_copy_is_independent(self):
        """Test that config copy is independent."""
        config = NumericsConfig()
        copy = config.copy()
        copy.optim_tol = 1e-15
        assert config.optim_tol != 1e-15

    def test_numerics_config_context_yields_correct_config(self):
        """Test that context manager yields the temporary config."""
        with numerics_config(optim_tol=1e-15) as temp:
            assert temp.optim_tol == 1e-15
            # Also global is updated
            assert get_numerics_config().optim_tol == 1e-15

    def test_load_config_from_env_bool_false(self):
        """Test loading boolean 'false' values from environment."""
        os.environ["QUANTPRICER_NUMERICS_WARN_ON_NON_CONVERGENCE"] = "false"
        os.environ["QUANTPRICER_NUMERICS_RAISE_ON_FAILURE"] = "no"
        os.environ["QUANTPRICER_NUMERICS_AUTO_SELECT_SOLVER"] = "0"

        try:
            config = load_config_from_env()
            assert config.warn_on_non_convergence is False
            assert config.raise_on_failure is False
            assert config.auto_select_solver is False
        finally:
            os.environ.pop("QUANTPRICER_NUMERICS_WARN_ON_NON_CONVERGENCE", None)
            os.environ.pop("QUANTPRICER_NUMERICS_RAISE_ON_FAILURE", None)
            os.environ.pop("QUANTPRICER_NUMERICS_AUTO_SELECT_SOLVER", None)
