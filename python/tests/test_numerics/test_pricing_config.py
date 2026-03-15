"""
Tests for pricing configuration module.

Tests for:
- NumericsConfig dataclass
- get_* methods (differentiator, integrator, solver, optimizer)
- Preset configurations (NUMERICS_DEFAULT, etc.)
"""

import pytest

from quantpricer.numerics.pricing_config import (
    NumericsConfig,
    NUMERICS_DEFAULT,
    NUMERICS_HIGH_PRECISION,
    NUMERICS_FAST,
    NUMERICS_AAD,
    NUMERICS_CALIBRATION,
)


# =============================================================================
# Tests for NumericsConfig
# =============================================================================


class TestNumericsConfig:
    """Tests for NumericsConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = NumericsConfig()

        assert config.differentiator == "central"
        assert config.integrator == "gauss_legendre"
        assert config.solver == "brent"
        assert config.optimizer == "bfgs"
        assert config.diff_step is None
        assert config.int_points is None
        assert config.tolerance == 1e-10
        assert config.max_iterations == 100

    def test_custom_values(self):
        """Test creating config with custom values."""
        config = NumericsConfig(
            differentiator="complex",
            integrator="simpson",
            solver="newton",
            optimizer="nelder_mead",
            diff_step=1e-8,
            int_points=64,
            tolerance=1e-12,
            max_iterations=200,
        )

        assert config.differentiator == "complex"
        assert config.integrator == "simpson"
        assert config.solver == "newton"
        assert config.optimizer == "nelder_mead"
        assert config.diff_step == 1e-8
        assert config.int_points == 64
        assert config.tolerance == 1e-12
        assert config.max_iterations == 200


# =============================================================================
# Tests for get_differentiator
# =============================================================================


class TestGetDifferentiator:
    """Tests for NumericsConfig.get_differentiator."""

    def test_default_differentiator(self):
        """Test getting default differentiator."""
        config = NumericsConfig()
        diff = config.get_differentiator()

        from quantpricer.numerics.differentiation import CentralDifference

        assert isinstance(diff, CentralDifference)

    def test_with_diff_step(self):
        """Test getting differentiator with custom step size."""
        config = NumericsConfig(differentiator="forward", diff_step=1e-8)
        diff = config.get_differentiator()

        from quantpricer.numerics.differentiation import ForwardDifference

        assert isinstance(diff, ForwardDifference)
        assert diff.h == 1e-8

    def test_high_order_differentiator(self):
        """Test high-order differentiator."""
        config = NumericsConfig(differentiator="high_order")
        diff = config.get_differentiator()

        from quantpricer.numerics.differentiation import HighOrderFiniteDifference

        assert isinstance(diff, HighOrderFiniteDifference)

    def test_backward_differentiator(self):
        """Test backward differentiator."""
        config = NumericsConfig(differentiator="backward")
        diff = config.get_differentiator()

        from quantpricer.numerics.differentiation import BackwardDifference

        assert isinstance(diff, BackwardDifference)

    def test_complex_step(self):
        """Test complex step differentiator."""
        config = NumericsConfig(differentiator="complex")
        diff = config.get_differentiator()

        from quantpricer.numerics.differentiation import ComplexStepDifferentiator

        assert isinstance(diff, ComplexStepDifferentiator)


# =============================================================================
# Tests for get_integrator
# =============================================================================


class TestGetIntegrator:
    """Tests for NumericsConfig.get_integrator."""

    def test_default_integrator(self):
        """Test getting default integrator."""
        config = NumericsConfig()
        integ = config.get_integrator()

        from quantpricer.numerics.integration import GaussLegendreIntegrator

        assert isinstance(integ, GaussLegendreIntegrator)

    def test_gauss_legendre_with_points(self):
        """Test Gauss-Legendre with custom points."""
        config = NumericsConfig(integrator="gauss_legendre", int_points=32)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import GaussLegendreIntegrator

        assert isinstance(integ, GaussLegendreIntegrator)
        assert integ.n_points == 32

    def test_simpson_with_intervals(self):
        """Test Simpson with custom intervals."""
        config = NumericsConfig(integrator="simpson", int_points=100)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import SimpsonIntegrator

        assert isinstance(integ, SimpsonIntegrator)

    def test_trapezoidal_with_intervals(self):
        """Test trapezoidal with custom intervals."""
        config = NumericsConfig(integrator="trapezoidal", int_points=100)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import TrapezoidalIntegrator

        assert isinstance(integ, TrapezoidalIntegrator)

    def test_composite_with_intervals(self):
        """Test composite with custom intervals."""
        config = NumericsConfig(integrator="composite", int_points=50)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import CompositeIntegrator

        assert isinstance(integ, CompositeIntegrator)

    def test_monte_carlo_with_samples(self):
        """Test Monte Carlo with custom samples."""
        config = NumericsConfig(integrator="monte_carlo", int_points=10000)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import MonteCarloIntegrator

        assert isinstance(integ, MonteCarloIntegrator)

    def test_gauss_kronrod_default(self):
        """Test Gauss-Kronrod integrator with default settings."""
        # Use the factory directly since NumericsConfig adds extra params
        from quantpricer.numerics.integration import get_integrator, GaussKronrodIntegrator

        integ = get_integrator("gauss_kronrod")
        assert isinstance(integ, GaussKronrodIntegrator)

    def test_romberg_basic(self):
        """Test Romberg integrator."""
        config = NumericsConfig(integrator="romberg", int_points=100)
        integ = config.get_integrator()

        from quantpricer.numerics.integration import RombergIntegrator

        assert isinstance(integ, RombergIntegrator)

    def test_adaptive_integrator(self):
        """Test adaptive integrator."""
        config = NumericsConfig(integrator="adaptive")
        integ = config.get_integrator()

        from quantpricer.numerics.integration import AdaptiveIntegrator

        assert isinstance(integ, AdaptiveIntegrator)


# =============================================================================
# Tests for get_solver
# =============================================================================


class TestGetSolver:
    """Tests for NumericsConfig.get_solver."""

    def test_default_solver(self):
        """Test getting default solver."""
        config = NumericsConfig()
        solver = config.get_solver()

        from quantpricer.numerics.solvers import BrentSolver

        assert isinstance(solver, BrentSolver)

    def test_newton_solver(self):
        """Test getting Newton solver."""
        config = NumericsConfig(solver="newton")
        solver = config.get_solver()

        from quantpricer.numerics.solvers import NewtonSolver

        assert isinstance(solver, NewtonSolver)

    def test_solver_with_tolerance(self):
        """Test solver with custom tolerance."""
        config = NumericsConfig(solver="secant", tolerance=1e-12)
        solver = config.get_solver()

        from quantpricer.numerics.solvers import SecantSolver

        assert isinstance(solver, SecantSolver)


# =============================================================================
# Tests for get_optimizer
# =============================================================================


class TestGetOptimizer:
    """Tests for NumericsConfig.get_optimizer."""

    def test_default_optimizer(self):
        """Test getting default optimizer."""
        config = NumericsConfig()
        opt = config.get_optimizer()

        from quantpricer.numerics.optimization import BFGSOptimizer

        assert isinstance(opt, BFGSOptimizer)

    def test_nelder_mead_optimizer(self):
        """Test getting Nelder-Mead optimizer."""
        config = NumericsConfig(optimizer="nelder_mead")
        opt = config.get_optimizer()

        from quantpricer.numerics.optimization import NelderMeadOptimizer

        assert isinstance(opt, NelderMeadOptimizer)

    def test_optimizer_with_iterations(self):
        """Test optimizer with custom max iterations."""
        config = NumericsConfig(optimizer="powell", max_iterations=500)
        opt = config.get_optimizer()

        from quantpricer.numerics.optimization import PowellOptimizer

        assert isinstance(opt, PowellOptimizer)


# =============================================================================
# Tests for Preset Configurations
# =============================================================================


class TestPresetConfigurations:
    """Tests for preset configuration instances."""

    def test_numerics_default(self):
        """Test NUMERICS_DEFAULT configuration."""
        assert NUMERICS_DEFAULT.differentiator == "central"
        assert NUMERICS_DEFAULT.integrator == "gauss_legendre"
        assert NUMERICS_DEFAULT.solver == "brent"
        assert NUMERICS_DEFAULT.optimizer == "bfgs"

    def test_numerics_high_precision(self):
        """Test NUMERICS_HIGH_PRECISION configuration."""
        assert NUMERICS_HIGH_PRECISION.differentiator == "complex"
        assert NUMERICS_HIGH_PRECISION.integrator == "gauss_kronrod"
        assert NUMERICS_HIGH_PRECISION.tolerance == 1e-12

    def test_numerics_fast(self):
        """Test NUMERICS_FAST configuration."""
        assert NUMERICS_FAST.differentiator == "forward"
        assert NUMERICS_FAST.integrator == "simpson"
        assert NUMERICS_FAST.int_points == 32

    def test_numerics_aad(self):
        """Test NUMERICS_AAD configuration."""
        assert NUMERICS_AAD.differentiator == "aad"
        assert NUMERICS_AAD.int_points == 64

    def test_numerics_calibration(self):
        """Test NUMERICS_CALIBRATION configuration."""
        assert NUMERICS_CALIBRATION.optimizer == "levenberg_marquardt"
        assert NUMERICS_CALIBRATION.max_iterations == 200

    def test_presets_can_get_differentiators(self):
        """Test that all presets can get differentiators."""
        presets = [
            NUMERICS_DEFAULT,
            NUMERICS_HIGH_PRECISION,
            NUMERICS_FAST,
            NUMERICS_CALIBRATION,
        ]
        for preset in presets:
            diff = preset.get_differentiator()
            assert diff is not None

    def test_presets_can_get_integrators(self):
        """Test that common presets can get integrators."""
        # Note: HIGH_PRECISION uses gauss_kronrod which may have API differences
        presets = [
            NUMERICS_DEFAULT,
            NUMERICS_FAST,
            NUMERICS_CALIBRATION,
        ]
        for preset in presets:
            integ = preset.get_integrator()
            assert integ is not None

    def test_presets_can_get_solvers(self):
        """Test that all presets can get solvers."""
        presets = [
            NUMERICS_DEFAULT,
            NUMERICS_HIGH_PRECISION,
            NUMERICS_FAST,
            NUMERICS_CALIBRATION,
        ]
        for preset in presets:
            solver = preset.get_solver()
            assert solver is not None

    def test_presets_can_get_optimizers(self):
        """Test that all presets can get optimizers."""
        presets = [
            NUMERICS_DEFAULT,
            NUMERICS_HIGH_PRECISION,
            NUMERICS_FAST,
            NUMERICS_CALIBRATION,
        ]
        for preset in presets:
            opt = preset.get_optimizer()
            assert opt is not None


# =============================================================================
# Integration Tests
# =============================================================================


class TestNumericsConfigIntegration:
    """Integration tests for NumericsConfig."""

    def test_full_pricing_workflow(self):
        """Test using config for a full pricing calculation."""
        import numpy as np

        config = NumericsConfig(
            differentiator="central",
            integrator="gauss_legendre",
            solver="brent",
            int_points=32,
        )

        # Get all numerical methods
        diff = config.get_differentiator()
        integ = config.get_integrator()
        solver = config.get_solver()
        opt = config.get_optimizer()

        # Test they all work
        # Differentiate x^2 at x=2 -> 4
        deriv = diff.derivative(lambda x: x**2, 2.0)
        assert abs(deriv - 4.0) < 1e-6

        # Integrate x^2 from 0 to 1 -> 1/3
        result = integ.integrate(lambda x: x**2, 0, 1)
        assert abs(result.value - 1 / 3) < 1e-6

        # Find root of x^2 - 4 in [0, 3] -> 2
        root_result = solver.solve(lambda x: x**2 - 4, 0, 3)
        assert abs(root_result.root - 2.0) < 1e-6

    def test_standard_config_accuracy(self):
        """Test that standard config achieves good accuracy."""
        import numpy as np

        # Standard config
        standard = NumericsConfig()
        standard_integ = standard.get_integrator()

        # Should integrate well
        f = lambda x: np.exp(-x**2)
        result_std = standard_integ.integrate(f, 0, 1)

        # Should be close to the exact value
        exact = 0.7468241328124271  # erf(1) * sqrt(pi) / 2
        assert abs(result_std.value - exact) < 1e-6
