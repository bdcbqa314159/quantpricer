"""
Tests for PDE time-stepping schemes (Phase 7).

Tests ThetaScheme, RannacherScheme, and factory functions.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.pde.time_stepping import (
    ThetaScheme,
    RannacherScheme,
    create_time_stepper,
    EXPLICIT_EULER,
    IMPLICIT_EULER,
    CRANK_NICOLSON,
    RANNACHER,
)


# =============================================================================
# Tests for ThetaScheme
# =============================================================================


class TestThetaScheme:
    """Tests for ThetaScheme."""

    def test_explicit_euler(self):
        """Test explicit Euler (theta=0)."""
        scheme = ThetaScheme(theta=0.0)

        assert scheme.theta == 0.0
        assert scheme.scheme_name == "explicit_euler"
        assert scheme.is_unconditionally_stable is False
        assert scheme.temporal_order == 1
        assert scheme.implicit_weight() == 0.0
        assert scheme.explicit_weight() == 1.0

    def test_implicit_euler(self):
        """Test implicit Euler (theta=1)."""
        scheme = ThetaScheme(theta=1.0)

        assert scheme.theta == 1.0
        assert scheme.scheme_name == "implicit_euler"
        assert scheme.is_unconditionally_stable is True
        assert scheme.temporal_order == 1
        assert scheme.implicit_weight() == 1.0
        assert scheme.explicit_weight() == 0.0

    def test_crank_nicolson(self):
        """Test Crank-Nicolson (theta=0.5)."""
        scheme = ThetaScheme(theta=0.5)

        assert scheme.theta == 0.5
        assert scheme.scheme_name == "crank_nicolson"
        assert scheme.is_unconditionally_stable is True
        assert scheme.temporal_order == 2
        assert scheme.implicit_weight() == 0.5
        assert scheme.explicit_weight() == 0.5

    def test_arbitrary_theta(self):
        """Test scheme with arbitrary theta."""
        scheme = ThetaScheme(theta=0.7)

        assert scheme.theta == 0.7
        assert scheme.scheme_name == "theta_0.70"
        assert scheme.is_unconditionally_stable is True  # theta >= 0.5
        assert scheme.temporal_order == 1  # Not exactly 0.5

    def test_theta_just_below_half(self):
        """Test theta just below 0.5 is conditionally stable."""
        scheme = ThetaScheme(theta=0.49)

        assert scheme.is_unconditionally_stable is False

    def test_validation_theta_negative(self):
        """Test theta < 0 raises error."""
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            ThetaScheme(theta=-0.1)

    def test_validation_theta_greater_than_one(self):
        """Test theta > 1 raises error."""
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            ThetaScheme(theta=1.5)

    def test_stability_limit_explicit(self):
        """Test stability limit for explicit scheme."""
        scheme = ThetaScheme(theta=0.0)

        dx = 0.1
        D = 0.5  # Diffusion coefficient

        dt_max = scheme.stability_limit(dx, D)

        # For explicit: dt <= dx² / (2D)
        expected = dx**2 / (2 * D)
        assert dt_max == pytest.approx(expected)

    def test_stability_limit_implicit(self):
        """Test stability limit for implicit scheme (infinite)."""
        scheme = ThetaScheme(theta=1.0)

        dt_max = scheme.stability_limit(dx=0.1, diffusion_coeff=0.5)

        assert dt_max == float("inf")

    def test_stability_limit_crank_nicolson(self):
        """Test stability limit for Crank-Nicolson (infinite)."""
        scheme = ThetaScheme(theta=0.5)

        dt_max = scheme.stability_limit(dx=0.1, diffusion_coeff=0.5)

        assert dt_max == float("inf")

    def test_stability_limit_partial_implicit(self):
        """Test stability limit for partially implicit scheme."""
        scheme = ThetaScheme(theta=0.3)

        dx = 0.1
        D = 0.5

        dt_max = scheme.stability_limit(dx, D)

        # dt <= dx² / (2 * D * (1 - 2θ))
        expected = dx**2 / (2 * D * (1 - 2 * 0.3))
        assert dt_max == pytest.approx(expected)

    def test_frozen_dataclass(self):
        """Test scheme is immutable."""
        scheme = ThetaScheme(theta=0.5)

        with pytest.raises(AttributeError):
            scheme.theta = 0.7  # type: ignore


# =============================================================================
# Tests for RannacherScheme
# =============================================================================


class TestRannacherScheme:
    """Tests for RannacherScheme."""

    def test_default_creation(self):
        """Test default Rannacher scheme."""
        scheme = RannacherScheme()

        assert scheme.n_smoothing_steps == 4
        assert scheme.smoothing_theta == 1.0
        assert scheme.main_theta == 0.5
        assert scheme.is_unconditionally_stable is True
        assert scheme.temporal_order == 2

    def test_custom_parameters(self):
        """Test Rannacher with custom parameters."""
        scheme = RannacherScheme(
            n_smoothing_steps=6,
            smoothing_theta=0.75,
            main_theta=0.6,
        )

        assert scheme.n_smoothing_steps == 6
        assert scheme.smoothing_theta == 0.75
        assert scheme.main_theta == 0.6

    def test_scheme_name(self):
        """Test scheme name."""
        scheme = RannacherScheme(n_smoothing_steps=4)
        assert scheme.scheme_name == "rannacher_4"

    def test_get_theta_smoothing_phase(self):
        """Test get_theta returns smoothing theta for initial steps."""
        scheme = RannacherScheme(n_smoothing_steps=4)

        # First 4 steps should use smoothing theta
        assert scheme.get_theta(step=0, total_steps=100) == 1.0
        assert scheme.get_theta(step=1, total_steps=100) == 1.0
        assert scheme.get_theta(step=2, total_steps=100) == 1.0
        assert scheme.get_theta(step=3, total_steps=100) == 1.0

    def test_get_theta_main_phase(self):
        """Test get_theta returns main theta after smoothing."""
        scheme = RannacherScheme(n_smoothing_steps=4)

        # After step 4, should use main theta (CN)
        assert scheme.get_theta(step=4, total_steps=100) == 0.5
        assert scheme.get_theta(step=10, total_steps=100) == 0.5
        assert scheme.get_theta(step=99, total_steps=100) == 0.5

    def test_is_smoothing_step(self):
        """Test is_smoothing_step method."""
        scheme = RannacherScheme(n_smoothing_steps=4)

        assert scheme.is_smoothing_step(0) is True
        assert scheme.is_smoothing_step(3) is True
        assert scheme.is_smoothing_step(4) is False
        assert scheme.is_smoothing_step(10) is False

    def test_stability_limit(self):
        """Test stability limit is infinite."""
        scheme = RannacherScheme()

        assert scheme.stability_limit(dx=0.1, diffusion_coeff=0.5) == float("inf")

    def test_validation_n_smoothing_steps(self):
        """Test negative n_smoothing_steps raises error."""
        with pytest.raises(ValueError, match="non-negative"):
            RannacherScheme(n_smoothing_steps=-1)

    def test_validation_smoothing_theta(self):
        """Test invalid smoothing_theta raises error."""
        with pytest.raises(ValueError, match="smoothing_theta"):
            RannacherScheme(smoothing_theta=1.5)

    def test_validation_main_theta(self):
        """Test invalid main_theta raises error."""
        with pytest.raises(ValueError, match="main_theta"):
            RannacherScheme(main_theta=-0.1)

    def test_zero_smoothing_steps(self):
        """Test with zero smoothing steps (pure CN)."""
        scheme = RannacherScheme(n_smoothing_steps=0)

        # All steps should use main theta
        assert scheme.get_theta(step=0, total_steps=100) == 0.5
        assert scheme.is_smoothing_step(0) is False


# =============================================================================
# Tests for create_time_stepper factory
# =============================================================================


class TestCreateTimeStepper:
    """Tests for create_time_stepper factory."""

    def test_explicit_euler(self):
        """Test creating explicit Euler."""
        scheme = create_time_stepper("explicit")
        assert isinstance(scheme, ThetaScheme)
        assert scheme.theta == 0.0

        scheme2 = create_time_stepper("explicit_euler")
        assert scheme2.theta == 0.0

    def test_implicit_euler(self):
        """Test creating implicit Euler."""
        scheme = create_time_stepper("implicit")
        assert isinstance(scheme, ThetaScheme)
        assert scheme.theta == 1.0

        scheme2 = create_time_stepper("implicit_euler")
        assert scheme2.theta == 1.0

    def test_crank_nicolson(self):
        """Test creating Crank-Nicolson."""
        scheme = create_time_stepper("crank_nicolson")
        assert isinstance(scheme, ThetaScheme)
        assert scheme.theta == 0.5

        scheme2 = create_time_stepper("cn")
        assert scheme2.theta == 0.5

    def test_crank_nicolson_case_insensitive(self):
        """Test scheme names are case insensitive."""
        scheme = create_time_stepper("Crank_Nicolson")
        assert scheme.theta == 0.5

        scheme2 = create_time_stepper("CRANK-NICOLSON")
        assert scheme2.theta == 0.5

    def test_theta_scheme_with_value(self):
        """Test creating theta scheme with value in name."""
        scheme = create_time_stepper("theta_0.7")
        assert isinstance(scheme, ThetaScheme)
        assert scheme.theta == 0.7

    def test_theta_scheme_with_kwarg(self):
        """Test creating theta scheme with kwarg."""
        scheme = create_time_stepper("theta", theta=0.8)
        assert scheme.theta == 0.8

    def test_rannacher(self):
        """Test creating Rannacher scheme."""
        scheme = create_time_stepper("rannacher")
        assert isinstance(scheme, RannacherScheme)
        assert scheme.n_smoothing_steps == 4

    def test_rannacher_with_kwargs(self):
        """Test creating Rannacher with custom smoothing steps."""
        scheme = create_time_stepper("rannacher", n_smoothing_steps=6)
        assert isinstance(scheme, RannacherScheme)
        assert scheme.n_smoothing_steps == 6

    def test_unknown_scheme(self):
        """Test unknown scheme raises error."""
        with pytest.raises(ValueError, match="Unknown"):
            create_time_stepper("unknown_scheme")


# =============================================================================
# Tests for predefined constants
# =============================================================================


class TestPredefinedSchemes:
    """Tests for predefined scheme constants."""

    def test_explicit_euler_constant(self):
        """Test EXPLICIT_EULER constant."""
        assert EXPLICIT_EULER.theta == 0.0
        assert EXPLICIT_EULER.scheme_name == "explicit_euler"

    def test_implicit_euler_constant(self):
        """Test IMPLICIT_EULER constant."""
        assert IMPLICIT_EULER.theta == 1.0
        assert IMPLICIT_EULER.scheme_name == "implicit_euler"

    def test_crank_nicolson_constant(self):
        """Test CRANK_NICOLSON constant."""
        assert CRANK_NICOLSON.theta == 0.5
        assert CRANK_NICOLSON.scheme_name == "crank_nicolson"

    def test_rannacher_constant(self):
        """Test RANNACHER constant."""
        assert isinstance(RANNACHER, RannacherScheme)
        assert RANNACHER.n_smoothing_steps == 4


# =============================================================================
# Integration tests
# =============================================================================


class TestIntegration:
    """Integration tests for time-stepping schemes."""

    def test_weights_sum_to_one(self):
        """Test implicit + explicit weights sum to 1."""
        for theta in [0.0, 0.3, 0.5, 0.7, 1.0]:
            scheme = ThetaScheme(theta=theta)
            assert scheme.implicit_weight() + scheme.explicit_weight() == pytest.approx(1.0)

    def test_stability_classification(self):
        """Test stability classification matches theory."""
        # theta < 0.5 is conditionally stable
        for theta in [0.0, 0.1, 0.2, 0.3, 0.4, 0.49]:
            scheme = ThetaScheme(theta=theta)
            assert scheme.is_unconditionally_stable is False
            assert scheme.stability_limit(0.1, 0.5) < float("inf")

        # theta >= 0.5 is unconditionally stable
        for theta in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            scheme = ThetaScheme(theta=theta)
            assert scheme.is_unconditionally_stable is True
            assert scheme.stability_limit(0.1, 0.5) == float("inf")

    def test_temporal_order_classification(self):
        """Test temporal order matches theory."""
        # Only CN (theta=0.5) is 2nd order
        assert ThetaScheme(theta=0.5).temporal_order == 2

        # All others are 1st order
        for theta in [0.0, 0.3, 0.7, 1.0]:
            assert ThetaScheme(theta=theta).temporal_order == 1

        # Rannacher achieves 2nd order
        assert RannacherScheme().temporal_order == 2
