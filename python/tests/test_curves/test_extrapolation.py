"""
Tests for unified extrapolation strategy across interpolators.

Validates that all interpolators support configurable extrapolation
at both short and long ends via ExtrapolationMethod enum.
"""

import pytest

pytestmark = pytest.mark.rates
import math
import numpy as np

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.exceptions import CurveError
from quantpricer.curves.interpolation import (
    LinearInterpolator,
    LogLinearInterpolator,
    CubicSplineInterpolator,
    FlatForwardInterpolator,
    LinearZeroInterpolator,
    MonotoneCubicInterpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
    DEFAULT_LONG_END_EXTRAPOLATION,
)


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def simple_data():
    """Simple linear test data."""
    x = [1.0, 2.0, 5.0, 10.0]
    y = [1.0, 0.9, 0.7, 0.5]
    return x, y


@pytest.fixture
def discount_factor_data():
    """Realistic discount factor data."""
    x = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    # DFs at ~4% rate
    y = [1.0, 0.98, 0.96, 0.92, 0.82, 0.67]
    return x, y


# =============================================================================
# Tests: Default Extrapolation Settings
# =============================================================================


class TestDefaultExtrapolation:
    """Test default extrapolation settings."""

    def test_default_short_end_is_flat(self):
        """Default short end extrapolation should be FLAT."""
        assert DEFAULT_SHORT_END_EXTRAPOLATION == ExtrapolationMethod.FLAT

    def test_default_long_end_is_flat(self):
        """Default long end extrapolation should be FLAT."""
        assert DEFAULT_LONG_END_EXTRAPOLATION == ExtrapolationMethod.FLAT

    def test_linear_uses_defaults(self, simple_data):
        """LinearInterpolator should use default extrapolation."""
        x, y = simple_data
        interp = LinearInterpolator(x, y)
        assert interp.short_end_extrapolation == ExtrapolationMethod.FLAT
        assert interp.long_end_extrapolation == ExtrapolationMethod.FLAT

    def test_log_linear_long_end_is_linear(self, discount_factor_data):
        """LogLinearInterpolator defaults to LINEAR at long end."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)
        assert interp.short_end_extrapolation == ExtrapolationMethod.FLAT
        assert interp.long_end_extrapolation == ExtrapolationMethod.LINEAR

    def test_flat_forward_long_end_is_flat_forward(self, discount_factor_data):
        """FlatForwardInterpolator defaults to FLAT_FORWARD at long end."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)
        assert interp.short_end_extrapolation == ExtrapolationMethod.FLAT
        assert interp.long_end_extrapolation == ExtrapolationMethod.FLAT_FORWARD


# =============================================================================
# Tests: FLAT Extrapolation
# =============================================================================


class TestFlatExtrapolation:
    """Test FLAT extrapolation behavior."""

    def test_linear_flat_short_end(self, simple_data):
        """Linear with FLAT should return first value at short end."""
        x, y = simple_data
        interp = LinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT,
        )
        assert interp(0.5) == y[0]
        assert interp(0.0) == y[0]
        assert interp(-1.0) == y[0]

    def test_linear_flat_long_end(self, simple_data):
        """Linear with FLAT should return last value at long end."""
        x, y = simple_data
        interp = LinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT,
        )
        assert interp(15.0) == y[-1]
        assert interp(20.0) == y[-1]

    def test_log_linear_flat_short_end(self, discount_factor_data):
        """LogLinear with FLAT should return first value at short end."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT,
        )
        assert interp(-1.0) == y[0]

    def test_cubic_flat_extrapolation(self, discount_factor_data):
        """CubicSpline with FLAT should return boundary values."""
        x, y = discount_factor_data
        interp = CubicSplineInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT,
            long_end_extrapolation=ExtrapolationMethod.FLAT,
        )
        assert interp(-1.0) == y[0]
        assert interp(20.0) == y[-1]


# =============================================================================
# Tests: LINEAR Extrapolation
# =============================================================================


class TestLinearExtrapolation:
    """Test LINEAR extrapolation behavior."""

    def test_linear_slope_extension_long_end(self, simple_data):
        """LINEAR extrapolation should extend using last segment slope."""
        x, y = simple_data
        interp = LinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.LINEAR,
        )

        # Calculate expected slope of last segment
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])

        # Extrapolate to t=15
        expected_15 = y[-1] + slope * (15.0 - x[-1])
        assert interp(15.0) == pytest.approx(expected_15, rel=1e-6)

    def test_log_linear_slope_extension(self, discount_factor_data):
        """LogLinear LINEAR extrapolation extends in log space."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.LINEAR,
        )

        # Value should continue decreasing beyond last point
        val_10 = interp(10.0)
        val_15 = interp(15.0)
        assert val_15 < val_10

    def test_monotone_cubic_linear_extension(self, discount_factor_data):
        """MonotoneCubic LINEAR extrapolation uses last slope."""
        x, y = discount_factor_data
        interp = MonotoneCubicInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.LINEAR,
        )

        # Value should be defined beyond last point
        val_15 = interp(15.0)
        assert val_15 is not None
        assert np.isfinite(val_15)


# =============================================================================
# Tests: FLAT_FORWARD Extrapolation
# =============================================================================


class TestFlatForwardExtrapolation:
    """Test FLAT_FORWARD extrapolation behavior."""

    def test_flat_forward_constant_forward_rate(self, discount_factor_data):
        """FLAT_FORWARD should extend with constant forward rate."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD,
        )

        # Forward rate at last segment
        last_fwd = interp.forward_rate(10.0)

        # Extrapolated values should use this forward rate
        val_10 = interp(10.0)
        val_15 = interp(15.0)

        # DF(15) = DF(10) * exp(-f * 5)
        expected_15 = val_10 * math.exp(-last_fwd * 5.0)
        assert val_15 == pytest.approx(expected_15, rel=1e-6)


# =============================================================================
# Tests: NONE Extrapolation (Error on Out of Bounds)
# =============================================================================


class TestNoneExtrapolation:
    """Test NONE extrapolation behavior (should raise errors)."""

    def test_linear_none_short_end_raises(self, simple_data):
        """NONE extrapolation should raise CurveError at short end."""
        x, y = simple_data
        interp = LinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.NONE,
        )

        with pytest.raises(CurveError) as exc_info:
            interp(0.5)
        assert "below curve domain" in str(exc_info.value)

    def test_linear_none_long_end_raises(self, simple_data):
        """NONE extrapolation should raise CurveError at long end."""
        x, y = simple_data
        interp = LinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.NONE,
        )

        with pytest.raises(CurveError) as exc_info:
            interp(15.0)
        assert "above curve domain" in str(exc_info.value)

    def test_log_linear_none_raises(self, discount_factor_data):
        """LogLinear NONE extrapolation should raise CurveError."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.NONE,
            long_end_extrapolation=ExtrapolationMethod.NONE,
        )

        with pytest.raises(CurveError):
            interp(-1.0)

        with pytest.raises(CurveError):
            interp(20.0)


# =============================================================================
# Tests: All Interpolators Support Extrapolation Interface
# =============================================================================


class TestInterpolatorInterface:
    """Test that all interpolators implement the extrapolation interface."""

    @pytest.fixture
    def interpolators(self, discount_factor_data):
        """Create all interpolator types."""
        x, y = discount_factor_data
        return [
            LinearInterpolator(x, y),
            LogLinearInterpolator(x, y),
            CubicSplineInterpolator(x, y),
            FlatForwardInterpolator(x, y),
            LinearZeroInterpolator(x, y),
            MonotoneCubicInterpolator(x, y),
        ]

    def test_all_have_x_min_x_max(self, interpolators):
        """All interpolators should have x_min and x_max properties."""
        for interp in interpolators:
            assert hasattr(interp, 'x_min')
            assert hasattr(interp, 'x_max')
            assert interp.x_min < interp.x_max

    def test_all_have_extrapolation_properties(self, interpolators):
        """All interpolators should have extrapolation properties."""
        for interp in interpolators:
            assert hasattr(interp, 'short_end_extrapolation')
            assert hasattr(interp, 'long_end_extrapolation')
            assert isinstance(interp.short_end_extrapolation, ExtrapolationMethod)
            assert isinstance(interp.long_end_extrapolation, ExtrapolationMethod)

    def test_all_accept_extrapolation_params(self, discount_factor_data):
        """All interpolators should accept extrapolation parameters."""
        x, y = discount_factor_data

        interp_classes = [
            LinearInterpolator,
            LogLinearInterpolator,
            CubicSplineInterpolator,
            FlatForwardInterpolator,
            LinearZeroInterpolator,
            MonotoneCubicInterpolator,
        ]

        for cls in interp_classes:
            # Should not raise
            interp = cls(
                x, y,
                short_end_extrapolation=ExtrapolationMethod.FLAT,
                long_end_extrapolation=ExtrapolationMethod.LINEAR,
            )
            assert interp.short_end_extrapolation == ExtrapolationMethod.FLAT

    def test_all_handle_extrapolation(self, interpolators):
        """All interpolators should handle extrapolation without error."""
        for interp in interpolators:
            # Short end
            val_short = interp(interp.x_min - 1.0)
            assert np.isfinite(val_short)

            # Long end
            val_long = interp(interp.x_max + 5.0)
            assert np.isfinite(val_long)


# =============================================================================
# Tests: Discount Curve Specific Behavior
# =============================================================================


class TestDiscountCurveExtrapolation:
    """Test extrapolation specific to discount factor curves."""

    def test_df_stays_positive_at_long_end(self, discount_factor_data):
        """Discount factors should remain positive under extrapolation."""
        x, y = discount_factor_data

        for cls in [LogLinearInterpolator, FlatForwardInterpolator]:
            interp = cls(x, y)

            for t in [15.0, 20.0, 30.0, 50.0]:
                df = interp(t)
                assert df > 0, f"{cls.__name__} produced negative DF at t={t}"

    def test_df_decreases_with_positive_rates(self, discount_factor_data):
        """DFs should decrease with positive rates under LINEAR/FLAT_FORWARD."""
        x, y = discount_factor_data

        for cls in [LogLinearInterpolator, FlatForwardInterpolator]:
            interp = cls(x, y)

            # Should decrease
            df_10 = interp(10.0)
            df_20 = interp(20.0)
            df_30 = interp(30.0)

            assert df_20 < df_10
            assert df_30 < df_20
