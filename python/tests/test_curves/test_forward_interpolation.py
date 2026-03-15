"""
Tests for FlatForwardInterpolator coverage.

These tests specifically target the missing coverage lines:
- Lines 54, 56: Validation errors (mismatched lengths, too few points)
- Line 69: Forward rate edge case when dt <= 0 or y values <= 0
- Lines 94-100: Short-end extrapolation with FLAT_FORWARD and LINEAR methods
- Line 105: Long-end extrapolation with FLAT method
- Line 114: Long-end extrapolation fallback (else branch)
- Line 119: Derivative when x <= x_min
- Line 122: Derivative when x >= x_max
- Line 134: forward_rate when x <= x[0]
"""

import math
import pytest

pytestmark = pytest.mark.rates

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.curves.interpolation.forward import FlatForwardInterpolator


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def standard_discount_factors():
    """Standard discount factors for testing."""
    x = [0.0, 0.5, 1.0, 2.0, 5.0]
    # DFs consistent with ~5% rate
    y = [1.0, 0.9753, 0.9512, 0.9048, 0.7788]
    return x, y


@pytest.fixture
def discount_factors_at_zero_start():
    """Discount factors starting exactly at t=0."""
    x = [0.0, 1.0, 2.0]
    y = [1.0, 0.95, 0.90]
    return x, y


# =============================================================================
# TESTS: Validation Errors (Lines 54, 56)
# =============================================================================


class TestFlatForwardValidation:
    """Tests for validation errors in FlatForwardInterpolator."""

    def test_mismatched_lengths_raises_error(self):
        """Test that mismatched x and y lengths raise ValueError (line 54)."""
        with pytest.raises(ValueError, match="x and y must have same length"):
            FlatForwardInterpolator([0.0, 1.0, 2.0], [1.0, 0.95])

    def test_too_few_points_raises_error(self):
        """Test that fewer than 2 points raises ValueError (line 56)."""
        with pytest.raises(ValueError, match="Need at least 2 points"):
            FlatForwardInterpolator([1.0], [0.95])

    def test_empty_arrays_raises_error(self):
        """Test that empty arrays raise ValueError."""
        with pytest.raises(ValueError):
            FlatForwardInterpolator([], [])


# =============================================================================
# TESTS: Forward Calculation Edge Cases (Line 69)
# =============================================================================


class TestFlatForwardEdgeCases:
    """Tests for edge cases in forward rate calculation."""

    def test_zero_y_values_give_zero_forward(self):
        """Test that zero y values result in zero forward rate (line 69)."""
        # y[1] = 0 should cause fwd = 0.0 for that segment
        x = [0.0, 1.0, 2.0]
        y = [1.0, 0.0, 0.5]  # zero value in middle

        interp = FlatForwardInterpolator(x, y)

        # The first forward (between y[0]=1.0 and y[1]=0.0) should be 0.0
        # because y[1] <= 0 triggers the else branch
        assert interp._forwards[0] == 0.0

    def test_negative_y_values_give_zero_forward(self):
        """Test that negative y values result in zero forward rate (line 69)."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, -0.5, 0.5]  # negative value in middle

        interp = FlatForwardInterpolator(x, y)

        # Negative y value should trigger fwd = 0.0
        assert interp._forwards[0] == 0.0

    def test_equal_time_points_give_zero_forward(self):
        """Test that equal time points (dt=0) result in zero forward rate (line 69)."""
        x = [0.0, 0.0, 1.0]  # duplicate time point
        y = [1.0, 0.95, 0.90]

        interp = FlatForwardInterpolator(x, y)

        # dt = 0 should trigger fwd = 0.0
        assert interp._forwards[0] == 0.0


# =============================================================================
# TESTS: Short-End Extrapolation (Lines 94-100)
# =============================================================================


class TestFlatForwardShortEndExtrapolation:
    """Tests for short-end extrapolation methods."""

    def test_short_end_flat_forward_extrapolation(self, standard_discount_factors):
        """Test FLAT_FORWARD extrapolation at short end (lines 94-97)."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        # Extrapolate before first point
        t_before = -0.5
        result = interp(t_before)

        # With FLAT_FORWARD, DF(t) = DF(t0) * exp(-f0 * (t - t0))
        # For t < t0, this should increase the DF (since (t - t0) is negative)
        expected = y[0] * math.exp(-interp._forwards[0] * (t_before - x[0]))
        assert abs(result - expected) < 1e-10

    def test_short_end_linear_extrapolation_returns_flat(self, standard_discount_factors):
        """Test LINEAR extrapolation at short end returns flat value (lines 98-100)."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.LINEAR
        )

        # LINEAR at short end falls through to FLAT behavior
        result = interp(-0.5)
        assert result == y[0]

    def test_short_end_flat_extrapolation(self, standard_discount_factors):
        """Test FLAT extrapolation at short end."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT
        )

        result = interp(-1.0)
        assert result == y[0]


# =============================================================================
# TESTS: Long-End Extrapolation (Lines 105, 114)
# =============================================================================


class TestFlatForwardLongEndExtrapolation:
    """Tests for long-end extrapolation methods."""

    def test_long_end_flat_extrapolation(self, standard_discount_factors):
        """Test FLAT extrapolation at long end (line 105)."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT
        )

        result = interp(10.0)  # Beyond last point at 5.0
        assert result == y[-1]

    def test_long_end_none_extrapolation_raises_error(self, standard_discount_factors):
        """Test NONE extrapolation at long end raises CurveError."""
        from quantpricer.core.exceptions import CurveError
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.NONE
        )

        # NONE raises CurveError from base class before reaching _extrapolate_long
        with pytest.raises(CurveError, match="above curve domain"):
            interp(10.0)

    def test_long_end_flat_forward_extrapolation(self, standard_discount_factors):
        """Test FLAT_FORWARD extrapolation at long end."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        t_after = 10.0
        result = interp(t_after)

        # Should continue with last forward rate
        expected = y[-1] * math.exp(-interp._forwards[-1] * (t_after - x[-1]))
        assert abs(result - expected) < 1e-10

    def test_long_end_linear_extrapolation_uses_flat_forward(self, standard_discount_factors):
        """Test LINEAR extrapolation at long end uses flat forward behavior."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.LINEAR
        )

        t_after = 10.0
        result = interp(t_after)

        # LINEAR for flat forward interpolator uses flat forward extension
        expected = y[-1] * math.exp(-interp._forwards[-1] * (t_after - x[-1]))
        assert abs(result - expected) < 1e-10

    def test_extrapolate_long_fallback_else_branch(self, standard_discount_factors):
        """Test _extrapolate_long else branch (line 114) - defensive code path.

        This tests the else branch in _extrapolate_long which is defensive code.
        Normally, NONE extrapolation raises in the base class __call__ before
        reaching _extrapolate_long. We test by directly calling the internal method.
        """
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.NONE
        )

        # Directly call _extrapolate_long to reach the else branch (line 114)
        # This bypasses the base class __call__ which would raise CurveError
        result = interp._extrapolate_long(10.0)

        # The else branch returns y[-1]
        assert result == y[-1]


# =============================================================================
# TESTS: Derivative Edge Cases (Lines 119, 122)
# =============================================================================


class TestFlatForwardDerivative:
    """Tests for derivative calculation edge cases."""

    def test_derivative_at_or_below_x_min_returns_zero(self, standard_discount_factors):
        """Test derivative returns 0 when x <= x_min (line 119)."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # Exactly at x_min
        assert interp.derivative(x[0]) == 0.0

        # Below x_min
        assert interp.derivative(-1.0) == 0.0

    def test_derivative_at_or_above_x_max(self, standard_discount_factors):
        """Test derivative when x >= x_max uses last forward (line 122)."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # At x_max
        deriv_at_max = interp.derivative(x[-1])
        df_at_max = interp(x[-1])
        expected = -interp._forwards[-1] * df_at_max
        assert abs(deriv_at_max - expected) < 1e-10

        # Beyond x_max
        t_beyond = 10.0
        deriv_beyond = interp.derivative(t_beyond)
        df_beyond = interp(t_beyond)
        expected_beyond = -interp._forwards[-1] * df_beyond
        assert abs(deriv_beyond - expected_beyond) < 1e-10

    def test_derivative_consistent_with_numerical(self, standard_discount_factors):
        """Test derivative is consistent with numerical differentiation."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # Test at various interior points
        for t in [0.25, 0.75, 1.5, 3.0]:
            eps = 1e-7
            numerical = (interp(t + eps) - interp(t - eps)) / (2 * eps)
            analytical = interp.derivative(t)
            assert abs(numerical - analytical) < 1e-5


# =============================================================================
# TESTS: Forward Rate Edge Cases (Line 134)
# =============================================================================


class TestFlatForwardForwardRate:
    """Tests for forward_rate method edge cases."""

    def test_forward_rate_at_or_below_x_min(self, standard_discount_factors):
        """Test forward_rate when x <= x[0] returns first forward (line 134)."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # Exactly at x_min
        fwd_at_min = interp.forward_rate(x[0])
        assert fwd_at_min == interp._forwards[0]

        # Below x_min
        fwd_below = interp.forward_rate(-1.0)
        assert fwd_below == interp._forwards[0]

    def test_forward_rate_at_or_above_x_max(self, standard_discount_factors):
        """Test forward_rate when x >= x[-1] returns last forward."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # Exactly at x_max
        fwd_at_max = interp.forward_rate(x[-1])
        assert fwd_at_max == interp._forwards[-1]

        # Beyond x_max
        fwd_beyond = interp.forward_rate(10.0)
        assert fwd_beyond == interp._forwards[-1]

    def test_forward_rate_piecewise_constant(self, standard_discount_factors):
        """Test forward rate is constant within each segment."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        # Within first segment
        fwd1 = interp.forward_rate(0.1)
        fwd2 = interp.forward_rate(0.4)
        assert abs(fwd1 - fwd2) < 1e-10

        # Within second segment
        fwd3 = interp.forward_rate(0.6)
        fwd4 = interp.forward_rate(0.9)
        assert abs(fwd3 - fwd4) < 1e-10


# =============================================================================
# TESTS: Combined Scenarios
# =============================================================================


class TestFlatForwardCombinedScenarios:
    """Integration tests combining multiple features."""

    def test_full_extrapolation_chain(self, standard_discount_factors):
        """Test complete extrapolation from short end through long end."""
        x, y = standard_discount_factors

        interp = FlatForwardInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD,
            long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        # Test continuity at short end boundary
        val_at_min = interp(x[0])
        val_just_below = interp(x[0] - 0.001)
        assert abs(val_at_min - val_just_below) < 0.001

        # Test continuity at long end boundary
        val_at_max = interp(x[-1])
        val_just_above = interp(x[-1] + 0.001)
        assert abs(val_at_max - val_just_above) < 0.001

    def test_properties_x_min_x_max(self, standard_discount_factors):
        """Test x_min and x_max properties."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        assert interp.x_min == x[0]
        assert interp.x_max == x[-1]

    def test_interpolation_at_all_nodes(self, standard_discount_factors):
        """Test interpolation exactly reproduces node values."""
        x, y = standard_discount_factors
        interp = FlatForwardInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_all_extrapolation_method_combinations(self, standard_discount_factors):
        """Test various combinations of short and long end extrapolation."""
        from quantpricer.core.exceptions import CurveError
        x, y = standard_discount_factors

        methods = [
            ExtrapolationMethod.FLAT,
            ExtrapolationMethod.FLAT_FORWARD,
            ExtrapolationMethod.LINEAR,
            ExtrapolationMethod.NONE,
        ]

        for short_method in methods:
            for long_method in methods:
                interp = FlatForwardInterpolator(
                    x, y,
                    short_end_extrapolation=short_method,
                    long_end_extrapolation=long_method
                )

                # Test short end - NONE should raise, others should work
                if short_method == ExtrapolationMethod.NONE:
                    with pytest.raises(CurveError, match="below curve domain"):
                        interp(-0.5)
                else:
                    val_before = interp(-0.5)
                    assert isinstance(val_before, float)

                # Test long end - NONE should raise, others should work
                if long_method == ExtrapolationMethod.NONE:
                    with pytest.raises(CurveError, match="above curve domain"):
                        interp(10.0)
                else:
                    val_after = interp(10.0)
                    assert isinstance(val_after, float)

                # Interior points should always work
                val_middle = interp(2.5)
                assert isinstance(val_middle, float)
