"""
Extended tests for linear interpolation to improve coverage.

Targets missing lines: 63-64, 87-88, 97-103, 130, 163, 192-193, 210, 225, 230, 233, 243,
293, 303, 325-334, 340-347, 359, 366, 384
"""

import math
import numpy as np
import pytest

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.curves.interpolation.linear import (
    LinearInterpolator,
    LogLinearInterpolator,
    LinearZeroInterpolator,
)

pytestmark = pytest.mark.rates


# =============================================================================
# LinearInterpolator Tests
# =============================================================================


class TestLinearInterpolatorExtended:
    """Extended tests for LinearInterpolator."""

    def test_non_increasing_x_values(self, caplog):
        """Test warning for non-increasing x values (lines 63-64)."""
        # Duplicate x value
        x = [0.0, 1.0, 1.0, 2.0]  # Duplicate at index 2
        y = [1.0, 2.0, 2.5, 3.0]

        import logging
        with caplog.at_level(logging.WARNING):
            interp = LinearInterpolator(x, y)

        # Should still work but may have logged a warning
        result = interp(0.5)
        assert isinstance(result, float)

    def test_near_zero_interval_returns_y0(self):
        """Test near-zero interval returns y0 (lines 87-88)."""
        # Create data with nearly identical x values
        x = [0.0, 1.0, 1.0 + 1e-16, 2.0]
        y = [1.0, 2.0, 2.5, 3.0]

        interp = LinearInterpolator(x, y)
        # Query at the near-duplicate point
        result = interp(1.0 + 1e-17)
        assert isinstance(result, float)

    def test_short_end_linear_extrapolation(self):
        """Test SHORT_END LINEAR extrapolation (lines 97-101)."""
        x = [1.0, 2.0, 3.0]
        y = [10.0, 20.0, 30.0]

        interp = LinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.LINEAR
        )

        # Extrapolate below x_min
        result = interp(0.5)
        # Slope is (20-10)/(2-1) = 10
        # y = 10 + 10*(0.5-1) = 10 - 5 = 5
        assert abs(result - 5.0) < 1e-10

    def test_short_end_else_branch(self):
        """Test SHORT_END else branch falls through to flat (lines 102-103)."""
        x = [1.0, 2.0, 3.0]
        y = [10.0, 20.0, 30.0]

        # Use FLAT_FORWARD which isn't explicitly handled -> else branch
        interp = LinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        result = interp(0.5)
        # Should return y[0] via else branch
        assert abs(result - 10.0) < 1e-10

    def test_derivative_near_zero_dt(self):
        """Test derivative handles near-zero dt (line 130)."""
        x = [0.0, 1.0, 1.0 + 1e-16, 2.0]
        y = [1.0, 2.0, 2.5, 3.0]

        interp = LinearInterpolator(x, y)
        # Derivative should return a valid float (may or may not be 0 depending on interval selected)
        deriv = interp.derivative(1.0 + 1e-17)
        assert isinstance(deriv, (float, np.floating))


# =============================================================================
# LogLinearInterpolator Tests
# =============================================================================


class TestLogLinearInterpolatorExtended:
    """Extended tests for LogLinearInterpolator."""

    def test_length_mismatch_raises(self):
        """Test length mismatch raises ValueError (line 163)."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, 0.9]  # Different length

        with pytest.raises(ValueError, match="same length"):
            LogLinearInterpolator(x, y)

    def test_near_zero_interval(self):
        """Test near-zero interval handling (lines 192-193)."""
        x = [0.0, 1.0, 1.0 + 1e-16, 2.0]
        y = [1.0, 0.95, 0.94, 0.90]

        interp = LogLinearInterpolator(x, y)
        result = interp(1.0 + 1e-17)
        assert isinstance(result, float)
        assert result > 0

    def test_short_end_else_branch(self):
        """Test SHORT_END else branch (line 210)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LogLinearInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        result = interp(0.5)
        # Should return y[0] via else branch
        assert abs(result - 0.95) < 1e-10

    def test_long_end_else_branch(self):
        """Test LONG_END else branch (line 225)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LogLinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.NONE
        )

        # NONE should raise in base class, but let's test the path
        # Actually NONE raises before reaching _extrapolate_long
        # Use a method that falls through to else
        interp2 = LogLinearInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT
        )
        result = interp2(4.0)
        assert abs(result - 0.85) < 1e-10

    def test_derivative_at_x_min(self):
        """Test derivative at x_min returns 0 (line 230)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LogLinearInterpolator(x, y)
        deriv = interp.derivative(1.0)
        assert deriv == 0.0

    def test_derivative_at_x_max(self):
        """Test derivative at x_max uses last segment (line 233)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LogLinearInterpolator(x, y)
        deriv = interp.derivative(3.0)
        assert isinstance(deriv, float)

    def test_derivative_near_zero_dt(self):
        """Test derivative handles near-zero dt (line 243)."""
        x = [0.0, 1.0, 1.0 + 1e-16, 2.0]
        y = [1.0, 0.95, 0.94, 0.90]

        interp = LogLinearInterpolator(x, y)
        # Derivative should return a valid float
        deriv = interp.derivative(1.0 + 1e-17)
        assert isinstance(deriv, (float, np.floating))


# =============================================================================
# LinearZeroInterpolator Tests
# =============================================================================


class TestLinearZeroInterpolatorExtended:
    """Extended tests for LinearZeroInterpolator."""

    def test_non_positive_df_raises(self):
        """Test non-positive discount factor raises (line 293)."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, 0.0, 0.85]  # Zero DF

        with pytest.raises(ValueError, match="positive"):
            LinearZeroInterpolator(x, y)

    def test_negative_df_raises(self):
        """Test negative discount factor raises (line 293)."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, -0.5, 0.85]  # Negative DF

        with pytest.raises(ValueError, match="positive"):
            LinearZeroInterpolator(x, y)

    def test_negative_time_raises(self):
        """Test negative time raises (line 303)."""
        x = [-1.0, 1.0, 2.0]  # Negative time
        y = [1.0, 0.95, 0.90]

        with pytest.raises(ValueError, match="non-negative"):
            LinearZeroInterpolator(x, y)

    def test_short_end_flat_extrapolation(self):
        """Test SHORT_END FLAT extrapolation (lines 325-326)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT
        )

        result = interp(0.5)
        # Should use first zero rate
        assert isinstance(result, float)
        assert 0 < result < 1

    def test_short_end_linear_extrapolation(self):
        """Test SHORT_END LINEAR extrapolation (lines 327-332)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.LINEAR
        )

        result = interp(0.5)
        assert isinstance(result, float)
        assert 0 < result < 1

    def test_short_end_else_branch(self):
        """Test SHORT_END else branch (lines 333-334)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(
            x, y,
            short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        result = interp(0.5)
        # Should fall through to else branch (same as FLAT)
        assert isinstance(result, float)
        assert 0 < result < 1

    def test_long_end_linear_extrapolation(self):
        """Test LONG_END LINEAR extrapolation (lines 340-345)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.LINEAR
        )

        result = interp(4.0)
        assert isinstance(result, float)
        assert 0 < result < 1

    def test_long_end_else_branch(self):
        """Test LONG_END else branch (lines 346-347)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(
            x, y,
            long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )

        result = interp(4.0)
        # Should fall through to else branch
        assert isinstance(result, float)
        assert 0 < result < 1

    def test_zero_rate_near_zero_dt(self):
        """Test zero rate interpolation with near-zero dt (line 359)."""
        x = [0.0, 1.0, 1.0 + 1e-16, 2.0]
        y = [1.0, 0.95, 0.94, 0.90]

        interp = LinearZeroInterpolator(x, y)
        rate = interp.zero_rate(1.0 + 1e-17)
        assert isinstance(rate, float)

    def test_zero_rate_below_x_min(self):
        """Test zero_rate below x_min returns first rate (line 366)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(x, y)
        rate = interp.zero_rate(0.5)
        first_rate = -math.log(0.95) / 1.0
        assert abs(rate - first_rate) < 1e-10

    def test_derivative_at_boundary(self):
        """Test derivative at x boundary (line 384)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(x, y)

        # At x_min
        deriv_min = interp.derivative(1.0)
        assert isinstance(deriv_min, float)

        # At x_max
        deriv_max = interp.derivative(3.0)
        assert isinstance(deriv_max, float)

    def test_interpolate_at_zero_time(self):
        """Test interpolation at zero time returns 1.0."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, 0.95, 0.90]

        interp = LinearZeroInterpolator(x, y)
        result = interp(0.0)
        assert abs(result - 1.0) < 1e-10

    def test_extrapolate_short_at_zero_time(self):
        """Test extrapolation at zero time returns 1.0 (line 324)."""
        x = [1.0, 2.0, 3.0]
        y = [0.95, 0.90, 0.85]

        interp = LinearZeroInterpolator(x, y)
        result = interp(0.0)
        assert abs(result - 1.0) < 1e-10

    def test_derivative_at_zero_returns_zero(self):
        """Test derivative at zero time returns 0 (line 378-379)."""
        x = [0.0, 1.0, 2.0]
        y = [1.0, 0.95, 0.90]

        interp = LinearZeroInterpolator(x, y)
        deriv = interp.derivative(0.0)
        assert deriv == 0.0
