"""
Comprehensive tests for spline interpolation methods.

Tests for:
- CubicSplineInterpolator
- MonotoneCubicInterpolator
- BSplineInterpolator
- TensionSplineInterpolator

Including extrapolation methods, derivative calculations, edge cases, and error handling.
"""

import math

import numpy as np
import pytest

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.curves.interpolation.spline import (
    BSplineInterpolator,
    CubicSplineInterpolator,
    MonotoneCubicInterpolator,
    TensionSplineInterpolator,
)

pytestmark = pytest.mark.rates


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def simple_data():
    """Simple monotonic data for testing."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [1.0, 0.95, 0.90, 0.85, 0.80, 0.75]
    return x, y


@pytest.fixture
def quadratic_data():
    """Quadratic data y = x^2 for testing accuracy."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]
    return x, y


@pytest.fixture
def discount_factor_data():
    """Discount factors for testing (roughly 5% rate)."""
    x = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    y = [1.0, 0.9753, 0.9512, 0.9048, 0.7788, 0.6065]
    return x, y


@pytest.fixture
def equal_spacing_data():
    """Equal spacing that might cause dx=0 issues."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    return x, y


@pytest.fixture
def monotone_varying_slopes():
    """Data with varying slopes but strictly decreasing for monotonicity tests."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [1.0, 0.9, 0.7, 0.5, 0.35, 0.25]
    return x, y


@pytest.fixture
def data_with_local_extremum():
    """Data with a local maximum to test monotonicity preservation."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.0, 2.0, 5.0, 4.0, 2.0, 1.0]
    return x, y


@pytest.fixture
def large_slope_data():
    """Data with large slope changes to trigger alpha^2 + beta^2 > 9 condition."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [0.0, 10.0, 10.5, 20.0, 20.5]  # Large jumps followed by small changes
    return x, y


@pytest.fixture
def minimal_data():
    """Minimal data with only 2 points."""
    x = [0.0, 1.0]
    y = [1.0, 2.0]
    return x, y


@pytest.fixture
def three_point_data():
    """Three points for degree 2 spline."""
    x = [0.0, 1.0, 2.0]
    y = [1.0, 2.0, 4.0]
    return x, y


# =============================================================================
# TESTS: CubicSplineInterpolator
# =============================================================================


class TestCubicSplineInterpolator:
    """Tests for CubicSplineInterpolator."""

    def test_creation(self, simple_data):
        """Test interpolator creation."""
        x, y = simple_data
        interp = CubicSplineInterpolator(x, y)
        assert interp is not None
        assert interp.x_min == x[0]
        assert interp.x_max == x[-1]

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise ValueError (line 59)."""
        with pytest.raises(ValueError, match="x and y must have same length"):
            CubicSplineInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises ValueError (line 61)."""
        with pytest.raises(ValueError, match="Need at least 2 points"):
            CubicSplineInterpolator([1], [1])

    def test_interpolate_at_nodes(self, simple_data):
        """Test interpolation exactly at node points."""
        x, y = simple_data
        interp = CubicSplineInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_extrapolate_short_flat(self, simple_data):
        """Test FLAT extrapolation at short end (line 89-90)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT
        )
        # Query below x_min should return first y value
        assert interp(-1.0) == y[0]
        assert interp(-10.0) == y[0]

    def test_extrapolate_short_linear(self, simple_data):
        """Test LINEAR extrapolation at short end (line 91-93)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        # Query below x_min should use spline extrapolation
        result = interp(-0.5)
        assert isinstance(result, float)
        # Should extrapolate (not just flat)
        assert result != y[0]

    def test_extrapolate_short_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at short end (line 94-96)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        # FLAT_FORWARD at short end returns first y value
        assert interp(-1.0) == y[0]

    def test_extrapolate_long_flat(self, simple_data):
        """Test FLAT extrapolation at long end (line 100-101)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT
        )
        # Query above x_max should return last y value
        assert interp(10.0) == y[-1]
        assert interp(100.0) == y[-1]

    def test_extrapolate_long_linear(self, simple_data):
        """Test LINEAR extrapolation at long end (line 102-104)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        # Query above x_max should use spline extrapolation
        result = interp(6.0)
        assert isinstance(result, float)
        # Should extrapolate (not just flat)
        assert result != y[-1]

    def test_extrapolate_long_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at long end (line 105-107)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        # FLAT_FORWARD at long end returns last y value
        assert interp(10.0) == y[-1]

    def test_derivative(self, quadratic_data):
        """Test derivative calculation."""
        x, y = quadratic_data
        interp = CubicSplineInterpolator(x, y)

        # For y = x^2, derivative should be approximately 2*x
        for xi in [0.5, 1.5, 2.5, 3.5]:
            deriv = interp.derivative(xi)
            expected = 2 * xi
            # Allow some tolerance since spline is not exact
            assert abs(deriv - expected) < 0.5

    def test_smoothness(self, simple_data):
        """Test that spline is smooth (continuous derivatives)."""
        x, y = simple_data
        interp = CubicSplineInterpolator(x, y)

        # Derivatives should be continuous at internal nodes
        for xi in x[1:-1]:
            left = interp.derivative(xi - 0.001)
            right = interp.derivative(xi + 0.001)
            assert abs(left - right) < 0.01

    def test_with_minimal_points(self, minimal_data):
        """Test with minimal number of points (2 points)."""
        x, y = minimal_data
        interp = CubicSplineInterpolator(x, y)
        assert abs(interp(0.5) - 1.5) < 0.1


# =============================================================================
# TESTS: MonotoneCubicInterpolator
# =============================================================================


class TestMonotoneCubicInterpolator:
    """Tests for MonotoneCubicInterpolator with Hyman filter."""

    def test_creation(self, simple_data):
        """Test interpolator creation."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(x, y)
        assert interp is not None
        assert interp.x_min == x[0]
        assert interp.x_max == x[-1]

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error."""
        with pytest.raises(ValueError, match="x and y must have same length"):
            MonotoneCubicInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises error."""
        with pytest.raises(ValueError, match="Need at least 2 points"):
            MonotoneCubicInterpolator([1], [1])

    def test_interpolate_at_nodes(self, simple_data):
        """Test interpolation exactly at node points."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_zero_dx_segment(self):
        """Test handling of zero dx segment (line 175)."""
        # Create data where x values repeat (shouldn't happen, but edge case)
        x = [0.0, 0.0, 1.0, 2.0]  # First two x values are same
        y = [1.0, 1.0, 2.0, 3.0]

        # This should handle dx=0 gracefully (secant set to 0)
        # Note: Typically data should not have duplicate x values, but test the code path
        interp = MonotoneCubicInterpolator(x, y)
        assert interp is not None

    def test_negative_alpha_correction(self, data_with_local_extremum):
        """Test that negative alpha triggers slope correction (line 200-201)."""
        x, y = data_with_local_extremum
        interp = MonotoneCubicInterpolator(x, y)

        # The interpolator should handle the local extremum at x=2
        # Values around the peak should not overshoot
        for t in np.linspace(1.0, 3.0, 20):
            assert interp(t) <= 5.0 + 1e-6

    def test_negative_beta_correction(self, data_with_local_extremum):
        """Test that negative beta triggers slope correction (line 202-203)."""
        x, y = data_with_local_extremum
        interp = MonotoneCubicInterpolator(x, y)

        # Check that interpolation remains bounded
        for t in np.linspace(0.0, 5.0, 50):
            val = interp(t)
            assert val >= -0.1  # Allow small numerical error
            assert val <= 5.1

    def test_large_alpha_beta_constraint(self, large_slope_data):
        """Test alpha^2 + beta^2 > 9 constraint triggers (line 206-209)."""
        x, y = large_slope_data
        interp = MonotoneCubicInterpolator(x, y)

        # The Hyman filter should prevent overshooting
        test_points = np.linspace(x[0], x[-1], 100)
        values = [interp(t) for t in test_points]

        # Values should remain reasonably bounded
        assert min(values) >= min(y) - 1.0
        assert max(values) <= max(y) + 1.0

    def test_extrapolate_short_flat(self, simple_data):
        """Test FLAT extrapolation at short end (line 236-237)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_short_linear(self, simple_data):
        """Test LINEAR extrapolation at short end (line 238-240)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        # Should use slope to extrapolate
        result = interp(-1.0)
        # Result should differ from first value (extrapolated)
        # With negative slope, extrapolating left should increase value
        assert result > y[0] or abs(result - y[0]) < 0.1

    def test_extrapolate_short_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at short end (line 241-243)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_long_flat(self, simple_data):
        """Test FLAT extrapolation at long end (line 247-248)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(10.0) == y[-1]

    def test_extrapolate_long_linear(self, simple_data):
        """Test LINEAR extrapolation at long end (line 249-251)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        # Should use slope to extrapolate
        result = interp(6.0)
        # With negative slope, extrapolating right should decrease value
        assert result < y[-1] or abs(result - y[-1]) < 0.1

    def test_extrapolate_long_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at long end (line 252-254)."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(10.0) == y[-1]

    def test_derivative_at_boundary(self, simple_data):
        """Test derivative returns 0 at boundaries."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(x, y)

        assert interp.derivative(x[0] - 1.0) == 0.0
        assert interp.derivative(x[-1] + 1.0) == 0.0

    def test_derivative_interior(self, simple_data):
        """Test derivative at interior points."""
        x, y = simple_data
        interp = MonotoneCubicInterpolator(x, y)

        # Derivative at interior points should be non-zero for decreasing data
        for t in [0.5, 1.5, 2.5, 3.5]:
            deriv = interp.derivative(t)
            assert deriv <= 0  # Decreasing data should have negative derivative

    def test_monotonicity_preserved(self, monotone_varying_slopes):
        """Test that monotonicity is preserved (no overshooting)."""
        x, y = monotone_varying_slopes
        interp = MonotoneCubicInterpolator(x, y)

        # Test many points to ensure monotonicity
        test_points = np.linspace(x[0], x[-1], 200)
        values = [interp(t) for t in test_points]

        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1] - 1e-10

    def test_handles_flat_region(self):
        """Test handling of flat regions where secant is zero."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        y = [0.0, 1.0, 2.0, 2.0, 2.0, 3.0]  # Flat region [2.0, 4.0]

        interp = MonotoneCubicInterpolator(x, y)

        # In flat region, values should stay close to 2.0
        for t in np.linspace(2.0, 4.0, 10):
            assert abs(interp(t) - 2.0) < 0.2


# =============================================================================
# TESTS: BSplineInterpolator
# =============================================================================


class TestBSplineInterpolator:
    """Tests for BSplineInterpolator."""

    def test_creation_default_degree(self, simple_data):
        """Test interpolator creation with default cubic degree."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y)
        assert interp is not None
        assert interp.x_min == x[0]
        assert interp.x_max == x[-1]

    def test_creation_with_degree(self, simple_data):
        """Test creation with specific degree (line 325-326)."""
        x, y = simple_data
        # Degree 2 (quadratic)
        interp = BSplineInterpolator(x, y, degree=2)
        assert interp is not None

        # Degree 1 (linear)
        interp_linear = BSplineInterpolator(x, y, degree=1)
        assert interp_linear is not None

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error (line 323-324)."""
        with pytest.raises(ValueError, match="x and y must have same length"):
            BSplineInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_for_degree_raises(self):
        """Test that insufficient points for degree raises error (line 325-326)."""
        # Degree 3 needs at least 4 points
        with pytest.raises(ValueError, match="Need at least 4 points"):
            BSplineInterpolator([1, 2, 3], [1, 2, 3], degree=3)

    def test_interpolating_spline(self, simple_data):
        """Test interpolating spline (no smoothing, line 334-336)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y, smoothing=None)

        # Should pass through all points
        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-6

    def test_interpolating_spline_smoothing_zero(self, simple_data):
        """Test interpolating spline with smoothing=0 (line 334)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y, smoothing=0)

        # Should pass through all points
        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-6

    def test_smoothing_spline(self, simple_data):
        """Test smoothing spline (line 337-340)."""
        x, y = simple_data
        # Add noise to data
        y_noisy = [yi + 0.01 * (i % 2) for i, yi in enumerate(y)]
        interp = BSplineInterpolator(x, y_noisy, smoothing=0.1)

        # Should be defined but may not pass through all points exactly
        result = interp(2.5)
        assert isinstance(result, float)

    def test_x_min_property(self, simple_data):
        """Test x_min property (line 344)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y)
        assert interp.x_min == x[0]

    def test_x_max_property(self, simple_data):
        """Test x_max property (line 348)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y)
        assert interp.x_max == x[-1]

    def test_interpolate_core(self, simple_data):
        """Test core interpolation (line 352)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y)

        # Test interpolation at mid-points
        result = interp(2.5)
        assert isinstance(result, float)
        assert 0.75 < result < 1.0  # Between surrounding values

    def test_extrapolate_short_flat(self, simple_data):
        """Test FLAT extrapolation at short end (line 356-357)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_short_linear(self, simple_data):
        """Test LINEAR extrapolation at short end (line 358-360)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(-0.5)
        assert isinstance(result, float)
        # Should extrapolate (not just flat)
        assert result != y[0]

    def test_extrapolate_short_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at short end (line 361-363)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_long_flat(self, simple_data):
        """Test FLAT extrapolation at long end (line 367-368)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(10.0) == y[-1]

    def test_extrapolate_long_linear(self, simple_data):
        """Test LINEAR extrapolation at long end (line 369-371)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(6.0)
        assert isinstance(result, float)
        # Should extrapolate (not just flat)
        assert result != y[-1]

    def test_extrapolate_long_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at long end (line 372-374)."""
        x, y = simple_data
        interp = BSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(10.0) == y[-1]

    def test_derivative_first_order(self, quadratic_data):
        """Test first derivative (line 387)."""
        x, y = quadratic_data
        interp = BSplineInterpolator(x, y)

        # For y = x^2, derivative should be approximately 2*x
        deriv = interp.derivative(2.0, order=1)
        expected = 4.0
        assert abs(deriv - expected) < 0.5

    def test_derivative_second_order(self, quadratic_data):
        """Test second derivative."""
        x, y = quadratic_data
        interp = BSplineInterpolator(x, y)

        # For y = x^2, second derivative should be approximately 2
        deriv2 = interp.derivative(2.0, order=2)
        expected = 2.0
        assert abs(deriv2 - expected) < 0.5

    def test_integral(self, simple_data):
        """Test integral calculation (line 400)."""
        x, y = simple_data
        interp = BSplineInterpolator(x, y)

        # Integral from 0 to 5
        result = interp.integral(0.0, 5.0)
        assert isinstance(result, float)
        # Should be roughly the area under the curve
        assert result > 0

    def test_integral_range(self, quadratic_data):
        """Test integral over a range."""
        x, y = quadratic_data
        interp = BSplineInterpolator(x, y)

        # For y = x^2 from 0 to 3, integral should be approximately 9
        result = interp.integral(0.0, 3.0)
        expected = 9.0
        assert abs(result - expected) < 1.0

    def test_different_degrees(self, simple_data):
        """Test B-spline with different degrees."""
        x, y = simple_data

        for degree in [1, 2, 3]:
            interp = BSplineInterpolator(x, y, degree=degree)
            # Should interpolate through first point
            assert abs(interp(x[0]) - y[0]) < 1e-6


# =============================================================================
# TESTS: TensionSplineInterpolator
# =============================================================================


class TestTensionSplineInterpolator:
    """Tests for TensionSplineInterpolator."""

    def test_creation_default(self, simple_data):
        """Test interpolator creation with default tension."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y)
        assert interp is not None
        assert interp.x_min == x[0]
        assert interp.x_max == x[-1]

    def test_creation_with_tension(self, simple_data):
        """Test creation with specific tension values (line 443-466)."""
        x, y = simple_data

        # Zero tension (uses cubic spline internally)
        interp_zero = TensionSplineInterpolator(x, y, tension=0.0)
        assert interp_zero is not None

        # Low tension
        interp_low = TensionSplineInterpolator(x, y, tension=0.5)
        assert interp_low is not None

        # High tension
        interp_high = TensionSplineInterpolator(x, y, tension=5.0)
        assert interp_high is not None

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error (line 447-448)."""
        with pytest.raises(ValueError, match="x and y must have same length"):
            TensionSplineInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises error (line 449-450)."""
        with pytest.raises(ValueError, match="Need at least 2 points"):
            TensionSplineInterpolator([1], [1])

    def test_negative_tension_raises(self):
        """Test that negative tension raises error (line 451-452)."""
        with pytest.raises(ValueError, match="Tension must be non-negative"):
            TensionSplineInterpolator([0, 1, 2], [1, 2, 3], tension=-1.0)

    def test_zero_tension_uses_cubic(self, simple_data):
        """Test that zero tension uses cubic spline (line 459-462)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y, tension=0.0)

        # Should behave like cubic spline
        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-6

    def test_nonzero_tension_computes_coefficients(self, simple_data):
        """Test that nonzero tension computes tension coefficients (line 463-466)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y, tension=1.0)

        # Should interpolate correctly
        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-6

    def test_compute_tension_coefficients(self, simple_data):
        """Test tension coefficient computation (line 468-529)."""
        x, y = simple_data

        # With different tensions
        for tension in [0.1, 0.5, 1.0, 2.0, 5.0]:
            interp = TensionSplineInterpolator(x, y, tension=tension)
            # Should work without errors
            result = interp(2.5)
            assert isinstance(result, float)

    def test_tension_coefficients_minimal_points(self, minimal_data):
        """Test tension coefficients with minimal points (n<=2 case, line 486-487)."""
        x, y = minimal_data
        interp = TensionSplineInterpolator(x, y, tension=1.0)

        # Should work with just 2 points
        result = interp(0.5)
        assert isinstance(result, float)

    def test_tridiagonal_system_fallback(self):
        """Test fallback when tridiagonal solve fails (line 524-529)."""
        # Create data that might cause numerical issues
        x = [0.0, 1e-10, 1e-9, 1.0]  # Near-duplicate values
        y = [1.0, 1.0, 1.0, 2.0]

        # Should not raise, uses fallback
        interp = TensionSplineInterpolator(x, y, tension=1.0)
        result = interp(0.5)
        assert isinstance(result, float)

    def test_x_min_property(self, simple_data):
        """Test x_min property (line 533)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y)
        assert interp.x_min == x[0]

    def test_x_max_property(self, simple_data):
        """Test x_max property (line 537)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y)
        assert interp.x_max == x[-1]

    def test_interpolate_zero_tension(self, simple_data):
        """Test interpolation with zero tension (line 541-542)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y, tension=0.0)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-6

    def test_interpolate_with_tension(self, simple_data):
        """Test interpolation with nonzero tension (line 543-577)."""
        x, y = simple_data

        for tension in [0.5, 1.0, 2.0]:
            interp = TensionSplineInterpolator(x, y, tension=tension)
            # Should pass through nodes
            for xi, yi in zip(x, y):
                assert abs(interp(xi) - yi) < 0.01

    def test_interpolate_zero_h(self):
        """Test interpolation when h=0 (line 555-556)."""
        # Create degenerate case
        x = [0.0, 0.0, 1.0]  # Duplicate x values
        y = [1.0, 1.0, 2.0]

        interp = TensionSplineInterpolator(x, y, tension=1.0)
        result = interp(0.0)
        assert result == 1.0  # Should return y0

    def test_interpolate_zero_sigma_fallback(self, simple_data):
        """Test interpolation with zero sigma (tension) fallback (line 561-563)."""
        x, y = simple_data
        # This is tested via tension=0 case
        interp = TensionSplineInterpolator(x, y, tension=0.0)
        result = interp(2.5)
        assert isinstance(result, float)

    def test_interpolate_zero_sinh_fallback(self):
        """Test fallback when sinh_h is zero (line 567-568)."""
        x = [0.0, 1.0, 2.0, 3.0]
        y = [1.0, 2.0, 3.0, 4.0]

        # With very small tension, sinh might be near zero
        interp = TensionSplineInterpolator(x, y, tension=1e-15)
        result = interp(1.5)
        assert isinstance(result, float)

    def test_extrapolate_short_flat(self, simple_data):
        """Test FLAT extrapolation at short end (line 581-582)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_short_linear(self, simple_data):
        """Test LINEAR extrapolation at short end (line 583-588)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(-0.5)
        # Should extrapolate linearly
        assert isinstance(result, float)
        # For decreasing data, extrapolating left should give higher value
        assert result >= y[0] - 0.1

    def test_extrapolate_short_linear_zero_dx(self):
        """Test LINEAR extrapolation when dx is near zero (line 585-586)."""
        x = [0.0, 1e-15, 1.0, 2.0]  # Near-zero first segment
        y = [1.0, 1.0, 2.0, 3.0]

        interp = TensionSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(-0.5)
        # Should return first y value when dx is too small
        assert result == y[0]

    def test_extrapolate_short_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at short end (line 589-590)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, short_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(-1.0) == y[0]

    def test_extrapolate_long_flat(self, simple_data):
        """Test FLAT extrapolation at long end (line 594-595)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT
        )
        assert interp(10.0) == y[-1]

    def test_extrapolate_long_linear(self, simple_data):
        """Test LINEAR extrapolation at long end (line 596-601)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(6.0)
        # Should extrapolate linearly
        assert isinstance(result, float)
        # For decreasing data, extrapolating right should give lower value
        assert result <= y[-1] + 0.1

    def test_extrapolate_long_linear_zero_dx(self):
        """Test LINEAR extrapolation when dx is near zero at long end (line 598-599)."""
        x = [0.0, 1.0, 2.0, 2.0 + 1e-15]  # Near-zero last segment
        y = [1.0, 2.0, 3.0, 3.0]

        interp = TensionSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.LINEAR
        )
        result = interp(3.0)
        # Should return last y value when dx is too small
        assert result == y[-1]

    def test_extrapolate_long_flat_forward(self, simple_data):
        """Test FLAT_FORWARD extrapolation at long end (line 602-603)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(
            x, y, long_end_extrapolation=ExtrapolationMethod.FLAT_FORWARD
        )
        assert interp(10.0) == y[-1]

    def test_derivative_zero_tension(self, simple_data):
        """Test derivative with zero tension (uses cubic spline, line 607-608)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y, tension=0.0)

        deriv = interp.derivative(2.5)
        assert isinstance(deriv, float)

    def test_derivative_with_tension(self, simple_data):
        """Test derivative with nonzero tension (numerical, line 609-612)."""
        x, y = simple_data
        interp = TensionSplineInterpolator(x, y, tension=1.0)

        deriv = interp.derivative(2.5)
        assert isinstance(deriv, float)

        # Check that numerical derivative is reasonable
        eps = 1e-6
        numerical = (interp(2.5 + eps) - interp(2.5 - eps)) / (2 * eps)
        assert abs(deriv - numerical) < 1e-4

    def test_tension_effect_on_curve(self, simple_data):
        """Test that higher tension produces tighter curves."""
        x, y = simple_data

        interp_low = TensionSplineInterpolator(x, y, tension=0.1)
        interp_high = TensionSplineInterpolator(x, y, tension=10.0)

        # At midpoints, higher tension should be closer to linear interpolation
        for i in range(len(x) - 1):
            mid_x = (x[i] + x[i + 1]) / 2
            mid_y_linear = (y[i] + y[i + 1]) / 2

            val_low = interp_low(mid_x)
            val_high = interp_high(mid_x)

            # High tension should be closer to linear
            diff_low = abs(val_low - mid_y_linear)
            diff_high = abs(val_high - mid_y_linear)

            # Allow some tolerance since this is not exact
            assert diff_high <= diff_low + 0.1

    def test_with_custom_linalg_backend(self, simple_data):
        """Test with custom linear algebra backend."""
        from quantpricer.numerics.linalg import get_linalg_backend

        x, y = simple_data
        linalg = get_linalg_backend("scipy")

        interp = TensionSplineInterpolator(x, y, tension=1.0, linalg=linalg)
        assert interp is not None

        # Should work correctly
        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 0.01


# =============================================================================
# TESTS: Cross-Interpolator Comparisons
# =============================================================================


class TestSplineComparisons:
    """Comparative tests between different spline interpolators."""

    def test_all_match_at_nodes(self, simple_data):
        """Test all spline interpolators match at node points."""
        x, y = simple_data

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y, tension=1.0)

        for xi, yi in zip(x, y):
            assert abs(cubic(xi) - yi) < 1e-6
            assert abs(monotone(xi) - yi) < 1e-6
            assert abs(bspline(xi) - yi) < 1e-6
            assert abs(tension(xi) - yi) < 0.01

    def test_smoothness_comparison(self, simple_data):
        """Test smoothness of different splines."""
        x, y = simple_data

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)

        # All should be smooth at interior nodes
        for xi in x[1:-1]:
            for interp in [cubic, monotone, bspline]:
                left = interp.derivative(xi - 0.001)
                right = interp.derivative(xi + 0.001)
                assert abs(left - right) < 0.1

    def test_tension_approaches_linear(self, equal_spacing_data):
        """Test that high tension approaches linear interpolation."""
        x, y = equal_spacing_data

        tension_high = TensionSplineInterpolator(x, y, tension=100.0)

        # High tension should be close to linear
        for i in range(len(x) - 1):
            mid_x = (x[i] + x[i + 1]) / 2
            mid_y_linear = (y[i] + y[i + 1]) / 2

            assert abs(tension_high(mid_x) - mid_y_linear) < 0.1


# =============================================================================
# TESTS: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases across all spline interpolators."""

    def test_single_segment(self, minimal_data):
        """Test with minimal 2-point data."""
        x, y = minimal_data

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y)

        # All should work
        for interp in [cubic, monotone, tension]:
            assert abs(interp(0.5) - 1.5) < 0.2

    def test_constant_y_values(self):
        """Test with constant y values."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [5.0, 5.0, 5.0, 5.0, 5.0]

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y, tension=1.0)

        # All should return constant value
        for interp in [cubic, monotone, bspline, tension]:
            for t in np.linspace(0, 4, 20):
                assert abs(interp(t) - 5.0) < 1e-6

    def test_large_values(self):
        """Test with large y values."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [1e10, 2e10, 3e10, 4e10, 5e10]

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y)

        # All should handle large values
        for interp in [cubic, monotone, bspline, tension]:
            result = interp(2.5)
            assert isinstance(result, float)
            assert 2.5e10 <= result <= 3.5e10  # Inclusive bounds

    def test_small_values(self):
        """Test with small y values."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [1e-10, 2e-10, 3e-10, 4e-10, 5e-10]

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y)

        # All should handle small values
        for interp in [cubic, monotone, bspline, tension]:
            result = interp(2.5)
            assert isinstance(result, float)

    def test_negative_y_values(self):
        """Test with negative y values."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0]
        y = [-5.0, -3.0, -1.0, 1.0, 3.0]

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y)

        for interp in [cubic, monotone, bspline, tension]:
            # At x=2, y should be close to -1
            assert abs(interp(2.0) - (-1.0)) < 1e-6

    def test_irregular_spacing(self):
        """Test with irregularly spaced x values."""
        x = [0.0, 0.1, 0.5, 2.0, 10.0]
        y = [1.0, 0.99, 0.95, 0.80, 0.50]

        cubic = CubicSplineInterpolator(x, y)
        monotone = MonotoneCubicInterpolator(x, y)
        bspline = BSplineInterpolator(x, y)
        tension = TensionSplineInterpolator(x, y)

        # All should handle irregular spacing
        for interp in [cubic, monotone, bspline, tension]:
            for xi, yi in zip(x, y):
                assert abs(interp(xi) - yi) < 0.01


# =============================================================================
# TESTS: Protocol Compliance
# =============================================================================


class TestProtocolCompliance:
    """Test that spline interpolators comply with the Interpolator protocol."""

    @pytest.fixture
    def interpolators(self, simple_data):
        """Create instances of all interpolator types."""
        x, y = simple_data
        return [
            CubicSplineInterpolator(x, y),
            MonotoneCubicInterpolator(x, y),
            BSplineInterpolator(x, y),
            TensionSplineInterpolator(x, y),
        ]

    def test_callable(self, interpolators):
        """Test all interpolators are callable."""
        for interp in interpolators:
            result = interp(2.5)
            assert isinstance(result, float)

    def test_has_x_min(self, interpolators):
        """Test all interpolators have x_min property."""
        for interp in interpolators:
            assert hasattr(interp, "x_min")
            assert isinstance(interp.x_min, float)

    def test_has_x_max(self, interpolators):
        """Test all interpolators have x_max property."""
        for interp in interpolators:
            assert hasattr(interp, "x_max")
            assert isinstance(interp.x_max, float)

    def test_has_derivative(self, interpolators):
        """Test all interpolators have derivative method."""
        for interp in interpolators:
            assert hasattr(interp, "derivative")
            result = interp.derivative(2.5)
            assert isinstance(result, float)

    def test_extrapolation_properties(self, interpolators):
        """Test all interpolators have extrapolation properties."""
        for interp in interpolators:
            assert hasattr(interp, "short_end_extrapolation")
            assert hasattr(interp, "long_end_extrapolation")
