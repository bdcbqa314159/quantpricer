"""
Tests for curve interpolation methods.
"""

import pytest

pytestmark = pytest.mark.rates
import math
import numpy as np

from quantpricer.curves.interpolation import (
    LinearInterpolator,
    LogLinearInterpolator,
    CubicSplineInterpolator,
    FlatForwardInterpolator,
    LinearZeroInterpolator,
    MonotoneCubicInterpolator,
    create_interpolator,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def linear_data():
    """Simple linear data for testing."""
    x = [0.0, 1.0, 2.0, 3.0, 5.0]
    y = [0.0, 1.0, 2.0, 3.0, 5.0]
    return x, y


@pytest.fixture
def discount_factor_data():
    """Discount factors for testing."""
    x = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    # DFs: roughly consistent with 5% flat rate
    y = [1.0, 0.9753, 0.9512, 0.9048, 0.7788, 0.6065]
    return x, y


@pytest.fixture
def nonlinear_data():
    """Non-linear data for testing spline."""
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0]  # y = x^2
    return x, y


# =============================================================================
# TESTS: LinearInterpolator
# =============================================================================

class TestLinearInterpolator:
    """Tests for LinearInterpolator."""

    def test_creation(self, linear_data):
        """Test interpolator creation."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)
        assert interp is not None

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error."""
        with pytest.raises(ValueError):
            LinearInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises error."""
        with pytest.raises(ValueError):
            LinearInterpolator([1], [1])

    def test_interpolate_at_nodes(self, linear_data):
        """Test interpolation exactly at node points."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_interpolate_midpoint(self, linear_data):
        """Test interpolation at midpoints."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)

        # Midpoint between 1.0 and 2.0 should be 1.5
        assert abs(interp(1.5) - 1.5) < 1e-10

    def test_extrapolate_below(self, linear_data):
        """Test extrapolation below first point (flat)."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)

        assert interp(-1.0) == y[0]

    def test_extrapolate_above(self, linear_data):
        """Test extrapolation above last point (flat)."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)

        assert interp(10.0) == y[-1]

    def test_derivative_constant(self):
        """Test derivative for constant slope segment."""
        x = [0.0, 1.0, 2.0]
        y = [0.0, 2.0, 4.0]  # Slope = 2
        interp = LinearInterpolator(x, y)

        assert abs(interp.derivative(0.5) - 2.0) < 1e-10
        assert abs(interp.derivative(1.5) - 2.0) < 1e-10

    def test_derivative_at_boundary(self, linear_data):
        """Test derivative at boundaries returns 0."""
        x, y = linear_data
        interp = LinearInterpolator(x, y)

        assert interp.derivative(-1.0) == 0.0
        assert interp.derivative(10.0) == 0.0


# =============================================================================
# TESTS: LogLinearInterpolator
# =============================================================================

class TestLogLinearInterpolator:
    """Tests for LogLinearInterpolator."""

    def test_creation(self, discount_factor_data):
        """Test interpolator creation."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)
        assert interp is not None

    def test_negative_values_raises(self):
        """Test that negative y values raise error."""
        with pytest.raises(ValueError):
            LogLinearInterpolator([0, 1, 2], [1.0, -0.5, 0.5])

    def test_zero_values_raises(self):
        """Test that zero y values raise error."""
        with pytest.raises(ValueError):
            LogLinearInterpolator([0, 1, 2], [1.0, 0.0, 0.5])

    def test_interpolate_at_nodes(self, discount_factor_data):
        """Test interpolation exactly at node points."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_interpolated_value_monotonic(self, discount_factor_data):
        """Test interpolated DFs are monotonically decreasing."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)

        test_points = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0]
        values = [interp(t) for t in test_points]

        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1]

    def test_interpolated_values_positive(self, discount_factor_data):
        """Test interpolated values are always positive."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)

        for t in np.linspace(0, 10, 50):
            assert interp(t) > 0

    def test_extrapolation(self, discount_factor_data):
        """Test extrapolation beyond bounds."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)

        # Beyond last point should continue to decrease
        val_10 = interp(10.0)
        val_15 = interp(15.0)
        assert val_15 < val_10 < 1.0

    def test_derivative_negative_for_decreasing(self, discount_factor_data):
        """Test derivative is negative for decreasing DFs."""
        x, y = discount_factor_data
        interp = LogLinearInterpolator(x, y)

        # Derivative should be negative (DFs decrease)
        for t in [0.5, 1.0, 2.0, 5.0]:
            assert interp.derivative(t) < 0


# =============================================================================
# TESTS: CubicSplineInterpolator
# =============================================================================

class TestCubicSplineInterpolator:
    """Tests for CubicSplineInterpolator."""

    def test_creation(self, nonlinear_data):
        """Test interpolator creation."""
        x, y = nonlinear_data
        interp = CubicSplineInterpolator(x, y)
        assert interp is not None

    def test_interpolate_at_nodes(self, nonlinear_data):
        """Test interpolation exactly at node points."""
        x, y = nonlinear_data
        interp = CubicSplineInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_smoothness(self, nonlinear_data):
        """Test cubic spline is smooth (continuous first derivative)."""
        x, y = nonlinear_data
        interp = CubicSplineInterpolator(x, y)

        # Derivatives should be continuous (no jumps)
        for xi in x[1:-1]:  # Internal nodes
            left = interp.derivative(xi - 0.001)
            right = interp.derivative(xi + 0.001)
            assert abs(left - right) < 0.01

    def test_derivative_at_interior(self, nonlinear_data):
        """Test derivative calculation."""
        x, y = nonlinear_data
        interp = CubicSplineInterpolator(x, y)

        # Derivative should be defined at interior points
        deriv = interp.derivative(2.5)
        assert isinstance(deriv, float)

    def test_extrapolation_disabled(self, nonlinear_data):
        """Test behavior when extrapolation uses FLAT (default)."""
        x, y = nonlinear_data
        # FLAT extrapolation is the default - returns boundary values
        interp = CubicSplineInterpolator(x, y)

        # Should return boundary values outside range
        assert interp(-1.0) == y[0]
        assert interp(10.0) == y[-1]


# =============================================================================
# TESTS: FlatForwardInterpolator
# =============================================================================

class TestFlatForwardInterpolator:
    """Tests for FlatForwardInterpolator."""

    def test_creation(self, discount_factor_data):
        """Test interpolator creation."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)
        assert interp is not None

    def test_interpolate_at_nodes(self, discount_factor_data):
        """Test interpolation exactly at node points."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_continuous_within_segment(self, discount_factor_data):
        """Test DFs are continuous within segments."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        # Within a segment, should be continuous
        test_points = np.linspace(0.5, 1.0, 10)
        values = [interp(t) for t in test_points]

        for i in range(len(values) - 1):
            # Changes should be smooth (exponential)
            assert abs(values[i] - values[i + 1]) < 0.01

    def test_forward_rate_piecewise_constant(self, discount_factor_data):
        """Test forward rates are constant within segments."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        # Forward rate should be constant within a segment
        fwd_1 = interp.forward_rate(0.25)
        fwd_2 = interp.forward_rate(0.4)
        assert abs(fwd_1 - fwd_2) < 1e-10

    def test_forward_rate_jumps_at_nodes(self, discount_factor_data):
        """Test forward rate can jump at nodes."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        # Forward rates in different segments may differ
        fwd_before = interp.forward_rate(0.4)  # First segment
        fwd_after = interp.forward_rate(0.6)  # Second segment

        # They could be different (depends on data)
        assert isinstance(fwd_before, float)
        assert isinstance(fwd_after, float)

    def test_extrapolation(self, discount_factor_data):
        """Test extrapolation with last forward rate."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        # Beyond last point should continue decreasing
        val_10 = interp(10.0)
        val_15 = interp(15.0)
        assert val_15 < val_10

    def test_derivative_consistent_with_forward(self, discount_factor_data):
        """Test derivative is consistent with forward rate."""
        x, y = discount_factor_data
        interp = FlatForwardInterpolator(x, y)

        for t in [0.5, 1.5, 3.0]:
            df = interp(t)
            deriv = interp.derivative(t)
            fwd = interp.forward_rate(t)

            # d(DF)/dt = -f * DF
            expected_deriv = -fwd * df
            assert abs(deriv - expected_deriv) < 1e-10


# =============================================================================
# TESTS: Cross-Interpolator Comparisons
# =============================================================================

class TestInterpolatorComparisons:
    """Comparative tests between interpolators."""

    def test_all_match_at_nodes(self, discount_factor_data):
        """Test all interpolators match at node points."""
        x, y = discount_factor_data

        linear = LinearInterpolator(x, y)
        log_linear = LogLinearInterpolator(x, y)
        flat_fwd = FlatForwardInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(linear(xi) - yi) < 1e-10
            assert abs(log_linear(xi) - yi) < 1e-10
            assert abs(flat_fwd(xi) - yi) < 1e-10

    def test_all_produce_decreasing_dfs(self, discount_factor_data):
        """Test all interpolators produce decreasing DFs."""
        x, y = discount_factor_data

        linear = LinearInterpolator(x, y)
        log_linear = LogLinearInterpolator(x, y)
        flat_fwd = FlatForwardInterpolator(x, y)

        test_times = np.linspace(0, 10, 20)

        for interp in [linear, log_linear, flat_fwd]:
            values = [interp(t) for t in test_times]
            for i in range(len(values) - 1):
                assert values[i] >= values[i + 1] - 1e-6  # Allow tiny tolerance

    def test_log_linear_preserves_rate_structure(self):
        """Test log-linear produces constant zero rates from flat data."""
        # Flat 5% rate -> DFs = exp(-0.05 * t)
        x = [0.0, 1.0, 2.0, 5.0, 10.0]
        y = [math.exp(-0.05 * t) for t in x]

        interp = LogLinearInterpolator(x, y)

        # Interpolated values should also follow exp(-0.05 * t)
        for t in [0.5, 1.5, 3.0, 7.0]:
            expected = math.exp(-0.05 * t)
            actual = interp(t)
            assert abs(actual - expected) < 1e-10


# =============================================================================
# TESTS: LinearZeroInterpolator
# =============================================================================

class TestLinearZeroInterpolator:
    """Tests for LinearZeroInterpolator."""

    @pytest.fixture
    def zero_rate_data(self):
        """Discount factors from linearly varying zero rates."""
        # Zero rates: 3%, 4%, 5%, 5.5%, 5% (hump shaped)
        x = [0.0, 1.0, 2.0, 5.0, 10.0]
        rates = [0.03, 0.04, 0.05, 0.055, 0.05]
        y = [math.exp(-r * t) if t > 0 else 1.0 for t, r in zip(x, rates)]
        return x, y, rates

    def test_creation(self, zero_rate_data):
        """Test interpolator creation."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)
        assert interp is not None

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error."""
        with pytest.raises(ValueError):
            LinearZeroInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises error."""
        with pytest.raises(ValueError):
            LinearZeroInterpolator([1], [1])

    def test_interpolate_at_nodes(self, zero_rate_data):
        """Test interpolation exactly at node points."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        for xi, yi in zip(x, y):
            if xi > 0:  # Skip t=0 where DF=1
                assert abs(interp(xi) - yi) < 1e-6

    def test_interpolate_at_zero(self, zero_rate_data):
        """Test interpolation at t=0 returns DF=1."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        assert abs(interp(0.0) - 1.0) < 1e-10

    def test_zero_rate_interpolation(self, zero_rate_data):
        """Test that zero rates are linearly interpolated."""
        x, y, rates = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        # At t=1.5 (between x[1]=1.0 with r=4% and x[2]=2.0 with r=5%)
        # Linearly interpolated rate should be 4.5%
        expected_rate = 0.045
        actual_rate = interp.zero_rate(1.5)
        assert abs(actual_rate - expected_rate) < 1e-6

    def test_discount_factor_from_zero_rate(self, zero_rate_data):
        """Test DF = exp(-r * t) relationship."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        for t in [0.5, 1.5, 3.0, 7.0]:
            rate = interp.zero_rate(t)
            expected_df = math.exp(-rate * t)
            actual_df = interp(t)
            assert abs(actual_df - expected_df) < 1e-10

    def test_extrapolation_flat_rate(self, zero_rate_data):
        """Test extrapolation uses flat zero rate."""
        x, y, rates = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        # Beyond last point, rate should equal last rate
        rate_15 = interp.zero_rate(15.0)
        assert abs(rate_15 - rates[-1]) < 1e-6

    def test_derivative_calculation(self, zero_rate_data):
        """Test derivative is calculated correctly."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        # Check derivative at midpoint numerically
        t = 3.0
        eps = 1e-6
        numerical_deriv = (interp(t + eps) - interp(t - eps)) / (2 * eps)
        analytical_deriv = interp.derivative(t)

        assert abs(numerical_deriv - analytical_deriv) < 1e-4

    def test_derivative_at_zero(self, zero_rate_data):
        """Test derivative at t=0 is zero."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        assert interp.derivative(0.0) == 0.0

    def test_interpolated_dfs_decreasing(self, zero_rate_data):
        """Test interpolated DFs decrease monotonically for positive rates."""
        x, y, _ = zero_rate_data
        interp = LinearZeroInterpolator(x, y)

        test_times = np.linspace(0.1, 10, 50)
        dfs = [interp(t) for t in test_times]

        for i in range(len(dfs) - 1):
            assert dfs[i] >= dfs[i + 1]


# =============================================================================
# TESTS: MonotoneCubicInterpolator
# =============================================================================

class TestMonotoneCubicInterpolator:
    """Tests for MonotoneCubicInterpolator (Hyman filter)."""

    @pytest.fixture
    def monotone_decreasing_data(self):
        """Monotonically decreasing data (like discount factors)."""
        x = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
        y = [1.0, 0.975, 0.95, 0.90, 0.78, 0.60]
        return x, y

    @pytest.fixture
    def humped_data(self):
        """Data with a local maximum."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        y = [0.0, 3.0, 5.0, 4.0, 2.0, 1.0]
        return x, y

    @pytest.fixture
    def flat_region_data(self):
        """Data with a flat region."""
        x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        y = [0.0, 1.0, 2.0, 2.0, 2.0, 3.0]
        return x, y

    def test_creation(self, monotone_decreasing_data):
        """Test interpolator creation."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)
        assert interp is not None

    def test_mismatched_lengths_raises(self):
        """Test that mismatched x,y lengths raise error."""
        with pytest.raises(ValueError):
            MonotoneCubicInterpolator([1, 2, 3], [1, 2])

    def test_too_few_points_raises(self):
        """Test that less than 2 points raises error."""
        with pytest.raises(ValueError):
            MonotoneCubicInterpolator([1], [1])

    def test_interpolate_at_nodes(self, monotone_decreasing_data):
        """Test interpolation exactly at node points."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        for xi, yi in zip(x, y):
            assert abs(interp(xi) - yi) < 1e-10

    def test_monotonicity_preserved_decreasing(self, monotone_decreasing_data):
        """Test monotonicity is preserved for decreasing data (no overshoot)."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        # Test that interpolated values don't overshoot
        test_times = np.linspace(x[0], x[-1], 100)
        values = [interp(t) for t in test_times]

        # Values should decrease (or stay flat)
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1] - 1e-10

        # Values should stay within bounds of data
        for i, t in enumerate(test_times):
            # Find surrounding node values
            idx = np.searchsorted(x, t)
            if idx == 0:
                assert values[i] <= y[0] + 1e-6
            elif idx >= len(x):
                assert values[i] >= y[-1] - 1e-6
            else:
                # Between nodes - shouldn't overshoot
                local_max = max(y[idx - 1], y[idx])
                local_min = min(y[idx - 1], y[idx])
                assert values[i] <= local_max + 1e-6
                assert values[i] >= local_min - 1e-6

    def test_monotonicity_handles_hump(self, humped_data):
        """Test monotonicity at local extremum doesn't overshoot."""
        x, y = humped_data
        interp = MonotoneCubicInterpolator(x, y)

        # Around the peak at x=2, y=5
        # Interpolated values should not exceed 5.0
        for t in np.linspace(1.0, 3.0, 20):
            assert interp(t) <= 5.0 + 1e-6

    def test_handles_flat_regions(self, flat_region_data):
        """Test interpolator handles flat regions correctly."""
        x, y = flat_region_data
        interp = MonotoneCubicInterpolator(x, y)

        # In the flat region [2.0, 4.0] with y=2.0
        for t in np.linspace(2.0, 4.0, 10):
            assert abs(interp(t) - 2.0) < 0.1  # Should be close to 2.0

    def test_smoothness(self, monotone_decreasing_data):
        """Test interpolation is smooth (continuous derivatives)."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        # Derivatives should be continuous (no jumps)
        for xi in x[1:-1]:  # Internal nodes
            left = interp.derivative(xi - 0.001)
            right = interp.derivative(xi + 0.001)
            assert abs(left - right) < 0.1

    def test_derivative_at_boundary(self, monotone_decreasing_data):
        """Test derivative returns 0 at boundaries."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        assert interp.derivative(x[0] - 1.0) == 0.0
        assert interp.derivative(x[-1] + 1.0) == 0.0

    def test_derivative_calculation(self, monotone_decreasing_data):
        """Test derivative is calculated correctly (numerical check)."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        for t in [0.25, 0.75, 1.5, 3.0]:
            eps = 1e-6
            numerical = (interp(t + eps) - interp(t - eps)) / (2 * eps)
            analytical = interp.derivative(t)
            assert abs(numerical - analytical) < 1e-3

    def test_extrapolation_returns_boundary(self, monotone_decreasing_data):
        """Test extrapolation returns boundary values."""
        x, y = monotone_decreasing_data
        interp = MonotoneCubicInterpolator(x, y)

        assert interp(-1.0) == y[0]
        assert interp(15.0) == y[-1]

    def test_comparison_with_regular_cubic(self, monotone_decreasing_data):
        """Test monotone cubic vs regular cubic on well-behaved data."""
        x, y = monotone_decreasing_data

        monotone = MonotoneCubicInterpolator(x, y)
        cubic = CubicSplineInterpolator(x, y)

        # Both should give similar results on smooth monotone data
        for t in [0.25, 0.75, 1.5, 3.0]:
            mono_val = monotone(t)
            cubic_val = cubic(t)
            # They may differ but should be in same ballpark
            assert abs(mono_val - cubic_val) < 0.05


# =============================================================================
# TESTS: Interpolator Factory
# =============================================================================

class TestCreateInterpolatorFactory:
    """Tests for create_interpolator factory function."""

    @pytest.fixture
    def sample_data(self):
        """Sample data for testing factory."""
        x = [0.0, 1.0, 2.0, 5.0, 10.0]
        y = [1.0, 0.95, 0.90, 0.78, 0.60]
        return x, y

    def test_create_linear(self, sample_data):
        """Test creating linear interpolator."""
        x, y = sample_data
        interp = create_interpolator("linear", x, y)
        assert isinstance(interp, LinearInterpolator)

    def test_create_log_linear(self, sample_data):
        """Test creating log-linear interpolator."""
        x, y = sample_data
        interp = create_interpolator("log_linear", x, y)
        assert isinstance(interp, LogLinearInterpolator)

    def test_create_loglinear_no_underscore(self, sample_data):
        """Test creating log-linear with no underscore."""
        x, y = sample_data
        interp = create_interpolator("loglinear", x, y)
        assert isinstance(interp, LogLinearInterpolator)

    def test_create_linear_zero(self, sample_data):
        """Test creating linear-zero interpolator."""
        x, y = sample_data
        interp = create_interpolator("linear_zero", x, y)
        assert isinstance(interp, LinearZeroInterpolator)

    def test_create_linearzero_no_underscore(self, sample_data):
        """Test creating linear-zero with no underscore."""
        x, y = sample_data
        interp = create_interpolator("linearzero", x, y)
        assert isinstance(interp, LinearZeroInterpolator)

    def test_create_cubic(self, sample_data):
        """Test creating cubic spline interpolator."""
        x, y = sample_data
        interp = create_interpolator("cubic", x, y)
        assert isinstance(interp, CubicSplineInterpolator)

    def test_create_cubic_spline(self, sample_data):
        """Test creating cubic spline with full name."""
        x, y = sample_data
        interp = create_interpolator("cubic_spline", x, y)
        assert isinstance(interp, CubicSplineInterpolator)

    def test_create_flat_forward(self, sample_data):
        """Test creating flat forward interpolator."""
        x, y = sample_data
        interp = create_interpolator("flat_forward", x, y)
        assert isinstance(interp, FlatForwardInterpolator)

    def test_create_flatforward_no_underscore(self, sample_data):
        """Test creating flat forward with no underscore."""
        x, y = sample_data
        interp = create_interpolator("flatforward", x, y)
        assert isinstance(interp, FlatForwardInterpolator)

    def test_create_monotone(self, sample_data):
        """Test creating monotone cubic interpolator."""
        x, y = sample_data
        interp = create_interpolator("monotone", x, y)
        assert isinstance(interp, MonotoneCubicInterpolator)

    def test_create_monotone_cubic(self, sample_data):
        """Test creating monotone cubic with full name."""
        x, y = sample_data
        interp = create_interpolator("monotone_cubic", x, y)
        assert isinstance(interp, MonotoneCubicInterpolator)

    def test_hyphen_underscore_equivalence(self, sample_data):
        """Test that hyphens work same as underscores."""
        x, y = sample_data

        # These should all work and produce same type
        interp1 = create_interpolator("log-linear", x, y)
        interp2 = create_interpolator("log_linear", x, y)
        assert type(interp1) == type(interp2)

        interp3 = create_interpolator("flat-forward", x, y)
        interp4 = create_interpolator("flat_forward", x, y)
        assert type(interp3) == type(interp4)

    def test_case_insensitive(self, sample_data):
        """Test factory is case insensitive."""
        x, y = sample_data

        interp1 = create_interpolator("LINEAR", x, y)
        interp2 = create_interpolator("linear", x, y)
        interp3 = create_interpolator("Linear", x, y)

        assert type(interp1) == type(interp2) == type(interp3)

    def test_unknown_method_raises(self, sample_data):
        """Test that unknown method raises ValueError."""
        x, y = sample_data

        with pytest.raises(ValueError) as excinfo:
            create_interpolator("unknown", x, y)

        assert "Unknown interpolation method" in str(excinfo.value)

    def test_all_methods_produce_callable(self, sample_data):
        """Test all factory methods produce callable interpolators."""
        x, y = sample_data

        methods = [
            "linear",
            "log_linear",
            "linear_zero",
            "cubic",
            "flat_forward",
            "monotone",
        ]

        for method in methods:
            interp = create_interpolator(method, x, y)
            # Should be callable and return float
            result = interp(1.5)
            assert isinstance(result, float)

    def test_all_methods_match_at_nodes(self, sample_data):
        """Test all interpolators match at node points."""
        x, y = sample_data

        methods = ["linear", "log_linear", "linear_zero", "cubic", "flat_forward", "monotone"]

        for method in methods:
            interp = create_interpolator(method, x, y)
            for xi, yi in zip(x, y):
                assert abs(interp(xi) - yi) < 1e-6, f"{method} failed at {xi}"
