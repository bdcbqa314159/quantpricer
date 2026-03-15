"""
Parametrized tests for interpolation methods.

Uses pytest.mark.parametrize to test multiple interpolation methods
and configurations with minimal code duplication.
"""

import pytest

pytestmark = pytest.mark.rates
import math
import numpy as np

from quantpricer.core.enums import ExtrapolationMethod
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
# Fixtures
# =============================================================================


@pytest.fixture
def discount_factor_data():
    """Realistic discount factor data."""
    x = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    y = [1.0, 0.98, 0.96, 0.92, 0.82, 0.67]
    return x, y


# =============================================================================
# Parametrized Tests: Interpolator Factory
# =============================================================================


INTERPOLATION_METHODS = [
    "linear",
    "log_linear",
    "loglinear",
    "cubic",
    "cubic_spline",
    "flat_forward",
    "flatforward",
    "linear_zero",
    "linearzero",
    "monotone",
    "monotone_cubic",
]


@pytest.mark.parametrize("method", INTERPOLATION_METHODS)
def test_create_interpolator_by_name(method, discount_factor_data):
    """Test that all interpolation methods can be created by name."""
    x, y = discount_factor_data
    interp = create_interpolator(method, x, y)
    assert interp is not None
    assert callable(interp)


@pytest.mark.parametrize("method", INTERPOLATION_METHODS)
def test_interpolation_at_nodes(method, discount_factor_data):
    """Test that all interpolators return exact values at nodes."""
    x, y = discount_factor_data
    interp = create_interpolator(method, x, y)

    for xi, yi in zip(x, y):
        if xi == 0 and method in ["linear_zero", "linearzero"]:
            # LinearZero returns 1.0 at t=0
            assert interp(xi) == pytest.approx(1.0, rel=1e-6)
        else:
            assert interp(xi) == pytest.approx(yi, rel=1e-6)


@pytest.mark.parametrize("method", INTERPOLATION_METHODS)
def test_interpolation_within_bounds(method, discount_factor_data):
    """Test that interpolation returns finite values within bounds."""
    x, y = discount_factor_data
    interp = create_interpolator(method, x, y)

    query_points = np.linspace(x[0], x[-1], 50)
    for q in query_points:
        result = interp(q)
        assert np.isfinite(result), f"Non-finite at {q}"


# =============================================================================
# Parametrized Tests: Extrapolation
# =============================================================================


EXTRAPOLATION_METHODS = [
    ExtrapolationMethod.FLAT,
    ExtrapolationMethod.LINEAR,
    ExtrapolationMethod.FLAT_FORWARD,
]


@pytest.mark.parametrize("extrap", EXTRAPOLATION_METHODS)
def test_linear_long_end_extrapolation(extrap, discount_factor_data):
    """Test LinearInterpolator with different extrapolation methods."""
    x, y = discount_factor_data
    interp = LinearInterpolator(x, y, long_end_extrapolation=extrap)

    # Should not raise
    result = interp(15.0)
    assert np.isfinite(result)


@pytest.mark.parametrize("extrap", EXTRAPOLATION_METHODS)
def test_log_linear_long_end_extrapolation(extrap, discount_factor_data):
    """Test LogLinearInterpolator with different extrapolation methods."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(x, y, long_end_extrapolation=extrap)

    result = interp(15.0)
    assert result > 0  # DFs must be positive


@pytest.mark.parametrize("short_extrap,long_extrap", [
    (ExtrapolationMethod.FLAT, ExtrapolationMethod.FLAT),
    (ExtrapolationMethod.FLAT, ExtrapolationMethod.LINEAR),
    (ExtrapolationMethod.FLAT, ExtrapolationMethod.FLAT_FORWARD),
    (ExtrapolationMethod.LINEAR, ExtrapolationMethod.LINEAR),
])
def test_combined_extrapolation(short_extrap, long_extrap, discount_factor_data):
    """Test combined short/long extrapolation settings."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(
        x, y,
        short_end_extrapolation=short_extrap,
        long_end_extrapolation=long_extrap,
    )

    # Short end
    short_result = interp(-0.5)
    assert np.isfinite(short_result)

    # Long end
    long_result = interp(20.0)
    assert np.isfinite(long_result)
    assert long_result > 0  # DFs positive


# =============================================================================
# Parametrized Tests: Discount Factor Properties
# =============================================================================


QUERY_TIMES = [0.5, 1.0, 2.0, 5.0, 10.0]
BOUNDARY_TIMES = [0.01, 0.25, 7.5, 15.0, 20.0]


@pytest.mark.parametrize("t", QUERY_TIMES)
def test_df_within_bounds(t, discount_factor_data):
    """Test discount factors are within reasonable bounds."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(x, y)

    df = interp(t)
    assert 0 < df <= 1.0, f"DF out of bounds at t={t}"


@pytest.mark.parametrize("t", BOUNDARY_TIMES)
def test_df_extrapolation_positive(t, discount_factor_data):
    """Test DFs remain positive under extrapolation."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(x, y)

    df = interp(t)
    assert df > 0, f"DF not positive at t={t}"


@pytest.mark.parametrize("interpolator_class", [
    LinearInterpolator,
    LogLinearInterpolator,
    CubicSplineInterpolator,
    FlatForwardInterpolator,
    MonotoneCubicInterpolator,
])
def test_all_interpolators_have_interface(interpolator_class, discount_factor_data):
    """Test all interpolators implement required interface."""
    x, y = discount_factor_data
    interp = interpolator_class(x, y)

    # Required properties
    assert hasattr(interp, 'x_min')
    assert hasattr(interp, 'x_max')
    assert hasattr(interp, 'short_end_extrapolation')
    assert hasattr(interp, 'long_end_extrapolation')

    # Required methods
    assert callable(interp)
    assert hasattr(interp, 'derivative')


# =============================================================================
# Parametrized Tests: Derivative Properties
# =============================================================================


@pytest.mark.parametrize("method", ["linear", "log_linear", "flat_forward", "monotone_cubic"])
@pytest.mark.parametrize("t", [0.5, 1.5, 3.0, 7.0])
def test_derivative_within_bounds(method, t, discount_factor_data):
    """Test derivative is defined within bounds."""
    x, y = discount_factor_data
    interp = create_interpolator(method, x, y)

    deriv = interp.derivative(t)
    assert np.isfinite(deriv)


@pytest.mark.parametrize("method", ["log_linear", "flat_forward"])
def test_derivative_negative_for_decreasing_dfs(method, discount_factor_data):
    """Test derivative is negative for decreasing DFs."""
    x, y = discount_factor_data
    interp = create_interpolator(method, x, y)

    for t in [0.5, 1.0, 2.0, 5.0]:
        deriv = interp.derivative(t)
        assert deriv < 0, f"Derivative should be negative at t={t}"


# =============================================================================
# Parametrized Tests: Curve Behavior
# =============================================================================


RATE_LEVELS = [0.01, 0.03, 0.05, 0.07, 0.10]


@pytest.mark.parametrize("rate", RATE_LEVELS)
def test_flat_curve_correct_df(rate):
    """Test flat curve produces correct DFs at different rate levels."""
    times = [0.0, 0.5, 1.0, 5.0, 10.0]
    dfs = [math.exp(-rate * t) for t in times]

    interp = LogLinearInterpolator(times, dfs)

    for t in [0.25, 1.5, 7.5]:
        expected_df = math.exp(-rate * t)
        actual_df = interp(t)
        assert actual_df == pytest.approx(expected_df, rel=1e-6)


@pytest.mark.parametrize("shift_bp", [-100, -50, -10, 10, 50, 100])
def test_shifted_curve_behavior(shift_bp, discount_factor_data):
    """Test that curve shifts work correctly at different levels."""
    x, y = discount_factor_data
    base_interp = LogLinearInterpolator(x, y)

    # Apply shift to DFs
    shift_decimal = shift_bp / 10000.0
    shifted_y = [y_i * math.exp(-shift_decimal * t_i) for t_i, y_i in zip(x, y)]
    shifted_interp = LogLinearInterpolator(x, shifted_y)

    # Check that shift was applied correctly
    for t in [1.0, 5.0]:
        base_df = base_interp(t)
        shifted_df = shifted_interp(t)

        # DF_shifted = DF_base * exp(-shift * t)
        expected_df = base_df * math.exp(-shift_decimal * t)
        assert shifted_df == pytest.approx(expected_df, rel=1e-6)


# =============================================================================
# Parametrized Tests: Edge Cases
# =============================================================================


SMALL_VALUES = [1e-10, 1e-8, 1e-6]
LARGE_VALUES = [100.0, 500.0, 1000.0]


@pytest.mark.parametrize("t", SMALL_VALUES)
def test_very_small_time_values(t, discount_factor_data):
    """Test interpolation near t=0."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(x, y)

    df = interp(t)
    assert 0.99 < df <= 1.0, f"DF near 1.0 at small t={t}"


@pytest.mark.parametrize("t", LARGE_VALUES)
def test_very_large_time_values(t, discount_factor_data):
    """Test extrapolation at very long maturities."""
    x, y = discount_factor_data
    interp = LogLinearInterpolator(x, y)

    df = interp(t)
    assert df > 0, f"DF should be positive at t={t}"
    assert df < 1.0, f"DF should be less than 1 at t={t}"
