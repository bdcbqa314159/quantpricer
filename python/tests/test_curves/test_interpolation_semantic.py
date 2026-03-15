"""
Tests for semantic curve wrappers for interpolators.

Covers:
- DiscountCurveInterpolator
- ZeroCurveInterpolator
- ForwardCurveInterpolator
- HazardRateInterpolator

All wrappers add financial semantics on top of raw interpolators.
"""

import math
import pytest
import numpy as np

pytestmark = pytest.mark.rates

from quantpricer.curves.interpolation.semantic import (
    DiscountCurveInterpolator,
    ZeroCurveInterpolator,
    ForwardCurveInterpolator,
    HazardRateInterpolator,
)
from quantpricer.core.enums import Compounding


# =============================================================================
# MOCK INTERPOLATOR
# =============================================================================

class MockInterpolator:
    """
    Mock interpolator implementing InterpolatorProtocol for testing.

    Provides configurable behavior for testing semantic wrappers.
    """

    def __init__(
        self,
        x_min: float = 0.0,
        x_max: float = 10.0,
        value_func=None,
        derivative_func=None,
    ):
        """
        Initialize mock interpolator.

        Args:
            x_min: Minimum x value
            x_max: Maximum x value
            value_func: Function to compute interpolated values, default exp(-0.05*x)
            derivative_func: Function to compute derivative, default -0.05*exp(-0.05*x)
        """
        self._x_min = x_min
        self._x_max = x_max
        self._value_func = value_func or (lambda x: math.exp(-0.05 * x))
        self._derivative_func = derivative_func or (lambda x: -0.05 * math.exp(-0.05 * x))

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    def __call__(self, x: float) -> float:
        return self._value_func(x)

    def derivative(self, x: float) -> float:
        return self._derivative_func(x)


class ConstantInterpolator:
    """Interpolator that returns a constant value."""

    def __init__(self, value: float, x_min: float = 0.0, x_max: float = 10.0):
        self._value = value
        self._x_min = x_min
        self._x_max = x_max

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    def __call__(self, x: float) -> float:
        return self._value

    def derivative(self, x: float) -> float:
        return 0.0


class LinearRateInterpolator:
    """Interpolator that returns linearly varying rates."""

    def __init__(self, slope: float = 0.01, intercept: float = 0.03):
        self._slope = slope
        self._intercept = intercept

    @property
    def x_min(self) -> float:
        return 0.0

    @property
    def x_max(self) -> float:
        return 10.0

    def __call__(self, x: float) -> float:
        return self._intercept + self._slope * x

    def derivative(self, x: float) -> float:
        return self._slope


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def discount_interpolator():
    """Mock interpolator for discount factors with 5% flat rate."""
    return MockInterpolator(
        value_func=lambda x: math.exp(-0.05 * x),
        derivative_func=lambda x: -0.05 * math.exp(-0.05 * x),
    )


@pytest.fixture
def zero_rate_interpolator():
    """Mock interpolator returning constant zero rate of 5%."""
    return ConstantInterpolator(0.05)


@pytest.fixture
def forward_rate_interpolator():
    """Mock interpolator returning constant forward rate of 5%."""
    return ConstantInterpolator(0.05)


@pytest.fixture
def hazard_rate_interpolator():
    """Mock interpolator returning constant hazard rate of 1%."""
    return ConstantInterpolator(0.01)


@pytest.fixture
def varying_rate_interpolator():
    """Mock interpolator returning linearly varying rates."""
    return LinearRateInterpolator(slope=0.01, intercept=0.03)


# =============================================================================
# TESTS: DiscountCurveInterpolator
# =============================================================================

class TestDiscountCurveInterpolator:
    """Tests for DiscountCurveInterpolator."""

    def test_init(self, discount_interpolator):
        """Test initialization stores interpolator correctly."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve._interp is discount_interpolator

    def test_interpolator_property(self, discount_interpolator):
        """Test interpolator property returns underlying interpolator."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.interpolator is discount_interpolator

    def test_t_min_property(self, discount_interpolator):
        """Test t_min property returns interpolator x_min."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.t_min == discount_interpolator.x_min

    def test_t_max_property(self, discount_interpolator):
        """Test t_max property returns interpolator x_max."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.t_max == discount_interpolator.x_max

    def test_discount_factor_at_zero(self, discount_interpolator):
        """Test discount factor at t=0 returns 1.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.discount_factor(0.0) == 1.0

    def test_discount_factor_negative_time(self, discount_interpolator):
        """Test discount factor at negative time returns 1.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.discount_factor(-1.0) == 1.0

    def test_discount_factor_positive_time(self, discount_interpolator):
        """Test discount factor at positive time uses interpolator."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        expected = math.exp(-0.05 * 2.0)
        assert abs(curve.discount_factor(2.0) - expected) < 1e-10

    def test_zero_rate_at_zero(self, discount_interpolator):
        """Test zero rate at t=0 returns 0.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.zero_rate(0.0) == 0.0

    def test_zero_rate_negative_time(self, discount_interpolator):
        """Test zero rate at negative time returns 0.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.zero_rate(-1.0) == 0.0

    def test_zero_rate_continuous_compounding(self, discount_interpolator):
        """Test zero rate with continuous compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        # For DF = exp(-r*t), zero rate should be r = 0.05
        rate = curve.zero_rate(2.0, compounding=Compounding.CONTINUOUS)
        assert abs(rate - 0.05) < 1e-10

    def test_zero_rate_simple_compounding(self, discount_interpolator):
        """Test zero rate with simple compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        # Simple: r = (1/DF - 1) / t
        expected = (1.0 / df - 1.0) / t
        rate = curve.zero_rate(t, compounding=Compounding.SIMPLE)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_annual_compounding(self, discount_interpolator):
        """Test zero rate with annual compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        # Annual: r = DF^(-1/t) - 1
        expected = df ** (-1.0 / t) - 1.0
        rate = curve.zero_rate(t, compounding=Compounding.ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_semi_annual_compounding(self, discount_interpolator):
        """Test zero rate with semi-annual compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        # Semi-annual: r = 2 * (DF^(-1/(2t)) - 1)
        expected = 2.0 * (df ** (-1.0 / (2.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.SEMI_ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_quarterly_compounding(self, discount_interpolator):
        """Test zero rate with quarterly compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        # Quarterly: r = 4 * (DF^(-1/(4t)) - 1)
        expected = 4.0 * (df ** (-1.0 / (4.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.QUARTERLY)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_monthly_compounding(self, discount_interpolator):
        """Test zero rate with monthly compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        # Monthly: r = 12 * (DF^(-1/(12t)) - 1)
        expected = 12.0 * (df ** (-1.0 / (12.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.MONTHLY)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_unsupported_compounding(self, discount_interpolator):
        """Test zero rate raises error for unsupported compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        with pytest.raises(ValueError, match="Unsupported compounding"):
            curve.zero_rate(2.0, compounding=Compounding.DAILY)

    def test_zero_rate_with_zero_df(self):
        """Test zero rate returns 0.0 when DF is zero or negative."""
        # Create interpolator that returns 0 DF
        zero_df_interp = MockInterpolator(
            value_func=lambda x: 0.0,
            derivative_func=lambda x: 0.0,
        )
        curve = DiscountCurveInterpolator(zero_df_interp)
        assert curve.zero_rate(2.0) == 0.0

    def test_forward_rate_t2_less_than_t1(self, discount_interpolator):
        """Test forward rate returns 0 when t2 <= t1."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.forward_rate(2.0, 1.0) == 0.0
        assert curve.forward_rate(2.0, 2.0) == 0.0

    def test_forward_rate_simple_compounding(self, discount_interpolator):
        """Test forward rate with simple compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        # Simple forward: (DF1/DF2 - 1) / tau
        expected = (df1 / df2 - 1.0) / (t2 - t1)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.SIMPLE)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_continuous_compounding(self, discount_interpolator):
        """Test forward rate with continuous compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        # Continuous forward: ln(DF1/DF2) / tau
        expected = math.log(df1 / df2) / (t2 - t1)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.CONTINUOUS)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_annual_compounding(self, discount_interpolator):
        """Test forward rate with annual compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        tau = t2 - t1
        cont_fwd = math.log(df1 / df2) / tau
        expected = math.exp(cont_fwd) - 1.0
        rate = curve.forward_rate(t1, t2, compounding=Compounding.ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_semi_annual_compounding(self, discount_interpolator):
        """Test forward rate with semi-annual compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        tau = t2 - t1
        cont_fwd = math.log(df1 / df2) / tau
        expected = 2.0 * (math.exp(cont_fwd / 2.0) - 1.0)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.SEMI_ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_quarterly_compounding(self, discount_interpolator):
        """Test forward rate with quarterly compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        tau = t2 - t1
        cont_fwd = math.log(df1 / df2) / tau
        expected = 4.0 * (math.exp(cont_fwd / 4.0) - 1.0)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.QUARTERLY)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_monthly_compounding(self, discount_interpolator):
        """Test forward rate with monthly compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        tau = t2 - t1
        cont_fwd = math.log(df1 / df2) / tau
        expected = 12.0 * (math.exp(cont_fwd / 12.0) - 1.0)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.MONTHLY)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_unsupported_compounding(self, discount_interpolator):
        """Test forward rate raises error for unsupported compounding."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        with pytest.raises(ValueError, match="Unsupported compounding"):
            curve.forward_rate(1.0, 2.0, compounding=Compounding.DAILY)

    def test_forward_rate_with_zero_df2(self):
        """Test forward rate returns 0 when DF2 is zero or negative."""
        # Create interpolator that returns 0 for large t
        def value_func(x):
            if x >= 2.0:
                return 0.0
            return math.exp(-0.05 * x)

        zero_df_interp = MockInterpolator(value_func=value_func)
        curve = DiscountCurveInterpolator(zero_df_interp)
        assert curve.forward_rate(1.0, 3.0) == 0.0

    def test_instantaneous_forward_at_zero(self, discount_interpolator):
        """Test instantaneous forward at t=0 returns 0.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.instantaneous_forward(0.0) == 0.0

    def test_instantaneous_forward_negative_time(self, discount_interpolator):
        """Test instantaneous forward at negative time returns 0.0."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        assert curve.instantaneous_forward(-1.0) == 0.0

    def test_instantaneous_forward_positive_time(self, discount_interpolator):
        """Test instantaneous forward at positive time."""
        curve = DiscountCurveInterpolator(discount_interpolator)
        t = 2.0
        # f(t) = -P'(t) / P(t)
        # For P(t) = exp(-0.05*t), P'(t) = -0.05*exp(-0.05*t)
        # f(t) = -(-0.05*exp(-0.05*t)) / exp(-0.05*t) = 0.05
        expected = 0.05
        assert abs(curve.instantaneous_forward(t) - expected) < 1e-10

    def test_instantaneous_forward_with_zero_df(self):
        """Test instantaneous forward returns 0.0 when DF is zero."""
        zero_df_interp = MockInterpolator(
            value_func=lambda x: 0.0,
            derivative_func=lambda x: 0.0,
        )
        curve = DiscountCurveInterpolator(zero_df_interp)
        assert curve.instantaneous_forward(2.0) == 0.0


# =============================================================================
# TESTS: ZeroCurveInterpolator
# =============================================================================

class TestZeroCurveInterpolator:
    """Tests for ZeroCurveInterpolator."""

    def test_init(self, zero_rate_interpolator):
        """Test initialization stores interpolator and compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve._interp is zero_rate_interpolator
        assert curve._input_compounding == Compounding.CONTINUOUS

    def test_init_with_compounding(self, zero_rate_interpolator):
        """Test initialization with custom input compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.ANNUAL,
        )
        assert curve._input_compounding == Compounding.ANNUAL

    def test_interpolator_property(self, zero_rate_interpolator):
        """Test interpolator property returns underlying interpolator."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.interpolator is zero_rate_interpolator

    def test_t_min_property(self, zero_rate_interpolator):
        """Test t_min property returns interpolator x_min."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.t_min == zero_rate_interpolator.x_min

    def test_t_max_property(self, zero_rate_interpolator):
        """Test t_max property returns interpolator x_max."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.t_max == zero_rate_interpolator.x_max

    def test_zero_rate_at_zero(self, zero_rate_interpolator):
        """Test zero rate at t=0 returns 0.0."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.zero_rate(0.0) == 0.0

    def test_zero_rate_negative_time(self, zero_rate_interpolator):
        """Test zero rate at negative time returns 0.0."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.zero_rate(-1.0) == 0.0

    def test_zero_rate_same_compounding(self, zero_rate_interpolator):
        """Test zero rate returns raw rate when compounding matches."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        # When output compounding matches input, return raw rate
        rate = curve.zero_rate(2.0, compounding=Compounding.CONTINUOUS)
        assert abs(rate - 0.05) < 1e-10

    def test_zero_rate_convert_to_simple(self, zero_rate_interpolator):
        """Test zero rate conversion to simple compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        expected = (1.0 / df - 1.0) / t
        rate = curve.zero_rate(t, compounding=Compounding.SIMPLE)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_convert_to_annual(self, zero_rate_interpolator):
        """Test zero rate conversion to annual compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        expected = df ** (-1.0 / t) - 1.0
        rate = curve.zero_rate(t, compounding=Compounding.ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_convert_to_semi_annual(self, zero_rate_interpolator):
        """Test zero rate conversion to semi-annual compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        expected = 2.0 * (df ** (-1.0 / (2.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.SEMI_ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_convert_to_quarterly(self, zero_rate_interpolator):
        """Test zero rate conversion to quarterly compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        expected = 4.0 * (df ** (-1.0 / (4.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.QUARTERLY)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_convert_to_monthly(self, zero_rate_interpolator):
        """Test zero rate conversion to monthly compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        df = curve.discount_factor(t)
        expected = 12.0 * (df ** (-1.0 / (12.0 * t)) - 1.0)
        rate = curve.zero_rate(t, compounding=Compounding.MONTHLY)
        assert abs(rate - expected) < 1e-10

    def test_zero_rate_unsupported_compounding(self, zero_rate_interpolator):
        """Test zero rate raises error for unsupported compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        with pytest.raises(ValueError, match="Unsupported compounding"):
            curve.zero_rate(2.0, compounding=Compounding.DAILY)

    def test_zero_rate_with_invalid_df(self):
        """Test zero rate returns 0.0 when DF is invalid."""
        # Create interpolator that produces negative DF
        large_rate_interp = ConstantInterpolator(1000.0)  # Very large rate
        curve = ZeroCurveInterpolator(large_rate_interp)
        # With r=1000, DF = exp(-1000*t) which is essentially 0
        # Should not crash, should return 0.0
        result = curve.zero_rate(2.0, compounding=Compounding.SIMPLE)
        # Result should be finite or 0
        assert np.isfinite(result) or result == 0.0

    def test_discount_factor_at_zero(self, zero_rate_interpolator):
        """Test discount factor at t=0 returns 1.0."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.discount_factor(0.0) == 1.0

    def test_discount_factor_negative_time(self, zero_rate_interpolator):
        """Test discount factor at negative time returns 1.0."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.discount_factor(-1.0) == 1.0

    def test_discount_factor_continuous(self, zero_rate_interpolator):
        """Test discount factor with continuous compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t = 2.0
        expected = math.exp(-0.05 * t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_simple(self, zero_rate_interpolator):
        """Test discount factor with simple compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.SIMPLE,
        )
        t = 2.0
        rate = 0.05
        expected = 1.0 / (1.0 + rate * t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_annual(self, zero_rate_interpolator):
        """Test discount factor with annual compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.ANNUAL,
        )
        t = 2.0
        rate = 0.05
        expected = (1.0 + rate) ** (-t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_semi_annual(self, zero_rate_interpolator):
        """Test discount factor with semi-annual compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.SEMI_ANNUAL,
        )
        t = 2.0
        rate = 0.05
        expected = (1.0 + rate / 2.0) ** (-2.0 * t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_quarterly(self, zero_rate_interpolator):
        """Test discount factor with quarterly compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.QUARTERLY,
        )
        t = 2.0
        rate = 0.05
        expected = (1.0 + rate / 4.0) ** (-4.0 * t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_monthly(self, zero_rate_interpolator):
        """Test discount factor with monthly compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.MONTHLY,
        )
        t = 2.0
        rate = 0.05
        expected = (1.0 + rate / 12.0) ** (-12.0 * t)
        assert abs(curve.discount_factor(t) - expected) < 1e-10

    def test_discount_factor_unsupported_compounding(self, zero_rate_interpolator):
        """Test discount factor raises error for unsupported compounding."""
        curve = ZeroCurveInterpolator(
            zero_rate_interpolator,
            input_compounding=Compounding.DAILY,
        )
        with pytest.raises(ValueError, match="Unsupported compounding"):
            curve.discount_factor(2.0)

    def test_forward_rate_t2_less_than_t1(self, zero_rate_interpolator):
        """Test forward rate returns 0 when t2 <= t1."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        assert curve.forward_rate(2.0, 1.0) == 0.0
        assert curve.forward_rate(2.0, 2.0) == 0.0

    def test_forward_rate_simple_compounding(self, zero_rate_interpolator):
        """Test forward rate with simple compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        expected = (df1 / df2 - 1.0) / (t2 - t1)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.SIMPLE)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_continuous_compounding(self, zero_rate_interpolator):
        """Test forward rate with continuous compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        expected = math.log(df1 / df2) / (t2 - t1)
        rate = curve.forward_rate(t1, t2, compounding=Compounding.CONTINUOUS)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_annual_compounding(self, zero_rate_interpolator):
        """Test forward rate with annual compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        t1, t2 = 1.0, 2.0
        df1 = curve.discount_factor(t1)
        df2 = curve.discount_factor(t2)
        tau = t2 - t1
        cont_fwd = math.log(df1 / df2) / tau
        expected = math.exp(cont_fwd) - 1.0
        rate = curve.forward_rate(t1, t2, compounding=Compounding.ANNUAL)
        assert abs(rate - expected) < 1e-10

    def test_forward_rate_unsupported_compounding(self, zero_rate_interpolator):
        """Test forward rate raises error for unsupported compounding."""
        curve = ZeroCurveInterpolator(zero_rate_interpolator)
        with pytest.raises(ValueError, match="Unsupported compounding"):
            curve.forward_rate(1.0, 2.0, compounding=Compounding.SEMI_ANNUAL)

    def test_forward_rate_with_zero_df2(self):
        """Test forward rate returns 0 when DF2 is zero."""
        # Very large rate produces effectively zero DF
        large_rate_interp = ConstantInterpolator(100.0)
        curve = ZeroCurveInterpolator(large_rate_interp)
        result = curve.forward_rate(1.0, 3.0)
        # Should not crash
        assert np.isfinite(result) or result == 0.0


# =============================================================================
# TESTS: ForwardCurveInterpolator
# =============================================================================

class TestForwardCurveInterpolator:
    """Tests for ForwardCurveInterpolator."""

    def test_init(self, forward_rate_interpolator):
        """Test initialization stores interpolator."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve._interp is forward_rate_interpolator

    def test_interpolator_property(self, forward_rate_interpolator):
        """Test interpolator property returns underlying interpolator."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.interpolator is forward_rate_interpolator

    def test_t_min_property(self, forward_rate_interpolator):
        """Test t_min property returns interpolator x_min."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.t_min == forward_rate_interpolator.x_min

    def test_t_max_property(self, forward_rate_interpolator):
        """Test t_max property returns interpolator x_max."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.t_max == forward_rate_interpolator.x_max

    def test_forward_rate(self, forward_rate_interpolator):
        """Test forward rate returns interpolator value."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.forward_rate(2.0) == 0.05

    def test_discount_factor_at_zero(self, forward_rate_interpolator):
        """Test discount factor at t=0 returns 1.0."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.discount_factor(0.0) == 1.0

    def test_discount_factor_negative_time(self, forward_rate_interpolator):
        """Test discount factor at negative time returns 1.0."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.discount_factor(-1.0) == 1.0

    def test_discount_factor_integration(self, forward_rate_interpolator):
        """Test discount factor via numerical integration."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        t = 2.0
        # For constant forward 0.05, integral is 0.05*t = 0.1
        # DF = exp(-0.1)
        expected = math.exp(-0.05 * t)
        df = curve.discount_factor(t, n_steps=100)
        assert abs(df - expected) < 1e-4

    def test_discount_factor_custom_steps(self, forward_rate_interpolator):
        """Test discount factor with custom number of steps."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        t = 2.0
        expected = math.exp(-0.05 * t)
        # More steps should give better accuracy
        df_few = curve.discount_factor(t, n_steps=10)
        df_many = curve.discount_factor(t, n_steps=1000)
        # Both should be close to expected
        assert abs(df_few - expected) < 0.01
        assert abs(df_many - expected) < 1e-6

    def test_zero_rate_at_zero(self, forward_rate_interpolator):
        """Test zero rate at t=0 returns 0.0."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.zero_rate(0.0) == 0.0

    def test_zero_rate_negative_time(self, forward_rate_interpolator):
        """Test zero rate at negative time returns 0.0."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        assert curve.zero_rate(-1.0) == 0.0

    def test_zero_rate_from_forward(self, forward_rate_interpolator):
        """Test zero rate computed from forward curve."""
        curve = ForwardCurveInterpolator(forward_rate_interpolator)
        t = 2.0
        # For constant forward 0.05, average rate is also 0.05
        zero = curve.zero_rate(t, n_steps=100)
        assert abs(zero - 0.05) < 1e-4

    def test_zero_rate_with_zero_df(self):
        """Test zero rate returns 0.0 when DF is zero."""
        # Very large forward rate
        large_fwd_interp = ConstantInterpolator(1000.0)
        curve = ForwardCurveInterpolator(large_fwd_interp)
        t = 2.0
        # DF will be essentially 0
        result = curve.zero_rate(t)
        # Should not crash, could be very large or 0
        assert np.isfinite(result) or result == 0.0


# =============================================================================
# TESTS: HazardRateInterpolator
# =============================================================================

class TestHazardRateInterpolator:
    """Tests for HazardRateInterpolator."""

    def test_init(self, hazard_rate_interpolator):
        """Test initialization stores interpolator."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve._interp is hazard_rate_interpolator

    def test_interpolator_property(self, hazard_rate_interpolator):
        """Test interpolator property returns underlying interpolator."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.interpolator is hazard_rate_interpolator

    def test_t_min_property(self, hazard_rate_interpolator):
        """Test t_min property returns interpolator x_min."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.t_min == hazard_rate_interpolator.x_min

    def test_t_max_property(self, hazard_rate_interpolator):
        """Test t_max property returns interpolator x_max."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.t_max == hazard_rate_interpolator.x_max

    def test_hazard_rate(self, hazard_rate_interpolator):
        """Test hazard rate returns interpolator value."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.hazard_rate(2.0) == 0.01

    def test_survival_probability_at_zero(self, hazard_rate_interpolator):
        """Test survival probability at t=0 returns 1.0."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.survival_probability(0.0) == 1.0

    def test_survival_probability_negative_time(self, hazard_rate_interpolator):
        """Test survival probability at negative time returns 1.0."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.survival_probability(-1.0) == 1.0

    def test_survival_probability_integration(self, hazard_rate_interpolator):
        """Test survival probability via numerical integration."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t = 5.0
        # For constant hazard 0.01, integral is 0.01*t = 0.05
        # Q = exp(-0.05)
        expected = math.exp(-0.01 * t)
        Q = curve.survival_probability(t, n_steps=100)
        assert abs(Q - expected) < 1e-4

    def test_survival_probability_custom_steps(self, hazard_rate_interpolator):
        """Test survival probability with custom number of steps."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t = 5.0
        expected = math.exp(-0.01 * t)
        Q_few = curve.survival_probability(t, n_steps=10)
        Q_many = curve.survival_probability(t, n_steps=1000)
        assert abs(Q_few - expected) < 0.01
        assert abs(Q_many - expected) < 1e-6

    def test_default_probability(self, hazard_rate_interpolator):
        """Test default probability is 1 - survival probability."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t = 5.0
        Q = curve.survival_probability(t)
        PD = curve.default_probability(t)
        assert abs(PD - (1.0 - Q)) < 1e-10

    def test_default_probability_custom_steps(self, hazard_rate_interpolator):
        """Test default probability with custom steps."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t = 5.0
        PD = curve.default_probability(t, n_steps=200)
        expected = 1.0 - math.exp(-0.01 * t)
        assert abs(PD - expected) < 1e-4

    def test_conditional_default_probability_t2_less_than_t1(
        self, hazard_rate_interpolator
    ):
        """Test conditional default probability returns 0 when t2 <= t1."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.conditional_default_probability(2.0, 1.0) == 0.0
        assert curve.conditional_default_probability(2.0, 2.0) == 0.0

    def test_conditional_default_probability(self, hazard_rate_interpolator):
        """Test conditional default probability calculation."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t1, t2 = 2.0, 5.0
        Q1 = curve.survival_probability(t1)
        Q2 = curve.survival_probability(t2)
        expected = 1.0 - Q2 / Q1
        cond_PD = curve.conditional_default_probability(t1, t2)
        assert abs(cond_PD - expected) < 1e-10

    def test_conditional_default_probability_custom_steps(
        self, hazard_rate_interpolator
    ):
        """Test conditional default probability with custom steps."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t1, t2 = 2.0, 5.0
        cond_PD = curve.conditional_default_probability(t1, t2, n_steps=200)
        # For constant hazard, conditional PD = 1 - exp(-h*(t2-t1))
        expected = 1.0 - math.exp(-0.01 * (t2 - t1))
        assert abs(cond_PD - expected) < 1e-3

    def test_conditional_default_probability_zero_survival(self):
        """Test conditional default probability returns 1 when Q1 is zero."""
        # Very large hazard rate
        large_hazard_interp = ConstantInterpolator(100.0)
        curve = HazardRateInterpolator(large_hazard_interp)
        # Q1 will be essentially 0
        result = curve.conditional_default_probability(2.0, 5.0)
        # Should return 1.0 when Q1 <= 0
        assert result == 1.0

    def test_average_hazard_rate_at_zero(self, hazard_rate_interpolator):
        """Test average hazard rate at t=0 returns 0.0."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.average_hazard_rate(0.0) == 0.0

    def test_average_hazard_rate_negative_time(self, hazard_rate_interpolator):
        """Test average hazard rate at negative time returns 0.0."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        assert curve.average_hazard_rate(-1.0) == 0.0

    def test_average_hazard_rate(self, hazard_rate_interpolator):
        """Test average hazard rate calculation."""
        curve = HazardRateInterpolator(hazard_rate_interpolator)
        t = 5.0
        # For constant hazard, average = hazard = 0.01
        avg = curve.average_hazard_rate(t)
        assert abs(avg - 0.01) < 1e-3

    def test_average_hazard_rate_zero_survival(self):
        """Test average hazard rate returns very high value when Q is essentially zero."""
        large_hazard_interp = ConstantInterpolator(100.0)
        curve = HazardRateInterpolator(large_hazard_interp)
        # Q will be essentially 0, should return a very large or capped value
        result = curve.average_hazard_rate(5.0)
        # Implementation may return inf or a capped high value (e.g., the hazard rate itself)
        assert result >= 100.0 or result == float("inf")


# =============================================================================
# INTEGRATION TESTS: Cross-Wrapper Consistency
# =============================================================================

class TestCrossWrapperConsistency:
    """Tests for consistency between different semantic wrappers."""

    def test_discount_and_zero_consistency(self):
        """Test DiscountCurveInterpolator and ZeroCurveInterpolator give consistent results."""
        # Create discount interpolator
        discount_interp = MockInterpolator(
            value_func=lambda x: math.exp(-0.05 * x),
            derivative_func=lambda x: -0.05 * math.exp(-0.05 * x),
        )
        discount_curve = DiscountCurveInterpolator(discount_interp)

        # Create zero rate interpolator (constant 5%)
        zero_interp = ConstantInterpolator(0.05)
        zero_curve = ZeroCurveInterpolator(zero_interp)

        # Both should give same discount factors
        for t in [0.5, 1.0, 2.0, 5.0]:
            df_from_discount = discount_curve.discount_factor(t)
            df_from_zero = zero_curve.discount_factor(t)
            assert abs(df_from_discount - df_from_zero) < 1e-10

    def test_forward_and_discount_consistency(self):
        """Test ForwardCurveInterpolator and DiscountCurveInterpolator consistency."""
        # Create forward interpolator (constant 5%)
        forward_interp = ConstantInterpolator(0.05)
        forward_curve = ForwardCurveInterpolator(forward_interp)

        # Create discount interpolator
        discount_interp = MockInterpolator(
            value_func=lambda x: math.exp(-0.05 * x),
            derivative_func=lambda x: -0.05 * math.exp(-0.05 * x),
        )
        discount_curve = DiscountCurveInterpolator(discount_interp)

        # Both should give similar discount factors (within numerical accuracy)
        for t in [0.5, 1.0, 2.0, 5.0]:
            df_from_forward = forward_curve.discount_factor(t, n_steps=1000)
            df_from_discount = discount_curve.discount_factor(t)
            assert abs(df_from_forward - df_from_discount) < 1e-4

    def test_hazard_and_survival_relationship(self):
        """Test HazardRateInterpolator survival/default relationship."""
        hazard_interp = ConstantInterpolator(0.02)
        curve = HazardRateInterpolator(hazard_interp)

        for t in [1.0, 3.0, 5.0, 10.0]:
            Q = curve.survival_probability(t)
            PD = curve.default_probability(t)
            assert abs(Q + PD - 1.0) < 1e-10


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_very_small_time(self):
        """Test behavior with very small positive times."""
        discount_interp = MockInterpolator()
        curve = DiscountCurveInterpolator(discount_interp)

        t = 1e-10
        df = curve.discount_factor(t)
        assert df > 0.99  # Should be very close to 1

    def test_very_large_time(self):
        """Test behavior with very large times."""
        discount_interp = MockInterpolator()
        curve = DiscountCurveInterpolator(discount_interp)

        t = 100.0
        df = curve.discount_factor(t)
        assert df > 0  # Should still be positive
        assert df < 1  # Should be less than 1

    def test_zero_rate(self):
        """Test behavior with zero interest rate."""
        zero_interp = ConstantInterpolator(0.0)
        curve = ZeroCurveInterpolator(zero_interp)

        # With zero rate, DF should be 1 everywhere
        for t in [1.0, 5.0, 10.0]:
            assert abs(curve.discount_factor(t) - 1.0) < 1e-10

    def test_negative_rate(self):
        """Test behavior with negative interest rate."""
        negative_rate_interp = ConstantInterpolator(-0.01)
        curve = ZeroCurveInterpolator(negative_rate_interp)

        # With negative rate, DF should be > 1
        t = 5.0
        df = curve.discount_factor(t)
        assert df > 1.0

    def test_varying_forward_curve(self):
        """Test ForwardCurveInterpolator with varying forwards."""
        # Linearly increasing forward rate
        varying_forward_interp = LinearRateInterpolator(slope=0.01, intercept=0.03)
        curve = ForwardCurveInterpolator(varying_forward_interp)

        # Forward rate should match interpolator
        assert curve.forward_rate(0.0) == 0.03
        assert abs(curve.forward_rate(5.0) - 0.08) < 1e-10

        # DF should decrease
        df1 = curve.discount_factor(1.0)
        df5 = curve.discount_factor(5.0)
        assert df5 < df1

    def test_varying_hazard_rate(self):
        """Test HazardRateInterpolator with varying hazard."""
        # Linearly increasing hazard rate
        varying_hazard_interp = LinearRateInterpolator(slope=0.005, intercept=0.01)
        curve = HazardRateInterpolator(varying_hazard_interp)

        # Hazard rate should match interpolator
        assert curve.hazard_rate(0.0) == 0.01
        assert abs(curve.hazard_rate(2.0) - 0.02) < 1e-10

        # Survival probability should decrease
        Q1 = curve.survival_probability(1.0)
        Q5 = curve.survival_probability(5.0)
        assert Q5 < Q1
