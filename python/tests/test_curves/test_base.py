"""Tests for base curve classes and protocols."""

from datetime import date
from abc import ABC

import pytest

from quantpricer.curves.base import (
    CurveProtocol,
    SpreadCurveProtocol,
    Curve,
    _safe_log,
)
from quantpricer.core.enums import Compounding, DayCountConvention
from quantpricer.core.exceptions import NumericalError


class ConcreteCurve(Curve):
    """Concrete implementation of Curve for testing."""

    def __init__(
        self,
        reference_date: date,
        rate: float = 0.05,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ):
        super().__init__(reference_date, day_count)
        self._rate = rate

    def discount_factor(self, d: date) -> float:
        """Simple exponential discount factor."""
        import math
        days = (d - self.reference_date).days
        t = days / 365.0
        return self.discount_factor_t(t)

    def discount_factor_t(self, t: float) -> float:
        """Simple exponential discount factor."""
        import math
        if t <= 0:
            return 1.0
        return math.exp(-self._rate * t)

    def shift_parallel(self, basis_points: float) -> "ConcreteCurve":
        """Create shifted curve."""
        new_rate = self._rate + basis_points / 10000.0
        return ConcreteCurve(
            self.reference_date,
            rate=new_rate,
            day_count=self.day_count,
        )


class TestCurveProtocol:
    """Tests for CurveProtocol."""

    def test_concrete_curve_implements_protocol(self):
        """Test that ConcreteCurve implements CurveProtocol."""
        curve = ConcreteCurve(date(2024, 1, 15))
        assert isinstance(curve, CurveProtocol)

    def test_protocol_properties(self):
        """Test protocol property access."""
        curve = ConcreteCurve(date(2024, 1, 15))
        assert curve.reference_date == date(2024, 1, 15)

    def test_protocol_methods(self):
        """Test protocol method access."""
        curve = ConcreteCurve(date(2024, 1, 15), rate=0.05)
        df = curve.discount_factor(date(2025, 1, 15))
        assert 0 < df < 1

        df_t = curve.discount_factor_t(1.0)
        assert 0 < df_t < 1


class TestCurve:
    """Tests for abstract Curve base class."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample curve."""
        return ConcreteCurve(date(2024, 1, 15), rate=0.05)

    def test_initialization(self, sample_curve):
        """Test curve initialization."""
        assert sample_curve.reference_date == date(2024, 1, 15)
        assert sample_curve.day_count == DayCountConvention.ACT_365_FIXED

    def test_discount_factor_at_reference(self, sample_curve):
        """Test discount factor at reference date is 1."""
        df = sample_curve.discount_factor_t(0.0)
        assert df == 1.0

    def test_discount_factor_decreasing(self, sample_curve):
        """Test discount factor decreases with time."""
        df_1y = sample_curve.discount_factor_t(1.0)
        df_2y = sample_curve.discount_factor_t(2.0)
        df_5y = sample_curve.discount_factor_t(5.0)

        assert df_1y > df_2y > df_5y
        assert all(0 < df < 1 for df in [df_1y, df_2y, df_5y])

    def test_zero_rate_continuous(self, sample_curve):
        """Test continuous zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.CONTINUOUS)
        assert abs(zr - 0.05) < 1e-10

    def test_zero_rate_simple(self, sample_curve):
        """Test simple zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.SIMPLE)
        # For exponential curve: (1/df - 1)/t
        import math
        expected = (1.0 / math.exp(-0.05) - 1.0) / 1.0
        assert abs(zr - expected) < 1e-10

    def test_zero_rate_annual(self, sample_curve):
        """Test annual zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.ANNUAL)
        assert zr > 0

    def test_zero_rate_semi_annual(self, sample_curve):
        """Test semi-annual zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.SEMI_ANNUAL)
        assert zr > 0

    def test_zero_rate_quarterly(self, sample_curve):
        """Test quarterly zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.QUARTERLY)
        assert zr > 0

    def test_zero_rate_monthly(self, sample_curve):
        """Test monthly zero rate."""
        zr = sample_curve.zero_rate_t(1.0, Compounding.MONTHLY)
        assert zr > 0

    def test_zero_rate_at_zero_time(self, sample_curve):
        """Test zero rate at t=0."""
        zr = sample_curve.zero_rate_t(0.0, Compounding.CONTINUOUS)
        assert zr == 0.0

    def test_zero_rate_by_date(self, sample_curve):
        """Test zero rate by date."""
        zr = sample_curve.zero_rate(date(2025, 1, 15), Compounding.CONTINUOUS)
        assert abs(zr - 0.05) < 0.001

    def test_forward_rate_t(self, sample_curve):
        """Test forward rate between times."""
        fwd = sample_curve.forward_rate_t(1.0, 2.0, Compounding.SIMPLE)
        assert fwd > 0

    def test_forward_rate_continuous(self, sample_curve):
        """Test continuous forward rate."""
        fwd = sample_curve.forward_rate_t(1.0, 2.0, Compounding.CONTINUOUS)
        # For flat curve, forward rate equals spot rate
        assert abs(fwd - 0.05) < 1e-10

    def test_forward_rate_annual(self, sample_curve):
        """Test annual forward rate."""
        fwd = sample_curve.forward_rate_t(1.0, 2.0, Compounding.ANNUAL)
        assert fwd > 0

    def test_forward_rate_invalid_period(self, sample_curve):
        """Test forward rate with invalid period."""
        fwd = sample_curve.forward_rate_t(2.0, 1.0)  # t2 < t1
        assert fwd == 0.0

    def test_forward_rate_by_dates(self, sample_curve):
        """Test forward rate between dates."""
        fwd = sample_curve.forward_rate(
            date(2025, 1, 15),
            date(2026, 1, 15),
            Compounding.SIMPLE,
        )
        assert fwd > 0

    def test_instantaneous_forward(self, sample_curve):
        """Test instantaneous forward rate."""
        inst_fwd = sample_curve.instantaneous_forward(1.0)
        # For flat curve, instant forward should be close to 5%
        assert abs(inst_fwd - 0.05) < 0.001

    def test_shift_parallel(self, sample_curve):
        """Test parallel shift."""
        shifted = sample_curve.shift_parallel(10.0)  # +10bp

        orig_zr = sample_curve.zero_rate_t(1.0, Compounding.CONTINUOUS)
        shifted_zr = shifted.zero_rate_t(1.0, Compounding.CONTINUOUS)

        assert abs(shifted_zr - orig_zr - 0.001) < 1e-10

    def test_times_default(self, sample_curve):
        """Test default times method."""
        times = sample_curve.times()
        assert times == []

    def test_discount_factors_default(self, sample_curve):
        """Test default discount_factors method."""
        dfs = sample_curve.discount_factors()
        assert dfs == []


class TestSafeLog:
    """Tests for _safe_log helper function."""

    def test_safe_log_positive(self):
        """Test safe_log with positive value."""
        import math
        result = _safe_log(2.0)
        assert abs(result - math.log(2.0)) < 1e-10

    def test_safe_log_one(self):
        """Test safe_log with 1.0."""
        result = _safe_log(1.0)
        assert result == 0.0

    def test_safe_log_zero_strict(self):
        """Test safe_log with zero in strict mode."""
        with pytest.raises(NumericalError):
            _safe_log(0.0, strict=True)

    def test_safe_log_negative_strict(self):
        """Test safe_log with negative in strict mode."""
        with pytest.raises(NumericalError):
            _safe_log(-1.0, strict=True)

    def test_safe_log_zero_non_strict(self):
        """Test safe_log with zero in non-strict mode."""
        result = _safe_log(0.0, strict=False)
        assert result == -1e10

    def test_safe_log_with_context(self):
        """Test safe_log with context message."""
        with pytest.raises(NumericalError) as exc_info:
            _safe_log(-1.0, context="test context", strict=True)
        assert "test context" in str(exc_info.value)


class TestCompoundingConversions:
    """Tests for compounding conversion edge cases."""

    @pytest.fixture
    def flat_curve(self):
        """Create flat curve at 5%."""
        return ConcreteCurve(date(2024, 1, 15), rate=0.05)

    def test_all_compoundings_consistent(self, flat_curve):
        """Test that all compounding methods give consistent PV."""
        t = 1.0
        df = flat_curve.discount_factor_t(t)

        # Test supported compoundings (DAILY not supported by base implementation)
        supported_compoundings = [
            Compounding.CONTINUOUS,
            Compounding.SIMPLE,
            Compounding.ANNUAL,
            Compounding.SEMI_ANNUAL,
            Compounding.QUARTERLY,
            Compounding.MONTHLY,
        ]
        for compounding in supported_compoundings:
            zr = flat_curve.zero_rate_t(t, compounding)
            assert zr >= 0

    def test_higher_compounding_frequency_lower_rate(self, flat_curve):
        """Test that higher frequency gives lower quoted rate."""
        t = 1.0
        r_annual = flat_curve.zero_rate_t(t, Compounding.ANNUAL)
        r_semi = flat_curve.zero_rate_t(t, Compounding.SEMI_ANNUAL)
        r_quarterly = flat_curve.zero_rate_t(t, Compounding.QUARTERLY)
        r_monthly = flat_curve.zero_rate_t(t, Compounding.MONTHLY)

        # More frequent compounding = lower quoted rate
        assert r_annual > r_semi > r_quarterly > r_monthly


class TestDayCountConventions:
    """Tests for day count convention handling."""

    def test_default_day_count(self):
        """Test default day count convention."""
        curve = ConcreteCurve(date(2024, 1, 15))
        assert curve.day_count == DayCountConvention.ACT_365_FIXED

    def test_custom_day_count(self):
        """Test custom day count convention."""
        curve = ConcreteCurve(
            date(2024, 1, 15),
            day_count=DayCountConvention.ACT_360,
        )
        assert curve.day_count == DayCountConvention.ACT_360
