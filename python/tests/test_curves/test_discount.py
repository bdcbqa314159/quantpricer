"""
Tests for discount curves.
"""

import pytest

pytestmark = pytest.mark.rates
import math
from datetime import date

from quantpricer.core.enums import DayCountConvention, Compounding
from quantpricer.curves.discount import DiscountCurve


class TestDiscountCurve:
    """Tests for DiscountCurve class."""

    @pytest.fixture
    def flat_curve(self) -> DiscountCurve:
        """Create a flat 5% curve."""
        return DiscountCurve.flat(
            reference_date=date(2024, 1, 15),
            rate=0.05,
            compounding=Compounding.CONTINUOUS,
        )

    @pytest.fixture
    def sample_curve(self) -> DiscountCurve:
        """Create a sample curve with multiple points."""
        times = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
        # Discount factors for approximately 5% flat rate
        dfs = [math.exp(-0.05 * t) for t in times]

        return DiscountCurve(
            reference_date=date(2024, 1, 15),
            times=times,
            discount_factors=dfs,
        )

    def test_flat_curve_discount_factor(self, flat_curve: DiscountCurve):
        """Test discount factor calculation for flat curve."""
        # At t=1, DF should be exp(-0.05) ≈ 0.9512
        df = flat_curve.discount_factor_t(1.0)
        expected = math.exp(-0.05)
        assert abs(df - expected) < 1e-6

    def test_flat_curve_zero_rate(self, flat_curve: DiscountCurve):
        """Test zero rate calculation for flat curve."""
        zr = flat_curve.zero_rate_t(1.0, Compounding.CONTINUOUS)
        assert abs(zr - 0.05) < 1e-6

    def test_flat_curve_forward_rate(self, flat_curve: DiscountCurve):
        """Test forward rate for flat curve (should equal spot rate)."""
        fwd = flat_curve.forward_rate_t(1.0, 2.0, Compounding.CONTINUOUS)
        assert abs(fwd - 0.05) < 1e-6

    def test_discount_factor_at_zero(self, sample_curve: DiscountCurve):
        """Test DF at t=0 is 1."""
        df = sample_curve.discount_factor_t(0.0)
        assert df == 1.0

    def test_discount_factor_decreasing(self, sample_curve: DiscountCurve):
        """Test that discount factors decrease with time."""
        times = [0.5, 1.0, 2.0, 5.0]
        dfs = [sample_curve.discount_factor_t(t) for t in times]

        for i in range(len(dfs) - 1):
            assert dfs[i] > dfs[i + 1], "Discount factors should decrease"

    def test_zero_rate_positive(self, sample_curve: DiscountCurve):
        """Test that zero rates are positive."""
        for t in [0.25, 1.0, 5.0, 10.0]:
            zr = sample_curve.zero_rate_t(t, Compounding.CONTINUOUS)
            assert zr > 0, f"Zero rate at t={t} should be positive"

    def test_from_zero_rates(self):
        """Test curve construction from zero rates."""
        ref_date = date(2024, 1, 15)
        times = [1.0, 2.0, 5.0, 10.0]
        rates = [0.05, 0.048, 0.045, 0.042]

        curve = DiscountCurve.from_zero_rates(
            reference_date=ref_date,
            times=times,
            zero_rates=rates,
            compounding=Compounding.CONTINUOUS,
        )

        # Check zero rates match
        for t, r in zip(times, rates):
            zr = curve.zero_rate_t(t, Compounding.CONTINUOUS)
            assert abs(zr - r) < 1e-6

    def test_parallel_shift(self, flat_curve: DiscountCurve):
        """Test parallel shift of curve."""
        shifted = flat_curve.shift_parallel(100)  # +100bp

        # Original should be 5%, shifted should be 6%
        zr_original = flat_curve.zero_rate_t(1.0, Compounding.CONTINUOUS)
        zr_shifted = shifted.zero_rate_t(1.0, Compounding.CONTINUOUS)

        assert abs(zr_original - 0.05) < 1e-6
        assert abs(zr_shifted - 0.06) < 1e-4  # Allow for numerical error

    def test_compounding_conversions(self, flat_curve: DiscountCurve):
        """Test zero rate with different compounding conventions."""
        t = 1.0
        r_cont = flat_curve.zero_rate_t(t, Compounding.CONTINUOUS)
        r_annual = flat_curve.zero_rate_t(t, Compounding.ANNUAL)
        r_semi = flat_curve.zero_rate_t(t, Compounding.SEMI_ANNUAL)

        # All should give same DF when converted back
        df = flat_curve.discount_factor_t(t)

        df_from_cont = math.exp(-r_cont * t)
        df_from_annual = (1 + r_annual) ** (-t)
        df_from_semi = (1 + r_semi / 2) ** (-2 * t)

        assert abs(df - df_from_cont) < 1e-10
        assert abs(df - df_from_annual) < 1e-10
        assert abs(df - df_from_semi) < 1e-10


class TestForwardRates:
    """Tests for forward rate calculations."""

    @pytest.fixture
    def upward_sloping_curve(self) -> DiscountCurve:
        """Create an upward sloping curve."""
        ref_date = date(2024, 1, 15)
        times = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
        rates = [0.04, 0.042, 0.045, 0.048, 0.050, 0.052]

        return DiscountCurve.from_zero_rates(
            reference_date=ref_date,
            times=times,
            zero_rates=rates,
            compounding=Compounding.CONTINUOUS,
        )

    def test_forward_rate_positive(self, upward_sloping_curve: DiscountCurve):
        """Test forward rates are positive."""
        fwd = upward_sloping_curve.forward_rate_t(1.0, 2.0, Compounding.SIMPLE)
        assert fwd > 0

    def test_forward_rate_upward_curve(self, upward_sloping_curve: DiscountCurve):
        """Test forward > spot for upward sloping curve."""
        t = 5.0
        spot = upward_sloping_curve.zero_rate_t(t, Compounding.CONTINUOUS)
        fwd = upward_sloping_curve.forward_rate_t(t, t + 1.0, Compounding.CONTINUOUS)

        # For upward sloping curve, forward > spot
        assert fwd > spot

    def test_instantaneous_forward(self, upward_sloping_curve: DiscountCurve):
        """Test instantaneous forward rate calculation."""
        t = 5.0
        inst_fwd = upward_sloping_curve.instantaneous_forward(t)

        # Should be positive
        assert inst_fwd > 0

        # Should be close to forward rate over small interval
        fwd_small = upward_sloping_curve.forward_rate_t(
            t, t + 0.01, Compounding.CONTINUOUS
        )
        assert abs(inst_fwd - fwd_small) < 0.002  # Allow for numerical differentiation error
