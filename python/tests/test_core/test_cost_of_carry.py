"""
Tests for Cost of Carry Protocol.

Tests the asset-class agnostic cost of carry abstraction used
in unified option pricing.
"""

import math
import pytest

from quantpricer.core.cost_of_carry import (
    CostOfCarry,
    EquityCostOfCarry,
    FXCostOfCarry,
    CommodityCostOfCarry,
    FuturesCostOfCarry,
    RatesCostOfCarry,
    ForwardCurveCostOfCarry,
    equity_cost_of_carry,
    fx_cost_of_carry,
    commodity_cost_of_carry,
    futures_cost_of_carry,
    rates_cost_of_carry,
)


class TestEquityCostOfCarry:
    """Tests for equity cost of carry (b = r - q)."""

    def test_zero_dividend(self):
        """With no dividends, b = r."""
        coc = EquityCostOfCarry(dividend_yield=0.0)
        assert coc.drift(0.05) == pytest.approx(0.05)

    def test_with_dividend(self):
        """With dividends, b = r - q."""
        coc = EquityCostOfCarry(dividend_yield=0.02)
        assert coc.drift(0.05) == pytest.approx(0.03)

    def test_high_dividend(self):
        """High dividend can make drift negative."""
        coc = EquityCostOfCarry(dividend_yield=0.08)
        assert coc.drift(0.05) == pytest.approx(-0.03)

    def test_forward_factor(self):
        """Forward factor = exp(b * T)."""
        coc = EquityCostOfCarry(dividend_yield=0.02)
        # b = 0.05 - 0.02 = 0.03, T = 1
        expected = math.exp(0.03 * 1.0)
        assert coc.forward_factor(0.05, 1.0) == pytest.approx(expected)

    def test_forward_factor_two_years(self):
        """Forward factor for 2 years."""
        coc = EquityCostOfCarry(dividend_yield=0.02)
        # b = 0.03, T = 2
        expected = math.exp(0.03 * 2.0)
        assert coc.forward_factor(0.05, 2.0) == pytest.approx(expected)

    def test_repr(self):
        """Test string representation."""
        coc = EquityCostOfCarry(dividend_yield=0.02)
        assert "0.0200" in repr(coc)

    def test_frozen_dataclass(self):
        """Verify immutability."""
        coc = EquityCostOfCarry(dividend_yield=0.02)
        with pytest.raises(AttributeError):
            coc.dividend_yield = 0.05

    def test_factory_function(self):
        """Test factory function."""
        coc = equity_cost_of_carry(dividend_yield=0.03)
        assert isinstance(coc, EquityCostOfCarry)
        assert coc.dividend_yield == 0.03


class TestFXCostOfCarry:
    """Tests for FX cost of carry (b = r_d - r_f)."""

    def test_positive_rate_differential(self):
        """Domestic rate > foreign rate."""
        coc = FXCostOfCarry(foreign_rate=0.02)
        # b = 0.05 - 0.02 = 0.03
        assert coc.drift(0.05) == pytest.approx(0.03)

    def test_negative_rate_differential(self):
        """Domestic rate < foreign rate (negative drift)."""
        coc = FXCostOfCarry(foreign_rate=0.08)
        # b = 0.05 - 0.08 = -0.03
        assert coc.drift(0.05) == pytest.approx(-0.03)

    def test_equal_rates(self):
        """Equal rates give zero drift."""
        coc = FXCostOfCarry(foreign_rate=0.05)
        assert coc.drift(0.05) == pytest.approx(0.0)

    def test_forward_factor(self):
        """Forward factor for FX = exp((r_d - r_f) * T)."""
        coc = FXCostOfCarry(foreign_rate=0.02)
        # b = 0.05 - 0.02 = 0.03, T = 0.5
        expected = math.exp(0.03 * 0.5)
        assert coc.forward_factor(0.05, 0.5) == pytest.approx(expected)

    def test_forward_discount(self):
        """Negative rate differential leads to forward discount."""
        coc = FXCostOfCarry(foreign_rate=0.08)
        # b = -0.03, T = 1 -> factor < 1
        factor = coc.forward_factor(0.05, 1.0)
        assert factor < 1.0
        assert factor == pytest.approx(math.exp(-0.03))

    def test_repr(self):
        """Test string representation."""
        coc = FXCostOfCarry(foreign_rate=0.03)
        assert "0.0300" in repr(coc)

    def test_factory_function(self):
        """Test factory function."""
        coc = fx_cost_of_carry(foreign_rate=0.04)
        assert isinstance(coc, FXCostOfCarry)
        assert coc.foreign_rate == 0.04


class TestCommodityCostOfCarry:
    """Tests for commodity cost of carry (b = r - c + y)."""

    def test_zero_convenience_storage(self):
        """With no convenience yield or storage, b = r."""
        coc = CommodityCostOfCarry()
        assert coc.drift(0.05) == pytest.approx(0.05)

    def test_convenience_yield_only(self):
        """Convenience yield reduces drift."""
        coc = CommodityCostOfCarry(convenience_yield=0.02)
        # b = 0.05 - 0.02 + 0 = 0.03
        assert coc.drift(0.05) == pytest.approx(0.03)

    def test_storage_cost_only(self):
        """Storage cost increases drift."""
        coc = CommodityCostOfCarry(storage_cost=0.01)
        # b = 0.05 - 0 + 0.01 = 0.06
        assert coc.drift(0.05) == pytest.approx(0.06)

    def test_convenience_and_storage(self):
        """Both convenience yield and storage cost."""
        coc = CommodityCostOfCarry(convenience_yield=0.03, storage_cost=0.01)
        # b = 0.05 - 0.03 + 0.01 = 0.03
        assert coc.drift(0.05) == pytest.approx(0.03)

    def test_high_convenience_yield(self):
        """High convenience yield can create backwardation (negative b)."""
        coc = CommodityCostOfCarry(convenience_yield=0.10)
        # b = 0.05 - 0.10 + 0 = -0.05 (backwardation)
        assert coc.drift(0.05) == pytest.approx(-0.05)

    def test_forward_factor_contango(self):
        """Contango: forward > spot (positive b)."""
        coc = CommodityCostOfCarry(convenience_yield=0.01, storage_cost=0.02)
        # b = 0.05 - 0.01 + 0.02 = 0.06
        factor = coc.forward_factor(0.05, 1.0)
        assert factor > 1.0
        assert factor == pytest.approx(math.exp(0.06))

    def test_forward_factor_backwardation(self):
        """Backwardation: forward < spot (negative b)."""
        coc = CommodityCostOfCarry(convenience_yield=0.10, storage_cost=0.01)
        # b = 0.05 - 0.10 + 0.01 = -0.04
        factor = coc.forward_factor(0.05, 1.0)
        assert factor < 1.0
        assert factor == pytest.approx(math.exp(-0.04))

    def test_repr(self):
        """Test string representation."""
        coc = CommodityCostOfCarry(convenience_yield=0.03, storage_cost=0.01)
        repr_str = repr(coc)
        assert "0.0300" in repr_str
        assert "0.0100" in repr_str

    def test_factory_function(self):
        """Test factory function."""
        coc = commodity_cost_of_carry(convenience_yield=0.02, storage_cost=0.005)
        assert isinstance(coc, CommodityCostOfCarry)
        assert coc.convenience_yield == 0.02
        assert coc.storage_cost == 0.005


class TestFuturesCostOfCarry:
    """Tests for futures cost of carry (b = 0)."""

    def test_always_zero_drift(self):
        """Futures have zero cost of carry."""
        coc = FuturesCostOfCarry()
        assert coc.drift(0.05) == 0.0
        assert coc.drift(0.10) == 0.0
        assert coc.drift(-0.01) == 0.0

    def test_forward_factor_always_one(self):
        """Forward factor is always 1 for futures."""
        coc = FuturesCostOfCarry()
        assert coc.forward_factor(0.05, 1.0) == 1.0
        assert coc.forward_factor(0.10, 5.0) == 1.0
        assert coc.forward_factor(-0.01, 0.25) == 1.0

    def test_repr(self):
        """Test string representation."""
        coc = FuturesCostOfCarry()
        assert repr(coc) == "FuturesCostOfCarry()"

    def test_factory_function(self):
        """Test factory function."""
        coc = futures_cost_of_carry()
        assert isinstance(coc, FuturesCostOfCarry)


class TestRatesCostOfCarry:
    """Tests for rates cost of carry (b = 0)."""

    def test_always_zero_drift(self):
        """Rates have zero cost of carry."""
        coc = RatesCostOfCarry()
        assert coc.drift(0.05) == 0.0
        assert coc.drift(0.10) == 0.0

    def test_forward_factor_always_one(self):
        """Forward factor is always 1 for rates."""
        coc = RatesCostOfCarry()
        assert coc.forward_factor(0.05, 1.0) == 1.0

    def test_repr(self):
        """Test string representation."""
        coc = RatesCostOfCarry()
        assert repr(coc) == "RatesCostOfCarry()"

    def test_factory_function(self):
        """Test factory function."""
        coc = rates_cost_of_carry()
        assert isinstance(coc, RatesCostOfCarry)


class TestProtocolCompliance:
    """Test that all implementations satisfy the CostOfCarry protocol."""

    @pytest.mark.parametrize("coc_class,kwargs", [
        (EquityCostOfCarry, {"dividend_yield": 0.02}),
        (FXCostOfCarry, {"foreign_rate": 0.03}),
        (CommodityCostOfCarry, {"convenience_yield": 0.01}),
        (FuturesCostOfCarry, {}),
        (RatesCostOfCarry, {}),
    ])
    def test_protocol_compliance(self, coc_class, kwargs):
        """All implementations satisfy CostOfCarry protocol."""
        coc = coc_class(**kwargs)
        assert isinstance(coc, CostOfCarry)

    @pytest.mark.parametrize("coc_class,kwargs", [
        (EquityCostOfCarry, {"dividend_yield": 0.02}),
        (FXCostOfCarry, {"foreign_rate": 0.03}),
        (CommodityCostOfCarry, {"convenience_yield": 0.01}),
        (FuturesCostOfCarry, {}),
        (RatesCostOfCarry, {}),
    ])
    def test_has_drift_method(self, coc_class, kwargs):
        """All implementations have drift() method."""
        coc = coc_class(**kwargs)
        result = coc.drift(0.05)
        assert isinstance(result, float)

    @pytest.mark.parametrize("coc_class,kwargs", [
        (EquityCostOfCarry, {"dividend_yield": 0.02}),
        (FXCostOfCarry, {"foreign_rate": 0.03}),
        (CommodityCostOfCarry, {"convenience_yield": 0.01}),
        (FuturesCostOfCarry, {}),
        (RatesCostOfCarry, {}),
    ])
    def test_has_forward_factor_method(self, coc_class, kwargs):
        """All implementations have forward_factor() method."""
        coc = coc_class(**kwargs)
        result = coc.forward_factor(0.05, 1.0)
        assert isinstance(result, float)
        assert result > 0  # Forward factor always positive


class TestFXCostOfCarryDomesticRate:
    """Tests for FXCostOfCarry domestic_rate property."""

    def test_domestic_rate_is_none(self):
        """Domestic rate property returns None (passed to drift)."""
        coc = FXCostOfCarry(foreign_rate=0.03)
        assert coc.domestic_rate is None


class TestForwardCurveCostOfCarry:
    """Tests for ForwardCurveCostOfCarry class."""

    @pytest.fixture
    def contango_curve(self):
        """Forward curve in contango (upward sloping)."""
        from quantpricer.core.cost_of_carry import ForwardCurveCostOfCarry

        return ForwardCurveCostOfCarry(
            forward_curve={0.25: 76.0, 0.5: 78.0, 1.0: 82.0},
            spot=74.0,
            risk_free_rate=0.05,
        )

    @pytest.fixture
    def backwardation_curve(self):
        """Forward curve in backwardation (downward sloping)."""
        from quantpricer.core.cost_of_carry import ForwardCurveCostOfCarry

        return ForwardCurveCostOfCarry(
            forward_curve={0.25: 72.0, 0.5: 70.0, 1.0: 68.0},
            spot=74.0,
            risk_free_rate=0.05,
        )

    def test_get_forward_exact_time(self, contango_curve):
        """Test get_forward at exact curve point."""
        assert contango_curve.get_forward(0.25) == 76.0
        assert contango_curve.get_forward(0.5) == 78.0
        assert contango_curve.get_forward(1.0) == 82.0

    def test_get_forward_interpolated(self, contango_curve):
        """Test get_forward with linear interpolation."""
        # Between 0.25 and 0.5
        f = contango_curve.get_forward(0.375)
        # Linear: 76 + (78-76) * (0.375-0.25)/(0.5-0.25) = 77.0
        assert f == pytest.approx(77.0)

    def test_get_forward_at_zero(self, contango_curve):
        """Test get_forward at t=0 returns spot."""
        assert contango_curve.get_forward(0.0) == 74.0

    def test_get_forward_negative_time(self, contango_curve):
        """Test get_forward with negative time returns spot."""
        assert contango_curve.get_forward(-0.1) == 74.0

    def test_get_forward_before_first_point(self, contango_curve):
        """Test extrapolation before first curve point."""
        # At t=0.125 (halfway to 0.25)
        f = contango_curve.get_forward(0.125)
        # Linear from spot to first point: 74 + (76-74) * 0.125/0.25 = 75.0
        assert f == pytest.approx(75.0)

    def test_get_forward_beyond_horizon(self, contango_curve):
        """Test flat extrapolation beyond curve."""
        assert contango_curve.get_forward(2.0) == 82.0
        assert contango_curve.get_forward(5.0) == 82.0

    def test_get_forwards_multiple(self, contango_curve):
        """Test get_forwards for multiple times."""
        times = [0.0, 0.25, 0.5, 1.0]
        forwards = contango_curve.get_forwards(times)

        assert forwards == [74.0, 76.0, 78.0, 82.0]

    def test_drift_contango(self, contango_curve):
        """Test drift calculation for contango curve."""
        b = contango_curve.drift(0.05)
        # Contango curve should have positive drift
        assert b > 0

    def test_drift_backwardation(self, backwardation_curve):
        """Test drift calculation for backwardation curve."""
        b = backwardation_curve.drift(0.05)
        # Backwardation should have negative drift
        assert b < 0

    def test_drift_empty_curve(self):
        """Test drift with empty curve returns zero."""
        from quantpricer.core.cost_of_carry import ForwardCurveCostOfCarry

        coc = ForwardCurveCostOfCarry(forward_curve={}, spot=100.0)
        assert coc.drift(0.05) == 0.0

    def test_forward_factor(self, contango_curve):
        """Test forward_factor returns F(t)/S."""
        factor = contango_curve.forward_factor(0.05, 0.25)
        # F(0.25) / spot = 76 / 74
        assert factor == pytest.approx(76.0 / 74.0)

    def test_forward_factor_at_one_year(self, contango_curve):
        """Test forward_factor at 1 year."""
        factor = contango_curve.forward_factor(0.05, 1.0)
        # F(1.0) / spot = 82 / 74
        assert factor == pytest.approx(82.0 / 74.0)

    def test_forward_factor_zero_spot(self):
        """Test forward_factor with zero spot returns 1."""
        from quantpricer.core.cost_of_carry import ForwardCurveCostOfCarry

        coc = ForwardCurveCostOfCarry(
            forward_curve={1.0: 100.0},
            spot=0.0,
        )
        assert coc.forward_factor(0.05, 1.0) == 1.0

    def test_repr(self, contango_curve):
        """Test string representation."""
        repr_str = repr(contango_curve)
        assert "ForwardCurveCostOfCarry" in repr_str
        assert "74.00" in repr_str
        assert "n_points=3" in repr_str

    def test_interpolate_in_empty_curve(self):
        """Test _interpolate returns spot for empty curve."""
        from quantpricer.core.cost_of_carry import ForwardCurveCostOfCarry

        coc = ForwardCurveCostOfCarry(forward_curve={}, spot=100.0)
        assert coc._interpolate(0.5) == 100.0

    def test_factory_function(self):
        """Test forward_curve_cost_of_carry factory function."""
        from quantpricer.core.cost_of_carry import forward_curve_cost_of_carry

        coc = forward_curve_cost_of_carry(
            forward_curve={0.5: 105.0, 1.0: 110.0},
            spot=100.0,
            risk_free_rate=0.05,
        )
        assert coc.spot == 100.0
        assert coc.get_forward(0.5) == 105.0


class TestUseCases:
    """Integration tests for real-world use cases."""

    def test_equity_option_drift(self):
        """Simulate equity option pricing setup."""
        # SPY with 1.5% dividend yield
        coc = EquityCostOfCarry(dividend_yield=0.015)
        r = 0.05  # 5% risk-free rate

        b = coc.drift(r)
        assert b == pytest.approx(0.035)  # 3.5% drift

        # 1-year forward factor
        F_factor = coc.forward_factor(r, 1.0)
        # If S = 100, F = 100 * exp(0.035) ≈ 103.56
        assert F_factor == pytest.approx(math.exp(0.035))

    def test_fx_option_drift(self):
        """Simulate FX option pricing setup (EUR/USD)."""
        # EUR rate = 4%, USD rate = 5%
        coc = FXCostOfCarry(foreign_rate=0.04)  # EUR is foreign
        r = 0.05  # USD is domestic

        b = coc.drift(r)
        assert b == pytest.approx(0.01)  # 1% drift

        # 6-month forward factor
        F_factor = coc.forward_factor(r, 0.5)
        assert F_factor == pytest.approx(math.exp(0.01 * 0.5))

    def test_crude_oil_option_drift(self):
        """Simulate crude oil option with convenience yield."""
        # Oil with 3% convenience yield, 0.5% storage
        coc = CommodityCostOfCarry(convenience_yield=0.03, storage_cost=0.005)
        r = 0.05

        b = coc.drift(r)
        # b = 0.05 - 0.03 + 0.005 = 0.025
        assert b == pytest.approx(0.025)

    def test_futures_option_drift(self):
        """Simulate option on S&P 500 futures."""
        coc = FuturesCostOfCarry()
        r = 0.05

        # Futures already incorporate cost of carry
        b = coc.drift(r)
        assert b == 0.0

        # No adjustment to forward
        F_factor = coc.forward_factor(r, 1.0)
        assert F_factor == 1.0

    def test_mixed_portfolio(self):
        """Test handling multiple asset classes in a portfolio."""
        positions = [
            ("AAPL", EquityCostOfCarry(dividend_yield=0.005)),
            ("EUR/USD", FXCostOfCarry(foreign_rate=0.04)),
            ("CL", CommodityCostOfCarry(convenience_yield=0.02)),
            ("ES", FuturesCostOfCarry()),
        ]

        r = 0.05
        drifts = {name: coc.drift(r) for name, coc in positions}

        assert drifts["AAPL"] == pytest.approx(0.045)
        assert drifts["EUR/USD"] == pytest.approx(0.01)
        assert drifts["CL"] == pytest.approx(0.03)
        assert drifts["ES"] == pytest.approx(0.0)


class TestForwardCurveCostOfCarryExtrapolation:
    """Tests for forward curve cost of carry extrapolation."""

    def test_extrapolation_beyond_last_time(self):
        """Test extrapolation beyond the last time point in forward curve."""
        forward_curve = {
            0.25: 105.0,
            0.5: 106.0,
            1.0: 108.0,  # Last point
        }
        coc = ForwardCurveCostOfCarry(spot=100.0, forward_curve=forward_curve)

        # Request time beyond last point
        forward = coc.get_forward(2.0)

        # Should return the last value (flat extrapolation)
        assert forward == 108.0

    def test_drift_with_zero_spot(self):
        """Test drift calculation with zero spot price."""
        forward_curve = {
            0.25: 105.0,
            0.5: 106.0,
        }
        # Zero spot price
        coc = ForwardCurveCostOfCarry(spot=0.0, forward_curve=forward_curve)

        # Should return 0.0 when calculation is invalid
        drift = coc.drift(risk_free_rate=0.05)
        assert drift == 0.0

    def test_drift_with_zero_forward(self):
        """Test drift calculation with zero forward price."""
        forward_curve = {
            0.25: 0.0,  # Zero forward
            0.5: 0.0,
        }
        coc = ForwardCurveCostOfCarry(spot=100.0, forward_curve=forward_curve)

        # Should return 0.0 when calculation is invalid
        drift = coc.drift(risk_free_rate=0.05)
        assert drift == 0.0

    def test_interpolate_second_interval(self):
        """Test interpolation in second interval to exercise loop continuation (273->272)."""
        coc = ForwardCurveCostOfCarry(
            spot=100.0,
            forward_curve={0.25: 102.0, 0.5: 104.0, 1.0: 108.0},
        )
        # t=0.75 is in the second interval [0.5, 1.0]
        # First iteration (i=0): 0.25 <= 0.75 <= 0.5 → False → loop continues
        # Second iteration (i=1): 0.5 <= 0.75 <= 1.0 → True → interpolate
        f = coc.get_forward(0.75)
        # Linear: 104 + (108-104) * (0.75-0.5)/(1.0-0.5) = 106.0
        assert f == pytest.approx(106.0)
