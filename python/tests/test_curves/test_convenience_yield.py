"""Tests for convenience yield curves."""

import math
from datetime import date, timedelta

import pytest

from quantpricer.curves.convenience_yield import (
    ConvenienceYieldCurve,
    ConvenienceYieldModel,
    InterpolationMethod,
    ForwardQuote,
    SeasonalPattern,
    InventoryData,
    MeanRevertingConvenienceYield,
    MeanRevertingCYParams,
    bootstrap_convenience_yield,
    calculate_basis,
    is_backwardated,
    is_contango,
    analyze_curve_shape,
    NATURAL_GAS_SEASONAL,
    HEATING_OIL_SEASONAL,
    AGRICULTURAL_SEASONAL,
)


class TestConvenienceYieldCurve:
    """Tests for ConvenienceYieldCurve class."""

    @pytest.fixture
    def sample_curve(self):
        """Create a sample convenience yield curve."""
        return ConvenienceYieldCurve(
            valuation_date=date(2024, 1, 15),
            spot_price=75.0,
            risk_free_rate=0.05,
            storage_cost_rate=0.02,
            interpolation=InterpolationMethod.LINEAR,
        )

    @pytest.fixture
    def sample_quotes(self):
        """Create sample forward quotes."""
        base_date = date(2024, 1, 15)
        return [
            ForwardQuote(contract_month=base_date + timedelta(days=30), price=74.0),
            ForwardQuote(contract_month=base_date + timedelta(days=60), price=73.5),
            ForwardQuote(contract_month=base_date + timedelta(days=90), price=73.0),
            ForwardQuote(contract_month=base_date + timedelta(days=180), price=72.0),
            ForwardQuote(contract_month=base_date + timedelta(days=365), price=71.0),
        ]

    def test_initialization(self, sample_curve):
        """Test curve initialization."""
        assert sample_curve.valuation_date == date(2024, 1, 15)
        assert sample_curve.spot == 75.0
        assert sample_curve.r == 0.05
        assert sample_curve.storage == 0.02

    def test_bootstrap_from_forwards(self, sample_curve, sample_quotes):
        """Test bootstrapping convenience yield from forward prices."""
        result = sample_curve.bootstrap_from_forwards(sample_quotes)

        assert result.valuation_date == date(2024, 1, 15)
        assert result.spot_price == 75.0
        assert result.model_type == ConvenienceYieldModel.TERM_STRUCTURE
        assert len(result.points) == 5
        assert result.average_convenience_yield > 0  # Backwardation implies positive CY

    def test_get_convenience_yield(self, sample_curve, sample_quotes):
        """Test convenience yield retrieval."""
        sample_curve.bootstrap_from_forwards(sample_quotes)

        # Test interpolation
        maturity = date(2024, 4, 15)  # 3 months
        cy = sample_curve.get_convenience_yield(maturity)
        assert isinstance(cy, float)
        assert cy >= 0  # Backwardated curve should have positive CY

    def test_get_forward_price(self, sample_curve, sample_quotes):
        """Test forward price calculation from convenience yield."""
        sample_curve.bootstrap_from_forwards(sample_quotes)

        maturity = date(2024, 4, 15)
        forward = sample_curve.get_forward_price(maturity)
        assert forward > 0
        assert forward < sample_curve.spot  # Backwardation

    def test_seasonal_pattern(self, sample_curve, sample_quotes):
        """Test seasonal pattern application."""
        sample_curve.bootstrap_from_forwards(sample_quotes)
        sample_curve.set_seasonal_pattern(NATURAL_GAS_SEASONAL)

        # Winter month should have higher CY
        winter_date = date(2024, 1, 20)
        summer_date = date(2024, 6, 20)

        cy_winter = sample_curve.get_convenience_yield(winter_date, apply_seasonal=True)
        cy_summer = sample_curve.get_convenience_yield(summer_date, apply_seasonal=True)

        # Natural gas has winter premium
        assert cy_winter > cy_summer

    def test_inventory_adjustment(self, sample_curve, sample_quotes):
        """Test inventory-based adjustment."""
        sample_curve.bootstrap_from_forwards(sample_quotes)

        inv_data = InventoryData(
            as_of_date=date(2024, 1, 15),
            current_inventory=1000,
            max_capacity=5000,
            historical_min=500,
            historical_max=4500,
            five_year_average=2500,
        )
        sample_curve.set_inventory_data(inv_data)

        maturity = date(2024, 4, 15)
        cy_with_inv = sample_curve.get_convenience_yield(
            maturity, apply_inventory=True
        )
        cy_without_inv = sample_curve.get_convenience_yield(
            maturity, apply_inventory=False
        )

        # Low inventory should boost convenience yield
        assert cy_with_inv > cy_without_inv

    def test_term_structure(self, sample_curve, sample_quotes):
        """Test term structure extraction."""
        sample_curve.bootstrap_from_forwards(sample_quotes)

        maturities = [
            date(2024, 2, 15),
            date(2024, 4, 15),
            date(2024, 7, 15),
        ]
        ts = sample_curve.term_structure(maturities)

        assert len(ts) == 3
        for mat, cy in ts.items():
            assert isinstance(cy, float)

    def test_forward_curve(self, sample_curve, sample_quotes):
        """Test forward curve generation."""
        sample_curve.bootstrap_from_forwards(sample_quotes)

        maturities = [
            date(2024, 2, 15),
            date(2024, 4, 15),
            date(2024, 7, 15),
        ]
        fwd_curve = sample_curve.forward_curve(maturities)

        assert len(fwd_curve) == 3
        for mat, price in fwd_curve.items():
            assert price > 0

    def test_log_linear_interpolation(self):
        """Test log-linear interpolation method."""
        curve = ConvenienceYieldCurve(
            valuation_date=date(2024, 1, 15),
            spot_price=75.0,
            risk_free_rate=0.05,
            interpolation=InterpolationMethod.LOG_LINEAR,
        )
        quotes = [
            ForwardQuote(contract_month=date(2024, 3, 15), price=74.0),
            ForwardQuote(contract_month=date(2024, 6, 15), price=73.0),
        ]
        curve.bootstrap_from_forwards(quotes)

        # Should not raise
        cy = curve.get_convenience_yield(date(2024, 4, 15))
        assert isinstance(cy, float)

    def test_zero_time_to_maturity(self, sample_curve):
        """Test handling of zero/negative time to maturity."""
        # Past date
        past_date = date(2024, 1, 10)
        cy = sample_curve.get_convenience_yield(past_date)
        assert cy == 0.0

        forward = sample_curve.get_forward_price(past_date)
        assert forward == sample_curve.spot

    def test_empty_quotes(self, sample_curve):
        """Test handling of empty quotes list."""
        result = sample_curve.bootstrap_from_forwards([])
        assert len(result.points) == 0
        assert result.average_convenience_yield == 0

    def test_invalid_price_handling(self):
        """Test that invalid prices are handled gracefully."""
        curve = ConvenienceYieldCurve(
            valuation_date=date(2024, 1, 15),
            spot_price=75.0,
            risk_free_rate=0.05,
        )
        # Quote with zero price should be skipped
        quotes = [
            ForwardQuote(contract_month=date(2024, 3, 15), price=0.0),
            ForwardQuote(contract_month=date(2024, 6, 15), price=74.0),
        ]
        result = curve.bootstrap_from_forwards(quotes)
        # Only the valid quote should be included
        assert len(result.points) == 1


class TestMeanRevertingConvenienceYield:
    """Tests for mean-reverting convenience yield model."""

    @pytest.fixture
    def mr_params(self):
        """Create mean-reverting parameters."""
        return MeanRevertingCYParams(
            kappa=2.0,
            theta=0.05,
            sigma=0.10,
            current_level=0.08,
        )

    def test_expected_yield(self, mr_params):
        """Test expected yield calculation."""
        model = MeanRevertingConvenienceYield(mr_params)

        # At t=0, should equal current level
        assert abs(model.expected_yield(0) - 0.08) < 1e-10

        # As t -> inf, should approach theta
        assert abs(model.expected_yield(100) - 0.05) < 0.01

    def test_variance(self, mr_params):
        """Test variance calculation."""
        model = MeanRevertingConvenienceYield(mr_params)

        # Variance at t=0 should be 0
        assert model.variance(0) == 0

        # Variance should increase and level off
        var_1 = model.variance(1.0)
        var_10 = model.variance(10.0)
        assert var_10 > var_1

    def test_integrated_yield(self, mr_params):
        """Test integrated yield calculation."""
        model = MeanRevertingConvenienceYield(mr_params)

        mean, var = model.integrated_yield(1.0)
        assert mean > 0
        assert var >= 0

    def test_term_structure(self, mr_params):
        """Test term structure generation."""
        model = MeanRevertingConvenienceYield(mr_params)

        times = [0.5, 1.0, 2.0, 5.0]
        ts = model.term_structure(times)

        assert len(ts) == 4
        for t, expected_cy in ts.items():
            assert isinstance(expected_cy, float)

    def test_simulate_path(self, mr_params):
        """Test path simulation."""
        model = MeanRevertingConvenienceYield(mr_params)

        paths = model.simulate_path(
            T=1.0,
            n_steps=100,
            n_paths=10,
            seed=42,
        )

        assert len(paths) == 10
        assert len(paths[0]) == 101  # n_steps + 1


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_calculate_basis_backwardation(self):
        """Test basis calculation for backwardation."""
        spot = 75.0
        forward = 70.0
        T = 1.0
        r = 0.05

        basis, cy = calculate_basis(spot, forward, T, r)

        assert basis == forward - spot  # Negative for backwardation
        assert cy > 0  # Positive convenience yield

    def test_calculate_basis_contango(self):
        """Test basis calculation for contango."""
        spot = 70.0
        forward = 75.0
        T = 1.0
        r = 0.05

        basis, cy = calculate_basis(spot, forward, T, r)

        assert basis > 0  # Positive for contango
        # cy could be negative or small positive

    def test_calculate_basis_zero_time(self):
        """Test basis with zero time to maturity."""
        basis, cy = calculate_basis(75.0, 75.0, 0.0, 0.05)
        assert basis == 0.0
        assert cy == 0.0

    def test_calculate_basis_invalid_prices(self):
        """Test basis with invalid prices."""
        # Zero spot
        basis, cy = calculate_basis(75.0, 0.0, 1.0, 0.05)
        assert basis == 0.0
        assert cy == 0.0

        # Zero forward
        basis, cy = calculate_basis(0.0, 75.0, 1.0, 0.05)
        assert basis == 0.0
        assert cy == 0.0

    def test_is_backwardated(self):
        """Test backwardation detection."""
        assert is_backwardated(75.0, 70.0) is True
        assert is_backwardated(70.0, 75.0) is False
        assert is_backwardated(75.0, 75.0) is False

    def test_is_contango(self):
        """Test contango detection."""
        assert is_contango(70.0, 75.0) is True
        assert is_contango(75.0, 70.0) is False
        assert is_contango(75.0, 75.0) is False

    def test_bootstrap_convenience_yield(self):
        """Test bootstrap convenience function."""
        spot = 75.0
        val_date = date(2024, 1, 15)
        quotes = [
            (date(2024, 4, 15), 74.0),
            (date(2024, 7, 15), 73.0),
        ]

        curve = bootstrap_convenience_yield(
            spot=spot,
            forward_quotes=quotes,
            risk_free_rate=0.05,
            valuation_date=val_date,
        )

        assert curve.spot == spot
        assert len(curve._points) == 2

    def test_analyze_curve_shape(self):
        """Test curve shape analysis."""
        curve = ConvenienceYieldCurve(
            valuation_date=date(2024, 1, 15),
            spot_price=75.0,
            risk_free_rate=0.05,
        )
        quotes = [
            ForwardQuote(contract_month=date(2024, 3, 15), price=74.0),
            ForwardQuote(contract_month=date(2024, 6, 15), price=73.0),
            ForwardQuote(contract_month=date(2024, 9, 15), price=72.0),
        ]
        curve.bootstrap_from_forwards(quotes)

        maturities = [date(2024, 3, 15), date(2024, 6, 15), date(2024, 9, 15)]
        analysis = analyze_curve_shape(curve, maturities)

        assert "market_state" in analysis
        assert "curve_shape" in analysis
        assert "average_yield" in analysis
        assert analysis["market_state"] == "backwardation"


class TestSeasonalPatterns:
    """Tests for predefined seasonal patterns."""

    def test_natural_gas_seasonal(self):
        """Test natural gas seasonal pattern."""
        # Winter months should have higher factors
        assert NATURAL_GAS_SEASONAL.monthly_factors[1] > 1.0  # January
        assert NATURAL_GAS_SEASONAL.monthly_factors[12] > 1.0  # December

        # Summer months should have lower factors
        assert NATURAL_GAS_SEASONAL.monthly_factors[5] < 1.0  # May
        assert NATURAL_GAS_SEASONAL.monthly_factors[6] < 1.0  # June

    def test_heating_oil_seasonal(self):
        """Test heating oil seasonal pattern."""
        # Similar to natural gas - winter premium
        assert HEATING_OIL_SEASONAL.monthly_factors[1] > HEATING_OIL_SEASONAL.monthly_factors[7]

    def test_agricultural_seasonal(self):
        """Test agricultural seasonal pattern."""
        # Harvest months should have lower factors (supply pressure)
        assert AGRICULTURAL_SEASONAL.monthly_factors[9] < 1.0  # September
        assert AGRICULTURAL_SEASONAL.monthly_factors[10] < 1.0  # October
