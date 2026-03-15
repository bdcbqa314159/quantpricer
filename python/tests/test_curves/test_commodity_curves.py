"""Tests for commodity curve submodule."""

from datetime import date, timedelta

import numpy as np
import pytest

from quantpricer.curves.commodity.forward_curve import (
    CommodityForwardCurve,
    ForwardCurveBuilder,
    ForwardQuote,
    CurvePoint,
    InterpolationMethod,
    ExtrapolationMethod,
    build_forward_curve,
    create_flat_curve,
    create_contango_curve,
    create_backwardation_curve,
)
from quantpricer.curves.commodity.curve_models import (
    SchwartzOneFactorModel,
    SchwartzTwoFactorModel,
    GibsonSchwartzModel,
    BlackModel,
    ModelCalibrator,
    CurveModelType,
    ModelCalibrationResult,
    create_schwartz_model,
)
from quantpricer.curves.commodity.interpolation import (
    CommodityCurveInterpolator,
    InterpolationConfig,
    InterpolationMethod as InterpMethod,
    ExtrapolationMethod as ExtrapMethod,
    InterpolatedCurve,
    ArbitrageFreeInterpolator,
    interpolate_forward_curve,
)
from quantpricer.curves.commodity.seasonal_adjustment import (
    SeasonalAdjuster,
    SeasonalFactorEstimator,
    SeasonalFactors,
    SeasonalDecomposition,
    SeasonalityType,
    SeasonalEstimationMethod,
    NATURAL_GAS_SEASONAL_FACTORS,
    HEATING_OIL_SEASONAL_FACTORS,
    get_seasonal_factors,
)


class TestCommodityForwardCurve:
    """Tests for CommodityForwardCurve class."""

    @pytest.fixture
    def sample_quotes(self):
        """Create sample forward quotes."""
        base_date = date(2024, 1, 15)
        return [
            ForwardQuote(expiry=base_date + timedelta(days=30), price=72.0),
            ForwardQuote(expiry=base_date + timedelta(days=60), price=73.0),
            ForwardQuote(expiry=base_date + timedelta(days=90), price=74.0),
            ForwardQuote(expiry=base_date + timedelta(days=180), price=75.0),
            ForwardQuote(expiry=base_date + timedelta(days=365), price=76.0),
        ]

    @pytest.fixture
    def sample_curve(self, sample_quotes):
        """Create a sample forward curve."""
        return build_forward_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
            spot_price=71.0,
        )

    def test_build_forward_curve(self, sample_curve):
        """Test building forward curve from quotes."""
        assert sample_curve.commodity == "WTI"
        assert sample_curve.spot_price == 71.0
        assert sample_curve.num_points == 5

    def test_forward_price_at_date(self, sample_curve):
        """Test getting forward price at a date."""
        price = sample_curve.forward_price(date(2024, 2, 15))
        assert 71 < price < 74

    def test_forward_price_at_time(self, sample_curve):
        """Test getting forward price at time."""
        price = sample_curve.forward_price_t(0.5)
        assert price > 0

    def test_forward_prices_multiple(self, sample_curve):
        """Test getting forward prices for multiple dates."""
        dates = [
            date(2024, 2, 15),
            date(2024, 4, 15),
            date(2024, 7, 15),
        ]
        prices = sample_curve.forward_prices(dates)
        assert len(prices) == 3

    def test_analyze_shape_contango(self, sample_curve):
        """Test curve shape analysis for contango."""
        shape = sample_curve.analyze_shape()
        assert shape.structure == "contango"
        assert shape.average_slope > 0

    def test_shift_parallel(self, sample_curve):
        """Test parallel shift."""
        shifted = sample_curve.shift_parallel(5.0)
        assert shifted.spot_price == sample_curve.spot_price + 5.0

    def test_shift_percentage(self, sample_curve):
        """Test percentage shift."""
        shifted = sample_curve.shift_percentage(0.10)  # +10%
        assert abs(shifted.spot_price - sample_curve.spot_price * 1.10) < 0.01

    def test_create_flat_curve(self):
        """Test creating flat curve."""
        curve = create_flat_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            price=75.0,
        )
        assert curve.forward_price_t(1.0) == 75.0
        assert curve.forward_price_t(2.0) == 75.0

    def test_create_contango_curve(self):
        """Test creating contango curve."""
        curve = create_contango_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            annual_contango=0.05,
        )
        assert curve.forward_price_t(1.0) > 70.0
        assert curve.forward_price_t(2.0) > curve.forward_price_t(1.0)

    def test_create_backwardation_curve(self):
        """Test creating backwardation curve."""
        curve = create_backwardation_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=75.0,
            annual_backwardation=0.05,
        )
        assert curve.forward_price_t(1.0) < 75.0
        assert curve.forward_price_t(2.0) < curve.forward_price_t(1.0)

    def test_interpolation_methods(self, sample_quotes):
        """Test different interpolation methods."""
        for method in InterpolationMethod:
            builder = ForwardCurveBuilder(default_interpolation=method)
            curve = builder.build(
                commodity="WTI",
                reference_date=date(2024, 1, 15),
                quotes=sample_quotes,
            )
            price = curve.forward_price_t(0.5)
            assert price > 0

    def test_extrapolation_flat(self, sample_curve):
        """Test flat extrapolation."""
        # Beyond curve range
        price = sample_curve.forward_price_t(5.0)
        assert price > 0

    def test_forward_quote_mid_price(self):
        """Test ForwardQuote mid price calculation."""
        quote = ForwardQuote(
            expiry=date(2024, 3, 15),
            price=75.0,
            bid=74.5,
            ask=75.5,
        )
        assert quote.mid_price == 75.0  # (74.5 + 75.5) / 2

    def test_forward_quote_spread(self):
        """Test ForwardQuote spread calculation."""
        quote = ForwardQuote(
            expiry=date(2024, 3, 15),
            price=75.0,
            bid=74.5,
            ask=75.5,
        )
        assert quote.spread == 1.0

    def test_forward_quote_spread_none_when_no_bid_ask(self):
        """Test ForwardQuote spread returns None when bid/ask not available (line 122)."""
        quote = ForwardQuote(
            expiry=date(2024, 3, 15),
            price=75.0,
        )
        assert quote.spread is None

    def test_empty_curve_min_max_date(self):
        """Test min_date and max_date return None for empty curve (lines 193-195, 200-202)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        assert curve.min_date is None
        assert curve.max_date is None

    def test_empty_curve_min_max_time(self):
        """Test min_time and max_time return 0.0 for empty curve (lines 208, 215)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        assert curve.min_time == 0.0
        assert curve.max_time == 0.0

    def test_forward_price_t_zero_or_negative_with_spot_price(self, sample_curve):
        """Test forward_price_t returns spot_price for t <= 0."""
        assert sample_curve.forward_price_t(0.0) == sample_curve.spot_price
        assert sample_curve.forward_price_t(-0.5) == sample_curve.spot_price

    def test_forward_price_t_zero_without_spot_price(self, sample_quotes):
        """Test forward_price_t returns front price when spot_price is 0 (line 242)."""
        curve = build_forward_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
            spot_price=0.0,
        )
        # Should return front price (the first point's price)
        result = curve.forward_price_t(0.0)
        assert result > 0
        assert result == curve._get_front_price()

    def test_forward_curve_points(self, sample_curve):
        """Test forward_curve_points generates curve points (lines 274-294)."""
        points = sample_curve.forward_curve_points(num_points=10)
        assert len(points) > 0
        assert all(isinstance(p, tuple) and len(p) == 2 for p in points)
        for d, price in points:
            assert isinstance(d, date)
            assert isinstance(price, float)

    def test_forward_curve_points_empty_curve(self):
        """Test forward_curve_points returns empty list for empty curve (lines 276-277)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        points = curve.forward_curve_points()
        assert points == []

    def test_forward_curve_points_single_point(self):
        """Test forward_curve_points with single point curve (lines 283-284)."""
        ref_date = date(2024, 1, 15)
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=70.0,
            points=[
                CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=180))
            ],
        )
        points = curve.forward_curve_points()
        assert len(points) == 1

    def test_analyze_shape_single_point(self):
        """Test analyze_shape with single point returns flat structure (line 304)."""
        ref_date = date(2024, 1, 15)
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=70.0,
            points=[
                CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=180))
            ],
        )
        shape = curve.analyze_shape()
        assert shape.structure == "flat"
        assert shape.average_slope == 0.0
        assert shape.front_back_spread == 0.0

    def test_analyze_shape_backwardation(self):
        """Test analyze_shape detects backwardation (lines 327-328)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=80.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=78.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=82.0,
            points=points,
        )
        shape = curve.analyze_shape()
        assert shape.structure == "backwardation"
        assert shape.average_slope < 0
        assert shape.max_backwardation < 0

    def test_analyze_shape_mixed(self):
        """Test analyze_shape detects mixed structure with inflection (lines 329-330, 343)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=70.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=75.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=72.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=68.0,
            points=points,
        )
        shape = curve.analyze_shape()
        assert shape.structure == "mixed"
        assert len(shape.inflection_dates) > 0

    def test_get_front_price_empty(self):
        """Test _get_front_price returns 0 for empty curve (lines 421-422)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        assert curve._get_front_price() == 0.0

    def test_interpolate_empty_curve(self):
        """Test _interpolate returns spot_price for empty curve (line 429)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        assert curve._interpolate(0.5) == 70.0

    def test_extrapolate_short_flat(self, sample_quotes):
        """Test extrapolation before curve start with FLAT method (lines 493-494)."""
        curve = build_forward_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
            interpolation=InterpolationMethod.LINEAR,
        )
        curve.extrapolation_method = ExtrapolationMethod.FLAT
        front_price = curve._get_front_price()
        result = curve.forward_price_t(curve.min_time - 0.5)
        assert result == front_price

    def test_extrapolate_short_none_raises(self, sample_quotes):
        """Test extrapolation before curve start with NONE raises error (lines 490-491)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.NONE)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        with pytest.raises(ValueError, match="before curve start"):
            curve._extrapolate_short(curve.min_time - 0.5)

    def test_extrapolate_short_linear(self, sample_quotes):
        """Test linear extrapolation before curve start (lines 497-504)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.LINEAR)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        result = curve._extrapolate_short(curve.min_time - 0.1)
        assert result > 0

    def test_extrapolate_long_none_raises(self, sample_quotes):
        """Test extrapolation after curve end with NONE raises error (lines 508-509)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.NONE)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        with pytest.raises(ValueError, match="after curve end"):
            curve._extrapolate_long(curve.max_time + 1.0)

    def test_extrapolate_long_linear(self, sample_quotes):
        """Test linear extrapolation after curve end (lines 517-523)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.LINEAR)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        result = curve._extrapolate_long(curve.max_time + 1.0)
        assert result > 0

    def test_extrapolate_long_exponential(self, sample_quotes):
        """Test exponential extrapolation after curve end (lines 525-533)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.EXPONENTIAL)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        result = curve._extrapolate_long(curve.max_time + 1.0)
        assert result > 0

    def test_cubic_spline_fallback_few_points(self):
        """Test cubic spline falls back to linear with < 4 points (line 467)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.CUBIC_SPLINE,
        )
        result = curve.forward_price_t(0.75)
        assert result > 0

    def test_build_interpolator_empty_points(self):
        """Test _build_interpolator with empty points does nothing (line 453)."""
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot_price=70.0,
            points=[],
        )
        curve._build_interpolator()
        assert curve._interpolator is None

    def test_linear_interpolate_fallback(self, sample_quotes):
        """Test _linear_interpolate as fallback (lines 539-549)."""
        curve = build_forward_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        result = curve._linear_interpolate(0.3)
        assert result > 0

    def test_linear_interpolate_same_time_points(self):
        """Test _linear_interpolate handles same time points (lines 545-546)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=183)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=70.0,
            points=points,
        )
        result = curve._linear_interpolate(0.5)
        assert result > 0

    def test_linear_interpolate_returns_last_price_beyond_range(self):
        """Test _linear_interpolate returns last price when t is beyond all points (line 549)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=70.0,
            points=points,
        )
        result = curve._linear_interpolate(2.0)
        assert result == 73.0

    def test_builder_filter_expired_quotes(self):
        """Test builder filters expired quotes (lines 658-659)."""
        ref_date = date(2024, 1, 15)
        quotes = [
            ForwardQuote(expiry=ref_date - timedelta(days=1), price=70.0),
            ForwardQuote(expiry=ref_date + timedelta(days=30), price=72.0),
        ]
        builder = ForwardCurveBuilder()
        curve = builder.build(commodity="WTI", reference_date=ref_date, quotes=quotes)
        assert curve.num_points == 1

    def test_builder_filter_low_volume(self):
        """Test builder filters low volume quotes (lines 661-662)."""
        ref_date = date(2024, 1, 15)
        quotes = [
            ForwardQuote(expiry=ref_date + timedelta(days=30), price=72.0, volume=10),
            ForwardQuote(expiry=ref_date + timedelta(days=60), price=73.0, volume=100),
        ]
        builder = ForwardCurveBuilder()
        curve = builder.build(
            commodity="WTI", reference_date=ref_date, quotes=quotes, min_volume=50
        )
        assert curve.num_points == 1

    def test_builder_filter_invalid_price(self):
        """Test builder filters invalid (non-positive) prices (lines 664-665)."""
        ref_date = date(2024, 1, 15)
        quotes = [
            ForwardQuote(expiry=ref_date + timedelta(days=30), price=0.0),
            ForwardQuote(expiry=ref_date + timedelta(days=60), price=-5.0),
            ForwardQuote(expiry=ref_date + timedelta(days=90), price=73.0),
        ]
        builder = ForwardCurveBuilder()
        curve = builder.build(commodity="WTI", reference_date=ref_date, quotes=quotes)
        assert curve.num_points == 1

    def test_builder_spot_price_default_zero_no_quotes(self):
        """Test builder defaults spot_price to 0.0 when no quotes remain (line 636)."""
        ref_date = date(2024, 1, 15)
        quotes = [ForwardQuote(expiry=ref_date - timedelta(days=1), price=70.0)]
        builder = ForwardCurveBuilder()
        curve = builder.build(commodity="WTI", reference_date=ref_date, quotes=quotes)
        assert curve.spot_price == 0.0
        assert curve.num_points == 0

    def test_log_linear_interpolation_method(self):
        """Test LOG_LINEAR interpolation method (lines 474-478)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.LOG_LINEAR,
        )
        result = curve.forward_price_t(0.75)
        assert result > 0

    def test_flat_forward_interpolation_method(self):
        """Test FLAT_FORWARD interpolation method (lines 479-482)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.FLAT_FORWARD,
        )
        result = curve.forward_price_t(0.6)
        assert result > 0

    def test_extrapolate_long_with_single_point(self):
        """Test extrapolation with single point curve returns last price (line 523)."""
        ref_date = date(2024, 1, 15)
        points = [CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=182))]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            extrapolation_method=ExtrapolationMethod.LINEAR,
        )
        result = curve._extrapolate_long(2.0)
        assert result == 72.0

    def test_extrapolate_short_with_single_point(self):
        """Test short extrapolation with single point returns front price (line 504)."""
        ref_date = date(2024, 1, 15)
        points = [CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=182))]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            extrapolation_method=ExtrapolationMethod.LINEAR,
        )
        result = curve._extrapolate_short(0.1)
        assert result == 72.0

    def test_extrapolate_long_exponential_with_single_point(self):
        """Test exponential extrapolation with single point returns last price (line 533)."""
        ref_date = date(2024, 1, 15)
        points = [CurvePoint(time=0.5, price=72.0, expiry=ref_date + timedelta(days=182))]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            extrapolation_method=ExtrapolationMethod.EXPONENTIAL,
        )
        result = curve._extrapolate_long(2.0)
        assert result == 72.0

    def test_extrapolate_long_exponential_negative_price(self):
        """Test exponential extrapolation handles negative prices gracefully (lines 530-533)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=-5.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            extrapolation_method=ExtrapolationMethod.EXPONENTIAL,
        )
        result = curve._extrapolate_long(2.0)
        assert result == 73.0

    def test_pchip_interpolation_method(self):
        """Test PCHIP interpolation method (lines 470-471)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.PCHIP,
        )
        result = curve.forward_price_t(0.75)
        assert result > 0

    def test_monotone_cubic_interpolation_method(self):
        """Test MONOTONE_CUBIC interpolation method (lines 472-473)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.MONOTONE_CUBIC,
        )
        result = curve.forward_price_t(0.75)
        assert result > 0

    def test_default_interpolation_method_fallback(self):
        """Test default else branch in _build_interpolator (line 484)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=71.0,
            points=points,
            interpolation_method=InterpolationMethod.LINEAR,
        )
        result = curve.forward_price_t(0.75)
        assert result > 0

    def test_extrapolate_short_triggers_via_interpolate(self, sample_quotes):
        """Test _extrapolate_short is called when t < min_time (line 437)."""
        builder = ForwardCurveBuilder(default_extrapolation=ExtrapolationMethod.FLAT)
        curve = builder.build(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            quotes=sample_quotes,
        )
        curve._build_interpolator()
        result = curve._interpolate(curve.min_time - 0.1)
        assert result == curve._get_front_price()

    def test_get_front_price_returns_sorted_first(self):
        """Test _get_front_price returns price of earliest point (lines 423-424)."""
        ref_date = date(2024, 1, 15)
        points = [
            CurvePoint(time=1.0, price=75.0, expiry=ref_date + timedelta(days=365)),
            CurvePoint(time=0.25, price=72.0, expiry=ref_date + timedelta(days=91)),
            CurvePoint(time=0.5, price=73.0, expiry=ref_date + timedelta(days=182)),
        ]
        curve = CommodityForwardCurve(
            commodity="WTI",
            reference_date=ref_date,
            spot_price=70.0,
            points=points,
        )
        assert curve._get_front_price() == 72.0


class TestCurveModels:
    """Tests for commodity curve models."""

    def test_schwartz_one_factor_zero_maturity(self):
        """Test forward price with zero maturity returns spot."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        # Line 209: maturity <= 0 returns spot
        assert model.forward_price(spot=75.0, maturity=0.0) == 75.0
        assert model.forward_price(spot=75.0, maturity=-1.0) == 75.0

    def test_schwartz_one_factor_invalid_kappa(self):
        """Test that invalid kappa raises ValueError."""
        model = SchwartzOneFactorModel(kappa=0.0, sigma=0.30, long_term_mean=70.0)
        # Line 217: kappa <= 0 raises ValueError
        with pytest.raises(ValueError, match="kappa must be positive"):
            model.forward_price(spot=75.0, maturity=1.0)

        model_neg = SchwartzOneFactorModel(kappa=-1.0, sigma=0.30, long_term_mean=70.0)
        with pytest.raises(ValueError, match="kappa must be positive"):
            model_neg.forward_price(spot=75.0, maturity=1.0)

    def test_schwartz_one_factor_invalid_long_term_mean(self):
        """Test that invalid long_term_mean raises ValueError."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=0.0)
        # Line 221: long_term_mean <= 0 raises ValueError
        with pytest.raises(ValueError, match="long_term_mean must be positive"):
            model.forward_price(spot=75.0, maturity=1.0)

        model_neg = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=-10.0)
        with pytest.raises(ValueError, match="long_term_mean must be positive"):
            model_neg.forward_price(spot=75.0, maturity=1.0)

    def test_schwartz_one_factor_implied_vol_zero_maturity(self):
        """Test implied volatility with zero maturity returns sigma."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        # Line 262: maturity <= 0 returns self.sigma
        assert model.implied_volatility(0.0) == 0.30
        assert model.implied_volatility(-1.0) == 0.30

    def test_schwartz_one_factor_to_forward_curve(self):
        """Test converting model to CommodityForwardCurve."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        # Lines 150-165: to_forward_curve() method
        curve = model.to_forward_curve(
            commodity="WTI",
            reference_date=date(2024, 1, 15),
            spot=75.0,
            max_years=2.0,
            num_points=25,
        )
        assert curve.commodity == "WTI"
        assert curve.spot_price == 75.0
        assert curve.num_points == 25
        # Verify curve points are properly created
        assert curve.forward_price_t(0.5) > 0
        assert curve.forward_price_t(1.0) > 0

    def test_schwartz_two_factor_zero_maturity(self):
        """Test two-factor forward price with zero maturity returns spot."""
        model = SchwartzTwoFactorModel(
            kappa=1.5,
            sigma_spot=0.35,
            sigma_cy=0.20,
            correlation=-0.3,
            long_term_cy=0.05,
        )
        # Line 379: maturity <= 0 returns spot
        assert model.forward_price(spot=75.0, maturity=0.0) == 75.0
        assert model.forward_price(spot=75.0, maturity=-0.5) == 75.0

    def test_schwartz_two_factor_forward_curve(self):
        """Test two-factor forward curve generation."""
        model = SchwartzTwoFactorModel(
            kappa=1.5,
            sigma_spot=0.35,
            sigma_cy=0.20,
            correlation=-0.3,
            long_term_cy=0.05,
        )
        # Line 421: forward_curve() method
        curve = model.forward_curve(
            spot=75.0,
            maturities=[0.5, 1.0, 2.0],
            convenience_yield=0.06,
        )
        assert len(curve) == 3
        assert all(p > 0 for p in curve.values())

    def test_schwartz_two_factor_forward_curve_default_cy(self):
        """Test two-factor forward curve with default convenience yield."""
        model = SchwartzTwoFactorModel(
            kappa=1.5,
            sigma_spot=0.35,
            sigma_cy=0.20,
            correlation=-0.3,
            long_term_cy=0.05,
        )
        # Uses long_term_cy by default
        curve = model.forward_curve(spot=75.0, maturities=[0.5, 1.0, 2.0])
        assert len(curve) == 3

    def test_gibson_schwartz_zero_maturity(self):
        """Test Gibson-Schwartz forward price with zero maturity returns spot."""
        model = GibsonSchwartzModel(
            kappa=2.0,
            sigma_spot=0.30,
            sigma_cy=0.25,
        )
        # Line 467: maturity <= 0 returns spot
        assert model.forward_price(spot=75.0, maturity=0.0) == 75.0
        assert model.forward_price(spot=75.0, maturity=-0.5) == 75.0

    def test_gibson_schwartz_forward_curve(self):
        """Test Gibson-Schwartz forward curve generation."""
        model = GibsonSchwartzModel(
            kappa=2.0,
            sigma_spot=0.30,
            sigma_cy=0.25,
        )
        # Line 492: forward_curve() method
        curve = model.forward_curve(
            spot=75.0,
            maturities=[0.5, 1.0, 2.0],
            convenience_yield=0.03,
        )
        assert len(curve) == 3
        assert all(p > 0 for p in curve.values())

    def test_gibson_schwartz_forward_curve_default_cy(self):
        """Test Gibson-Schwartz forward curve with default convenience yield."""
        model = GibsonSchwartzModel(
            kappa=2.0,
            sigma_spot=0.30,
            sigma_cy=0.25,
        )
        curve = model.forward_curve(spot=75.0, maturities=[0.5, 1.0, 2.0])
        assert len(curve) == 3

    def test_black_model_forward_curve(self):
        """Test Black model forward curve generation."""
        model = BlackModel(sigma=0.30, interest_rate=0.05, convenience_yield=0.02)
        # Line 530: forward_curve() method
        curve = model.forward_curve(spot=75.0, maturities=[0.5, 1.0, 2.0])
        assert len(curve) == 3
        # Verify cost of carry relationship
        for t, price in curve.items():
            expected = 75.0 * np.exp((0.05 - 0.02) * t)
            assert abs(price - expected) < 0.01

    def test_schwartz_one_factor(self):
        """Test Schwartz one-factor model."""
        model = SchwartzOneFactorModel(
            kappa=1.0,
            sigma=0.30,
            long_term_mean=70.0,
        )

        assert model.model_type == CurveModelType.SCHWARTZ_ONE_FACTOR

        # Forward should converge to long-term mean
        fwd_short = model.forward_price(75.0, 0.5)
        fwd_long = model.forward_price(75.0, 10.0)
        assert abs(fwd_long - 70.0) < abs(fwd_short - 70.0)

    def test_schwartz_one_factor_curve(self):
        """Test forward curve generation."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        curve = model.forward_curve(spot=75.0, maturities=[0.5, 1.0, 2.0, 5.0])

        assert len(curve) == 4
        assert all(p > 0 for p in curve.values())

    def test_schwartz_one_factor_implied_vol(self):
        """Test implied volatility from model."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        vol = model.implied_volatility(1.0)
        assert 0 < vol < 1

    def test_schwartz_one_factor_simulation(self):
        """Test spot price simulation."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        paths = model.simulate_spot(
            spot=75.0,
            dt=0.01,
            num_steps=100,
            num_paths=10,
            seed=42,
        )
        assert paths.shape == (10, 101)

    def test_schwartz_two_factor(self):
        """Test Schwartz two-factor model."""
        model = SchwartzTwoFactorModel(
            kappa=1.5,
            sigma_spot=0.35,
            sigma_cy=0.20,
            correlation=-0.3,
            long_term_cy=0.05,
        )

        assert model.model_type == CurveModelType.SCHWARTZ_TWO_FACTOR
        fwd = model.forward_price(spot=75.0, maturity=1.0)
        assert fwd > 0

    def test_gibson_schwartz(self):
        """Test Gibson-Schwartz model."""
        model = GibsonSchwartzModel(
            kappa=2.0,
            sigma_spot=0.30,
            sigma_cy=0.25,
        )

        assert model.model_type == CurveModelType.GIBSON_SCHWARTZ
        fwd = model.forward_price(spot=75.0, maturity=1.0)
        assert fwd > 0

    def test_black_model(self):
        """Test Black model."""
        model = BlackModel(sigma=0.30, interest_rate=0.05)

        assert model.model_type == CurveModelType.BLACK
        fwd = model.forward_price(spot=75.0, maturity=1.0)
        expected = 75.0 * np.exp(0.05 * 1.0)
        assert abs(fwd - expected) < 0.01

    def test_spot_validation(self):
        """Test that non-positive spot returns 0."""
        model = SchwartzOneFactorModel(kappa=1.0, sigma=0.30, long_term_mean=70.0)
        fwd = model.forward_price(spot=0.0, maturity=1.0)
        assert fwd == 0.0

        fwd = model.forward_price(spot=-10.0, maturity=1.0)
        assert fwd == 0.0


class TestModelCalibrator:
    """Tests for model calibration."""

    def test_calibrate_schwartz_1f(self):
        """Test calibrating Schwartz one-factor model."""
        calibrator = ModelCalibrator()

        # Create synthetic forward prices
        forward_prices = {
            0.5: 73.0,
            1.0: 72.0,
            2.0: 71.0,
            5.0: 70.5,
        }

        model, result = calibrator.calibrate_schwartz_1f(
            spot=75.0,
            forward_prices=forward_prices,
        )

        assert result.converged
        assert result.rmse < 5.0  # Reasonable fit

    def test_calibrate_schwartz_1f_with_initial_guess(self):
        """Test calibrating Schwartz one-factor model with initial guess."""
        calibrator = ModelCalibrator()

        forward_prices = {
            0.5: 73.0,
            1.0: 72.0,
            2.0: 71.0,
            5.0: 70.5,
        }

        initial_guess = {
            "kappa": 0.8,
            "sigma": 0.25,
            "long_term_mean": 71.0,
        }

        model, result = calibrator.calibrate_schwartz_1f(
            spot=75.0,
            forward_prices=forward_prices,
            initial_guess=initial_guess,
        )

        assert result.model_type == CurveModelType.SCHWARTZ_ONE_FACTOR
        assert "kappa" in result.parameters
        assert "sigma" in result.parameters
        assert "long_term_mean" in result.parameters

    def test_calibrate_schwartz_2f(self):
        """Test calibrating Schwartz two-factor model."""
        calibrator = ModelCalibrator()

        # Lines 654-738: calibrate_schwartz_2f() method
        # Create synthetic forward prices with more structure
        forward_prices = {
            0.25: 74.0,
            0.5: 73.5,
            1.0: 73.0,
            2.0: 72.0,
            5.0: 71.0,
        }

        model, result = calibrator.calibrate_schwartz_2f(
            spot=75.0,
            forward_prices=forward_prices,
            initial_cy=0.05,
        )

        assert result.model_type == CurveModelType.SCHWARTZ_TWO_FACTOR
        assert result.rmse >= 0
        assert "kappa" in result.parameters
        assert "sigma_spot" in result.parameters
        assert "sigma_cy" in result.parameters
        assert "correlation" in result.parameters
        assert "long_term_cy" in result.parameters
        # Check model prices are populated
        assert len(result.model_prices) == len(forward_prices)
        assert len(result.market_prices) == len(forward_prices)

    def test_calibrate_schwartz_2f_with_initial_guess(self):
        """Test calibrating Schwartz two-factor model with initial guess."""
        calibrator = ModelCalibrator()

        forward_prices = {
            0.5: 73.0,
            1.0: 72.5,
            2.0: 72.0,
        }

        initial_guess = {
            "kappa": 2.0,
            "sigma_spot": 0.25,
            "sigma_cy": 0.15,
            "correlation": -0.2,
            "long_term_cy": 0.03,
        }

        model, result = calibrator.calibrate_schwartz_2f(
            spot=75.0,
            forward_prices=forward_prices,
            initial_cy=0.04,
            initial_guess=initial_guess,
        )

        assert result.model_type == CurveModelType.SCHWARTZ_TWO_FACTOR
        assert model.kappa > 0
        assert model.sigma_spot > 0
        assert model.sigma_cy > 0
        assert -1 < model.correlation < 1

    def test_model_calibration_result_repr(self):
        """Test ModelCalibrationResult representation."""
        result = ModelCalibrationResult(
            model_type=CurveModelType.SCHWARTZ_ONE_FACTOR,
            converged=True,
            rmse=0.5,
            mae=0.3,
            max_error=0.8,
            parameters={"kappa": 1.0, "sigma": 0.3},
        )

        assert result.converged is True
        assert result.rmse == 0.5
        assert result.model_type == CurveModelType.SCHWARTZ_ONE_FACTOR


class TestCreateSchwartzModel:
    """Tests for create_schwartz_model factory function."""

    def test_create_schwartz_1f_model(self):
        """Test creating one-factor model via factory."""
        # Lines 755-756: create_schwartz_model with "1f"
        model = create_schwartz_model(
            model_type="1f",
            kappa=1.5,
            sigma=0.35,
            long_term_mean=70.0,
        )

        assert isinstance(model, SchwartzOneFactorModel)
        assert model.kappa == 1.5
        assert model.sigma == 0.35
        assert model.long_term_mean == 70.0

    def test_create_schwartz_2f_model(self):
        """Test creating two-factor model via factory."""
        # Lines 757-758: create_schwartz_model with "2f"
        model = create_schwartz_model(
            model_type="2f",
            kappa=2.0,
            sigma_spot=0.30,
            sigma_cy=0.20,
            correlation=-0.3,
            long_term_cy=0.05,
        )

        assert isinstance(model, SchwartzTwoFactorModel)
        assert model.kappa == 2.0
        assert model.sigma_spot == 0.30
        assert model.sigma_cy == 0.20
        assert model.correlation == -0.3
        assert model.long_term_cy == 0.05

    def test_create_schwartz_invalid_type(self):
        """Test that invalid model type raises ValueError."""
        # Lines 759-760: unknown model type raises ValueError
        with pytest.raises(ValueError, match="Unknown model type"):
            create_schwartz_model(model_type="3f")

        with pytest.raises(ValueError, match="Unknown model type"):
            create_schwartz_model(model_type="invalid")


class TestCommodityInterpolation:
    """Tests for commodity-specific interpolation."""

    def test_linear_interpolation(self):
        """Test linear interpolation."""
        config = InterpolationConfig(method=InterpMethod.LINEAR)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
        )

        assert result.num_points > 0

    def test_pchip_interpolation(self):
        """Test PCHIP interpolation."""
        config = InterpolationConfig(method=InterpMethod.PCHIP)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0, 2.0],
            prices=[72.0, 73.0, 75.0, 76.0],
        )

        assert result.num_points > 0

    def test_log_linear_interpolation(self):
        """Test log-linear interpolation."""
        config = InterpolationConfig(method=InterpMethod.LOG_LINEAR)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
        )

        assert result.num_points > 0

    def test_log_linear_with_zero_price(self):
        """Test log-linear with zero price falls back to linear."""
        config = InterpolationConfig(method=InterpMethod.LOG_LINEAR)
        interp = CommodityCurveInterpolator(config=config)

        # Should not raise - falls back to linear
        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[0.0, 73.0, 75.0],  # Zero price
        )
        assert result.num_points > 0

    def test_arbitrage_free_interpolator(self):
        """Test arbitrage-free interpolation."""
        interp = ArbitrageFreeInterpolator(
            storage_cost=0.02,
            convenience_yield=0.01,
            interest_rate=0.05,
        )

        prices = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0],
        )

        assert len(prices) == 4
        assert all(p > 0 for p in prices)

    def test_interpolate_forward_curve_convenience(self):
        """Test convenience function."""
        expiries, prices = interpolate_forward_curve(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
        )

        assert len(expiries) > 0
        assert len(prices) > 0


class TestSeasonalAdjustment:
    """Tests for seasonal adjustment."""

    def test_seasonal_factors_creation(self):
        """Test SeasonalFactors creation."""
        factors = SeasonalFactors(
            commodity="Test",
            jan=1.10,
            feb=1.05,
            dec=1.15,
        )

        assert factors.get_factor(1) == 1.10
        assert factors.get_factor(2) == 1.05
        assert factors.get_factor(12) == 1.15

    def test_seasonal_factors_peak_trough(self):
        """Test peak and trough identification."""
        factors = NATURAL_GAS_SEASONAL_FACTORS

        peak = factors.peak_month
        trough = factors.trough_month

        assert 1 <= peak <= 12
        assert 1 <= trough <= 12
        assert factors.get_factor(peak) > factors.get_factor(trough)

    def test_get_seasonal_factors(self):
        """Test getting predefined factors."""
        ng_factors = get_seasonal_factors("Natural Gas")
        assert ng_factors is not None
        assert ng_factors.commodity == "Natural Gas"

        ho_factors = get_seasonal_factors("Heating Oil")
        assert ho_factors is not None

        unknown = get_seasonal_factors("Unknown")
        assert unknown is None

    def test_seasonal_adjuster_deseasonalize(self):
        """Test deseasonalization."""
        adjuster = SeasonalAdjuster(NATURAL_GAS_SEASONAL_FACTORS)

        # Create a simple forward curve
        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=4.0,
        )

        deseas_curve = adjuster.deseasonalize(curve)
        assert deseas_curve.spot_price != curve.spot_price

    def test_seasonal_adjuster_reseasonalize(self):
        """Test reseasonalization."""
        adjuster = SeasonalAdjuster(NATURAL_GAS_SEASONAL_FACTORS)

        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=4.0,
        )

        # Deseasonalize then reseasonalize should give back original
        deseas = adjuster.deseasonalize(curve)
        reseas = adjuster.reseasonalize(deseas)

        assert abs(reseas.spot_price - curve.spot_price) < 0.01

    def test_seasonal_factor_estimator(self):
        """Test seasonal factor estimation from historical data."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.HISTORICAL_AVERAGE
        )

        # Create synthetic seasonal data
        dates = [date(2023, m, 15) for m in range(1, 13)]
        # Winter premium pattern
        prices = [4.5, 4.3, 3.8, 3.2, 3.0, 2.9, 3.1, 3.2, 3.5, 3.8, 4.2, 4.6]

        factors = estimator.estimate_from_prices(
            prices=prices,
            dates=dates,
            commodity="Natural Gas",
        )

        # Winter months should have higher factors
        assert factors.get_factor(1) > factors.get_factor(6)


class TestInterpolatedCurveGetPrice:
    """Tests for InterpolatedCurve.get_price() method (lines 126-136)."""

    def test_get_price_at_start(self):
        """Test get_price when expiry is at or before the first point."""
        curve = InterpolatedCurve(
            commodity="TEST",
            reference_date=date(2024, 1, 15),
            interpolation_method=InterpMethod.LINEAR,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        # Expiry before first point should return first price
        price = curve.get_price(0.1)
        assert price == 72.0

    def test_get_price_at_end(self):
        """Test get_price when expiry is at or after the last point."""
        curve = InterpolatedCurve(
            commodity="TEST",
            reference_date=date(2024, 1, 15),
            interpolation_method=InterpMethod.LINEAR,
            expiries=np.array([0.25, 0.5, 1.0]),
            prices=np.array([72.0, 73.0, 75.0]),
        )
        # Expiry after last point should return last price
        price = curve.get_price(2.0)
        assert price == 75.0

    def test_get_price_interpolated(self):
        """Test get_price for an interpolated expiry between points."""
        curve = InterpolatedCurve(
            commodity="TEST",
            reference_date=date(2024, 1, 15),
            interpolation_method=InterpMethod.LINEAR,
            expiries=np.array([0.0, 1.0]),
            prices=np.array([70.0, 80.0]),
        )
        # Linear interpolation at midpoint
        price = curve.get_price(0.5)
        assert abs(price - 75.0) < 0.01


class TestCubicSplineInterpolation:
    """Tests for cubic spline interpolation (lines 301-305, 216)."""

    def test_cubic_spline_with_sufficient_points(self):
        """Test cubic spline with 4+ points."""
        config = InterpolationConfig(method=InterpMethod.CUBIC_SPLINE)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0, 2.0],
            prices=[72.0, 73.0, 75.0, 77.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        )

        assert result.num_points == 6
        assert result.interpolation_method == InterpMethod.CUBIC_SPLINE

    def test_cubic_spline_fallback_with_few_points(self):
        """Test cubic spline falls back to linear with < 4 points (lines 301-302)."""
        config = InterpolationConfig(method=InterpMethod.CUBIC_SPLINE)
        interp = CommodityCurveInterpolator(config=config)

        # Only 3 points - should fall back to linear
        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0],
        )

        assert result.num_points == 4


class TestPchipInterpolation:
    """Tests for PCHIP interpolation edge cases (line 315)."""

    def test_pchip_single_point_fallback(self):
        """Test PCHIP with single point returns constant (line 315)."""
        config = InterpolationConfig(method=InterpMethod.PCHIP)
        interp = CommodityCurveInterpolator(config=config)

        # Single point should return constant
        result = interp.interpolate(
            expiries=[0.5],
            prices=[73.0],
            target_expiries=[0.25, 0.5, 1.0],
        )

        assert result.num_points == 3
        # All prices should be the same constant
        assert np.allclose(result.prices, 73.0)


class TestVarianceInterpolation:
    """Tests for variance-based interpolation (lines 346-371)."""

    def test_variance_interpolation(self):
        """Test variance interpolation with valid data."""
        config = InterpolationConfig(method=InterpMethod.VARIANCE)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0, 2.0],
            prices=[72.0, 73.0, 75.0, 78.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        )

        assert result.num_points == 6
        assert all(p > 0 for p in result.prices)

    def test_variance_interpolation_empty_fallback(self):
        """Test variance with non-positive spot falls back to linear (line 351-352)."""
        config = InterpolationConfig(method=InterpMethod.VARIANCE)
        interp = CommodityCurveInterpolator(config=config)

        # With non-positive spot should fall back
        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[0.0, 73.0, 75.0],  # Zero spot
            target_expiries=[0.25, 0.5, 0.75, 1.0],
        )

        assert result.num_points == 4


class TestSeasonalSplineInterpolation:
    """Tests for seasonal spline interpolation (lines 385-420, 221-224)."""

    def test_seasonal_spline_with_sufficient_points(self):
        """Test seasonal spline with 6+ points (lines 385-420)."""
        config = InterpolationConfig(method=InterpMethod.SEASONAL_SPLINE)
        interp = CommodityCurveInterpolator(config=config)

        # Need at least 6 points for seasonal spline
        result = interp.interpolate(
            expiries=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
            prices=[72.0, 73.0, 74.0, 75.0, 76.0, 77.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
            reference_date=date(2024, 1, 15),
        )

        assert result.num_points == 8

    def test_seasonal_spline_fallback_with_few_points(self):
        """Test seasonal spline falls back to PCHIP with < 6 points (line 385-386)."""
        config = InterpolationConfig(method=InterpMethod.SEASONAL_SPLINE)
        interp = CommodityCurveInterpolator(config=config)

        # Only 4 points - should fall back to PCHIP
        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0, 2.0],
            prices=[72.0, 73.0, 75.0, 77.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        )

        assert result.num_points == 6


class TestExtrapolationMethods:
    """Tests for extrapolation methods (lines 440-456)."""

    def test_extrapolation_linear(self):
        """Test linear extrapolation (lines 440-442)."""
        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            extrapolation=ExtrapMethod.LINEAR,
        )
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.5, 1.0],
            prices=[72.0, 74.0],
            target_expiries=[0.25, 0.5, 1.0, 1.5],  # Includes extrapolation
        )

        assert result.num_points == 4
        # Linear extrapolation should continue the trend
        assert result.prices[3] > result.prices[2]  # Beyond should continue

    def test_extrapolation_exponential(self):
        """Test exponential extrapolation to long-term price (lines 444-452)."""
        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            extrapolation=ExtrapMethod.EXPONENTIAL,
            long_term_price=70.0,
            mean_reversion_rate=0.5,
        )
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.5, 1.0],
            prices=[72.0, 74.0],
            target_expiries=[0.5, 1.0, 2.0, 5.0],  # Includes extrapolation
        )

        assert result.num_points == 4
        # Should converge toward long-term price
        assert result.prices[-1] != result.prices[-2]

    def test_extrapolation_exponential_default_params(self):
        """Test exponential extrapolation with default parameters."""
        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            extrapolation=ExtrapMethod.EXPONENTIAL,
            # No long_term_price or mean_reversion_rate - uses defaults
        )
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.5, 1.0],
            prices=[72.0, 74.0],
            target_expiries=[0.5, 1.0, 2.0],
        )

        assert result.num_points == 3

    def test_extrapolation_none(self):
        """Test no extrapolation (returns NaN) (lines 454-456)."""
        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            extrapolation=ExtrapMethod.NONE,
        )
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.5, 1.0],
            prices=[72.0, 74.0],
            target_expiries=[0.25, 0.5, 1.0, 1.5],  # Includes extrapolation
        )

        assert result.num_points == 4
        # Out of range should be NaN
        assert np.isnan(result.prices[0])  # Before range
        assert np.isnan(result.prices[-1])  # After range


class TestSeasonalityHandling:
    """Tests for seasonality removal and addition (lines 208, 237, 468-473, 483-488)."""

    def test_interpolation_with_seasonal_factors(self):
        """Test interpolation with seasonal factor removal and addition."""
        seasonal_factors = {
            1: 1.2,  # January higher
            2: 1.15,
            3: 1.1,
            4: 1.0,
            5: 0.9,
            6: 0.85,
            7: 0.85,
            8: 0.9,
            9: 0.95,
            10: 1.0,
            11: 1.1,
            12: 1.2,
        }

        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            apply_seasonal=True,
        )
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 0.75, 1.0],
            prices=[72.0, 73.0, 74.0, 75.0],
            target_expiries=[0.25, 0.5, 0.75, 1.0],
            reference_date=date(2024, 1, 15),
            seasonal_factors=seasonal_factors,
        )

        assert result.num_points == 4
        # Prices should be adjusted by seasonal factors


class TestSinglePointCurve:
    """Tests for single/few point curves (lines 255-256)."""

    def test_single_point_curve_metrics(self):
        """Test smoothness and max_slope for single point curve."""
        config = InterpolationConfig(method=InterpMethod.LINEAR)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.5],
            prices=[73.0],
            target_expiries=[0.5],
        )

        assert result.num_points == 1
        assert result.smoothness == 0
        assert result.max_slope == 0


class TestArbitrageFreeInterpolatorEdgeCases:
    """Additional tests for arbitrage-free interpolator (line 555)."""

    def test_arbitrage_adjustment_when_price_exceeds_bound(self):
        """Test that arbitrage violations are adjusted (line 554-555)."""
        # Use parameters that create a tight no-arbitrage bound
        interp = ArbitrageFreeInterpolator(
            storage_cost=0.01,
            convenience_yield=0.0,
            interest_rate=0.02,
        )

        # Create prices that would violate no-arbitrage (steep contango)
        # The price at t2 exceeds what carry would allow from t1
        prices = interp.interpolate(
            expiries=[0.0, 0.5, 1.0],
            prices=[70.0, 80.0, 100.0],  # Steep contango that may violate bounds
            target_expiries=[0.0, 0.25, 0.5, 0.75, 1.0],
        )

        assert len(prices) == 5
        # Verify monotonicity and bounds are respected
        carry = 0.02 + 0.01 - 0.0  # r + u - y
        for i in range(len(prices) - 1):
            t1, t2 = [0.0, 0.25, 0.5, 0.75, 1.0][i], [0.0, 0.25, 0.5, 0.75, 1.0][i + 1]
            max_allowed = prices[i] * np.exp(carry * (t2 - t1))
            assert prices[i + 1] <= max_allowed + 1e-10  # Allow small numerical tolerance


class TestInterpolationConfigDefaults:
    """Test InterpolationConfig and edge cases."""

    def test_config_defaults(self):
        """Test default configuration values."""
        config = InterpolationConfig()
        assert config.method == InterpMethod.PCHIP
        assert config.extrapolation == ExtrapMethod.FLAT
        assert config.smoothing_factor == 0.0
        assert config.seasonal_period == 12
        assert config.apply_seasonal is False
        assert config.preserve_monotonicity is False
        assert config.non_negative is True

    def test_interpolator_default_commodity(self):
        """Test default commodity name."""
        interp = CommodityCurveInterpolator()
        assert interp.commodity == "COMMODITY"

    def test_non_negative_constraint(self):
        """Test non-negative price constraint is applied."""
        config = InterpolationConfig(
            method=InterpMethod.LINEAR,
            non_negative=True,
        )
        interp = CommodityCurveInterpolator(config=config)

        # Use prices that could extrapolate to negative
        result = interp.interpolate(
            expiries=[0.5, 1.0],
            prices=[10.0, 5.0],
            target_expiries=[0.5, 1.0, 2.0],  # Extrapolation could go negative
        )

        # All prices should be non-negative
        assert all(p >= 0 for p in result.prices)


class TestInterpolatedCurveProperties:
    """Test InterpolatedCurve properties."""

    def test_num_points_property(self):
        """Test num_points property."""
        curve = InterpolatedCurve(
            commodity="TEST",
            reference_date=date(2024, 1, 15),
            interpolation_method=InterpMethod.LINEAR,
            expiries=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
            prices=np.array([72.0, 73.0, 75.0, 77.0, 80.0]),
        )
        assert curve.num_points == 5

    def test_is_interpolated_flag(self):
        """Test is_interpolated flag is set correctly."""
        config = InterpolationConfig(method=InterpMethod.LINEAR)
        interp = CommodityCurveInterpolator(config=config)

        result = interp.interpolate(
            expiries=[0.25, 0.5, 1.0],
            prices=[72.0, 73.0, 75.0],
            target_expiries=[0.25, 0.375, 0.5, 0.75, 1.0],
        )

        # Market points should not be flagged as interpolated
        assert not result.is_interpolated[0]  # 0.25 is market point
        assert result.is_interpolated[1]       # 0.375 is interpolated
        assert not result.is_interpolated[2]  # 0.5 is market point
        assert result.is_interpolated[3]       # 0.75 is interpolated
        assert not result.is_interpolated[4]  # 1.0 is market point


class TestSeasonalAdjustmentEdgeCases:
    """Additional tests for seasonal adjustment edge cases and missing coverage."""

    def test_seasonal_factors_invalid_month(self):
        """Test that invalid month raises ValueError (line 100)."""
        factors = SeasonalFactors(commodity="Test")

        with pytest.raises(ValueError, match="Invalid month"):
            factors.get_factor(0)

        with pytest.raises(ValueError, match="Invalid month"):
            factors.get_factor(13)

        with pytest.raises(ValueError, match="Invalid month"):
            factors.get_factor(-1)

    def test_seasonal_factors_peak_to_trough_ratio(self):
        """Test peak_to_trough property (lines 129-134)."""
        factors = SeasonalFactors(
            commodity="Test",
            jan=1.25,
            feb=1.0,
            mar=0.8,
            apr=0.75,  # trough
            may=0.8,
            jun=0.9,
            jul=1.0,
            aug=1.0,
            sep=0.9,
            oct=0.85,
            nov=1.1,
            dec=1.2,
        )

        ratio = factors.peak_to_trough
        expected = 1.25 / 0.75
        assert abs(ratio - expected) < 0.001

    def test_seasonal_factors_peak_to_trough_with_zero(self):
        """Test peak_to_trough returns 0 when min factor is 0 (line 134)."""
        factors = SeasonalFactors(
            commodity="Test",
            jan=1.0,
            feb=0.0,  # zero factor
        )

        assert factors.peak_to_trough == 0

    def test_seasonal_factors_to_dict(self):
        """Test conversion to dictionary (line 138)."""
        factors = SeasonalFactors(
            commodity="Test",
            jan=1.1,
            feb=1.05,
            mar=1.0,
            apr=0.95,
            may=0.9,
            jun=0.85,
            jul=0.9,
            aug=0.95,
            sep=1.0,
            oct=1.05,
            nov=1.1,
            dec=1.15,
        )

        d = factors.to_dict()
        assert len(d) == 12
        assert d[1] == 1.1
        assert d[6] == 0.85
        assert d[12] == 1.15

    def test_seasonal_decomposition_empty_trend(self):
        """Test trend_level property with empty trend (line 194)."""
        decomp = SeasonalDecomposition(
            commodity="Test",
            reference_date=date(2024, 1, 1),
            trend=[],
            seasonal=[],
            residual=[],
            dates=[],
        )

        assert decomp.trend_level == 0.0

    def test_seasonal_decomposition_empty_seasonal(self):
        """Test seasonal_amplitude property with empty seasonal (lines 199-201)."""
        decomp = SeasonalDecomposition(
            commodity="Test",
            reference_date=date(2024, 1, 1),
            trend=[1.0, 2.0],
            seasonal=[],
            residual=[],
            dates=[],
        )

        assert decomp.seasonal_amplitude == 0.0

    def test_seasonal_decomposition_with_data(self):
        """Test decomposition properties with data."""
        decomp = SeasonalDecomposition(
            commodity="Test",
            reference_date=date(2024, 1, 1),
            trend=[100.0, 101.0, 102.0],
            seasonal=[0.1, -0.2, 0.15],
            residual=[0.01, -0.01, 0.02],
            dates=[date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)],
        )

        assert decomp.trend_level == pytest.approx(101.0, rel=0.01)
        assert decomp.seasonal_amplitude == pytest.approx(0.35, rel=0.01)

    def test_deseasonalize_no_factors_error(self):
        """Test deseasonalize raises error when no factors provided (line 252)."""
        adjuster = SeasonalAdjuster()  # No factors

        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=4.0,
        )

        with pytest.raises(ValueError, match="No seasonal factors provided"):
            adjuster.deseasonalize(curve)

    def test_reseasonalize_no_factors_error(self):
        """Test reseasonalize raises error when no factors provided (line 304)."""
        adjuster = SeasonalAdjuster()  # No factors

        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=4.0,
        )

        with pytest.raises(ValueError, match="No seasonal factors provided"):
            adjuster.reseasonalize(curve)

    def test_deseasonalize_additive(self):
        """Test deseasonalization with additive seasonality (lines 261, 275)."""
        factors = SeasonalFactors(
            commodity="Test",
            seasonality_type=SeasonalityType.ADDITIVE,
            jan=0.5,
            feb=0.3,
            mar=0.1,
            apr=-0.1,
            may=-0.3,
            jun=-0.5,
            jul=-0.3,
            aug=-0.1,
            sep=0.1,
            oct=0.2,
            nov=0.3,
            dec=0.4,
        )

        adjuster = SeasonalAdjuster(factors)

        curve = create_flat_curve(
            commodity="Test",
            reference_date=date(2024, 1, 15),  # January
            price=4.0,
        )

        deseas_curve = adjuster.deseasonalize(curve)

        # For additive: new_price = price - factor
        # January factor is 0.5, so spot should be 4.0 - 0.5 = 3.5
        assert abs(deseas_curve.spot_price - 3.5) < 0.01

    def test_reseasonalize_additive(self):
        """Test reseasonalization with additive seasonality (lines 313, 327)."""
        factors = SeasonalFactors(
            commodity="Test",
            seasonality_type=SeasonalityType.ADDITIVE,
            jan=0.5,
            feb=0.3,
            mar=0.1,
            apr=-0.1,
            may=-0.3,
            jun=-0.5,
            jul=-0.3,
            aug=-0.1,
            sep=0.1,
            oct=0.2,
            nov=0.3,
            dec=0.4,
        )

        adjuster = SeasonalAdjuster(factors)

        curve = create_flat_curve(
            commodity="Test",
            reference_date=date(2024, 1, 15),  # January
            price=3.5,
        )

        reseas_curve = adjuster.reseasonalize(curve)

        # For additive: new_price = price + factor
        # January factor is 0.5, so spot should be 3.5 + 0.5 = 4.0
        assert abs(reseas_curve.spot_price - 4.0) < 0.01

    def test_adjust_factor_deseasonalize_multiplicative(self):
        """Test adjust_factor for deseasonalization with multiplicative (lines 358-366)."""
        factors = NATURAL_GAS_SEASONAL_FACTORS
        adjuster = SeasonalAdjuster(factors)

        price = 4.0
        target_date = date(2024, 1, 15)  # January

        adjusted = adjuster.adjust_factor(
            price=price,
            target_date=target_date,
            deseasonalize=True,
        )

        # January factor is 1.25, so adjusted = 4.0 / 1.25 = 3.2
        assert abs(adjusted - 3.2) < 0.01

    def test_adjust_factor_reseasonalize_multiplicative(self):
        """Test adjust_factor for reseasonalization with multiplicative (lines 369-370)."""
        factors = NATURAL_GAS_SEASONAL_FACTORS
        adjuster = SeasonalAdjuster(factors)

        price = 3.2
        target_date = date(2024, 1, 15)  # January

        adjusted = adjuster.adjust_factor(
            price=price,
            target_date=target_date,
            deseasonalize=False,
        )

        # January factor is 1.25, so adjusted = 3.2 * 1.25 = 4.0
        assert abs(adjusted - 4.0) < 0.01

    def test_adjust_factor_no_factors_returns_original(self):
        """Test adjust_factor returns original price when no factors (lines 358-360)."""
        adjuster = SeasonalAdjuster()  # No factors

        price = 4.0
        target_date = date(2024, 1, 15)

        adjusted = adjuster.adjust_factor(
            price=price,
            target_date=target_date,
            deseasonalize=True,
        )

        assert adjusted == price

    def test_adjust_factor_additive_deseasonalize(self):
        """Test adjust_factor with additive seasonality for deseasonalization (line 367)."""
        factors = SeasonalFactors(
            commodity="Test",
            seasonality_type=SeasonalityType.ADDITIVE,
            jan=0.5,
        )
        adjuster = SeasonalAdjuster(factors)

        adjusted = adjuster.adjust_factor(
            price=4.0,
            target_date=date(2024, 1, 15),
            deseasonalize=True,
        )

        assert abs(adjusted - 3.5) < 0.01  # 4.0 - 0.5

    def test_adjust_factor_additive_reseasonalize(self):
        """Test adjust_factor with additive seasonality for reseasonalization (line 371)."""
        factors = SeasonalFactors(
            commodity="Test",
            seasonality_type=SeasonalityType.ADDITIVE,
            jan=0.5,
        )
        adjuster = SeasonalAdjuster(factors)

        adjusted = adjuster.adjust_factor(
            price=3.5,
            target_date=date(2024, 1, 15),
            deseasonalize=False,
        )

        assert abs(adjusted - 4.0) < 0.01  # 3.5 + 0.5

    def test_adjust_factor_zero_multiplicative_factor(self):
        """Test adjust_factor handles zero factor gracefully (line 366)."""
        factors = SeasonalFactors(
            commodity="Test",
            jan=0.0,  # zero factor
        )
        adjuster = SeasonalAdjuster(factors)

        # Should return original price when dividing by zero
        adjusted = adjuster.adjust_factor(
            price=4.0,
            target_date=date(2024, 1, 15),
            deseasonalize=True,
        )

        assert adjusted == 4.0

    def test_estimator_mismatched_lengths_error(self):
        """Test estimator raises error for mismatched price/date lengths (line 430)."""
        estimator = SeasonalFactorEstimator()

        prices = [4.0, 4.5, 3.8]
        dates = [date(2024, 1, 15), date(2024, 2, 15)]  # Missing one date

        with pytest.raises(ValueError, match="same length"):
            estimator.estimate_from_prices(prices, dates, "Test")

    def test_estimator_ratio_to_moving_avg_method(self):
        """Test estimation using ratio-to-moving-average method (lines 434-435, 485-517)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.RATIO_TO_MOVING_AVG
        )

        # Create 2+ years of data for proper MA calculation
        np.random.seed(42)
        dates = []
        prices = []
        for year in [2022, 2023]:
            for month in range(1, 13):
                dates.append(date(year, month, 15))
                # Simulate seasonal pattern
                if month in [1, 2, 12]:
                    prices.append(4.5 + np.random.normal(0, 0.1))
                elif month in [6, 7, 8]:
                    prices.append(3.0 + np.random.normal(0, 0.1))
                else:
                    prices.append(3.8 + np.random.normal(0, 0.1))

        factors = estimator.estimate_from_prices(prices, dates, "Natural Gas")

        # Should identify winter premium
        assert factors.get_factor(1) > factors.get_factor(6)

    def test_estimator_ratio_to_ma_short_series(self):
        """Test ratio-to-MA falls back to historical avg for short series (line 489)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.RATIO_TO_MOVING_AVG
        )

        # Less than 13 data points - should fall back to historical average
        dates = [date(2024, m, 15) for m in range(1, 6)]
        prices = [4.5, 4.3, 3.8, 3.2, 3.0]

        factors = estimator.estimate_from_prices(prices, dates, "Test")

        # Should still produce valid factors
        assert factors.commodity == "Test"

    def test_estimator_regression_method(self):
        """Test estimation using regression method (lines 436-437, 525-555)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.REGRESSION
        )

        # Create seasonal data
        dates = []
        prices = []
        for year in [2022, 2023]:
            for month in range(1, 13):
                dates.append(date(year, month, 15))
                # Simulate seasonal pattern
                base = 3.5 + 0.5 * np.cos(2 * np.pi * (month - 1) / 12)
                prices.append(base)

        factors = estimator.estimate_from_prices(prices, dates, "Test")

        # Should identify seasonal pattern
        assert factors.commodity == "Test"

    def test_estimator_additive_seasonality(self):
        """Test estimation with additive seasonality type (line 472)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.HISTORICAL_AVERAGE,
            seasonality_type=SeasonalityType.ADDITIVE
        )

        dates = [date(2023, m, 15) for m in range(1, 13)]
        prices = [4.5, 4.3, 3.8, 3.2, 3.0, 2.9, 3.1, 3.2, 3.5, 3.8, 4.2, 4.6]

        factors = estimator.estimate_from_prices(prices, dates, "Test")

        # Additive factors should be differences from overall average
        assert factors.seasonality_type == SeasonalityType.ADDITIVE
        # January should have positive factor (above average)
        assert factors.get_factor(1) > 0
        # June should have negative factor (below average)
        assert factors.get_factor(6) < 0

    def test_estimator_stl_method_fallback(self):
        """Test that STL method falls back to historical average (lines 438-439)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.STL
        )

        dates = [date(2023, m, 15) for m in range(1, 13)]
        prices = [4.5, 4.3, 3.8, 3.2, 3.0, 2.9, 3.1, 3.2, 3.5, 3.8, 4.2, 4.6]

        # STL should fall back to historical average (else branch)
        factors = estimator.estimate_from_prices(prices, dates, "Test")
        assert factors.commodity == "Test"

    def test_estimator_decompose(self):
        """Test seasonal decomposition (lines 574-607)."""
        estimator = SeasonalFactorEstimator(
            method=SeasonalEstimationMethod.HISTORICAL_AVERAGE
        )

        # Create 2 years of seasonal data
        dates = []
        prices = []
        for year in [2022, 2023]:
            for month in range(1, 13):
                dates.append(date(year, month, 15))
                # Simulate seasonal pattern with trend
                base = 3.5 + 0.01 * ((year - 2022) * 12 + month)  # slight trend
                seasonal = 0.5 * np.cos(2 * np.pi * (month - 1) / 12)
                prices.append(base + seasonal)

        decomp = estimator.decompose(prices, dates, "Test")

        assert decomp.commodity == "Test"
        assert len(decomp.trend) == len(prices)
        assert len(decomp.seasonal) == len(prices)
        assert len(decomp.residual) == len(prices)
        assert decomp.estimated_factors is not None

    def test_estimator_decompose_short_series(self):
        """Test decomposition with short series (< 12 data points) (line 587)."""
        estimator = SeasonalFactorEstimator()

        dates = [date(2024, m, 15) for m in range(1, 6)]
        prices = [4.5, 4.3, 3.8, 3.2, 3.0]

        decomp = estimator.decompose(prices, dates, "Test")

        # Should still produce valid decomposition
        assert len(decomp.trend) == 5
        assert decomp.trend_level > 0

    def test_estimator_decompose_additive(self):
        """Test decomposition with additive seasonality (lines 598-599, 604-605)."""
        estimator = SeasonalFactorEstimator(
            seasonality_type=SeasonalityType.ADDITIVE
        )

        dates = []
        prices = []
        for year in [2022, 2023]:
            for month in range(1, 13):
                dates.append(date(year, month, 15))
                base = 3.5
                seasonal = 0.5 * np.cos(2 * np.pi * (month - 1) / 12)
                prices.append(base + seasonal)

        decomp = estimator.decompose(prices, dates, "Test")

        assert decomp.estimated_factors.seasonality_type == SeasonalityType.ADDITIVE
        assert decomp.seasonal_amplitude > 0

    def test_deseasonalize_with_explicit_factors(self):
        """Test deseasonalize using explicit factors parameter."""
        adjuster = SeasonalAdjuster()  # No default factors

        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=4.0,
        )

        # Pass factors explicitly
        deseas_curve = adjuster.deseasonalize(curve, factors=NATURAL_GAS_SEASONAL_FACTORS)

        # January factor is 1.25, so spot should be 4.0 / 1.25 = 3.2
        assert abs(deseas_curve.spot_price - 3.2) < 0.01

    def test_reseasonalize_with_explicit_factors(self):
        """Test reseasonalize using explicit factors parameter."""
        adjuster = SeasonalAdjuster()  # No default factors

        curve = create_flat_curve(
            commodity="Natural Gas",
            reference_date=date(2024, 1, 15),
            price=3.2,
        )

        # Pass factors explicitly
        reseas_curve = adjuster.reseasonalize(curve, factors=NATURAL_GAS_SEASONAL_FACTORS)

        # January factor is 1.25, so spot should be 3.2 * 1.25 = 4.0
        assert abs(reseas_curve.spot_price - 4.0) < 0.01

    def test_seasonal_factors_get_factor_for_date(self):
        """Test get_factor_for_date method."""
        factors = NATURAL_GAS_SEASONAL_FACTORS

        jan_date = date(2024, 1, 15)
        jun_date = date(2024, 6, 15)

        assert factors.get_factor_for_date(jan_date) == factors.jan
        assert factors.get_factor_for_date(jun_date) == factors.jun

    def test_seasonal_factors_from_dict(self):
        """Test creating SeasonalFactors from dictionary."""
        factor_dict = {
            1: 1.25, 2: 1.20, 3: 1.05, 4: 0.90,
            5: 0.85, 6: 0.88, 7: 0.95, 8: 0.95,
            9: 0.88, 10: 0.92, 11: 1.05, 12: 1.20,
        }

        factors = SeasonalFactors.from_dict(
            factors=factor_dict,
            commodity="Custom Gas",
            seasonality_type=SeasonalityType.MULTIPLICATIVE,
        )

        assert factors.commodity == "Custom Gas"
        assert factors.jan == 1.25
        assert factors.may == 0.85

    def test_seasonal_factors_from_dict_missing_months(self):
        """Test from_dict with missing months defaults to 1.0."""
        factor_dict = {1: 1.25, 6: 0.88}  # Only two months

        factors = SeasonalFactors.from_dict(
            factors=factor_dict,
            commodity="Partial",
        )

        assert factors.jan == 1.25
        assert factors.jun == 0.88
        assert factors.feb == 1.0  # default
        assert factors.dec == 1.0  # default
