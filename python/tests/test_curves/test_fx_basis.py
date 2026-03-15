"""
Tests for FX Basis Curve.
"""

import pytest

pytestmark = pytest.mark.rates
from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from quantpricer.curves.fx_basis import (
    FXBasisCurve,
    FXBasisPoint,
    FXBasisInterpolation,
    FXBasisScenario,
    bootstrap_fx_basis_curve,
    generate_fx_basis_scenarios,
    usd_eur_basis_curve,
    usd_jpy_basis_curve,
)
from quantpricer.core.enums import Currency


class TestFXBasisCurve:
    """Tests for FXBasisCurve class."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def sample_curve(self, reference_date):
        """Create a sample USD/EUR basis curve."""
        return FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 2.0, 3.0, 5.0, 7.0, 10.0],
            basis_bps=[-10.0, -12.0, -14.0, -15.0, -16.0, -18.0],
        )

    def test_basic_creation(self, reference_date):
        """Test basic curve creation."""
        curve = FXBasisCurve(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0, 10.0],
            basis_spreads=[-0.0010, -0.0015, -0.0018],
        )
        assert curve.reference_date == reference_date
        assert curve.base_currency == Currency.USD
        assert curve.quote_currency == Currency.EUR
        assert len(curve._times) >= 3

    def test_from_bps(self, reference_date):
        """Test creation from basis points."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0],
            basis_bps=[-10.0, -15.0],
        )
        assert curve.basis(1.0) == pytest.approx(-0.0010, rel=1e-6)
        assert curve.basis(5.0) == pytest.approx(-0.0015, rel=1e-6)

    def test_from_quotes(self, reference_date):
        """Test creation from tenor quote dict."""
        curve = FXBasisCurve.from_quotes(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            quotes={"1Y": -10.0, "5Y": -15.0, "10Y": -18.0},
        )
        assert curve.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert curve.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)
        assert curve.basis_bps(10.0) == pytest.approx(-18.0, rel=1e-6)

    def test_flat_curve(self, reference_date):
        """Test flat curve creation."""
        curve = FXBasisCurve.flat(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            basis_bps=-15.0,
        )
        assert curve.basis_bps(1.0) == pytest.approx(-15.0, rel=1e-6)
        assert curve.basis_bps(10.0) == pytest.approx(-15.0, rel=1e-6)

    def test_currency_pair(self, sample_curve):
        """Test currency pair property."""
        assert sample_curve.currency_pair == "USD/EUR"

    def test_basis_interpolation(self, sample_curve):
        """Test basis interpolation."""
        # At pillars
        assert sample_curve.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert sample_curve.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)

        # Between pillars
        basis_2_5y = sample_curve.basis_bps(2.5)
        assert -14.0 < basis_2_5y < -12.0  # Between 2Y and 3Y values

    def test_basis_at_date(self, sample_curve, reference_date):
        """Test basis at specific date."""
        target_date = reference_date + relativedelta(years=5)
        basis = sample_curve.basis_bps_at_date(target_date)
        assert basis == pytest.approx(-15.0, rel=0.01)

    def test_shift_parallel(self, sample_curve):
        """Test parallel shift."""
        shifted = sample_curve.shift_parallel(5.0)  # +5bp

        # All basis should be higher by 5bp
        assert shifted.basis_bps(1.0) == pytest.approx(-5.0, rel=1e-6)
        assert shifted.basis_bps(5.0) == pytest.approx(-10.0, rel=1e-6)

    def test_shift_tenor(self, sample_curve):
        """Test single tenor shift."""
        bumped = sample_curve.shift_tenor(5.0, 2.0)  # Bump 5Y by 2bp

        # 5Y should be higher
        assert bumped.basis_bps(5.0) == pytest.approx(-13.0, rel=1e-6)
        # Other points should be close to original
        assert bumped.basis_bps(1.0) == pytest.approx(-10.0, rel=0.1)

    def test_pillar_points(self, sample_curve):
        """Test pillar points extraction."""
        points = sample_curve.pillar_points()
        assert len(points) >= 6
        assert all(isinstance(p, FXBasisPoint) for p in points)

    def test_average_basis(self, sample_curve):
        """Test average basis calculation."""
        avg = sample_curve.average_basis_bps()
        # Should be negative (between -10 and -18)
        assert -18.0 < avg < -10.0

    def test_to_dataframe(self, sample_curve):
        """Test DataFrame conversion."""
        df = sample_curve.to_dataframe()
        assert "Tenor (Years)" in df.columns
        assert "Basis (bps)" in df.columns
        assert len(df) >= 6


class TestFXBasisInterpolation:
    """Tests for different interpolation methods."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curve_data(self):
        return {
            "times": [1.0, 2.0, 5.0, 10.0],
            "basis_bps": [-10.0, -12.0, -15.0, -18.0],
        }

    def test_linear_interpolation(self, reference_date, curve_data):
        """Test linear interpolation."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            interpolation=FXBasisInterpolation.LINEAR,
            **curve_data,
        )
        # Linear midpoint between 1Y (-10bp) and 2Y (-12bp) should be -11bp
        midpoint = curve.basis_bps(1.5)
        assert midpoint == pytest.approx(-11.0, rel=1e-6)

    def test_cubic_spline_interpolation(self, reference_date, curve_data):
        """Test cubic spline interpolation."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            interpolation=FXBasisInterpolation.CUBIC_SPLINE,
            **curve_data,
        )
        # Cubic spline should be smooth
        basis_1_5y = curve.basis_bps(1.5)
        assert -13.0 < basis_1_5y < -10.0

    def test_flat_forward_interpolation(self, reference_date, curve_data):
        """Test flat forward (step) interpolation."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            interpolation=FXBasisInterpolation.FLAT_FORWARD,
            **curve_data,
        )
        # Between 1Y and 2Y should use 1Y value
        basis_1_5y = curve.basis_bps(1.5)
        assert basis_1_5y == pytest.approx(-10.0, rel=1e-6)


class TestFXBasisFactoryMethods:
    """Tests for factory methods."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_usd_eur_basis_curve(self, reference_date):
        """Test USD/EUR factory method."""
        curve = usd_eur_basis_curve(
            reference_date=reference_date,
            quotes={"1Y": -10.0, "5Y": -15.0},
        )
        assert curve.base_currency == Currency.USD
        assert curve.quote_currency == Currency.EUR
        assert curve.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)

    def test_usd_jpy_basis_curve(self, reference_date):
        """Test USD/JPY factory method."""
        curve = usd_jpy_basis_curve(
            reference_date=reference_date,
            quotes={"1Y": -40.0, "5Y": -50.0},
        )
        assert curve.base_currency == Currency.USD
        assert curve.quote_currency == Currency.JPY
        assert curve.basis_bps(1.0) == pytest.approx(-40.0, rel=1e-6)


class TestBootstrapFXBasisCurve:
    """Tests for FX basis curve bootstrapping."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_bootstrap_from_quotes(self, reference_date):
        """Test bootstrapping from XCCY quotes."""
        quotes = {
            "1Y": -10.0,
            "2Y": -12.0,
            "3Y": -14.0,
            "5Y": -15.0,
            "10Y": -18.0,
        }

        curve = bootstrap_fx_basis_curve(
            reference_date=reference_date,
            xccy_quotes=quotes,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
        )

        assert curve.basis_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert curve.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)


class TestGenerateFXBasisScenarios:
    """Tests for FX basis scenario generation."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def base_curve(self, reference_date):
        return FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0, 10.0],
            basis_bps=[-10.0, -15.0, -18.0],
        )

    def test_generate_scenarios(self, base_curve):
        """Test scenario generation."""
        scenarios = generate_fx_basis_scenarios(base_curve)
        assert len(scenarios) > 0
        assert all(isinstance(s, FXBasisScenario) for s in scenarios)

    def test_base_scenario_included(self, base_curve):
        """Test that base scenario is included."""
        scenarios = generate_fx_basis_scenarios(base_curve)
        base = [s for s in scenarios if s.name == "Base"]
        assert len(base) == 1

    def test_parallel_shifts(self, base_curve):
        """Test parallel shift scenarios."""
        scenarios = generate_fx_basis_scenarios(
            base_curve,
            parallel_shifts=[-10, 0, 10],
        )
        parallel = [s for s in scenarios if "Parallel" in s.name]
        assert len(parallel) == 2  # -10 and +10

    def test_steepening_scenarios(self, base_curve):
        """Test steepening/flattening scenarios."""
        scenarios = generate_fx_basis_scenarios(
            base_curve,
            steepening_shifts=[-5, 0, 5],
        )
        steep = [s for s in scenarios if "Steep" in s.name or "Flatten" in s.name]
        assert len(steep) == 2


class TestFXBasisCurveConversion:
    """Tests for curve conversion."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_to_basis_spread_curve(self, reference_date):
        """Test conversion to generic BasisSpreadCurve."""
        fx_curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0],
            basis_bps=[-10.0, -15.0],
        )

        basis_curve = fx_curve.to_basis_spread_curve()

        assert basis_curve.spread_bps(1.0) == pytest.approx(-10.0, rel=1e-6)
        assert basis_curve.spread_bps(5.0) == pytest.approx(-15.0, rel=1e-6)


class TestFXBasisCurveEdgeCases:
    """Tests for edge cases."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_single_point(self, reference_date):
        """Test curve with single point."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[5.0],
            basis_bps=[-15.0],
        )
        assert curve.basis_bps(5.0) == pytest.approx(-15.0, rel=1e-6)
        assert curve.basis_bps(1.0) == pytest.approx(-15.0, rel=1e-6)  # Extrapolation

    def test_positive_basis(self, reference_date):
        """Test positive basis spreads (rare but possible)."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.GBP,
            times=[1.0, 5.0],
            basis_bps=[5.0, 3.0],
        )
        assert curve.basis_bps(1.0) == pytest.approx(5.0, rel=1e-6)

    def test_t_zero(self, reference_date):
        """Test basis at t=0."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0],
            basis_bps=[-10.0, -15.0],
        )
        # Should have extrapolated value at t=0
        basis_t0 = curve.basis(0.0)
        assert basis_t0 is not None

    def test_repr(self, reference_date):
        """Test string representation."""
        curve = FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0],
            basis_bps=[-10.0, -15.0],
        )
        repr_str = repr(curve)
        assert "USD/EUR" in repr_str
        assert "bp" in repr_str


class TestFXBasisPoint:
    """Tests for FXBasisPoint dataclass."""

    def test_basis_point_creation(self):
        """Test FXBasisPoint creation."""
        point = FXBasisPoint(
            time=5.0,
            basis=-0.0015,
            tenor="5Y",
        )
        assert point.time == 5.0
        assert point.basis == -0.0015
        assert point.tenor == "5Y"

    def test_basis_bps_property(self):
        """Test basis_bps property."""
        point = FXBasisPoint(time=5.0, basis=-0.0015)
        assert point.basis_bps == pytest.approx(-15.0, rel=1e-6)


class TestSpreadCurveProtocol:
    """Tests for SpreadCurveProtocol compliance."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def fx_basis_curve(self, reference_date):
        return FXBasisCurve.from_bps(
            reference_date=reference_date,
            base_currency=Currency.USD,
            quote_currency=Currency.EUR,
            times=[1.0, 5.0, 10.0],
            basis_bps=[-10.0, -15.0, -18.0],
        )

    def test_fx_basis_curve_is_spread_curve(self, fx_basis_curve):
        """Test that FXBasisCurve satisfies SpreadCurveProtocol."""
        from quantpricer.curves.base import SpreadCurveProtocol

        # Check that FXBasisCurve is a SpreadCurveProtocol
        assert isinstance(fx_basis_curve, SpreadCurveProtocol)

    def test_spread_method_alias(self, fx_basis_curve):
        """Test that spread() is an alias for basis()."""
        for t in [0.5, 1.0, 2.5, 5.0, 10.0]:
            assert fx_basis_curve.spread(t) == fx_basis_curve.basis(t)

    def test_spread_bps_method_alias(self, fx_basis_curve):
        """Test that spread_bps() is an alias for basis_bps()."""
        for t in [0.5, 1.0, 2.5, 5.0, 10.0]:
            assert fx_basis_curve.spread_bps(t) == fx_basis_curve.basis_bps(t)

    def test_shift_parallel_returns_protocol(self, fx_basis_curve):
        """Test that shift_parallel returns a SpreadCurveProtocol."""
        from quantpricer.curves.base import SpreadCurveProtocol

        shifted = fx_basis_curve.shift_parallel(5.0)
        assert isinstance(shifted, SpreadCurveProtocol)
