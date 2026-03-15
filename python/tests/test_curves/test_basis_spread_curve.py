"""
Tests for BasisSpreadCurve and related utilities.
"""

import pytest

pytestmark = pytest.mark.rates
from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from quantpricer.curves.basis_spread import (
    BasisSpreadCurve,
    BasisSpreadPoint,
    BasisSpreadInterpolation,
    BasisSpreadScenario,
    HistoricalBasisAnalysis,
    calibrate_basis_spread_curve,
    implied_basis_spread_curve,
    generate_basis_scenarios,
    analyze_historical_basis,
)
from quantpricer.curves.discount import DiscountCurve
from quantpricer.core.enums import Currency, Compounding


class TestBasisSpreadCurve:
    """Tests for BasisSpreadCurve class."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def sample_curve(self, reference_date):
        """Create a sample basis spread curve."""
        times = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        spreads_bps = [5.0, 4.5, 4.0, 3.5, 3.2, 3.0]
        return BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=times,
            spreads_bps=spreads_bps,
            short_tenor="3M",
            long_tenor="6M",
        )

    def test_basic_creation(self, reference_date):
        """Test basic curve creation."""
        curve = BasisSpreadCurve(
            reference_date=reference_date,
            times=[1.0, 5.0, 10.0],
            spreads=[0.0005, 0.0004, 0.0003],
        )
        assert curve.reference_date == reference_date
        assert len(curve._times) >= 3

    def test_from_bps(self, reference_date):
        """Test creation from basis points."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0],
            spreads_bps=[5.0, 4.0],
        )
        assert curve.spread(1.0) == pytest.approx(0.0005, rel=1e-6)
        assert curve.spread(5.0) == pytest.approx(0.0004, rel=1e-6)

    def test_flat_curve(self, reference_date):
        """Test flat curve creation."""
        curve = BasisSpreadCurve.flat(
            reference_date=reference_date,
            spread_bps=5.0,
        )
        assert curve.spread_bps(1.0) == pytest.approx(5.0, rel=1e-6)
        assert curve.spread_bps(10.0) == pytest.approx(5.0, rel=1e-6)

    def test_spread_interpolation(self, sample_curve):
        """Test spread interpolation."""
        # At pillars
        assert sample_curve.spread_bps(1.0) == pytest.approx(5.0, rel=1e-6)
        assert sample_curve.spread_bps(5.0) == pytest.approx(3.5, rel=1e-6)

        # Between pillars (cubic spline)
        spread_2_5y = sample_curve.spread_bps(2.5)
        assert 4.0 < spread_2_5y < 4.5  # Between 2Y and 3Y values

    def test_spread_at_date(self, sample_curve, reference_date):
        """Test spread at specific date."""
        target_date = reference_date + relativedelta(years=5)
        spread = sample_curve.spread_bps_at_date(target_date)
        assert spread == pytest.approx(3.5, rel=0.01)

    def test_shift_parallel(self, sample_curve):
        """Test parallel shift."""
        shifted = sample_curve.shift_parallel(2.0)  # +2bp

        # All spreads should be higher by 2bp
        assert shifted.spread_bps(1.0) == pytest.approx(7.0, rel=1e-6)
        assert shifted.spread_bps(5.0) == pytest.approx(5.5, rel=1e-6)

    def test_shift_point(self, sample_curve):
        """Test single pillar shift."""
        bumped = sample_curve.shift_point(5.0, 1.0)  # Bump 5Y by 1bp

        # 5Y should be higher
        assert bumped.spread_bps(5.0) == pytest.approx(4.5, rel=1e-6)
        # Other points unchanged
        assert bumped.spread_bps(1.0) == pytest.approx(5.0, rel=0.1)

    def test_average_spread(self, sample_curve):
        """Test average spread calculation."""
        avg = sample_curve.average_spread_bps()
        # Should be somewhere in the middle
        assert 3.0 < avg < 5.0

    def test_pillar_points(self, sample_curve):
        """Test pillar points extraction."""
        points = sample_curve.pillar_points()
        assert len(points) >= 6
        assert all(isinstance(p, BasisSpreadPoint) for p in points)

    def test_to_dataframe(self, sample_curve):
        """Test DataFrame conversion."""
        df = sample_curve.to_dataframe()
        assert "Time (Years)" in df.columns
        assert "Spread (bps)" in df.columns
        assert len(df) >= 6


class TestBasisSpreadInterpolation:
    """Tests for different interpolation methods."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curve_data(self):
        return {
            "times": [1.0, 2.0, 5.0, 10.0],
            "spreads_bps": [5.0, 4.5, 4.0, 3.5],
        }

    def test_linear_interpolation(self, reference_date, curve_data):
        """Test linear interpolation."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            interpolation=BasisSpreadInterpolation.LINEAR,
            **curve_data,
        )
        # Linear midpoint between 1Y (5bp) and 2Y (4.5bp) should be 4.75bp
        midpoint = curve.spread_bps(1.5)
        assert midpoint == pytest.approx(4.75, rel=1e-6)

    def test_cubic_spline_interpolation(self, reference_date, curve_data):
        """Test cubic spline interpolation."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            interpolation=BasisSpreadInterpolation.CUBIC_SPLINE,
            **curve_data,
        )
        # Cubic spline should be smooth
        spread_1_5y = curve.spread_bps(1.5)
        assert 4.0 < spread_1_5y < 5.0

    def test_flat_forward_interpolation(self, reference_date, curve_data):
        """Test flat forward (step) interpolation."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            interpolation=BasisSpreadInterpolation.FLAT_FORWARD,
            **curve_data,
        )
        # Between 1Y and 2Y should use 1Y value
        spread_1_5y = curve.spread_bps(1.5)
        assert spread_1_5y == pytest.approx(5.0, rel=1e-6)

    def test_pchip_interpolation(self, reference_date, curve_data):
        """Test monotonic cubic (PCHIP) interpolation."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            interpolation=BasisSpreadInterpolation.PCHIP,
            **curve_data,
        )
        # PCHIP should be smooth and monotonic
        spread_1_5y = curve.spread_bps(1.5)
        assert 4.0 < spread_1_5y < 5.0


class TestCalibrateBasisSpreadCurve:
    """Tests for basis spread curve calibration."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def market_quotes(self):
        return {
            "1Y": 5.0,
            "2Y": 4.5,
            "3Y": 4.2,
            "5Y": 4.0,
            "7Y": 3.8,
            "10Y": 3.5,
        }

    def test_exact_calibration(self, reference_date, market_quotes):
        """Test exact calibration (no smoothing)."""
        curve = calibrate_basis_spread_curve(
            reference_date=reference_date,
            market_quotes=market_quotes,
            smoothing_weight=0.0,
        )
        # Should exactly match quotes
        assert curve.spread_bps(1.0) == pytest.approx(5.0, rel=1e-6)
        assert curve.spread_bps(5.0) == pytest.approx(4.0, rel=1e-6)

    def test_smoothed_calibration(self, reference_date, market_quotes):
        """Test calibration with smoothing."""
        curve = calibrate_basis_spread_curve(
            reference_date=reference_date,
            market_quotes=market_quotes,
            smoothing_weight=0.1,
        )
        # Should be close but not exact
        assert abs(curve.spread_bps(1.0) - 5.0) < 1.0
        assert abs(curve.spread_bps(5.0) - 4.0) < 1.0


class TestGenerateBasisScenarios:
    """Tests for scenario generation."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def base_curve(self, reference_date):
        return BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0, 10.0],
            spreads_bps=[5.0, 4.0, 3.5],
        )

    def test_generate_scenarios(self, base_curve):
        """Test scenario generation."""
        scenarios = generate_basis_scenarios(base_curve)
        assert len(scenarios) > 0
        assert all(isinstance(s, BasisSpreadScenario) for s in scenarios)

    def test_base_scenario_included(self, base_curve):
        """Test that base scenario is included."""
        scenarios = generate_basis_scenarios(base_curve)
        base = [s for s in scenarios if s.name == "Base"]
        assert len(base) == 1

    def test_parallel_shifts(self, base_curve):
        """Test parallel shift scenarios."""
        scenarios = generate_basis_scenarios(
            base_curve,
            parallel_shifts=[-5, 0, 5],
        )
        parallel = [s for s in scenarios if "Parallel" in s.name]
        assert len(parallel) == 2  # -5 and +5

    def test_steepening_scenarios(self, base_curve):
        """Test steepening/flattening scenarios."""
        scenarios = generate_basis_scenarios(
            base_curve,
            steepening_shifts=[-5, 0, 5],
        )
        steep = [s for s in scenarios if "Steep" in s.name or "Flatten" in s.name]
        assert len(steep) == 2


class TestAnalyzeHistoricalBasis:
    """Tests for historical basis analysis."""

    def test_analyze_historical(self):
        """Test historical analysis calculation."""
        current = {"5Y": 4.0}
        history = {"5Y": [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 4.2, 3.8]}

        results = analyze_historical_basis(current, history)

        assert "5Y" in results
        analysis = results["5Y"]
        assert isinstance(analysis, HistoricalBasisAnalysis)
        assert analysis.current_spread == 4.0
        assert 3.0 < analysis.historical_mean < 5.0
        assert analysis.min_spread == 3.0
        assert analysis.max_spread == 5.5

    def test_percentile_calculation(self):
        """Test percentile calculation."""
        current = {"5Y": 3.0}  # At minimum
        history = {"5Y": [3.0, 4.0, 5.0, 6.0]}

        results = analyze_historical_basis(current, history)
        analysis = results["5Y"]

        # At minimum should be low percentile
        assert analysis.percentile < 50

    def test_z_score(self):
        """Test z-score calculation."""
        current = {"5Y": 5.0}
        history = {"5Y": [4.0, 4.5, 5.0, 5.5, 6.0]}

        results = analyze_historical_basis(current, history)
        analysis = results["5Y"]

        # Should have reasonable z-score
        assert -3 < analysis.z_score < 3


class TestImpliedBasisSpreadCurve:
    """Tests for implied basis spread curve from projection curves."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def curves(self, reference_date):
        """Create test curves."""
        times = [0.5, 1.0, 2.0, 5.0, 10.0]

        # OIS discount curve
        discount = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=[0.045, 0.046, 0.047, 0.048, 0.049],
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

        # 3M projection (slightly higher)
        short_tenor = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=[0.0455, 0.0465, 0.0475, 0.0485, 0.0495],
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

        # 6M projection (even higher)
        long_tenor = DiscountCurve.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=[0.046, 0.047, 0.048, 0.049, 0.050],
            compounding=Compounding.CONTINUOUS,
            currency=Currency.USD,
        )

        return discount, short_tenor, long_tenor

    def test_implied_curve_creation(self, reference_date, curves):
        """Test implied basis spread curve creation."""
        discount, short_tenor, long_tenor = curves

        implied = implied_basis_spread_curve(
            reference_date=reference_date,
            short_tenor_curve=short_tenor,
            long_tenor_curve=long_tenor,
            discount_curve=discount,
            maturities=[1.0, 5.0],
        )

        assert isinstance(implied, BasisSpreadCurve)
        assert len(implied._times) >= 2

    def test_implied_spread_reasonable(self, reference_date, curves):
        """Test that implied spreads are reasonable."""
        discount, short_tenor, long_tenor = curves

        implied = implied_basis_spread_curve(
            reference_date=reference_date,
            short_tenor_curve=short_tenor,
            long_tenor_curve=long_tenor,
            discount_curve=discount,
        )

        # Implied spreads should be in reasonable range
        for t in [1.0, 5.0]:
            spread = implied.spread_bps(t)
            assert -50 < spread < 50  # Within 50bp


class TestBasisSpreadCurveEdgeCases:
    """Tests for edge cases and error handling."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_single_point(self, reference_date):
        """Test curve with single point."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[5.0],
            spreads_bps=[4.0],
        )
        # Should handle single point gracefully
        assert curve.spread_bps(5.0) == pytest.approx(4.0, rel=1e-6)
        assert curve.spread_bps(1.0) == pytest.approx(4.0, rel=1e-6)  # Extrapolation

    def test_negative_spreads(self, reference_date):
        """Test negative basis spreads."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0],
            spreads_bps=[-2.0, -3.0],
        )
        assert curve.spread_bps(1.0) == pytest.approx(-2.0, rel=1e-6)
        assert curve.spread_bps(3.0) < 0  # Between points

    def test_t_zero(self, reference_date):
        """Test spread at t=0."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0],
            spreads_bps=[5.0, 4.0],
        )
        # Should have extrapolated value at t=0
        spread_t0 = curve.spread(0.0)
        assert spread_t0 is not None

    def test_repr(self, reference_date):
        """Test string representation."""
        curve = BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0],
            spreads_bps=[5.0, 4.0],
            short_tenor="3M",
            long_tenor="6M",
        )
        repr_str = repr(curve)
        assert "3M vs 6M" in repr_str
        assert "bp" in repr_str


class TestSpreadCurveProtocol:
    """Tests for SpreadCurveProtocol compliance."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    @pytest.fixture
    def basis_spread_curve(self, reference_date):
        return BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=[1.0, 5.0, 10.0],
            spreads_bps=[5.0, 4.0, 3.5],
            short_tenor="3M",
            long_tenor="6M",
        )

    def test_basis_spread_curve_is_spread_curve(self, basis_spread_curve):
        """Test that BasisSpreadCurve satisfies SpreadCurveProtocol."""
        from quantpricer.curves.base import SpreadCurveProtocol

        # Check that BasisSpreadCurve is a SpreadCurveProtocol
        assert isinstance(basis_spread_curve, SpreadCurveProtocol)

    def test_protocol_methods_available(self, basis_spread_curve):
        """Test that all protocol methods are available."""
        # These methods are required by SpreadCurveProtocol
        assert hasattr(basis_spread_curve, 'reference_date')
        assert hasattr(basis_spread_curve, 'spread')
        assert hasattr(basis_spread_curve, 'spread_bps')
        assert hasattr(basis_spread_curve, 'shift_parallel')

        # Verify they work
        assert basis_spread_curve.reference_date is not None
        assert basis_spread_curve.spread(5.0) is not None
        assert basis_spread_curve.spread_bps(5.0) is not None

    def test_shift_parallel_returns_protocol(self, basis_spread_curve):
        """Test that shift_parallel returns a SpreadCurveProtocol."""
        from quantpricer.curves.base import SpreadCurveProtocol

        shifted = basis_spread_curve.shift_parallel(5.0)
        assert isinstance(shifted, SpreadCurveProtocol)
