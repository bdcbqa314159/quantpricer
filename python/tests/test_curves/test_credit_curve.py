"""
Tests for CreditCurve class.

Tests both existing functionality and new methods:
- from_pd() constructor
- from_spread() constructor
- expected_loss() and expected_loss_rate()
- marginal_default_probability alias
"""

import pytest

pytestmark = pytest.mark.rates
import math
import numpy as np
from datetime import date

from quantpricer.curves.credit import CreditCurve, CreditCurvePoint
from quantpricer.core.enums import DayCountConvention


class TestCreditCurveBasics:
    """Basic tests for CreditCurve creation."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_creation_from_survival_probs(self, reference_date):
        """Test creation from survival probabilities."""
        curve = CreditCurve(
            reference_date=reference_date,
            times=[1.0, 5.0, 10.0],
            survival_probabilities=[0.99, 0.95, 0.90],
        )
        assert curve is not None
        assert curve.reference_date == reference_date

    def test_creation_prepends_t0(self, reference_date):
        """Test that t=0, S(0)=1 is prepended if missing."""
        curve = CreditCurve(
            reference_date=reference_date,
            times=[1.0, 5.0],
            survival_probabilities=[0.99, 0.95],
        )
        times = curve.times()
        assert times[0] == 0.0
        assert curve.survival_probability_t(0.0) == 1.0

    def test_mismatched_lengths_raises(self, reference_date):
        """Test that mismatched lengths raise error."""
        with pytest.raises(ValueError):
            CreditCurve(
                reference_date=reference_date,
                times=[1.0, 5.0],
                survival_probabilities=[0.99],
            )

    def test_invalid_survival_prob_raises(self, reference_date):
        """Test that invalid survival probabilities raise error."""
        with pytest.raises(ValueError):
            CreditCurve(
                reference_date=reference_date,
                times=[1.0],
                survival_probabilities=[1.5],  # > 1
            )
        with pytest.raises(ValueError):
            CreditCurve(
                reference_date=reference_date,
                times=[1.0],
                survival_probabilities=[-0.1],  # < 0
            )


class TestFromHazardRates:
    """Tests for from_hazard_rates constructor."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_from_hazard_rates_constant(self, reference_date):
        """Test creation from constant hazard rate."""
        curve = CreditCurve.from_hazard_rates(
            reference_date=reference_date,
            times=[1.0, 5.0, 10.0],
            hazard_rates=[0.02, 0.02, 0.02],  # 2% hazard rate
        )

        # S(t) = exp(-h*t) for constant hazard
        assert curve.survival_probability_t(1.0) == pytest.approx(
            math.exp(-0.02 * 1.0), rel=1e-3
        )

    def test_from_hazard_rates_term_structure(self, reference_date):
        """Test creation from hazard rate term structure."""
        curve = CreditCurve.from_hazard_rates(
            reference_date=reference_date,
            times=[1.0, 5.0],
            hazard_rates=[0.01, 0.02],  # Rising hazard rates
        )
        assert curve is not None


class TestFlatCurve:
    """Tests for flat curve constructor."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_flat_curve(self, reference_date):
        """Test flat hazard rate curve."""
        curve = CreditCurve.flat(
            reference_date=reference_date,
            hazard_rate=0.02,
        )

        # Constant hazard rate means S(t) = exp(-h*t)
        assert curve.survival_probability_t(1.0) == pytest.approx(
            math.exp(-0.02), rel=1e-3
        )
        assert curve.survival_probability_t(5.0) == pytest.approx(
            math.exp(-0.10), rel=1e-3
        )


class TestFromPD:
    """Tests for from_pd constructor."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_from_pd_basic(self, reference_date):
        """Test creation from annual PD."""
        annual_pd = 0.02  # 2% annual PD
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=annual_pd,
        )

        # 1-year default probability should match input
        assert curve.default_probability_t(1.0) == pytest.approx(annual_pd, rel=1e-3)

    def test_from_pd_implied_hazard_rate(self, reference_date):
        """Test that implied hazard rate is correct."""
        annual_pd = 0.05  # 5% annual PD
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=annual_pd,
        )

        # Hazard rate = -ln(1 - PD)
        expected_hazard = -math.log(1 - annual_pd)
        # For small t, hazard rate should be approximately constant
        assert curve.hazard_rate_t(0.5) == pytest.approx(expected_hazard, rel=1e-2)

    def test_from_pd_zero(self, reference_date):
        """Test from_pd with zero PD."""
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=0.0,
        )
        assert curve.survival_probability_t(1.0) == 1.0
        assert curve.default_probability_t(1.0) == 0.0

    def test_from_pd_high(self, reference_date):
        """Test from_pd with high PD."""
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=0.5,  # 50% annual PD
        )
        assert curve.default_probability_t(1.0) == pytest.approx(0.5, rel=1e-3)

    def test_from_pd_one(self, reference_date):
        """Test from_pd with PD=1 (certain default)."""
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=1.0,
        )
        # Should use capped hazard rate
        assert curve.survival_probability_t(1.0) < 0.001

    def test_from_pd_with_recovery_rate(self, reference_date):
        """Test from_pd with custom recovery rate."""
        curve = CreditCurve.from_pd(
            reference_date=reference_date,
            annual_pd=0.02,
            recovery_rate=0.60,  # 60% recovery
        )
        assert curve.recovery_rate == 0.60


class TestFromSpread:
    """Tests for from_spread constructor."""

    @pytest.fixture
    def reference_date(self):
        return date(2024, 1, 15)

    def test_from_spread_basic(self, reference_date):
        """Test creation from CDS spread."""
        spread = 0.01  # 100bp
        recovery = 0.40
        curve = CreditCurve.from_spread(
            reference_date=reference_date,
            spread=spread,
            recovery_rate=recovery,
        )

        # h ≈ spread / (1 - R) = 0.01 / 0.6 ≈ 0.0167
        expected_hazard = spread / (1 - recovery)
        assert curve.hazard_rate_t(0.5) == pytest.approx(expected_hazard, rel=1e-2)

    def test_from_spread_with_name(self, reference_date):
        """Test that name is set correctly."""
        curve = CreditCurve.from_spread(
            reference_date=reference_date,
            spread=0.0100,  # 100bp
        )
        assert "100bp" in curve.name


class TestSurvivalAndDefaultProbabilities:
    """Tests for survival and default probability methods."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_survival_probability_t(self, curve):
        """Test survival probability at time t."""
        assert curve.survival_probability_t(0.0) == 1.0
        assert curve.survival_probability_t(1.0) == pytest.approx(math.exp(-0.02), rel=1e-3)

    def test_default_probability_t(self, curve):
        """Test default probability at time t."""
        s = math.exp(-0.02)
        assert curve.default_probability_t(1.0) == pytest.approx(1 - s, rel=1e-3)

    def test_survival_plus_default_equals_one(self, curve):
        """Test that S(t) + Q(t) = 1."""
        for t in [0.5, 1.0, 5.0, 10.0]:
            s = curve.survival_probability_t(t)
            q = curve.default_probability_t(t)
            assert s + q == pytest.approx(1.0, rel=1e-10)

    def test_survival_probability_by_date(self, curve):
        """Test survival probability by date."""
        d = date(2025, 1, 15)  # ~1 year later
        s = curve.survival_probability(d)
        assert s == pytest.approx(math.exp(-0.02), rel=1e-2)


class TestForwardDefaultProbability:
    """Tests for forward/marginal default probability."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_forward_default_probability(self, curve):
        """Test forward default probability between two times."""
        # P(default in [1,2] | survived to 1)
        fwd_pd = curve.forward_default_probability(1.0, 2.0)

        # For constant hazard, this equals 1 - exp(-h * dt)
        expected = 1 - math.exp(-0.02 * 1.0)
        assert fwd_pd == pytest.approx(expected, rel=1e-3)

    def test_forward_default_same_time(self, curve):
        """Test forward default probability when t1 == t2."""
        assert curve.forward_default_probability(1.0, 1.0) == 0.0

    def test_forward_default_t2_before_t1(self, curve):
        """Test forward default probability when t2 < t1."""
        assert curve.forward_default_probability(5.0, 1.0) == 0.0

    def test_marginal_default_probability_alias(self, curve):
        """Test that marginal_default_probability is an alias."""
        fwd = curve.forward_default_probability(1.0, 2.0)
        marginal = curve.marginal_default_probability(1.0, 2.0)
        assert fwd == marginal


class TestExpectedLoss:
    """Tests for expected loss methods."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.from_pd(
            reference_date=date(2024, 1, 15),
            annual_pd=0.02,  # 2% annual PD
            recovery_rate=0.40,  # 40% recovery = 60% LGD
        )

    def test_expected_loss_basic(self, curve):
        """Test expected loss calculation."""
        exposure = 1_000_000  # $1M exposure
        el = curve.expected_loss(exposure, t=1.0)

        # EL = PD * LGD * Exposure
        # EL = 0.02 * 0.60 * 1,000,000 = 12,000
        expected = 0.02 * 0.60 * 1_000_000
        assert el == pytest.approx(expected, rel=1e-3)

    def test_expected_loss_multiyear(self, curve):
        """Test expected loss over multiple years."""
        exposure = 1_000_000
        el_1y = curve.expected_loss(exposure, t=1.0)
        el_5y = curve.expected_loss(exposure, t=5.0)

        # 5-year EL should be higher than 1-year
        assert el_5y > el_1y

    def test_expected_loss_rate(self, curve):
        """Test expected loss rate (as spread)."""
        el_rate = curve.expected_loss_rate(t=1.0)

        # EL rate = PD * LGD = 0.02 * 0.60 = 0.012 = 120bp
        expected = 0.02 * 0.60
        assert el_rate == pytest.approx(expected, rel=1e-3)

    def test_expected_loss_rate_default(self, curve):
        """Test expected loss rate with default t=1."""
        # Should default to 1 year
        el_rate = curve.expected_loss_rate()
        expected = 0.02 * 0.60
        assert el_rate == pytest.approx(expected, rel=1e-3)


class TestHazardRate:
    """Tests for hazard rate methods."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_hazard_rate_constant(self, curve):
        """Test hazard rate for flat curve."""
        assert curve.hazard_rate_t(1.0) == pytest.approx(0.02, rel=1e-2)
        assert curve.hazard_rate_t(5.0) == pytest.approx(0.02, rel=1e-2)

    def test_hazard_rate_at_zero(self, curve):
        """Test hazard rate at t=0."""
        h0 = curve.hazard_rate_t(0.0)
        assert h0 >= 0  # Should be non-negative


class TestParallelShift:
    """Tests for parallel shift method."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
            name="Test",
        )

    def test_positive_shift(self, curve):
        """Test positive parallel shift."""
        shifted = curve.shift_parallel(100)  # +100bp

        # Original hazard ≈ 0.02, shifted should be higher
        orig_hazard = curve.hazard_rate_t(1.0)
        shifted_hazard = shifted.hazard_rate_t(1.0)
        assert shifted_hazard > orig_hazard

    def test_negative_shift(self, curve):
        """Test negative parallel shift."""
        shifted = curve.shift_parallel(-50)  # -50bp

        orig_hazard = curve.hazard_rate_t(1.0)
        shifted_hazard = shifted.hazard_rate_t(1.0)
        assert shifted_hazard < orig_hazard

    def test_shift_name(self, curve):
        """Test that shifted curve has appropriate name."""
        shifted = curve.shift_parallel(100)
        assert "100bp" in shifted.name


class TestPillarPoints:
    """Tests for pillar_points method."""

    @pytest.fixture
    def curve(self):
        return CreditCurve(
            reference_date=date(2024, 1, 15),
            times=[1.0, 5.0],
            survival_probabilities=[0.98, 0.90],
        )

    def test_pillar_points_returns_list(self, curve):
        """Test that pillar_points returns a list."""
        points = curve.pillar_points()
        assert isinstance(points, list)

    def test_pillar_points_are_credit_curve_points(self, curve):
        """Test that items are CreditCurvePoint instances."""
        points = curve.pillar_points()
        for p in points:
            assert isinstance(p, CreditCurvePoint)

    def test_pillar_points_values(self, curve):
        """Test pillar point values."""
        points = curve.pillar_points()
        # First point is t=0
        assert points[0].time == 0.0
        assert points[0].survival_probability == 1.0


class TestDiscountFactor:
    """Tests for risky discount factor methods."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_discount_factor_equals_survival(self, curve):
        """Test that discount_factor equals survival probability."""
        for t in [0.5, 1.0, 5.0]:
            assert curve.discount_factor_t(t) == curve.survival_probability_t(t)


class TestRepr:
    """Tests for string representation."""

    def test_repr(self):
        """Test string representation."""
        curve = CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
            name="TestCurve",
            recovery_rate=0.40,
        )
        repr_str = repr(curve)
        assert "CreditCurve" in repr_str
        assert "TestCurve" in repr_str
        assert "40%" in repr_str


class TestCumulativeHazard:
    """Tests for cumulative hazard method."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_cumulative_hazard_at_zero(self, curve):
        """Test that cumulative hazard at t=0 is 0."""
        assert curve.cumulative_hazard(0.0) == 0.0

    def test_cumulative_hazard_positive(self, curve):
        """Test that cumulative hazard is positive for t > 0."""
        assert curve.cumulative_hazard(1.0) > 0
        assert curve.cumulative_hazard(5.0) > 0

    def test_cumulative_hazard_increasing(self, curve):
        """Test that cumulative hazard increases with time."""
        h1 = curve.cumulative_hazard(1.0)
        h5 = curve.cumulative_hazard(5.0)
        h10 = curve.cumulative_hazard(10.0)

        assert h1 < h5 < h10

    def test_cumulative_hazard_linear_for_flat_curve(self, curve):
        """Test that cumulative hazard is linear for flat curve."""
        # For constant hazard λ, Λ(t) = λ*t
        h1 = curve.cumulative_hazard(1.0)
        h2 = curve.cumulative_hazard(2.0)

        assert h2 == pytest.approx(2 * h1, rel=1e-2)

    def test_cumulative_hazard_equals_negative_log_survival(self, curve):
        """Test Λ(t) = -ln(S(t))."""
        for t in [1.0, 3.0, 5.0]:
            s = curve.survival_probability_t(t)
            expected = -math.log(s)
            assert curve.cumulative_hazard(t) == pytest.approx(expected, rel=1e-6)


class TestForwardHazardRate:
    """Tests for forward hazard rate method."""

    @pytest.fixture
    def curve(self):
        return CreditCurve.flat(
            reference_date=date(2024, 1, 15),
            hazard_rate=0.02,
        )

    def test_forward_hazard_same_as_spot_for_flat(self, curve):
        """Test that forward hazard equals spot for flat curve."""
        # For flat curve, forward hazard should equal spot hazard
        forward = curve.forward_hazard_rate(1.0, 2.0)
        spot = curve.hazard_rate_t(1.5)  # Midpoint

        assert forward == pytest.approx(spot, rel=0.1)

    def test_forward_hazard_zero_for_same_times(self, curve):
        """Test that forward hazard is 0 when t1 == t2."""
        assert curve.forward_hazard_rate(1.0, 1.0) == 0.0

    def test_forward_hazard_zero_for_reversed_times(self, curve):
        """Test that forward hazard is 0 when t2 < t1."""
        assert curve.forward_hazard_rate(5.0, 2.0) == 0.0

    def test_forward_hazard_positive(self, curve):
        """Test that forward hazard is positive."""
        assert curve.forward_hazard_rate(0.0, 1.0) > 0
        assert curve.forward_hazard_rate(1.0, 5.0) > 0
        assert curve.forward_hazard_rate(5.0, 10.0) > 0


class TestShiftTerm:
    """Tests for term-specific shift method."""

    @pytest.fixture
    def curve(self):
        return CreditCurve(
            reference_date=date(2024, 1, 15),
            times=[1.0, 2.0, 3.0, 5.0, 7.0, 10.0],
            survival_probabilities=[0.98, 0.96, 0.94, 0.90, 0.86, 0.80],
            name="TestCurve",
        )

    def test_shift_term_creates_new_curve(self, curve):
        """Test that shift_term creates a new curve."""
        shifted = curve.shift_term(5.0, 100)

        assert shifted is not curve
        assert isinstance(shifted, CreditCurve)

    def test_shift_term_name(self, curve):
        """Test that shifted curve has appropriate name."""
        shifted = curve.shift_term(5.0, 100)

        assert "5.0Y" in shifted.name
        assert "100bp" in shifted.name

    def test_positive_shift_increases_default_prob(self, curve):
        """Test that positive shift increases default probability at tenor."""
        shifted = curve.shift_term(5.0, 100)

        orig_default = curve.default_probability_t(5.0)
        shifted_default = shifted.default_probability_t(5.0)

        assert shifted_default > orig_default

    def test_negative_shift_decreases_default_prob(self, curve):
        """Test that negative shift decreases default probability at tenor."""
        shifted = curve.shift_term(5.0, -50)

        orig_default = curve.default_probability_t(5.0)
        shifted_default = shifted.default_probability_t(5.0)

        assert shifted_default < orig_default

    def test_shift_localized_to_tenor(self, curve):
        """Test that shift is localized near the specified tenor."""
        shifted = curve.shift_term(5.0, 100, spread_to_neighbors=True)

        # Maximum impact should be at tenor=5
        delta_at_5 = abs(
            shifted.default_probability_t(5.0) - curve.default_probability_t(5.0)
        )

        # Impact at far tenors should be smaller
        delta_at_1 = abs(
            shifted.default_probability_t(1.0) - curve.default_probability_t(1.0)
        )

        assert delta_at_5 > delta_at_1

    def test_shift_preserves_recovery_rate(self, curve):
        """Test that shift preserves recovery rate."""
        shifted = curve.shift_term(5.0, 100)

        assert shifted.recovery_rate == curve.recovery_rate
