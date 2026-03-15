"""Tests for forward variance curve infrastructure."""

import pytest
from datetime import date
import numpy as np

from quantpricer.curves.forward_variance import (
    ForwardVarianceCurve,
    bootstrap_forward_variance,
    compute_vix_from_variance_curve,
)
from quantpricer.core.enums import DayCountConvention


class TestForwardVarianceCurve:
    """Tests for ForwardVarianceCurve."""

    def test_from_atm_vols(self):
        """Test creation from ATM volatilities."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.25, 0.5, 1.0, 2.0],
            atm_vols=[0.15, 0.16, 0.18, 0.20],
        )
        assert curve.atm_vol(1.0) == pytest.approx(0.18, rel=1e-6)

    def test_forward_variance(self):
        """Test forward variance calculation."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0, 2.0],
            atm_vols=[0.15, 0.18, 0.20],
        )
        fwd_var = curve.forward_variance(0.5, 1.0)
        # Forward variance should be higher than spot variance at 1Y
        assert fwd_var > curve.instantaneous_variance(0.5)

    def test_forward_vol(self):
        """Test forward vol is sqrt of forward variance."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.15, 0.20],
        )
        fwd_vol = curve.forward_vol(0.5, 1.0)
        fwd_var = curve.forward_variance(0.5, 1.0)
        assert fwd_vol == pytest.approx(np.sqrt(fwd_var), rel=1e-10)

    def test_flat_curve(self):
        """Test flat variance curve."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        assert curve.atm_vol(0.5) == pytest.approx(0.20, rel=1e-6)
        assert curve.atm_vol(5.0) == pytest.approx(0.20, rel=1e-6)

    def test_vix_calculation(self):
        """Test VIX-style index calculation."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        vix = compute_vix_from_variance_curve(curve)
        assert vix == pytest.approx(20.0, rel=1e-2)

    def test_shift_parallel(self):
        """Test parallel shift in variance."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        shifted = curve.shift_vol_parallel(0.05)  # +5 vol points
        assert shifted.atm_vol(1.0) == pytest.approx(0.25, rel=1e-4)


class TestForwardVarianceCurveValidation:
    """Tests for ForwardVarianceCurve validation and error handling."""

    def test_expiries_and_variances_length_mismatch(self):
        """Test error when expiries and total_variances have different lengths."""
        with pytest.raises(ValueError, match="must have same length"):
            ForwardVarianceCurve(
                reference_date=date(2024, 1, 1),
                expiries=[0.25, 0.5, 1.0],
                total_variances=[0.01, 0.02],  # One fewer element
            )

    def test_fewer_than_two_points(self):
        """Test error when fewer than 2 points provided."""
        with pytest.raises(ValueError, match="at least 2 points"):
            ForwardVarianceCurve(
                reference_date=date(2024, 1, 1),
                expiries=[0.5],
                total_variances=[0.01],
            )

    def test_calendar_arbitrage_decreasing_variance(self):
        """Test error when total variance is decreasing (calendar arbitrage)."""
        with pytest.raises(ValueError, match="non-decreasing"):
            ForwardVarianceCurve(
                reference_date=date(2024, 1, 1),
                expiries=[0.5, 1.0],
                total_variances=[0.05, 0.02],  # Decreasing variance
            )

    def test_numerical_stability_variance_adjustment(self):
        """Test that small floating-point decreases are adjusted for stability."""
        # Create a curve where variance is barely decreasing within tolerance
        # This should not raise but should adjust the value
        curve = ForwardVarianceCurve(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            total_variances=[0.02, 0.02 - 1e-12],  # Within tolerance
        )
        # Should be adjusted to be non-decreasing
        assert curve.total_variances[1] >= curve.total_variances[0]


class TestForwardVarianceCurveInstantaneousVariance:
    """Tests for instantaneous_variance edge cases."""

    def test_instantaneous_variance_at_zero_time(self):
        """Test instantaneous_variance at t=0 returns first point's implied variance."""
        curve = ForwardVarianceCurve(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            total_variances=[0.02, 0.04],  # V(T) values
        )
        # At t=0, should return first point's implied variance = 0.02 / 0.5 = 0.04
        inst_var = curve.instantaneous_variance(0.0)
        expected = 0.02 / 0.5
        assert inst_var == pytest.approx(expected, rel=1e-10)

    def test_instantaneous_variance_negative_time(self):
        """Test instantaneous_variance at negative t returns first point's implied variance."""
        curve = ForwardVarianceCurve(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            total_variances=[0.02, 0.04],
        )
        inst_var = curve.instantaneous_variance(-0.1)
        expected = 0.02 / 0.5
        assert inst_var == pytest.approx(expected, rel=1e-10)


class TestForwardVarianceCurveForwardVariance:
    """Tests for forward_variance error handling."""

    def test_forward_variance_t2_less_than_t1(self):
        """Test error when t2 <= t1 in forward_variance."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        with pytest.raises(ValueError, match="must be > t1"):
            curve.forward_variance(1.0, 0.5)

    def test_forward_variance_t2_equals_t1(self):
        """Test error when t2 == t1 in forward_variance."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        with pytest.raises(ValueError, match="must be > t1"):
            curve.forward_variance(1.0, 1.0)


class TestForwardVarianceCurveSwapFairValues:
    """Tests for variance_swap_fair_value and vol_swap_fair_value."""

    def test_variance_swap_fair_value(self):
        """Test variance_swap_fair_value returns instantaneous variance."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.20, 0.20],
        )
        fair_value = curve.variance_swap_fair_value(1.0)
        expected = 0.20 * 0.20  # sigma^2
        assert fair_value == pytest.approx(expected, rel=1e-10)

    def test_vol_swap_fair_value(self):
        """Test vol_swap_fair_value returns instantaneous volatility."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.20, 0.20],
        )
        fair_value = curve.vol_swap_fair_value(1.0)
        assert fair_value == pytest.approx(0.20, rel=1e-10)


class TestForwardVarianceCurveShiftMethods:
    """Tests for shift_parallel and shift_vol_parallel methods."""

    def test_shift_parallel_variance(self):
        """Test parallel shift in variance space."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.20, 0.20],
        )
        variance_shift = 0.01  # Add 0.01 to variance
        shifted = curve.shift_parallel(variance_shift)

        # Original variance at 1Y = 0.04, new should be 0.05
        original_var = curve.instantaneous_variance(1.0)
        shifted_var = shifted.instantaneous_variance(1.0)
        assert shifted_var == pytest.approx(original_var + variance_shift, rel=1e-10)

    def test_shift_vol_parallel_with_zero_expiry(self):
        """Test shift_vol_parallel handles t=0 in expiries gracefully."""
        # Create curve with near-zero expiry to test branch
        curve = ForwardVarianceCurve(
            reference_date=date(2024, 1, 1),
            expiries=[0.001, 1.0],  # Very small first expiry
            total_variances=[0.00004, 0.04],
        )
        # Should not raise
        shifted = curve.shift_vol_parallel(0.05)
        assert shifted is not None


class TestForwardVarianceCurveUtilityMethods:
    """Tests for term_structure and to_dict methods."""

    def test_term_structure(self):
        """Test term_structure returns expiry-volatility pairs."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0, 2.0],
            atm_vols=[0.15, 0.18, 0.20],
        )
        ts = curve.term_structure()
        assert len(ts) == 3
        assert ts[0] == (0.5, pytest.approx(0.15, rel=1e-6))
        assert ts[1] == (1.0, pytest.approx(0.18, rel=1e-6))
        assert ts[2] == (2.0, pytest.approx(0.20, rel=1e-6))

    def test_to_dict(self):
        """Test to_dict returns correct dictionary representation."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.20, 0.20],
        )
        d = curve.to_dict()
        assert d["reference_date"] == "2024-01-01"
        assert d["expiries"] == [0.5, 1.0]
        assert len(d["total_variances"]) == 2
        assert len(d["atm_vols"]) == 2
        assert d["atm_vols"][0] == pytest.approx(0.20, rel=1e-6)


class TestForwardVarianceCurveFromAtmVolsValidation:
    """Tests for from_atm_vols validation."""

    def test_from_atm_vols_negative_volatility(self):
        """Test error when negative volatility provided."""
        with pytest.raises(ValueError, match="non-negative"):
            ForwardVarianceCurve.from_atm_vols(
                reference_date=date(2024, 1, 1),
                expiries=[0.5, 1.0],
                atm_vols=[0.20, -0.10],
            )

    def test_from_atm_vols_non_finite_volatility(self):
        """Test error when non-finite volatility provided."""
        with pytest.raises(ValueError, match="Non-finite"):
            ForwardVarianceCurve.from_atm_vols(
                reference_date=date(2024, 1, 1),
                expiries=[0.5, 1.0],
                atm_vols=[0.20, np.nan],
            )

    def test_from_atm_vols_infinite_volatility(self):
        """Test error when infinite volatility provided."""
        with pytest.raises(ValueError, match="Non-finite"):
            ForwardVarianceCurve.from_atm_vols(
                reference_date=date(2024, 1, 1),
                expiries=[0.5, 1.0],
                atm_vols=[0.20, np.inf],
            )


class TestForwardVarianceCurveFromVarianceSwaps:
    """Tests for from_variance_swaps class method."""

    def test_from_variance_swaps(self):
        """Test creation from variance swap strikes."""
        variance_strikes = [0.04, 0.04]  # 20% vol squared
        curve = ForwardVarianceCurve.from_variance_swaps(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            variance_strikes=variance_strikes,
        )
        # Total variance at T=1.0 should be 0.04 * 1.0 = 0.04
        assert curve.total_variance(1.0) == pytest.approx(0.04, rel=1e-10)
        # ATM vol should be sqrt(0.04) = 0.20
        assert curve.atm_vol(1.0) == pytest.approx(0.20, rel=1e-6)

    def test_from_variance_swaps_with_day_count(self):
        """Test from_variance_swaps with explicit day count convention."""
        curve = ForwardVarianceCurve.from_variance_swaps(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            variance_strikes=[0.04, 0.04],
            day_count=DayCountConvention.ACT_360,
        )
        assert curve.day_count == DayCountConvention.ACT_360


class TestBootstrapForwardVariance:
    """Tests for bootstrap_forward_variance function."""

    def test_bootstrap_forward_variance_basic(self):
        """Test basic forward variance bootstrapping."""
        expiries = [0.5, 1.0, 2.0]
        total_variances = [0.02, 0.04, 0.08]  # Flat 0.04 variance
        fwd_vars = bootstrap_forward_variance(expiries, total_variances)

        assert len(fwd_vars) == 3
        # First period: 0.02 / 0.5 = 0.04
        assert fwd_vars[0] == pytest.approx(0.04, rel=1e-10)
        # Second period: (0.04 - 0.02) / (1.0 - 0.5) = 0.04
        assert fwd_vars[1] == pytest.approx(0.04, rel=1e-10)
        # Third period: (0.08 - 0.04) / (2.0 - 1.0) = 0.04
        assert fwd_vars[2] == pytest.approx(0.04, rel=1e-10)

    def test_bootstrap_forward_variance_length_mismatch(self):
        """Test error when expiries and variances have different lengths."""
        with pytest.raises(ValueError, match="same length"):
            bootstrap_forward_variance([0.5, 1.0], [0.02])

    def test_bootstrap_forward_variance_non_increasing_expiries(self):
        """Test error when expiries are non-increasing."""
        with pytest.raises(ValueError, match="Non-increasing expiries"):
            bootstrap_forward_variance([0.5, 0.5, 1.0], [0.02, 0.04, 0.06])

    def test_bootstrap_forward_variance_negative_forward_variance(self):
        """Test that negative forward variance is clamped to zero."""
        # This represents calendar arbitrage
        expiries = [0.5, 1.0]
        total_variances = [0.04, 0.03]  # Decreasing total variance
        fwd_vars = bootstrap_forward_variance(expiries, total_variances)

        # Second period forward variance should be clamped to 0
        assert fwd_vars[1] == 0.0


class TestComputeVixEdgeCases:
    """Tests for compute_vix_from_variance_curve edge cases."""

    def test_compute_vix_zero_time(self):
        """Test error when t <= 0 for VIX computation."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        with pytest.raises(ValueError, match="requires t > 0"):
            compute_vix_from_variance_curve(curve, t=0)

    def test_compute_vix_negative_time(self):
        """Test error when t < 0 for VIX computation."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        with pytest.raises(ValueError, match="requires t > 0"):
            compute_vix_from_variance_curve(curve, t=-0.1)

    def test_compute_vix_custom_time_horizon(self):
        """Test VIX computation with custom time horizon."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.25,
        )
        # 60-day VIX
        vix = compute_vix_from_variance_curve(curve, t=60 / 365)
        assert vix == pytest.approx(25.0, rel=1e-2)


class TestForwardVarianceCurveTotalVariance:
    """Tests for total_variance method edge cases."""

    def test_total_variance_before_first_expiry(self):
        """Test total variance extrapolation before first expiry."""
        curve = ForwardVarianceCurve(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            total_variances=[0.02, 0.04],
        )
        # At t=0.25 (before first expiry), should use first instantaneous variance
        total_var = curve.total_variance(0.25)
        first_inst_var = 0.02 / 0.5  # = 0.04
        expected = first_inst_var * 0.25  # = 0.01
        assert total_var == pytest.approx(expected, rel=1e-10)

    def test_total_variance_at_zero(self):
        """Test total variance at t=0 returns 0."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        assert curve.total_variance(0) == 0.0

    def test_total_variance_negative_time(self):
        """Test total variance at negative t returns 0."""
        curve = ForwardVarianceCurve.flat(
            reference_date=date(2024, 1, 1),
            volatility=0.20,
        )
        assert curve.total_variance(-0.5) == 0.0


class TestForwardVarianceCurveInstantaneousVol:
    """Tests for instantaneous_vol method."""

    def test_instantaneous_vol_is_sqrt_of_variance(self):
        """Test that instantaneous_vol is sqrt of instantaneous_variance."""
        curve = ForwardVarianceCurve.from_atm_vols(
            reference_date=date(2024, 1, 1),
            expiries=[0.5, 1.0],
            atm_vols=[0.20, 0.25],
        )
        vol = curve.instantaneous_vol(1.0)
        var = curve.instantaneous_variance(1.0)
        assert vol == pytest.approx(np.sqrt(var), rel=1e-10)
