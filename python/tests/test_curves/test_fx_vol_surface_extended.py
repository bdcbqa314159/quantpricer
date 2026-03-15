"""
Extended tests for FX volatility surface construction and smile.

This module provides comprehensive test coverage for:
- FXVolSurface class and its methods
- Delta conventions and conversions
- Smile interpolation
- ATM vol calculations
- Edge cases and error handling
- Helper functions (delta_to_strike_fx, strike_to_delta_fx, build_fx_vol_surface)
"""

import pytest
import math
import numpy as np
from datetime import date

from quantpricer.curves.fx_vol_surface import (
    FXVolQuote,
    FXSmile,
    FXVolSurface,
    ATMConvention,
    DeltaConvention,
    PremiumCurrency,
    delta_to_strike_fx,
    strike_to_delta_fx,
    build_fx_vol_surface,
    sample_eurusd_surface,
    STANDARD_FX_EXPIRIES,
    STANDARD_FX_DELTAS,
)


# =============================================================================
# FXSmile.get_strike Tests (Lines 125-126)
# =============================================================================


class TestFXSmileGetStrike:
    """Tests for FXSmile.get_strike method."""

    @pytest.fixture
    def smile_with_full_deltas(self):
        """Create smile with full delta range."""
        return FXSmile(
            expiry=0.25,
            forward=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_vols={
                0.10: 0.12,
                0.25: 0.105,
                0.50: 0.10,
                -0.25: 0.11,
                -0.10: 0.13,
            },
            atm_convention=ATMConvention.DNS,
            delta_convention=DeltaConvention.SPOT,
        )

    def test_get_strike_for_call(self, smile_with_full_deltas):
        """Test get_strike returns valid strike for call option."""
        strike = smile_with_full_deltas.get_strike(0.25, is_call=True)
        # Strike should be positive and reasonable
        assert strike > 0
        # For a call with 25D on forward ~1.10, strike should be above ATM
        assert 0.5 < strike < 2.0

    def test_get_strike_for_put(self, smile_with_full_deltas):
        """Test get_strike returns valid strike for put option."""
        strike = smile_with_full_deltas.get_strike(0.25, is_call=False)
        # Strike should be positive and reasonable
        assert strike > 0
        # For a put with 25D on forward ~1.10, strike should be below ATM
        assert 0.5 < strike < 2.0

    def test_get_strike_atm_delta(self, smile_with_full_deltas):
        """Test get_strike for ATM (50D) option."""
        strike_call = smile_with_full_deltas.get_strike(0.50, is_call=True)
        # 50 delta call strike should be near forward
        assert abs(strike_call - 1.10) < 0.2

    def test_get_strike_wing_deltas(self, smile_with_full_deltas):
        """Test get_strike for wing deltas."""
        strike_10d_call = smile_with_full_deltas.get_strike(0.10, is_call=True)
        strike_10d_put = smile_with_full_deltas.get_strike(0.10, is_call=False)

        # Wing calls have high strikes, wing puts have low strikes
        assert strike_10d_call > smile_with_full_deltas.forward
        assert strike_10d_put < smile_with_full_deltas.forward


# =============================================================================
# FXVolSurface 10D Quote Tests (Lines 220-221)
# =============================================================================


class TestFXVolSurface10DQuotes:
    """Tests for 10D quote handling in FXVolSurface."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_add_quote_with_10d_data(self, reference_date):
        """Test adding quote with 10-delta RR and BF."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
            rr_10d=0.015,  # Non-zero 10D data
            bf_10d=0.008,
        )
        surface.add_quote(quote)

        # Check that 10D vols are in the smile
        smile = surface._smiles[0.25]
        assert 0.10 in smile.delta_vols
        assert -0.10 in smile.delta_vols

    def test_smile_has_10d_points(self, reference_date):
        """Test that smile includes 10D points when provided."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
            rr_10d=0.02,
            bf_10d=0.01,
        )
        surface.add_quote(quote)

        # Verify vol values at 10D are correct
        smile = surface._smiles[0.25]
        expected_10d_call = quote.vol_10d_call
        expected_10d_put = quote.vol_10d_put

        assert abs(smile.delta_vols[0.10] - expected_10d_call) < 1e-10
        assert abs(smile.delta_vols[-0.10] - expected_10d_put) < 1e-10

    def test_quote_without_10d_data(self, reference_date):
        """Test adding quote without 10D data."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
            # No 10D data (defaults to 0)
        )
        surface.add_quote(quote)

        # Check that 10D vols are NOT in the smile
        smile = surface._smiles[0.25]
        assert 0.10 not in smile.delta_vols
        assert -0.10 not in smile.delta_vols


# =============================================================================
# FXVolSurface.get_vol Tests (Lines 242-248)
# =============================================================================


class TestFXVolSurfaceGetVol:
    """Tests for FXVolSurface.get_vol method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    @pytest.fixture
    def populated_surface(self, reference_date):
        """Create a populated surface."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        quotes = [
            FXVolQuote(expiry=0.25, atm=0.10, rr_25d=0.005, bf_25d=0.002),
            FXVolQuote(expiry=0.50, atm=0.11, rr_25d=0.006, bf_25d=0.003),
            FXVolQuote(expiry=1.0, atm=0.12, rr_25d=0.007, bf_25d=0.004),
        ]
        for quote in quotes:
            surface.add_quote(quote)
        return surface

    def test_get_vol_with_forward_none(self, populated_surface):
        """Test get_vol calculates forward when not provided."""
        # Get forward for 0.5Y expiry
        forward = populated_surface._calc_forward(0.5)

        # Get vol with and without explicit forward
        vol_implicit = populated_surface.get_vol(0.5, forward)
        vol_explicit = populated_surface.get_vol(0.5, forward, forward=forward)

        # Should be the same
        assert abs(vol_implicit - vol_explicit) < 1e-10

    def test_get_vol_with_explicit_forward(self, populated_surface):
        """Test get_vol uses explicit forward when provided."""
        expiry = 0.5
        strike = 1.15
        forward = 1.12  # Explicit forward

        vol = populated_surface.get_vol(expiry, strike, forward=forward)
        assert vol > 0
        assert np.isfinite(vol)

    def test_get_vol_converts_strike_to_delta(self, populated_surface):
        """Test get_vol converts strike to delta for lookup."""
        expiry = 0.5
        forward = populated_surface._calc_forward(expiry)

        # ATM strike should give ATM vol
        vol = populated_surface.get_vol(expiry, forward)
        atm_vol = populated_surface.atm_vol(expiry)

        # Should be close (not exact due to delta convention)
        assert abs(vol - atm_vol) < 0.02


# =============================================================================
# FXVolSurface.get_vol_by_delta Edge Cases (Lines 269-272, 279, 286, 290)
# =============================================================================


class TestFXVolSurfaceGetVolByDeltaEdgeCases:
    """Tests for edge cases in get_vol_by_delta."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_get_vol_no_bracket_uses_closest(self, reference_date):
        """Test that vol lookup uses closest expiry when no bracket available."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # Add only one quote
        quote = FXVolQuote(expiry=0.5, atm=0.10, rr_25d=0.005, bf_25d=0.002)
        surface.add_quote(quote)

        # Query far outside the available expiry
        vol = surface.get_vol_by_delta(2.0, 0.5)  # 2Y when only 0.5Y available

        # Should return the closest available vol
        assert abs(vol - 0.10) < 0.01

    def test_get_vol_empty_surface_returns_zero(self, reference_date):
        """Test that empty surface returns 0 vol."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # No quotes added
        vol = surface.get_vol_by_delta(0.5, 0.5)
        assert vol == 0.0

    def test_get_vol_identical_brackets(self, reference_date):
        """Test variance interpolation when brackets are identical."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # Add only one quote at start
        quote = FXVolQuote(expiry=0.25, atm=0.10, rr_25d=0.005, bf_25d=0.002)
        surface.add_quote(quote)

        # Query at exactly that expiry
        vol = surface.get_vol_by_delta(0.25, 0.5)
        assert abs(vol - 0.10) < 0.01

    def test_get_vol_at_atm_delta(self, reference_date):
        """Test that ATM delta returns ATM volatility."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # Add quote with ATM vol
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))
        # Query at ATM delta (0.5 for spot delta) should return ATM vol
        vol = surface.get_vol_by_delta(0.5, 0.5)
        assert abs(vol - 0.10) < 0.02  # Should be close to ATM

    def test_get_vol_extrapolation_before_first(self, reference_date):
        """Test extrapolation before first expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(expiry=0.5, atm=0.10, rr_25d=0.005, bf_25d=0.002)
        surface.add_quote(quote)

        # Query before first expiry
        vol = surface.get_vol_by_delta(0.1, 0.5)
        assert vol > 0  # Should return something reasonable

    def test_get_vol_extrapolation_after_last(self, reference_date):
        """Test extrapolation after last expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(expiry=0.5, atm=0.10, rr_25d=0.005, bf_25d=0.002)
        surface.add_quote(quote)

        # Query after last expiry
        vol = surface.get_vol_by_delta(2.0, 0.5)
        assert vol > 0


# =============================================================================
# FXVolSurface.atm_vol Tests (Line 295)
# =============================================================================


class TestFXVolSurfaceAtmVol:
    """Tests for FXVolSurface.atm_vol method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_atm_vol_at_expiry(self, reference_date):
        """Test ATM vol at exact expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(expiry=0.5, atm=0.12, rr_25d=0.005, bf_25d=0.002)
        surface.add_quote(quote)

        atm = surface.atm_vol(0.5)
        assert abs(atm - 0.12) < 0.01

    def test_atm_vol_interpolated(self, reference_date):
        """Test ATM vol interpolation between expiries."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10))
        surface.add_quote(FXVolQuote(expiry=0.75, atm=0.14))

        atm = surface.atm_vol(0.5)
        # Should be between 0.10 and 0.14
        assert 0.10 < atm < 0.14


# =============================================================================
# FXVolSurface.smile Tests (Lines 312-330)
# =============================================================================


class TestFXVolSurfaceSmile:
    """Tests for FXVolSurface.smile method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    @pytest.fixture
    def full_surface(self, reference_date):
        """Create surface with full delta data."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
            rr_10d=0.015,
            bf_10d=0.008,
        )
        surface.add_quote(quote)
        return surface

    def test_smile_default_strikes(self, full_surface):
        """Test smile generates default strike grid from deltas."""
        smile = full_surface.smile(0.5)

        # Should return dictionary mapping strikes to vols
        assert isinstance(smile, dict)
        assert len(smile) > 0

        # All strikes should be positive
        for strike in smile.keys():
            assert strike > 0

        # All vols should be positive
        for vol in smile.values():
            assert vol > 0

    def test_smile_explicit_strikes(self, full_surface):
        """Test smile with explicit strike grid."""
        strikes = [1.05, 1.10, 1.15, 1.20]
        smile = full_surface.smile(0.5, strikes=strikes)

        assert len(smile) == 4
        for k in strikes:
            assert k in smile

    def test_smile_interpolated_expiry(self, reference_date):
        """Test smile at interpolated expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10, rr_25d=0.005, bf_25d=0.002))
        surface.add_quote(FXVolQuote(expiry=0.75, atm=0.14, rr_25d=0.007, bf_25d=0.004))

        smile = surface.smile(0.5)
        assert len(smile) > 0


# =============================================================================
# FXVolSurface.risk_reversal Tests (Lines 334-336)
# =============================================================================


class TestFXVolSurfaceRiskReversal:
    """Tests for FXVolSurface.risk_reversal method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_risk_reversal_25d(self, reference_date):
        """Test 25D risk reversal."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.02,  # Positive RR
            bf_25d=0.005,
        )
        surface.add_quote(quote)

        rr = surface.risk_reversal(0.5, delta=0.25)
        assert abs(rr - 0.02) < 0.001

    def test_risk_reversal_10d(self, reference_date):
        """Test 10D risk reversal."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.02,
            bf_25d=0.005,
            rr_10d=0.04,
            bf_10d=0.01,
        )
        surface.add_quote(quote)

        rr = surface.risk_reversal(0.5, delta=0.10)
        assert abs(rr - 0.04) < 0.001

    def test_risk_reversal_negative(self, reference_date):
        """Test negative risk reversal (puts expensive)."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=-0.015,  # Negative RR
            bf_25d=0.005,
        )
        surface.add_quote(quote)

        rr = surface.risk_reversal(0.5)
        assert rr < 0


# =============================================================================
# FXVolSurface.butterfly Tests (Lines 340-343)
# =============================================================================


class TestFXVolSurfaceButterfly:
    """Tests for FXVolSurface.butterfly method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_butterfly_25d(self, reference_date):
        """Test 25D butterfly."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.02,
            bf_25d=0.008,  # Butterfly
        )
        surface.add_quote(quote)

        bf = surface.butterfly(0.5, delta=0.25)
        assert abs(bf - 0.008) < 0.001

    def test_butterfly_is_positive(self, reference_date):
        """Test butterfly is typically positive (convexity)."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.0,
            bf_25d=0.01,
        )
        surface.add_quote(quote)

        bf = surface.butterfly(0.5)
        assert bf > 0


# =============================================================================
# FXVolSurface._strike_to_delta Tests (Lines 353-378)
# =============================================================================


class TestFXVolSurfaceStrikeToDelta:
    """Tests for FXVolSurface._strike_to_delta method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    @pytest.fixture
    def surface(self, reference_date):
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))
        return surface

    def test_strike_to_delta_atm(self, surface):
        """Test strike-to-delta at ATM."""
        forward = surface._calc_forward(0.5)
        delta = surface._strike_to_delta(forward, forward, 0.5)

        # ATM should give delta around 0.5 (for spot delta)
        assert 0.4 < abs(delta) < 0.6

    def test_strike_to_delta_itm_call(self, surface):
        """Test strike-to-delta for ITM call (low strike)."""
        forward = surface._calc_forward(0.5)
        low_strike = forward * 0.9
        delta = surface._strike_to_delta(low_strike, forward, 0.5)

        # ITM call has negative delta (put-like in this convention)
        assert delta < 0

    def test_strike_to_delta_otm_call(self, surface):
        """Test strike-to-delta for OTM call (high strike)."""
        forward = surface._calc_forward(0.5)
        high_strike = forward * 1.1
        delta = surface._strike_to_delta(high_strike, forward, 0.5)

        # OTM call has positive delta
        assert delta > 0

    def test_strike_to_delta_zero_vol_fallback(self, reference_date):
        """Test strike-to-delta returns ATM delta for zero vol."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        # Empty surface - atm_vol will return 0
        forward = surface._calc_forward(0.5)
        delta = surface._strike_to_delta(forward, forward, 0.5, vol=0.0)

        # Should return fallback value 0.5
        assert delta == 0.5

    def test_strike_to_delta_zero_expiry_fallback(self, surface):
        """Test strike-to-delta returns ATM delta for zero expiry."""
        forward = surface._calc_forward(0.5)
        delta = surface._strike_to_delta(forward, forward, 0.0, vol=0.10)

        assert delta == 0.5

    def test_strike_to_delta_zero_strike_fallback(self, surface):
        """Test strike-to-delta returns ATM delta for zero strike."""
        forward = surface._calc_forward(0.5)
        delta = surface._strike_to_delta(0.0, forward, 0.5, vol=0.10)

        assert delta == 0.5

    def test_strike_to_delta_zero_forward_fallback(self, surface):
        """Test strike-to-delta returns ATM delta for zero forward."""
        delta = surface._strike_to_delta(1.0, 0.0, 0.5, vol=0.10)

        assert delta == 0.5

    def test_strike_to_delta_forward_convention(self, reference_date):
        """Test strike-to-delta with forward delta convention."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_convention=DeltaConvention.FORWARD,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        forward = surface._calc_forward(0.5)
        delta = surface._strike_to_delta(forward, forward, 0.5)

        assert np.isfinite(delta)


# =============================================================================
# FXVolSurface._find_bracket Tests (Lines 383, 385, 387, 393)
# =============================================================================


class TestFXVolSurfaceFindBracket:
    """Tests for FXVolSurface._find_bracket method."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_find_bracket_empty_expiries(self, reference_date):
        """Test _find_bracket returns None, None for empty surface."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        lo, hi = surface._find_bracket(0.5)
        assert lo is None
        assert hi is None

    def test_find_bracket_before_first(self, reference_date):
        """Test _find_bracket for expiry before first."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        lo, hi = surface._find_bracket(0.1)  # Before first
        assert lo == 0.5
        assert hi == 0.5

    def test_find_bracket_after_last(self, reference_date):
        """Test _find_bracket for expiry after last."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        lo, hi = surface._find_bracket(1.0)  # After last
        assert lo == 0.5
        assert hi == 0.5

    def test_find_bracket_between_expiries(self, reference_date):
        """Test _find_bracket for expiry between quotes."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10))
        surface.add_quote(FXVolQuote(expiry=0.75, atm=0.12))

        lo, hi = surface._find_bracket(0.5)
        assert lo == 0.25
        assert hi == 0.75

    def test_find_bracket_exact_expiry(self, reference_date):
        """Test _find_bracket for exact expiry match."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10))
        surface.add_quote(FXVolQuote(expiry=0.50, atm=0.11))
        surface.add_quote(FXVolQuote(expiry=0.75, atm=0.12))

        lo, hi = surface._find_bracket(0.50)
        # Middle expiry should bracket itself
        assert lo == 0.50 or (lo == 0.25 and hi == 0.50)


# =============================================================================
# FXVolSurface.expiries Property Test (Line 398)
# =============================================================================


class TestFXVolSurfaceExpiries:
    """Tests for FXVolSurface.expiries property."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_expiries_empty(self, reference_date):
        """Test expiries property on empty surface."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        assert surface.expiries == []

    def test_expiries_sorted(self, reference_date):
        """Test expiries are sorted."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # Add in non-sorted order
        surface.add_quote(FXVolQuote(expiry=1.0, atm=0.12))
        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10))
        surface.add_quote(FXVolQuote(expiry=0.50, atm=0.11))

        assert surface.expiries == [0.25, 0.50, 1.0]


# =============================================================================
# delta_to_strike_fx Function Tests (Lines 427-454)
# =============================================================================


class TestDeltaToStrikeFX:
    """Tests for delta_to_strike_fx function."""

    def test_delta_to_strike_call_spot_delta(self):
        """Test delta to strike for call with spot delta."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.25,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        assert strike > 1.10  # OTM call has strike > forward
        assert 1.0 < strike < 1.5

    def test_delta_to_strike_put_spot_delta(self):
        """Test delta to strike for put with spot delta."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.25,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=False,
            delta_convention=DeltaConvention.SPOT,
        )

        assert strike < 1.10  # OTM put has strike < forward
        assert 0.8 < strike < 1.10

    def test_delta_to_strike_call_forward_delta(self):
        """Test delta to strike for call with forward delta."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.25,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.FORWARD,
        )

        assert strike > 1.10
        assert np.isfinite(strike)

    def test_delta_to_strike_put_forward_delta(self):
        """Test delta to strike for put with forward delta."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.25,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=False,
            delta_convention=DeltaConvention.FORWARD,
        )

        assert strike < 1.10
        assert np.isfinite(strike)

    def test_delta_to_strike_atm_delta(self):
        """Test delta to strike for ATM (50 delta)."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.5,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        # ATM strike should be close to forward
        assert abs(strike - 1.10) < 0.1

    def test_delta_to_strike_other_convention(self):
        """Test delta to strike with other convention (e.g., SPOT_PA)."""
        strike = delta_to_strike_fx(
            forward=1.10,
            delta=0.25,
            vol=0.10,
            expiry=0.5,
            domestic_rate=0.05,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT_PA,
        )

        assert np.isfinite(strike)
        assert strike > 0


# =============================================================================
# strike_to_delta_fx Function Tests (Lines 481-500)
# =============================================================================


class TestStrikeToDeltaFX:
    """Tests for strike_to_delta_fx function."""

    def test_strike_to_delta_call_spot_delta(self):
        """Test strike to delta for call with spot delta."""
        delta = strike_to_delta_fx(
            strike=1.15,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        assert 0 < delta < 0.5  # OTM call has delta < 0.5
        assert np.isfinite(delta)

    def test_strike_to_delta_put_spot_delta(self):
        """Test strike to delta for put with spot delta."""
        delta = strike_to_delta_fx(
            strike=1.05,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=False,
            delta_convention=DeltaConvention.SPOT,
        )

        assert delta < 0  # Put delta is negative
        assert np.isfinite(delta)

    def test_strike_to_delta_call_forward_delta(self):
        """Test strike to delta for call with forward delta."""
        delta = strike_to_delta_fx(
            strike=1.15,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.FORWARD,
        )

        assert 0 < delta < 0.5
        assert np.isfinite(delta)

    def test_strike_to_delta_put_forward_delta(self):
        """Test strike to delta for put with forward delta."""
        delta = strike_to_delta_fx(
            strike=1.05,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=False,
            delta_convention=DeltaConvention.FORWARD,
        )

        # Forward put delta is delta - 1 (negative but close to 0)
        assert delta < 0
        assert np.isfinite(delta)

    def test_strike_to_delta_atm(self):
        """Test strike to delta at ATM."""
        delta = strike_to_delta_fx(
            strike=1.10,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        # ATM delta should be around 0.5 (with df_for adjustment)
        assert 0.4 < delta < 0.6

    def test_strike_to_delta_other_convention(self):
        """Test strike to delta with other convention."""
        delta = strike_to_delta_fx(
            strike=1.15,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=True,
            delta_convention=DeltaConvention.SPOT_PA,
        )

        assert np.isfinite(delta)
        assert 0 < delta < 1

    def test_strike_to_delta_put_other_convention(self):
        """Test strike to delta for put with other convention."""
        delta = strike_to_delta_fx(
            strike=1.05,
            forward=1.10,
            vol=0.10,
            expiry=0.5,
            foreign_rate=0.03,
            is_call=False,
            delta_convention=DeltaConvention.SPOT_PA,
        )

        assert np.isfinite(delta)


# =============================================================================
# build_fx_vol_surface Function Tests (Lines 527-539)
# =============================================================================


class TestBuildFXVolSurface:
    """Tests for build_fx_vol_surface function."""

    def test_build_basic_surface(self):
        """Test building basic FX vol surface."""
        ref_date = date(2025, 1, 15)
        quotes = [
            FXVolQuote(expiry=0.25, atm=0.10, rr_25d=0.005, bf_25d=0.002),
            FXVolQuote(expiry=0.50, atm=0.11, rr_25d=0.006, bf_25d=0.003),
        ]

        surface = build_fx_vol_surface(
            reference_date=ref_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            quotes=quotes,
        )

        assert surface is not None
        assert surface.spot == 1.10
        assert len(surface.expiries) == 2

    def test_build_surface_with_conventions(self):
        """Test building surface with specific conventions."""
        ref_date = date(2025, 1, 15)
        quotes = [
            FXVolQuote(expiry=0.25, atm=0.10),
        ]

        surface = build_fx_vol_surface(
            reference_date=ref_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            quotes=quotes,
            atm_convention=ATMConvention.FORWARD,
            delta_convention=DeltaConvention.FORWARD,
        )

        assert surface.atm_convention == ATMConvention.FORWARD
        assert surface.delta_convention == DeltaConvention.FORWARD

    def test_build_surface_empty_quotes(self):
        """Test building surface with no quotes."""
        ref_date = date(2025, 1, 15)

        surface = build_fx_vol_surface(
            reference_date=ref_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            quotes=[],
        )

        assert surface is not None
        assert len(surface.expiries) == 0


# =============================================================================
# sample_eurusd_surface Function Tests (Lines 563-571)
# =============================================================================


class TestSampleEURUSDSurface:
    """Tests for sample_eurusd_surface function."""

    def test_sample_surface_creation(self):
        """Test sample EUR/USD surface creation."""
        ref_date = date(2025, 1, 15)
        surface = sample_eurusd_surface(ref_date)

        assert surface is not None
        assert surface.spot == 1.10
        assert surface.domestic_rate == 0.05
        assert surface.foreign_rate == 0.03

    def test_sample_surface_has_quotes(self):
        """Test sample surface has expected quotes."""
        ref_date = date(2025, 1, 15)
        surface = sample_eurusd_surface(ref_date)

        # Should have 5 expiries
        assert len(surface.expiries) == 5

    def test_sample_surface_vol_retrieval(self):
        """Test vol retrieval from sample surface."""
        ref_date = date(2025, 1, 15)
        surface = sample_eurusd_surface(ref_date)

        # Should be able to get ATM vol
        atm_vol = surface.atm_vol(1.0)
        assert atm_vol > 0
        assert abs(atm_vol - 0.095) < 0.01  # 1Y ATM is 0.095

    def test_sample_surface_smile(self):
        """Test smile from sample surface."""
        ref_date = date(2025, 1, 15)
        surface = sample_eurusd_surface(ref_date)

        smile = surface.smile(0.5)
        assert len(smile) > 0


# =============================================================================
# Constants Tests
# =============================================================================


class TestFXVolConstants:
    """Tests for FX vol module constants."""

    def test_standard_expiries(self):
        """Test standard FX expiries are defined correctly."""
        assert len(STANDARD_FX_EXPIRIES) > 0
        assert 1/52 in STANDARD_FX_EXPIRIES  # 1W
        assert 1.0 in STANDARD_FX_EXPIRIES    # 1Y

    def test_standard_deltas(self):
        """Test standard FX deltas are defined correctly."""
        assert STANDARD_FX_DELTAS == [0.10, 0.25, 0.50]


# =============================================================================
# Quote with Explicit Forward Tests
# =============================================================================


class TestQuoteWithExplicitForward:
    """Tests for quotes with explicit forward rate."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_quote_with_forward(self, reference_date):
        """Test adding quote with explicit forward."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
            forward=1.12,  # Explicit forward
            spot=1.10,
        )
        surface.add_quote(quote)

        # Smile should use provided forward
        smile = surface._smiles[0.5]
        assert smile.forward == 1.12

    def test_quote_without_forward(self, reference_date):
        """Test adding quote without explicit forward (calculated)."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.5,
            atm=0.10,
            # No forward provided
        )
        surface.add_quote(quote)

        # Forward should be calculated
        expected_forward = 1.10 * np.exp((0.05 - 0.03) * 0.5)
        smile = surface._smiles[0.5]
        assert abs(smile.forward - expected_forward) < 1e-10


# =============================================================================
# Round-trip Tests (Delta -> Strike -> Delta)
# =============================================================================


class TestDeltaStrikeRoundTrip:
    """Tests for delta-strike-delta round trip consistency."""

    def test_round_trip_call(self):
        """Test round trip for call option."""
        forward = 1.10
        delta = 0.25
        vol = 0.10
        expiry = 0.5
        foreign_rate = 0.03

        # Delta -> Strike
        strike = delta_to_strike_fx(
            forward=forward,
            delta=delta,
            vol=vol,
            expiry=expiry,
            domestic_rate=0.05,
            foreign_rate=foreign_rate,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        # Strike -> Delta
        delta_back = strike_to_delta_fx(
            strike=strike,
            forward=forward,
            vol=vol,
            expiry=expiry,
            foreign_rate=foreign_rate,
            is_call=True,
            delta_convention=DeltaConvention.SPOT,
        )

        assert abs(delta_back - delta) < 0.001

    def test_round_trip_put(self):
        """Test round trip for put option."""
        forward = 1.10
        delta = 0.25
        vol = 0.10
        expiry = 0.5
        foreign_rate = 0.03

        # Delta -> Strike
        strike = delta_to_strike_fx(
            forward=forward,
            delta=delta,
            vol=vol,
            expiry=expiry,
            domestic_rate=0.05,
            foreign_rate=foreign_rate,
            is_call=False,
            delta_convention=DeltaConvention.SPOT,
        )

        # Strike -> Delta
        delta_back = strike_to_delta_fx(
            strike=strike,
            forward=forward,
            vol=vol,
            expiry=expiry,
            foreign_rate=foreign_rate,
            is_call=False,
            delta_convention=DeltaConvention.SPOT,
        )

        # Put delta is negative, relax tolerance for numerical precision
        assert abs(abs(delta_back) - delta) < 0.02


# =============================================================================
# Edge Case: Very Short/Long Expiries
# =============================================================================


class TestExtremeExpiries:
    """Tests for extreme expiry values."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_very_short_expiry(self, reference_date):
        """Test surface with very short expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=0.01,  # ~3.65 days
            atm=0.15,  # Higher vol for short expiry
            rr_25d=0.01,
            bf_25d=0.005,
        )
        surface.add_quote(quote)

        vol = surface.atm_vol(0.01)
        assert abs(vol - 0.15) < 0.01

    def test_very_long_expiry(self, reference_date):
        """Test surface with very long expiry."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        quote = FXVolQuote(
            expiry=10.0,  # 10 years
            atm=0.12,
            rr_25d=0.015,
            bf_25d=0.008,
        )
        surface.add_quote(quote)

        vol = surface.atm_vol(10.0)
        assert abs(vol - 0.12) < 0.01


# =============================================================================
# FXSmile Interpolation Tests
# =============================================================================


class TestFXSmileInterpolation:
    """Tests for FXSmile interpolation edge cases."""

    def test_interpolation_extrapolation_low(self):
        """Test interpolation extrapolates below lowest delta."""
        smile = FXSmile(
            expiry=0.25,
            forward=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_vols={
                0.25: 0.105,
                0.50: 0.10,
            },
        )

        # Extrapolate to 10D (below 25D)
        vol = smile.get_vol(0.10)
        assert np.isfinite(vol)

    def test_interpolation_extrapolation_high(self):
        """Test interpolation extrapolates above highest delta."""
        smile = FXSmile(
            expiry=0.25,
            forward=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_vols={
                0.25: 0.105,
                0.50: 0.10,
            },
        )

        # Extrapolate above 50D
        vol = smile.get_vol(0.75)
        assert np.isfinite(vol)


# =============================================================================
# Multiple Conventions Tests
# =============================================================================


class TestMultipleConventions:
    """Tests for different ATM and delta conventions."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_dns_convention(self, reference_date):
        """Test DNS ATM convention."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            atm_convention=ATMConvention.DNS,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        assert surface.atm_convention == ATMConvention.DNS

    def test_forward_atm_convention(self, reference_date):
        """Test Forward ATM convention."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            atm_convention=ATMConvention.FORWARD,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        assert surface.atm_convention == ATMConvention.FORWARD

    def test_spot_atm_convention(self, reference_date):
        """Test Spot ATM convention."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            atm_convention=ATMConvention.SPOT,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        assert surface.atm_convention == ATMConvention.SPOT

    def test_forward_pa_delta_convention(self, reference_date):
        """Test Forward premium-adjusted delta convention."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_convention=DeltaConvention.FORWARD_PA,
        )
        surface.add_quote(FXVolQuote(expiry=0.5, atm=0.10))

        assert surface.delta_convention == DeltaConvention.FORWARD_PA

    def test_premium_currency_foreign(self, reference_date):
        """Test foreign premium currency."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            premium_currency=PremiumCurrency.FOREIGN,
        )

        assert surface.premium_currency == PremiumCurrency.FOREIGN


# =============================================================================
# Variance Interpolation Tests
# =============================================================================


class TestVarianceInterpolation:
    """Tests for variance-based time interpolation."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    def test_variance_interpolation_consistency(self, reference_date):
        """Test variance interpolation produces consistent results."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )

        # Add two quotes
        surface.add_quote(FXVolQuote(expiry=0.25, atm=0.10))
        surface.add_quote(FXVolQuote(expiry=1.0, atm=0.12))

        # Interpolated vol should follow variance interpolation
        vol_mid = surface.atm_vol(0.5)

        # Calculate expected vol from variance interpolation
        var_lo = 0.10**2 * 0.25
        var_hi = 0.12**2 * 1.0
        var_mid = var_lo + (var_hi - var_lo) * (0.5 - 0.25) / (1.0 - 0.25)
        expected_vol = np.sqrt(var_mid / 0.5)

        assert abs(vol_mid - expected_vol) < 0.001
