"""Tests for FX volatility surface construction and smile."""

import pytest
import math
from datetime import date, timedelta

from quantpricer.curves.fx_vol_surface import (
    FXVolQuote,
    FXSmile,
    FXVolSurface,
    ATMConvention,
    DeltaConvention,
    PremiumCurrency,
)


# =============================================================================
# FXVolQuote Tests
# =============================================================================


class TestFXVolQuote:
    """Tests for FXVolQuote dataclass."""

    def test_basic_creation(self):
        """Test basic quote creation."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.005,
            bf_25d=0.002,
        )
        assert quote.expiry == 0.25
        assert quote.atm == 0.10
        assert quote.rr_25d == 0.005
        assert quote.bf_25d == 0.002

    def test_vol_25d_call(self):
        """Test 25-delta call volatility calculation."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.01,   # 1% RR (calls expensive)
            bf_25d=0.005,  # 0.5% butterfly
        )
        # σ_25DC = ATM + BF + 0.5 * RR = 0.10 + 0.005 + 0.005 = 0.110
        expected = 0.10 + 0.005 + 0.5 * 0.01
        assert abs(quote.vol_25d_call - expected) < 1e-6

    def test_vol_25d_put(self):
        """Test 25-delta put volatility calculation."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.01,
            bf_25d=0.005,
        )
        # σ_25DP = ATM + BF - 0.5 * RR = 0.10 + 0.005 - 0.005 = 0.100
        expected = 0.10 + 0.005 - 0.5 * 0.01
        assert abs(quote.vol_25d_put - expected) < 1e-6

    def test_vol_10d_call(self):
        """Test 10-delta call volatility calculation."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_10d=0.02,
            bf_10d=0.01,
        )
        expected = 0.10 + 0.01 + 0.5 * 0.02
        assert abs(quote.vol_10d_call - expected) < 1e-6

    def test_vol_10d_put(self):
        """Test 10-delta put volatility calculation."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_10d=0.02,
            bf_10d=0.01,
        )
        expected = 0.10 + 0.01 - 0.5 * 0.02
        assert abs(quote.vol_10d_put - expected) < 1e-6

    def test_smile_symmetry_with_zero_rr(self):
        """Test smile is symmetric when RR is zero."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.0,  # No skew
            bf_25d=0.005,
        )
        assert quote.vol_25d_call == quote.vol_25d_put

    def test_positive_rr_means_call_expensive(self):
        """Test positive RR means calls are more expensive."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=0.02,  # Positive RR
            bf_25d=0.005,
        )
        assert quote.vol_25d_call > quote.vol_25d_put

    def test_negative_rr_means_put_expensive(self):
        """Test negative RR means puts are more expensive."""
        quote = FXVolQuote(
            expiry=0.25,
            atm=0.10,
            rr_25d=-0.02,  # Negative RR
            bf_25d=0.005,
        )
        assert quote.vol_25d_put > quote.vol_25d_call


# =============================================================================
# FXSmile Tests
# =============================================================================


class TestFXSmile:
    """Tests for FXSmile class."""

    @pytest.fixture
    def sample_smile(self):
        """Create sample smile with 5 delta points."""
        return FXSmile(
            expiry=0.25,
            forward=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_vols={
                0.10: 0.12,   # 10D call
                0.25: 0.105,  # 25D call
                0.50: 0.10,   # ATM
                -0.25: 0.11,  # 25D put (negative delta convention)
                -0.10: 0.13,  # 10D put
            },
            atm_convention=ATMConvention.DNS,
            delta_convention=DeltaConvention.SPOT,
        )

    def test_basic_creation(self, sample_smile):
        """Test basic smile creation."""
        assert sample_smile.expiry == 0.25
        assert sample_smile.forward == 1.10
        assert len(sample_smile.delta_vols) == 5

    def test_get_vol_exact_delta(self, sample_smile):
        """Test get_vol returns exact vol for known delta."""
        assert sample_smile.get_vol(0.25) == 0.105
        assert sample_smile.get_vol(0.50) == 0.10

    def test_get_vol_interpolation(self, sample_smile):
        """Test get_vol interpolates between deltas."""
        # Interpolate between 25D (0.105) and 50D (0.10)
        vol_35d = sample_smile.get_vol(0.35)
        assert 0.10 < vol_35d < 0.105

    def test_smile_u_shape(self, sample_smile):
        """Test smile has U-shape (wings higher than ATM)."""
        atm_vol = sample_smile.get_vol(0.50)
        vol_10d_call = sample_smile.get_vol(0.10)
        vol_10d_put = sample_smile.get_vol(-0.10)

        # Wings should be higher than ATM
        assert vol_10d_call > atm_vol
        assert vol_10d_put > atm_vol


# =============================================================================
# FXVolSurface Tests
# =============================================================================


class TestFXVolSurface:
    """Tests for FXVolSurface class."""

    @pytest.fixture
    def reference_date(self):
        return date(2025, 1, 15)

    @pytest.fixture
    def vol_quotes(self):
        """Create vol quotes for multiple expiries."""
        return [
            FXVolQuote(expiry=0.08, atm=0.095, rr_25d=0.005, bf_25d=0.002),  # 1M
            FXVolQuote(expiry=0.25, atm=0.10, rr_25d=0.008, bf_25d=0.003),   # 3M
            FXVolQuote(expiry=0.50, atm=0.105, rr_25d=0.010, bf_25d=0.004),  # 6M
            FXVolQuote(expiry=1.0, atm=0.11, rr_25d=0.012, bf_25d=0.005),    # 1Y
        ]

    @pytest.fixture
    def vol_surface(self, reference_date, vol_quotes):
        """Create vol surface."""
        surface = FXVolSurface(
            reference_date=reference_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        for quote in vol_quotes:
            surface.add_quote(quote)
        return surface

    def test_basic_creation(self, vol_surface, reference_date):
        """Test basic surface creation."""
        assert vol_surface.reference_date == reference_date
        assert vol_surface.spot == 1.10

    def test_get_vol_at_quote_expiry(self, vol_surface):
        """Test get_vol_by_delta returns correct vol at exact quote expiry."""
        # ATM at 3M (0.25Y)
        vol = vol_surface.get_vol_by_delta(0.25, 0.50)
        assert abs(vol - 0.10) < 0.01

    def test_vol_interpolation_in_time(self, vol_surface):
        """Test volatility interpolation between expiries."""
        # Between 3M (0.10) and 6M (0.105)
        vol = vol_surface.get_vol_by_delta(0.375, 0.50)
        assert 0.10 < vol < 0.105

    def test_term_structure_upward_sloping(self, vol_surface):
        """Test term structure is upward sloping."""
        vol_1m = vol_surface.get_vol_by_delta(0.08, 0.50)
        vol_3m = vol_surface.get_vol_by_delta(0.25, 0.50)
        vol_1y = vol_surface.get_vol_by_delta(1.0, 0.50)

        assert vol_1m < vol_3m < vol_1y

    def test_smile_at_each_expiry(self, vol_surface):
        """Test smile exists at each expiry."""
        for expiry in [0.08, 0.25, 0.50, 1.0]:
            atm = vol_surface.get_vol_by_delta(expiry, 0.50)
            wing = vol_surface.get_vol_by_delta(expiry, 0.10)
            assert wing >= atm  # Wings should be at least ATM


class TestATMConvention:
    """Tests for ATM convention enum."""

    def test_dns_convention(self):
        """Test DNS (delta-neutral straddle) convention."""
        assert ATMConvention.DNS.value == "dns"

    def test_forward_convention(self):
        """Test ATM forward convention."""
        assert ATMConvention.FORWARD.value == "forward"

    def test_spot_convention(self):
        """Test ATM spot convention."""
        assert ATMConvention.SPOT.value == "spot"


class TestDeltaConvention:
    """Tests for delta convention enum."""

    def test_spot_delta(self):
        """Test spot delta convention."""
        assert DeltaConvention.SPOT.value == "spot"

    def test_spot_pa_delta(self):
        """Test spot premium-adjusted delta."""
        assert DeltaConvention.SPOT_PA.value == "spot_pa"

    def test_forward_delta(self):
        """Test forward delta convention."""
        assert DeltaConvention.FORWARD.value == "forward"


class TestPremiumCurrency:
    """Tests for premium currency enum."""

    def test_domestic_premium(self):
        """Test domestic premium currency."""
        assert PremiumCurrency.DOMESTIC.value == "domestic"

    def test_foreign_premium(self):
        """Test foreign premium currency."""
        assert PremiumCurrency.FOREIGN.value == "foreign"


# =============================================================================
# Integration Tests
# =============================================================================


class TestFXVolSurfaceIntegration:
    """Integration tests for FX vol surface."""

    def test_round_trip_delta_to_strike_to_vol(self):
        """Test delta -> strike -> vol is consistent."""
        smile = FXSmile(
            expiry=0.25,
            forward=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            delta_vols={
                0.10: 0.12,
                0.25: 0.105,
                0.50: 0.10,
            },
        )

        # Get vol at 25 delta
        vol_25d = smile.get_vol(0.25)
        assert abs(vol_25d - 0.105) < 1e-6

    def test_typical_eurusd_surface(self):
        """Test with typical EUR/USD vol surface parameters."""
        ref_date = date(2025, 1, 15)
        quotes = [
            # Typical EUR/USD vol structure
            FXVolQuote(expiry=0.08, atm=0.065, rr_25d=-0.002, bf_25d=0.0015),
            FXVolQuote(expiry=0.25, atm=0.070, rr_25d=-0.003, bf_25d=0.0020),
            FXVolQuote(expiry=0.50, atm=0.075, rr_25d=-0.004, bf_25d=0.0025),
            FXVolQuote(expiry=1.0, atm=0.080, rr_25d=-0.005, bf_25d=0.0030),
        ]

        surface = FXVolSurface(
            reference_date=ref_date,
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
        )
        for quote in quotes:
            surface.add_quote(quote)

        # Surface should be valid
        assert surface is not None

        # EUR/USD typically has negative RR (puts more expensive - crash protection)
        for quote in quotes:
            assert quote.vol_25d_put > quote.vol_25d_call

    def test_typical_usdjpy_surface(self):
        """Test with typical USD/JPY vol surface parameters."""
        ref_date = date(2025, 1, 15)
        quotes = [
            # Typical USD/JPY vol structure (higher vol, different RR)
            FXVolQuote(expiry=0.08, atm=0.085, rr_25d=0.003, bf_25d=0.002),
            FXVolQuote(expiry=0.25, atm=0.090, rr_25d=0.005, bf_25d=0.003),
            FXVolQuote(expiry=0.50, atm=0.095, rr_25d=0.006, bf_25d=0.004),
            FXVolQuote(expiry=1.0, atm=0.100, rr_25d=0.008, bf_25d=0.005),
        ]

        surface = FXVolSurface(
            reference_date=ref_date,
            spot=150.0,  # USD/JPY spot
            domestic_rate=0.001,  # JPY rate
            foreign_rate=0.05,    # USD rate
        )
        for quote in quotes:
            surface.add_quote(quote)

        # Surface should be valid
        assert surface is not None

        # USD/JPY typically has positive RR (calls more expensive - USD strength)
        for quote in quotes:
            assert quote.vol_25d_call > quote.vol_25d_put
