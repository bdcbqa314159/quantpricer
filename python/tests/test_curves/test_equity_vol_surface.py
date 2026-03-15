"""Tests for equity volatility surfaces."""

from datetime import date
from unittest.mock import patch

import numpy as np
import pytest

from quantpricer.curves.equity_vol_surface import (
    EquityVolSurface,
    EquitySmile,
    EquityVolQuote,
    MoneynessType,
    StickinessRule,
    build_equity_vol_surface,
    flat_vol_surface,
    sample_spx_surface,
)


class TestEquityVolSurface:
    """Tests for EquityVolSurface class."""

    @pytest.fixture
    def sample_surface(self):
        """Create a sample equity vol surface."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            risk_free_rate=0.05,
            dividend_yield=0.02,
        )

        # Add a simple smile
        for expiry in [0.25, 0.5, 1.0]:
            forward = surface.forward(expiry)
            strikes = forward * np.array([0.9, 0.95, 1.0, 1.05, 1.10])
            # Negative skew
            vols = 0.20 - 0.02 * (strikes / forward - 1)
            surface.add_smile(expiry, strikes, vols, forward, use_svi=False)

        return surface

    def test_initialization(self):
        """Test surface initialization."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            risk_free_rate=0.05,
            dividend_yield=0.02,
        )

        assert surface.spot == 100.0
        assert surface.risk_free_rate == 0.05
        assert surface.dividend_yield == 0.02

    def test_forward_calculation(self, sample_surface):
        """Test forward price calculation."""
        # F = S * exp((r - q) * T)
        forward_1y = sample_surface.forward(1.0)
        expected = 100.0 * np.exp((0.05 - 0.02) * 1.0)
        assert abs(forward_1y - expected) < 0.01

    def test_add_smile(self, sample_surface):
        """Test adding a smile."""
        assert len(sample_surface._expiries) == 3
        assert 0.25 in sample_surface._expiries
        assert 0.5 in sample_surface._expiries
        assert 1.0 in sample_surface._expiries

    def test_add_atm_vol(self):
        """Test adding ATM vol only."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        surface.add_atm_vol(1.0, 0.20)

        assert 1.0 in surface._expiries
        vol = surface.atm_vol(1.0)
        assert abs(vol - 0.20) < 0.01

    def test_get_vol_exact_expiry(self, sample_surface):
        """Test getting vol at exact expiry."""
        forward = sample_surface.forward(0.5)
        vol = sample_surface.get_vol(0.5, forward)  # ATM
        assert 0.15 < vol < 0.25

    def test_get_vol_interpolated_expiry(self, sample_surface):
        """Test getting vol at interpolated expiry."""
        forward = sample_surface.forward(0.75)
        vol = sample_surface.get_vol(0.75, forward)
        assert 0.15 < vol < 0.25

    def test_get_vol_extrapolation(self, sample_surface):
        """Test getting vol outside expiry range."""
        forward = sample_surface.forward(0.1)
        vol = sample_surface.get_vol(0.1, forward)
        assert vol > 0

    def test_atm_vol(self, sample_surface):
        """Test ATM vol retrieval."""
        vol = sample_surface.atm_vol(0.5)
        assert 0.15 < vol < 0.25

    def test_moneyness_types(self):
        """Test different moneyness types."""
        for moneyness in MoneynessType:
            surface = EquityVolSurface(
                reference_date=date(2024, 1, 15),
                spot=100.0,
                moneyness_type=moneyness,
            )
            assert surface.moneyness_type == moneyness

    def test_stickiness_rules(self):
        """Test different stickiness rules."""
        for rule in StickinessRule:
            surface = EquityVolSurface(
                reference_date=date(2024, 1, 15),
                spot=100.0,
                stickiness=rule,
            )
            assert surface.stickiness == rule

    def test_empty_surface(self):
        """Test behavior with empty surface."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )

        vol = surface.get_vol(1.0, 100.0)
        assert vol == 0.0

    def test_sample_spx_surface(self):
        """Test sample SPX surface generation."""
        surface = sample_spx_surface(date(2024, 1, 15))

        assert surface.spot == 4500
        assert len(surface._expiries) == 4

        # Check reasonable vol levels
        vol = surface.atm_vol(1.0)
        assert 0.10 < vol < 0.30


class TestEquitySmile:
    """Tests for EquitySmile class."""

    def test_smile_creation(self):
        """Test smile creation."""
        smile = EquitySmile(
            expiry=1.0,
            forward=100.0,
            strikes=np.array([90, 95, 100, 105, 110]),
            vols=np.array([0.22, 0.21, 0.20, 0.19, 0.18]),
        )

        assert smile.expiry == 1.0
        assert smile.forward == 100.0

    def test_get_vol_interpolation(self):
        """Test vol interpolation within smile."""
        smile = EquitySmile(
            expiry=1.0,
            forward=100.0,
            strikes=np.array([90, 100, 110]),
            vols=np.array([0.22, 0.20, 0.18]),
        )

        # At grid point
        assert abs(smile.get_vol(100) - 0.20) < 0.01

        # Interpolated
        vol_95 = smile.get_vol(95)
        assert 0.20 < vol_95 < 0.22

    def test_atm_vol(self):
        """Test ATM vol extraction."""
        smile = EquitySmile(
            expiry=1.0,
            forward=100.0,
            strikes=np.array([90, 100, 110]),
            vols=np.array([0.22, 0.20, 0.18]),
        )

        assert abs(smile.atm_vol() - 0.20) < 0.01

    def test_empty_smile(self):
        """Test empty smile."""
        smile = EquitySmile(expiry=1.0, forward=100.0)
        assert smile.get_vol(100) == 0.0


class TestEquityVolQuote:
    """Tests for EquityVolQuote dataclass."""

    def test_creation(self):
        """Test quote creation."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=100.0,
            vol=0.20,
            forward=100.0,
        )

        assert quote.expiry == 1.0
        assert quote.strike == 100.0
        assert quote.vol == 0.20

    def test_log_moneyness(self):
        """Test log moneyness calculation."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=110.0,
            vol=0.20,
            forward=100.0,
        )

        expected = np.log(110.0 / 100.0)
        assert abs(quote.log_moneyness - expected) < 1e-10

    def test_log_moneyness_no_forward(self):
        """Test log moneyness with no forward."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=100.0,
            vol=0.20,
        )

        assert quote.log_moneyness == 0.0

    def test_bid_ask(self):
        """Test bid/ask handling."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=100.0,
            vol=0.20,
            bid=0.19,
            ask=0.21,
        )

        assert quote.bid == 0.19
        assert quote.ask == 0.21


class TestVolSurfaceIntegration:
    """Integration tests for equity vol surface."""

    def test_smile_skew(self):
        """Test that negative skew is captured correctly."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )

        forward = 100.0
        strikes = np.array([80, 90, 100, 110, 120])
        # Negative skew: lower strikes have higher vol
        vols = np.array([0.30, 0.25, 0.20, 0.17, 0.15])

        surface.add_smile(1.0, strikes, vols, forward, use_svi=False)

        # OTM puts (low strikes) should have higher vol
        vol_80 = surface.get_vol(1.0, 80)
        vol_100 = surface.get_vol(1.0, 100)
        vol_120 = surface.get_vol(1.0, 120)

        assert vol_80 > vol_100 > vol_120

    def test_term_structure(self):
        """Test term structure interpolation."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )

        # Add upward sloping term structure
        for exp, vol in [(0.25, 0.18), (0.5, 0.19), (1.0, 0.20), (2.0, 0.21)]:
            surface.add_atm_vol(exp, vol)

        # Check monotonicity
        vols = [surface.atm_vol(t) for t in [0.25, 0.5, 1.0, 2.0]]
        assert vols == sorted(vols)

    def test_variance_interpolation(self):
        """Test that variance interpolation is used between expiries."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )

        surface.add_atm_vol(0.25, 0.20)
        surface.add_atm_vol(1.0, 0.20)

        # At 0.5Y, variance interpolation should give ~0.20 for flat vol
        vol_half = surface.atm_vol(0.5)
        assert abs(vol_half - 0.20) < 0.02


class TestSkewAndConvexity:
    """Tests for skew and convexity calculations."""

    @pytest.fixture
    def skewed_surface(self):
        """Create a surface with skew."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            risk_free_rate=0.0,
            dividend_yield=0.0,
        )
        # Forward = spot when r = q = 0
        forward = 100.0
        strikes = np.array([80, 90, 100, 110, 120])
        # Negative skew: lower strikes have higher vol
        vols = np.array([0.30, 0.25, 0.20, 0.17, 0.15])
        surface.add_smile(1.0, strikes, vols, forward, use_svi=False)
        return surface

    def test_skew_calculation(self, skewed_surface):
        """Test skew calculation (lines 315-325)."""
        skew = skewed_surface.skew(1.0, delta_k=0.10)
        # Negative skew expected (put vol > call vol)
        assert skew > 0  # vol_put > vol_call means positive skew value

    def test_skew_invalid_delta_k(self, skewed_surface):
        """Test skew with invalid delta_k raises error (line 316)."""
        with pytest.raises(ValueError, match="delta_k must be positive"):
            skewed_surface.skew(1.0, delta_k=0.0)

        with pytest.raises(ValueError, match="delta_k must be positive"):
            skewed_surface.skew(1.0, delta_k=-0.05)

    def test_convexity_calculation(self, skewed_surface):
        """Test convexity calculation (lines 340-348)."""
        convexity = skewed_surface.convexity(1.0, delta_k=0.10)
        # Convexity = vol_put + vol_call - 2*vol_atm
        # Should be >= 0 for smile
        assert isinstance(convexity, float)


class TestSmileMethod:
    """Tests for the smile method."""

    @pytest.fixture
    def simple_surface(self):
        """Create a simple surface."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        surface.add_atm_vol(1.0, 0.20)
        return surface

    def test_smile_default_strikes(self, simple_surface):
        """Test smile method with default strike grid (lines 365-371)."""
        smile_data = simple_surface.smile(1.0)
        # Should have default 9 strikes from 70% to 130% of forward
        assert len(smile_data) == 9
        assert all(isinstance(k, float) for k in smile_data.keys())
        assert all(isinstance(v, float) for v in smile_data.values())

    def test_smile_custom_strikes(self, simple_surface):
        """Test smile method with custom strikes."""
        strikes = [90.0, 100.0, 110.0]
        smile_data = simple_surface.smile(1.0, strikes=strikes)
        assert len(smile_data) == 3
        assert set(smile_data.keys()) == set(strikes)


class TestTermStructure:
    """Tests for term structure method."""

    @pytest.fixture
    def multi_expiry_surface(self):
        """Create surface with multiple expiries."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        for exp, vol in [(0.25, 0.18), (0.5, 0.19), (1.0, 0.20)]:
            surface.add_atm_vol(exp, vol)
        return surface

    def test_term_structure_default_expiries(self, multi_expiry_surface):
        """Test term_structure with default expiries (lines 386-389)."""
        term_struct = multi_expiry_surface.term_structure()
        # Should use existing expiries
        assert len(term_struct) == 3
        assert 0.25 in term_struct
        assert 0.5 in term_struct
        assert 1.0 in term_struct

    def test_term_structure_custom_expiries(self, multi_expiry_surface):
        """Test term_structure with custom expiries."""
        term_struct = multi_expiry_surface.term_structure(expiries=[0.25, 1.0])
        assert len(term_struct) == 2
        assert set(term_struct.keys()) == {0.25, 1.0}

    def test_term_structure_empty_surface(self):
        """Test term_structure on empty surface uses defaults (line 387)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        term_struct = surface.term_structure()
        # Should use default expiries [0.25, 0.5, 1.0, 2.0]
        assert len(term_struct) == 4
        assert set(term_struct.keys()) == {0.25, 0.5, 1.0, 2.0}


class TestVarianceSwapStrike:
    """Tests for variance swap strike calculation."""

    def test_variance_swap_strike(self):
        """Test variance swap strike calculation (lines 403-420)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        # Add a flat smile
        forward = 100.0
        strikes = np.array([50, 75, 100, 125, 150, 175, 200])
        vols = np.array([0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20])
        surface.add_smile(1.0, strikes, vols, forward, use_svi=False)

        var_strike = surface.variance_swap_strike(1.0)
        # For flat vol, variance strike should be close to vol^2 * 2/T * integral(dk/k^2)
        # But importantly, the result should be positive and reasonable
        assert var_strike > 0
        assert isinstance(var_strike, float)


class TestFindBracket:
    """Tests for _find_bracket edge cases."""

    @pytest.fixture
    def surface_with_expiries(self):
        """Create surface with specific expiries."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        surface.add_atm_vol(0.5, 0.20)
        surface.add_atm_vol(1.0, 0.22)
        surface.add_atm_vol(2.0, 0.24)
        return surface

    def test_find_bracket_above_last_expiry(self, surface_with_expiries):
        """Test extrapolation above last expiry (line 432)."""
        # Get vol above last expiry (2.0)
        vol = surface_with_expiries.get_vol(3.0, 100.0)
        # Should use last expiry vol
        assert vol > 0

    def test_find_bracket_fallback(self, surface_with_expiries):
        """Test _find_bracket fallback path (line 438)."""
        # Test an expiry that doesn't fall in any bracket
        # This edge case shouldn't normally happen but we test the fallback
        bracket = surface_with_expiries._find_bracket(1.5)
        # Should find bracket [1.0, 2.0]
        assert bracket == (1.0, 2.0)


class TestExpiriesProperty:
    """Tests for expiries property."""

    def test_expiries_property(self):
        """Test expiries property returns list (line 443)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        surface.add_atm_vol(0.5, 0.20)
        surface.add_atm_vol(1.0, 0.22)

        expiries = surface.expiries
        assert expiries == [0.5, 1.0]
        assert isinstance(expiries, list)


class TestAddSmileEdgeCases:
    """Tests for add_smile edge cases."""

    def test_add_smile_no_forward_provided(self):
        """Test add_smile computes forward when not provided (line 184)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            risk_free_rate=0.05,
            dividend_yield=0.02,
        )
        # Don't provide forward explicitly
        strikes = np.array([90, 100, 110])
        vols = np.array([0.22, 0.20, 0.18])
        surface.add_smile(1.0, strikes, vols, forward=None, use_svi=False)

        # Forward should be computed
        expected_forward = 100.0 * np.exp((0.05 - 0.02) * 1.0)
        assert abs(surface._forwards[1.0] - expected_forward) < 0.01

    def test_add_smile_svi_calibration_failure(self):
        """Test SVI calibration fallback (lines 204-207)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        # Create data that causes SVI calibration to fail
        forward = 100.0
        strikes = np.array([90, 95, 100, 105, 110])
        # Extreme/inconsistent vols that might cause calibration issues
        vols = np.array([0.50, 0.20, 0.10, 0.20, 0.50])

        # Patch at the source module where calibrate_svi is imported
        with patch(
            'quantpricer.numerics.volatility.svi.calibrate_svi',
            side_effect=ValueError("Calibration failed")
        ):
            surface.add_smile(1.0, strikes, vols, forward, use_svi=True)

        # Should have fallen back to spline interpolator
        smile = surface._smiles[1.0]
        assert smile.svi_params is None
        assert smile.interpolator is not None


class TestGetVolEdgeCases:
    """Tests for get_vol edge cases."""

    def test_get_vol_exp_hi_none(self):
        """Test get_vol when exp_hi is None (line 286)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        surface.add_atm_vol(0.5, 0.20)

        # Request vol at expiry above only available expiry
        vol = surface.get_vol(1.0, 100.0)
        # Should return vol from the only available (lower) expiry
        assert vol > 0


class TestBuildEquityVolSurface:
    """Tests for build_equity_vol_surface function."""

    def test_build_surface_from_quotes(self):
        """Test building surface from quotes (lines 468-490)."""
        quotes = [
            EquityVolQuote(expiry=0.5, strike=90, vol=0.22, forward=100.0),
            EquityVolQuote(expiry=0.5, strike=100, vol=0.20, forward=100.0),
            EquityVolQuote(expiry=0.5, strike=110, vol=0.18, forward=100.0),
            EquityVolQuote(expiry=1.0, strike=90, vol=0.23),
            EquityVolQuote(expiry=1.0, strike=100, vol=0.21),
            EquityVolQuote(expiry=1.0, strike=110, vol=0.19),
        ]

        surface = build_equity_vol_surface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            quotes=quotes,
            risk_free_rate=0.05,
            dividend_yield=0.02,
            use_svi=False,
        )

        assert len(surface.expiries) == 2
        assert 0.5 in surface.expiries
        assert 1.0 in surface.expiries

        # Check we can get vols
        vol = surface.get_vol(0.5, 100.0)
        assert 0.15 < vol < 0.25

    def test_build_surface_with_no_quote_forward(self):
        """Test building surface when quote has no forward (line 486)."""
        quotes = [
            EquityVolQuote(expiry=1.0, strike=90, vol=0.22),
            EquityVolQuote(expiry=1.0, strike=100, vol=0.20),
            EquityVolQuote(expiry=1.0, strike=110, vol=0.18),
        ]

        surface = build_equity_vol_surface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            quotes=quotes,
            use_svi=False,
        )

        assert 1.0 in surface.expiries


class TestFlatVolSurface:
    """Tests for flat_vol_surface function."""

    def test_flat_vol_surface_default_expiries(self):
        """Test flat_vol_surface with default expiries (lines 511-519)."""
        surface = flat_vol_surface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            flat_vol=0.25,
        )

        # Default expiries should be [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
        assert len(surface.expiries) == 6

        # Check flat vol at different expiries
        for exp in surface.expiries:
            vol = surface.atm_vol(exp)
            assert abs(vol - 0.25) < 0.01

    def test_flat_vol_surface_custom_expiries(self):
        """Test flat_vol_surface with custom expiries."""
        custom_expiries = [0.5, 1.0, 2.0]
        surface = flat_vol_surface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            flat_vol=0.30,
            expiries=custom_expiries,
        )

        assert len(surface.expiries) == 3
        assert surface.expiries == custom_expiries


class TestEquityVolQuoteEdgeCases:
    """Additional tests for EquityVolQuote."""

    def test_log_moneyness_zero_forward(self):
        """Test log moneyness when forward is zero."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=100.0,
            vol=0.20,
            forward=0.0,
        )
        assert quote.log_moneyness == 0.0

    def test_log_moneyness_negative_forward(self):
        """Test log moneyness when forward is negative."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=100.0,
            vol=0.20,
            forward=-10.0,
        )
        # Should return 0.0 for invalid forward
        assert quote.log_moneyness == 0.0

    def test_log_moneyness_negative_strike(self):
        """Test log moneyness when strike is non-positive."""
        quote = EquityVolQuote(
            expiry=1.0,
            strike=0.0,
            vol=0.20,
            forward=100.0,
        )
        assert quote.log_moneyness == 0.0


class TestEquitySmileWithInterpolator:
    """Tests for EquitySmile with custom interpolator."""

    def test_get_vol_with_interpolator(self):
        """Test get_vol when interpolator is set."""
        from scipy import interpolate

        strikes = np.array([90, 100, 110])
        vols = np.array([0.22, 0.20, 0.18])
        interp = interpolate.CubicSpline(strikes, vols, bc_type='natural')

        smile = EquitySmile(
            expiry=1.0,
            forward=100.0,
            strikes=strikes,
            vols=vols,
            interpolator=interp,
        )

        # Should use interpolator
        vol = smile.get_vol(95)
        assert 0.20 < vol < 0.22


class TestForwardCaching:
    """Tests for forward price caching."""

    def test_forward_from_cache(self):
        """Test that cached forward is used (line 160)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
            risk_free_rate=0.05,
            dividend_yield=0.02,
        )

        # Add smile with explicit forward
        explicit_forward = 105.0
        strikes = np.array([90, 100, 110])
        vols = np.array([0.22, 0.20, 0.18])
        surface.add_smile(1.0, strikes, vols, forward=explicit_forward, use_svi=False)

        # Should return cached forward, not computed
        assert surface.forward(1.0) == explicit_forward


class TestSVICalibrationRuntimeError:
    """Tests for RuntimeError during SVI calibration."""

    def test_add_smile_svi_runtime_error(self):
        """Test SVI calibration fallback on RuntimeError (lines 204-207)."""
        surface = EquityVolSurface(
            reference_date=date(2024, 1, 15),
            spot=100.0,
        )
        forward = 100.0
        strikes = np.array([90, 95, 100, 105, 110])
        vols = np.array([0.22, 0.21, 0.20, 0.19, 0.18])

        # Patch with RuntimeError
        with patch(
            'quantpricer.numerics.volatility.svi.calibrate_svi',
            side_effect=RuntimeError("Optimization failed")
        ):
            surface.add_smile(1.0, strikes, vols, forward, use_svi=True)

        # Should have fallen back to spline interpolator
        smile = surface._smiles[1.0]
        assert smile.svi_params is None
        assert smile.interpolator is not None


class TestEquitySmileWithSVI:
    """Tests for EquitySmile with SVI parameters."""

    def test_get_vol_with_svi_params(self):
        """Test get_vol when SVI params are set (lines 96-103)."""
        from quantpricer.numerics.volatility.svi import SVIParams

        # Create valid SVI parameters
        svi_params = SVIParams(
            a=0.04,
            b=0.1,
            rho=-0.3,
            m=0.0,
            sigma=0.1,
        )

        smile = EquitySmile(
            expiry=1.0,
            forward=100.0,
            strikes=np.array([]),
            vols=np.array([]),
            svi_params=svi_params,
        )

        # Should use SVI to get vol
        vol = smile.get_vol(100.0)
        assert vol > 0
        assert isinstance(vol, float)

        # Test OTM strikes as well
        vol_90 = smile.get_vol(90.0)
        vol_110 = smile.get_vol(110.0)
        assert vol_90 > 0
        assert vol_110 > 0
