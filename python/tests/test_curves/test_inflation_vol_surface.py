"""Tests for quantpricer.curves.inflation_vol_surface module."""

import pytest
from datetime import date
from typing import List

import numpy as np

from quantpricer.curves.inflation_vol_surface import (
    InflationVolSurface,
    YoYVolSurface,
    ZCVolSurface,
    InflationVolQuote,
    InflationSmile,
    InflationOptionType,
    build_inflation_vol_surface,
    build_yoy_vol_surface,
    sample_cpi_vol_surface,
    STANDARD_INFLATION_EXPIRIES,
    STANDARD_INFLATION_STRIKES,
)


class TestInflationVolQuote:
    """Tests for InflationVolQuote dataclass."""

    def test_creation(self):
        """Test basic creation."""
        quote = InflationVolQuote(
            expiry=2.0,
            strike=0.02,
            vol=0.01,
            option_type=InflationOptionType.YOY_CAP,
            forward_inflation=0.025,
        )
        assert quote.expiry == 2.0
        assert quote.strike == 0.02
        assert quote.vol == 0.01

    def test_is_atm(self):
        """Test ATM detection."""
        quote_atm = InflationVolQuote(
            expiry=2.0,
            strike=0.025,
            vol=0.01,
            forward_inflation=0.025,
        )
        assert quote_atm.is_atm

        quote_otm = InflationVolQuote(
            expiry=2.0,
            strike=0.03,
            vol=0.01,
            forward_inflation=0.025,
        )
        assert not quote_otm.is_atm


class TestInflationSmile:
    """Tests for InflationSmile dataclass."""

    def test_creation(self):
        """Test basic creation."""
        smile = InflationSmile(
            expiry=2.0,
            forward_inflation=0.025,
            strikes=np.array([0.01, 0.02, 0.03, 0.04]),
            vols=np.array([0.012, 0.010, 0.010, 0.011]),
        )
        assert smile.expiry == 2.0
        assert len(smile.strikes) == 4

    def test_get_vol_interpolation(self):
        """Test volatility interpolation."""
        smile = InflationSmile(
            expiry=2.0,
            forward_inflation=0.025,
            strikes=np.array([0.01, 0.02, 0.03, 0.04]),
            vols=np.array([0.012, 0.010, 0.010, 0.011]),
        )

        # At strike point
        vol = smile.get_vol(0.02)
        assert abs(vol - 0.010) < 0.001

        # Interpolated
        vol_interp = smile.get_vol(0.025)
        assert 0.009 < vol_interp < 0.012

    def test_get_vol_extrapolation(self):
        """Test volatility extrapolation."""
        smile = InflationSmile(
            expiry=2.0,
            forward_inflation=0.025,
            strikes=np.array([0.01, 0.02, 0.03, 0.04]),
            vols=np.array([0.012, 0.010, 0.010, 0.011]),
        )

        # Below range - flat extrapolation
        vol_low = smile.get_vol(-0.01)
        assert vol_low == 0.012

        # Above range - flat extrapolation
        vol_high = smile.get_vol(0.10)
        assert vol_high == 0.011

    def test_atm_vol(self):
        """Test ATM volatility."""
        smile = InflationSmile(
            expiry=2.0,
            forward_inflation=0.025,
            strikes=np.array([0.01, 0.02, 0.03, 0.04]),
            vols=np.array([0.012, 0.010, 0.010, 0.011]),
        )

        atm = smile.atm_vol()
        assert 0.009 < atm < 0.012


class TestInflationVolSurface:
    """Tests for InflationVolSurface class."""

    @pytest.fixture
    def sample_surface(self):
        """Create sample vol surface."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
            base_index=310.0,
        )

        # Add smiles at different expiries
        strikes = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
        vols_1y = np.array([0.011, 0.010, 0.009, 0.009, 0.010, 0.011])
        vols_5y = np.array([0.012, 0.011, 0.010, 0.010, 0.011, 0.012])
        vols_10y = np.array([0.013, 0.012, 0.011, 0.011, 0.012, 0.013])

        surface.add_smile(1.0, strikes, vols_1y, 0.025)
        surface.add_smile(5.0, strikes, vols_5y, 0.024)
        surface.add_smile(10.0, strikes, vols_10y, 0.023)

        return surface

    def test_creation(self):
        """Test surface creation."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )
        assert surface.index_name == "CPI"
        assert len(surface.expiries) == 0

    def test_add_smile(self, sample_surface):
        """Test adding smile."""
        assert len(sample_surface.expiries) == 3
        assert 1.0 in sample_surface.expiries
        assert 5.0 in sample_surface.expiries
        assert 10.0 in sample_surface.expiries

    def test_add_atm_vol(self):
        """Test adding ATM vol only."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )

        surface.add_atm_vol(2.0, 0.01, 0.025)

        assert 2.0 in surface.expiries
        vol = surface.get_vol(2.0, 0.025)
        assert abs(vol - 0.01) < 0.001

    def test_get_vol_exact_expiry(self, sample_surface):
        """Test getting vol at exact expiry."""
        vol = sample_surface.get_vol(5.0, 0.02)
        assert abs(vol - 0.010) < 0.001

    def test_get_vol_interpolated_expiry(self, sample_surface):
        """Test getting vol at interpolated expiry."""
        vol = sample_surface.get_vol(3.0, 0.02)
        # Should be between 1y and 5y values
        assert 0.009 < vol < 0.011

    def test_get_vol_extrapolated_expiry(self, sample_surface):
        """Test getting vol at extrapolated expiry."""
        # Below range
        vol_short = sample_surface.get_vol(0.5, 0.02)
        assert vol_short > 0

        # Above range
        vol_long = sample_surface.get_vol(15.0, 0.02)
        assert vol_long > 0

    def test_atm_vol(self, sample_surface):
        """Test ATM vol retrieval."""
        atm = sample_surface.atm_vol(5.0)
        assert 0.009 < atm < 0.012

    def test_get_forward_inflation(self, sample_surface):
        """Test forward inflation retrieval."""
        fwd = sample_surface.get_forward_inflation(5.0)
        assert abs(fwd - 0.024) < 0.001

        # Interpolated
        fwd_interp = sample_surface.get_forward_inflation(3.0)
        assert 0.023 < fwd_interp < 0.026

    def test_smile(self, sample_surface):
        """Test smile extraction."""
        smile = sample_surface.smile(5.0)

        assert isinstance(smile, dict)
        assert 0.02 in smile
        assert 0.03 in smile

    def test_term_structure(self, sample_surface):
        """Test ATM term structure."""
        ts = sample_surface.term_structure()

        assert isinstance(ts, dict)
        assert 1.0 in ts
        assert 5.0 in ts
        assert 10.0 in ts

    def test_skew(self, sample_surface):
        """Test skew calculation."""
        skew = sample_surface.skew(5.0)
        # Inflation typically has mild skew
        assert isinstance(skew, float)


class TestYoYVolSurface:
    """Tests for YoYVolSurface class."""

    @pytest.fixture
    def yoy_surface(self):
        """Create sample YoY vol surface."""
        surface = YoYVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )

        strikes = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
        vols = np.array([0.012, 0.011, 0.010, 0.010, 0.011, 0.012])

        for exp in [1, 2, 3, 5, 7, 10]:
            surface.add_smile(float(exp), strikes, vols * (1 + exp * 0.01), 0.025)

        return surface

    def test_caplet_vol(self, yoy_surface):
        """Test caplet volatility."""
        vol = yoy_surface.caplet_vol(5.0, 0.03)
        assert vol > 0

    def test_floorlet_vol(self, yoy_surface):
        """Test floorlet volatility."""
        vol = yoy_surface.floorlet_vol(5.0, 0.01)
        assert vol > 0

    def test_cap_vol(self, yoy_surface):
        """Test flat cap volatility."""
        cap_vol = yoy_surface.cap_vol(5.0, 0.03)
        assert cap_vol > 0

        # Should be variance average
        assert 0.005 < cap_vol < 0.02


class TestZCVolSurface:
    """Tests for ZCVolSurface class."""

    @pytest.fixture
    def zc_surface(self):
        """Create sample ZC vol surface."""
        surface = ZCVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
            base_index=310.0,
        )

        strikes = np.array([0.0, 0.01, 0.02, 0.03, 0.04])
        vols = np.array([0.011, 0.010, 0.010, 0.010, 0.011])

        surface.add_smile(5.0, strikes, vols, 0.025)
        surface.add_smile(10.0, strikes, vols * 1.1, 0.024)

        return surface

    def test_get_vol_for_index(self, zc_surface):
        """Test vol for index strike."""
        # Strike index of 350 with base 310 over 5 years
        vol = zc_surface.get_vol_for_index(5.0, 350.0)
        assert vol > 0


class TestBuildFunctions:
    """Tests for surface building functions."""

    def test_build_inflation_vol_surface(self):
        """Test build_inflation_vol_surface function."""
        surface = build_inflation_vol_surface(
            reference_date=date(2024, 1, 15),
            expiries=[1, 2, 3, 5, 10],
            atm_vols=[0.009, 0.010, 0.010, 0.011, 0.012],
            forward_inflations=[0.025, 0.024, 0.024, 0.023, 0.023],
            index_name="CPI",
        )

        assert len(surface.expiries) == 5
        assert surface.atm_vol(5.0) > 0

    def test_build_yoy_vol_surface(self):
        """Test build_yoy_vol_surface function."""
        quotes = [
            InflationVolQuote(1.0, 0.02, 0.010, InflationOptionType.YOY_CAP, 0.025),
            InflationVolQuote(1.0, 0.03, 0.011, InflationOptionType.YOY_CAP, 0.025),
            InflationVolQuote(2.0, 0.02, 0.011, InflationOptionType.YOY_CAP, 0.024),
            InflationVolQuote(2.0, 0.03, 0.012, InflationOptionType.YOY_CAP, 0.024),
        ]

        surface = build_yoy_vol_surface(
            reference_date=date(2024, 1, 15),
            quotes=quotes,
            index_name="CPI",
        )

        assert len(surface.expiries) == 2

    def test_sample_cpi_vol_surface(self):
        """Test sample_cpi_vol_surface function."""
        surface = sample_cpi_vol_surface(date(2024, 1, 15))

        assert surface.index_name == "US_CPI"
        assert len(surface.expiries) > 0

        # Check can get vols
        vol = surface.get_vol(5.0, 0.02)
        assert vol > 0


class TestConstants:
    """Tests for module constants."""

    def test_standard_expiries(self):
        """Test standard inflation vol expiries."""
        assert 1 in STANDARD_INFLATION_EXPIRIES
        assert 5 in STANDARD_INFLATION_EXPIRIES
        assert 10 in STANDARD_INFLATION_EXPIRIES
        assert 30 in STANDARD_INFLATION_EXPIRIES

    def test_standard_strikes(self):
        """Test standard inflation strikes."""
        assert 0.0 in STANDARD_INFLATION_STRIKES
        assert 0.02 in STANDARD_INFLATION_STRIKES
        assert 0.05 in STANDARD_INFLATION_STRIKES


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_surface(self):
        """Test empty surface behavior."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )

        # Should return 0 for empty surface
        vol = surface.get_vol(5.0, 0.02)
        assert vol == 0.0

    def test_single_point_surface(self):
        """Test surface with single point."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )

        surface.add_atm_vol(5.0, 0.01, 0.025)

        # Should extrapolate from single point
        vol = surface.get_vol(3.0, 0.02)
        assert vol > 0

    def test_negative_strikes(self):
        """Test negative strikes (deflation)."""
        surface = InflationVolSurface(
            reference_date=date(2024, 1, 15),
            index_name="CPI",
        )

        strikes = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
        vols = np.array([0.015, 0.013, 0.011, 0.010, 0.010])

        surface.add_smile(5.0, strikes, vols, 0.01)

        vol = surface.get_vol(5.0, -0.01)
        assert abs(vol - 0.013) < 0.001
