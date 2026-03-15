"""Tests for IR volatility surfaces (swaption/cap vol cubes)."""

from datetime import date

import numpy as np
import pytest

from quantpricer.curves.ir_vol_surface import (
    IRVolType,
    SwaptionQuoteType,
    SwaptionVolPoint,
    CapVolPoint,
    SABRSlice,
    SwaptionVolCube,
    CapFloorVolSurface,
    build_swaption_cube,
    build_cap_surface,
    STANDARD_SWAPTION_EXPIRIES,
    STANDARD_SWAPTION_TENORS,
    STANDARD_CAP_EXPIRIES,
    STANDARD_STRIKE_SPREADS_BP,
)
from quantpricer.core.volatility import VolType
from quantpricer.numerics.volatility.sabr import SABRParams


class TestSwaptionVolPoint:
    """Tests for SwaptionVolPoint dataclass."""

    def test_creation(self):
        """Test point creation."""
        point = SwaptionVolPoint(
            expiry=1.0,
            tenor=5.0,
            strike=0.03,
            vol=0.0080,
            vol_type=VolType.NORMAL,
            forward_rate=0.03,
        )

        assert point.expiry == 1.0
        assert point.tenor == 5.0
        assert point.strike == 0.03
        assert point.vol == 0.0080

    def test_is_atm_no_strike(self):
        """Test ATM detection with no strike."""
        point = SwaptionVolPoint(expiry=1.0, tenor=5.0, vol=0.008)
        assert point.is_atm is True

    def test_is_atm_at_forward(self):
        """Test ATM detection when strike equals forward."""
        point = SwaptionVolPoint(
            expiry=1.0,
            tenor=5.0,
            strike=0.03,
            vol=0.008,
            forward_rate=0.03,
        )
        assert point.is_atm is True

    def test_is_atm_away_from_forward(self):
        """Test ATM detection when strike differs from forward."""
        point = SwaptionVolPoint(
            expiry=1.0,
            tenor=5.0,
            strike=0.035,
            vol=0.008,
            forward_rate=0.03,
        )
        assert point.is_atm is False


class TestCapVolPoint:
    """Tests for CapVolPoint dataclass."""

    def test_creation(self):
        """Test point creation."""
        point = CapVolPoint(
            expiry=5.0,
            strike=0.03,
            vol=0.008,
            vol_type=VolType.NORMAL,
        )

        assert point.expiry == 5.0
        assert point.strike == 0.03
        assert point.vol == 0.008


class TestSABRSlice:
    """Tests for SABRSlice class."""

    def test_get_vol_no_params(self):
        """Test get_vol with no SABR params."""
        slice_ = SABRSlice(expiry=1.0, forward=0.03)
        assert slice_.get_vol(0.03) == 0.0

    def test_get_vol_with_params(self):
        """Test get_vol with SABR params."""
        params = SABRParams(alpha=0.03, beta=0.5, rho=-0.2, nu=0.3)
        slice_ = SABRSlice(
            expiry=1.0,
            forward=0.03,
            params=params,
            vol_type=VolType.LOGNORMAL,
        )

        vol = slice_.get_vol(0.03)
        assert vol > 0


class TestSwaptionVolCube:
    """Tests for SwaptionVolCube class."""

    @pytest.fixture
    def sample_cube(self):
        """Create a sample swaption vol cube."""
        cube = SwaptionVolCube(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
            shift=0.0,
        )

        # Add ATM points for a grid
        expiries = [1.0, 2.0, 5.0, 10.0]
        tenors = [1.0, 5.0, 10.0]

        for exp in expiries:
            for ten in tenors:
                forward = 0.03 + 0.001 * exp  # Slight upward sloping
                vol = 0.008 - 0.0001 * exp + 0.0002 * ten  # Some vol structure
                cube.add_atm_point(exp, ten, vol, forward)

        return cube

    def test_initialization(self):
        """Test cube initialization."""
        cube = SwaptionVolCube(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
            shift=0.03,
        )

        assert cube.vol_type == VolType.NORMAL
        assert cube.shift == 0.03

    def test_add_atm_point(self, sample_cube):
        """Test adding ATM points."""
        assert len(sample_cube.expiries) == 4
        assert len(sample_cube.tenors) == 3
        assert 1.0 in sample_cube.expiries
        assert 5.0 in sample_cube.tenors

    def test_get_vol_exact_point(self, sample_cube):
        """Test getting vol at exact grid point."""
        vol = sample_cube.get_vol(1.0, 0.031, tenor=5.0)
        assert vol > 0

    def test_get_vol_interpolated(self, sample_cube):
        """Test getting vol at interpolated point."""
        vol = sample_cube.get_vol(1.5, 0.032, tenor=3.0)
        assert vol > 0

    def test_get_vol_requires_tenor(self, sample_cube):
        """Test that tenor is required."""
        with pytest.raises(ValueError, match="Tenor required"):
            sample_cube.get_vol(1.0, 0.03)

    def test_atm_vol_exact(self, sample_cube):
        """Test ATM vol at exact expiry/tenor."""
        vol = sample_cube.atm_vol(1.0, tenor=5.0)
        assert vol > 0

    def test_atm_vol_requires_tenor(self, sample_cube):
        """Test ATM vol requires tenor."""
        with pytest.raises(ValueError, match="Tenor required"):
            sample_cube.atm_vol(1.0)

    def test_get_forward_rate(self, sample_cube):
        """Test forward rate retrieval."""
        rate = sample_cube.get_forward_rate(1.0, 5.0)
        assert 0.02 < rate < 0.05

    def test_atm_surface(self, sample_cube):
        """Test full ATM surface extraction."""
        surface = sample_cube.atm_surface()
        assert len(surface) == 12  # 4 expiries x 3 tenors

    def test_smile_extraction(self, sample_cube):
        """Test smile extraction."""
        smile = sample_cube.smile(1.0, 5.0)
        assert len(smile) > 0
        for strike, vol in smile.items():
            assert vol > 0

    def test_add_smile_with_sabr(self):
        """Test adding smile with SABR calibration."""
        cube = SwaptionVolCube(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.LOGNORMAL,
        )

        forward = 0.03
        strikes = np.array([0.02, 0.025, 0.03, 0.035, 0.04])
        # Typical skew pattern
        vols = np.array([0.25, 0.22, 0.20, 0.19, 0.18])

        cube.add_smile(
            expiry=1.0,
            tenor=5.0,
            strikes=strikes,
            vols=vols,
            forward_rate=forward,
            beta=0.5,
        )

        # Check SABR slice was created - get vol at exact strike where we have data
        # Use ATM strike to avoid interpolation weight issues
        vol = cube.get_vol(1.0, forward, tenor=5.0)
        assert vol > 0


class TestCapFloorVolSurface:
    """Tests for CapFloorVolSurface class."""

    @pytest.fixture
    def sample_surface(self):
        """Create a sample cap vol surface."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
        )

        # Add flat vols
        expiries = [1.0, 2.0, 5.0, 10.0]
        strikes = [0.02, 0.03, 0.04, 0.05]

        for exp in expiries:
            for strike in strikes:
                vol = 0.008 - 0.0001 * exp - 0.01 * (strike - 0.03)
                surface.add_flat_vol(exp, strike, vol, forward_rate=0.03)

        return surface

    def test_initialization(self):
        """Test surface initialization."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
            shift=0.02,
        )

        assert surface.vol_type == VolType.NORMAL
        assert surface.shift == 0.02

    def test_add_flat_vol(self, sample_surface):
        """Test adding flat vols."""
        vol = sample_surface.get_vol(1.0, 0.03)
        assert vol > 0

    def test_add_caplet_vol(self):
        """Test adding caplet vols."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
        )

        surface.add_caplet_vol(0.5, 0.03, 0.0085)
        surface.add_caplet_vol(1.0, 0.03, 0.0080)

        assert surface.get_vol(0.5, 0.03) == 0.0085

    def test_get_vol_interpolated(self, sample_surface):
        """Test vol interpolation."""
        vol = sample_surface.get_vol(1.5, 0.035)
        assert vol > 0

    def test_get_vol_extrapolation(self, sample_surface):
        """Test vol extrapolation."""
        vol = sample_surface.get_vol(0.5, 0.025)  # Outside grid
        assert vol >= 0

    def test_atm_vol(self, sample_surface):
        """Test ATM vol retrieval."""
        vol = sample_surface.atm_vol(1.0)
        assert vol > 0

    def test_add_smile_with_sabr(self):
        """Test adding smile with SABR calibration."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.LOGNORMAL,
        )

        forward = 0.03
        strikes = np.array([0.02, 0.025, 0.03, 0.035, 0.04])
        vols = np.array([0.25, 0.22, 0.20, 0.19, 0.18])

        surface.add_smile(
            expiry=1.0,
            strikes=strikes,
            vols=vols,
            forward_rate=forward,
            beta=0.0,
        )

        vol = surface.get_vol(1.0, 0.025)
        assert 0.15 < vol < 0.30

    def test_strip_caplet_vols(self):
        """Test caplet stripping from flat vols."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
        )

        # Typical flat cap vols
        cap_expiries = [1.0, 2.0, 3.0, 5.0]
        cap_vols = [0.008, 0.0078, 0.0076, 0.0074]
        strike = 0.03
        caplet_schedule = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0,
                          2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5, 5.0]

        caplet_vols = surface.strip_caplet_vols(
            cap_expiries, cap_vols, strike, caplet_schedule
        )

        assert len(caplet_vols) > 0
        for t, vol in caplet_vols.items():
            assert vol >= 0

    def test_empty_surface(self):
        """Test empty surface returns zero vol."""
        surface = CapFloorVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.NORMAL,
        )

        vol = surface.get_vol(1.0, 0.03)
        assert vol == 0.0


class TestBuildFunctions:
    """Tests for convenience build functions."""

    def test_build_swaption_cube(self):
        """Test building swaption cube from ATM vols."""
        atm_vols = {
            (1.0, 5.0): 0.0080,
            (1.0, 10.0): 0.0082,
            (5.0, 5.0): 0.0078,
            (5.0, 10.0): 0.0080,
        }

        forward_rates = {
            (1.0, 5.0): 0.030,
            (1.0, 10.0): 0.032,
            (5.0, 5.0): 0.033,
            (5.0, 10.0): 0.035,
        }

        cube = build_swaption_cube(
            reference_date=date(2024, 1, 15),
            atm_vols=atm_vols,
            forward_rates=forward_rates,
            vol_type=VolType.NORMAL,
        )

        assert len(cube.expiries) == 2
        assert len(cube.tenors) == 2
        vol = cube.atm_vol(1.0, tenor=5.0)
        assert abs(vol - 0.0080) < 0.0001

    def test_build_cap_surface(self):
        """Test building cap surface from flat vols."""
        flat_vols = {
            (1.0, 0.02): 0.0085,
            (1.0, 0.03): 0.0080,
            (5.0, 0.02): 0.0080,
            (5.0, 0.03): 0.0075,
        }

        surface = build_cap_surface(
            reference_date=date(2024, 1, 15),
            flat_vols=flat_vols,
            vol_type=VolType.NORMAL,
        )

        vol = surface.get_vol(1.0, 0.03)
        assert abs(vol - 0.0080) < 0.0001


class TestStandardGrids:
    """Tests for standard market grids."""

    def test_swaption_expiries(self):
        """Test standard swaption expiries."""
        assert len(STANDARD_SWAPTION_EXPIRIES) == 12
        assert 1/12 in STANDARD_SWAPTION_EXPIRIES  # 1M
        assert 1 in STANDARD_SWAPTION_EXPIRIES  # 1Y
        assert 30 in STANDARD_SWAPTION_EXPIRIES  # 30Y

    def test_swaption_tenors(self):
        """Test standard swaption tenors."""
        assert len(STANDARD_SWAPTION_TENORS) == 9
        assert 1 in STANDARD_SWAPTION_TENORS  # 1Y
        assert 10 in STANDARD_SWAPTION_TENORS  # 10Y

    def test_cap_expiries(self):
        """Test standard cap expiries."""
        assert len(STANDARD_CAP_EXPIRIES) == 12
        assert 1 in STANDARD_CAP_EXPIRIES
        assert 30 in STANDARD_CAP_EXPIRIES

    def test_strike_spreads(self):
        """Test standard strike spreads."""
        assert -200 in STANDARD_STRIKE_SPREADS_BP
        assert 0 in STANDARD_STRIKE_SPREADS_BP
        assert 200 in STANDARD_STRIKE_SPREADS_BP


class TestVolTypeEnum:
    """Tests for IRVolType enum."""

    def test_ir_vol_types(self):
        """Test IR vol type values."""
        assert IRVolType.SWAPTION.value == "swaption"
        assert IRVolType.CAPFLOOR.value == "capfloor"


class TestSwaptionQuoteType:
    """Tests for SwaptionQuoteType enum."""

    def test_quote_types(self):
        """Test swaption quote type values."""
        assert SwaptionQuoteType.ATM.value == "atm"
        assert SwaptionQuoteType.ABSOLUTE.value == "absolute"
        assert SwaptionQuoteType.RELATIVE.value == "relative"
