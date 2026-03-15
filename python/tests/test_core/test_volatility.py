"""Tests for quantpricer.core.volatility module."""

import pytest
from datetime import date
from typing import Dict, List, Optional

from quantpricer.core.volatility import (
    VolType,
    VolQuoteType,
    VolPoint,
    VolSurface,
)


class TestVolType:
    """Tests for VolType enum."""

    def test_normal_value(self):
        """Test NORMAL enum value."""
        assert VolType.NORMAL.value == "normal"

    def test_lognormal_value(self):
        """Test LOGNORMAL enum value."""
        assert VolType.LOGNORMAL.value == "lognormal"

    def test_shifted_lognormal_value(self):
        """Test SHIFTED_LOGNORMAL enum value."""
        assert VolType.SHIFTED_LOGNORMAL.value == "shifted"


class TestVolQuoteType:
    """Tests for VolQuoteType enum."""

    def test_atm_value(self):
        """Test ATM enum value."""
        assert VolQuoteType.ATM.value == "atm"

    def test_delta_value(self):
        """Test DELTA enum value."""
        assert VolQuoteType.DELTA.value == "delta"

    def test_strike_value(self):
        """Test STRIKE enum value."""
        assert VolQuoteType.STRIKE.value == "strike"

    def test_moneyness_value(self):
        """Test MONEYNESS enum value."""
        assert VolQuoteType.MONEYNESS.value == "moneyness"


class TestVolPoint:
    """Tests for VolPoint dataclass."""

    def test_basic_creation(self):
        """Test basic VolPoint creation."""
        point = VolPoint(expiry=1.0, vol=0.20)
        assert point.expiry == 1.0
        assert point.vol == 0.20

    def test_with_strike(self):
        """Test VolPoint with strike."""
        point = VolPoint(expiry=0.5, strike=100.0, vol=0.18)
        assert point.strike == 100.0
        assert point.delta is None

    def test_with_delta(self):
        """Test VolPoint with delta."""
        point = VolPoint(expiry=0.25, delta=0.25, vol=0.22)
        assert point.delta == 0.25
        assert point.strike is None

    def test_with_tenor(self):
        """Test VolPoint with tenor (swaptions)."""
        point = VolPoint(expiry=1.0, tenor=5.0, vol=0.15)
        assert point.tenor == 5.0

    def test_default_vol_type(self):
        """Test default vol type is lognormal."""
        point = VolPoint(expiry=1.0, vol=0.20)
        assert point.vol_type == VolType.LOGNORMAL

    def test_custom_vol_type(self):
        """Test custom vol type."""
        point = VolPoint(expiry=1.0, vol=50.0, vol_type=VolType.NORMAL)
        assert point.vol_type == VolType.NORMAL


class ConcreteVolSurface(VolSurface):
    """Concrete implementation for testing abstract class."""

    def __init__(
        self,
        reference_date: date,
        vol_type: VolType = VolType.LOGNORMAL,
        shift: float = 0.0,
        flat_vol: float = 0.20,
    ):
        super().__init__(reference_date, vol_type, shift)
        self.flat_vol = flat_vol

    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: Optional[float] = None,
    ) -> float:
        """Return flat vol for testing."""
        return self.flat_vol

    def atm_vol(self, expiry: float) -> float:
        """Return ATM vol."""
        return self.flat_vol


class TestVolSurface:
    """Tests for VolSurface abstract class."""

    @pytest.fixture
    def surface(self):
        """Create test surface."""
        return ConcreteVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.LOGNORMAL,
            shift=0.0,
            flat_vol=0.20,
        )

    def test_init(self, surface):
        """Test initialization."""
        assert surface.reference_date == date(2024, 1, 15)
        assert surface.vol_type == VolType.LOGNORMAL
        assert surface.shift == 0.0

    def test_init_with_shift(self):
        """Test initialization with shift."""
        surface = ConcreteVolSurface(
            reference_date=date(2024, 1, 15),
            vol_type=VolType.SHIFTED_LOGNORMAL,
            shift=0.03,
        )
        assert surface.vol_type == VolType.SHIFTED_LOGNORMAL
        assert surface.shift == 0.03

    def test_get_vol(self, surface):
        """Test get_vol method."""
        vol = surface.get_vol(expiry=1.0, strike=100.0)
        assert vol == 0.20

    def test_get_vol_with_forward(self, surface):
        """Test get_vol with forward parameter."""
        vol = surface.get_vol(expiry=1.0, strike=100.0, forward=105.0)
        assert vol == 0.20

    def test_atm_vol(self, surface):
        """Test atm_vol method."""
        vol = surface.atm_vol(1.0)
        assert vol == 0.20

    def test_smile_default_strikes(self, surface):
        """Test smile with default strikes."""
        smile = surface.smile(expiry=1.0)

        # Default strikes: [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
        assert len(smile) == 7
        assert 0.8 in smile
        assert 1.0 in smile
        assert 1.2 in smile

        # All should be flat vol
        for strike, vol in smile.items():
            assert vol == 0.20

    def test_smile_custom_strikes(self, surface):
        """Test smile with custom strikes."""
        strikes = [90.0, 100.0, 110.0]
        smile = surface.smile(expiry=0.5, strikes=strikes)

        assert len(smile) == 3
        assert 90.0 in smile
        assert 100.0 in smile
        assert 110.0 in smile

    def test_term_structure_default_expiries(self, surface):
        """Test term_structure with default expiries."""
        term = surface.term_structure()

        # Default expiries: [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
        assert len(term) == 8
        assert 0.25 in term
        assert 1.0 in term
        assert 10.0 in term

        # All should be flat vol
        for expiry, vol in term.items():
            assert vol == 0.20

    def test_term_structure_custom_expiries(self, surface):
        """Test term_structure with custom expiries."""
        expiries = [0.5, 1.0, 2.0]
        term = surface.term_structure(expiries=expiries)

        assert len(term) == 3
        assert 0.5 in term
        assert 1.0 in term
        assert 2.0 in term

    def test_to_dict(self, surface):
        """Test to_dict method."""
        d = surface.to_dict()

        assert d["reference_date"] == "2024-01-15"
        assert d["vol_type"] == "lognormal"
        assert d["shift"] == 0.0

    def test_to_dict_with_shift(self):
        """Test to_dict with non-zero shift."""
        surface = ConcreteVolSurface(
            reference_date=date(2024, 6, 1),
            vol_type=VolType.SHIFTED_LOGNORMAL,
            shift=0.03,
        )
        d = surface.to_dict()

        assert d["reference_date"] == "2024-06-01"
        assert d["vol_type"] == "shifted"
        assert d["shift"] == 0.03


class TestVolSurfaceWithSkew:
    """Tests for VolSurface with skew/smile."""

    class SkewedSurface(VolSurface):
        """Surface with simple skew."""

        def __init__(self, reference_date: date, atm: float = 0.20, skew: float = 0.01):
            super().__init__(reference_date)
            self._atm = atm
            self._skew = skew

        def get_vol(self, expiry: float, strike: float, forward: Optional[float] = None) -> float:
            if forward is None:
                forward = 1.0
            moneyness = strike / forward - 1.0
            return self._atm + self._skew * moneyness

        def atm_vol(self, expiry: float) -> float:
            return self._atm

    @pytest.fixture
    def skewed_surface(self):
        return self.SkewedSurface(date(2024, 1, 15), atm=0.20, skew=0.05)

    def test_smile_shows_skew(self, skewed_surface):
        """Test that smile shows skew pattern."""
        # Use strikes relative to forward=1.0
        smile = skewed_surface.smile(expiry=1.0, strikes=[0.9, 1.0, 1.1])

        # OTM put (strike < forward) should have lower vol with positive skew
        # ATM should be base vol
        # OTM call (strike > forward) should have higher vol
        assert smile[0.9] < smile[1.0]
        assert smile[1.1] > smile[1.0]
        assert smile[1.0] == pytest.approx(0.20, rel=0.01)
