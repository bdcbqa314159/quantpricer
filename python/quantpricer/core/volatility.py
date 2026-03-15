"""
Base types for volatility surfaces.

Provides fundamental types used by both curves and models for
volatility surface representation.

Note:
    These types are defined in core to avoid circular dependencies
    between curves and models.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Dict, List, Optional


class VolType(Enum):
    """Volatility quoting convention."""
    NORMAL = "normal"                    # Bachelier (absolute, often in bps)
    LOGNORMAL = "lognormal"              # Black-Scholes (relative, %)
    SHIFTED_LOGNORMAL = "shifted"        # Shifted Black (for negative rates)


class VolQuoteType(Enum):
    """How volatility is quoted in the market."""
    ATM = "atm"                          # At-the-money
    DELTA = "delta"                      # Delta-space (FX convention)
    STRIKE = "strike"                    # Absolute strike
    MONEYNESS = "moneyness"              # K/F or log(K/F)


@dataclass
class VolPoint:
    """Single volatility observation."""
    expiry: float                        # Time to expiry in years
    strike: Optional[float] = None       # Strike (if strike-space)
    delta: Optional[float] = None        # Delta (if delta-space)
    tenor: Optional[float] = None        # Underlying tenor (for swaptions)
    vol: float = 0.0                     # Volatility value
    vol_type: VolType = VolType.LOGNORMAL


class VolSurface(ABC):
    """
    Abstract base class for volatility surfaces.

    All volatility surfaces (IR, FX, Equity) should inherit from this
    to ensure consistent interface across asset classes.

    Implementations should handle:
    - Interpolation between quoted points
    - Extrapolation at boundaries
    - Conversion between vol types if needed
    """

    def __init__(
        self,
        reference_date: date,
        vol_type: VolType = VolType.LOGNORMAL,
        shift: float = 0.0,
    ):
        """
        Initialize volatility surface.

        Args:
            reference_date: Valuation date
            vol_type: Type of volatility (normal, lognormal, shifted)
            shift: Shift for shifted lognormal (e.g., 0.03 = 3%)
        """
        self.reference_date = reference_date
        self.vol_type = vol_type
        self.shift = shift

    @abstractmethod
    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: Optional[float] = None,
    ) -> float:
        """
        Get volatility for given expiry and strike.

        Args:
            expiry: Time to expiry in years
            strike: Strike price/rate
            forward: Forward price/rate (for moneyness/delta calculation)

        Returns:
            Volatility in the surface's vol_type convention
        """
        ...  # pragma: no cover

    @abstractmethod
    def atm_vol(self, expiry: float) -> float:
        """
        Get ATM volatility for given expiry.

        Args:
            expiry: Time to expiry in years

        Returns:
            ATM volatility
        """
        ...  # pragma: no cover

    def smile(self, expiry: float, strikes: Optional[List[float]] = None) -> Dict[float, float]:
        """
        Get volatility smile at given expiry.

        Args:
            expiry: Time to expiry in years
            strikes: List of strikes (uses default grid if None)

        Returns:
            Dictionary mapping strike to volatility
        """
        if strikes is None:
            # Default strike grid around ATM
            strikes = [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]

        return {k: self.get_vol(expiry, k) for k in strikes}

    def term_structure(self, expiries: Optional[List[float]] = None) -> Dict[float, float]:
        """
        Get ATM volatility term structure.

        Args:
            expiries: List of expiries (uses default if None)

        Returns:
            Dictionary mapping expiry to ATM vol
        """
        if expiries is None:
            expiries = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]

        return {t: self.atm_vol(t) for t in expiries}

    def to_dict(self) -> Dict:
        """Convert surface to dictionary for serialization."""
        return {
            "reference_date": self.reference_date.isoformat(),
            "vol_type": self.vol_type.value,
            "shift": self.shift,
        }


__all__ = [
    "VolType",
    "VolQuoteType",
    "VolPoint",
    "VolSurface",
]
