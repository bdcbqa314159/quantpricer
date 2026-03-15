"""
Inflation Volatility Surface.

Implements volatility surfaces for inflation options:
- Year-on-year (YoY) inflation caps/floors
- Zero-coupon inflation options
- Inflation swaptions

Key Features:
- Normal (Bachelier) volatility standard for inflation
- Term structure of inflation vol
- Strike smile (usually modest for inflation)
- Seasonality effects

Market Conventions:
- Typically quote normal volatility
- YoY caps/floors: Strike in inflation rate terms (e.g., 0%, 2%, 4%)
- Zero-coupon: Strike in index terms
- Common indices: US CPI, UK RPI, EU HICP

References:
    - Mercurio, F. (2005) "Pricing Inflation-Indexed Derivatives"
    - Kerkhof, J. (2005) "Inflation Derivatives Explained"
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import interpolate

from quantpricer.core.volatility import VolSurface, VolType, VolPoint


class InflationOptionType(Enum):
    """Type of inflation option."""
    YOY_CAP = "yoy_cap"            # Year-on-year cap
    YOY_FLOOR = "yoy_floor"        # Year-on-year floor
    ZC_CAP = "zc_cap"              # Zero-coupon cap
    ZC_FLOOR = "zc_floor"          # Zero-coupon floor
    INFLATION_SWAPTION = "swaption"  # Inflation swaption


@dataclass
class InflationVolQuote:
    """
    Inflation volatility quote.
    """
    expiry: float
    strike: float
    vol: float
    option_type: InflationOptionType = InflationOptionType.YOY_CAP
    forward_inflation: Optional[float] = None

    @property
    def is_atm(self) -> bool:
        """Check if quote is ATM."""
        if self.forward_inflation is None:
            return False
        return abs(self.strike - self.forward_inflation) < 1e-6


@dataclass
class InflationSmile:
    """
    Inflation volatility smile at one expiry.

    Typically simpler than equity/FX smiles.
    """
    expiry: float
    forward_inflation: float
    strikes: np.ndarray = field(default_factory=lambda: np.array([]))
    vols: np.ndarray = field(default_factory=lambda: np.array([]))
    interpolator: Optional[Callable] = None

    def get_vol(self, strike: float) -> float:
        """Get volatility at strike."""
        if self.interpolator is not None:
            return float(self.interpolator(strike))

        if len(self.strikes) > 0:
            # Linear interpolation with flat extrapolation
            if strike <= self.strikes[0]:
                return float(self.vols[0])
            if strike >= self.strikes[-1]:
                return float(self.vols[-1])
            return float(np.interp(strike, self.strikes, self.vols))

        return 0.0

    def atm_vol(self) -> float:
        """Get ATM volatility."""
        return self.get_vol(self.forward_inflation)


class InflationVolSurface(VolSurface):
    """
    Inflation volatility surface.

    2D surface: expiry × strike
    Uses normal (Bachelier) volatility convention.
    """

    def __init__(
        self,
        reference_date: date,
        index_name: str = "CPI",
        base_index: float = 100.0,
    ):
        """
        Initialize inflation vol surface.

        Args:
            reference_date: Valuation date
            index_name: Inflation index name
            base_index: Base index level
        """
        super().__init__(reference_date, VolType.NORMAL, 0.0)
        self.index_name = index_name
        self.base_index = base_index

        self._smiles: Dict[float, InflationSmile] = {}
        self._expiries: List[float] = []
        self._forward_inflations: Dict[float, float] = {}

    def add_smile(
        self,
        expiry: float,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward_inflation: float,
    ) -> None:
        """
        Add volatility smile at expiry.

        Args:
            expiry: Time to expiry
            strikes: Array of strike inflation rates
            vols: Array of normal volatilities
            forward_inflation: Forward inflation rate
        """
        self._forward_inflations[expiry] = forward_inflation

        # Sort by strike
        idx = np.argsort(strikes)
        strikes = strikes[idx]
        vols = vols[idx]

        smile = InflationSmile(
            expiry=expiry,
            forward_inflation=forward_inflation,
            strikes=strikes,
            vols=vols,
        )

        # Use cubic spline if enough points
        if len(strikes) >= 3:
            smile.interpolator = interpolate.CubicSpline(
                strikes, vols, bc_type='natural'
            )

        self._smiles[expiry] = smile

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()

    def add_atm_vol(
        self,
        expiry: float,
        vol: float,
        forward_inflation: float,
    ) -> None:
        """
        Add ATM volatility at expiry.

        Args:
            expiry: Time to expiry
            vol: ATM normal volatility
            forward_inflation: Forward inflation rate
        """
        self._forward_inflations[expiry] = forward_inflation

        smile = InflationSmile(
            expiry=expiry,
            forward_inflation=forward_inflation,
            strikes=np.array([forward_inflation]),
            vols=np.array([vol]),
        )
        self._smiles[expiry] = smile

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()

    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: Optional[float] = None,
    ) -> float:
        """
        Get volatility for expiry and strike.

        Args:
            expiry: Time to expiry
            strike: Strike inflation rate
            forward: Forward inflation (optional)

        Returns:
            Normal volatility
        """
        # Exact expiry match
        if expiry in self._smiles:
            return self._smiles[expiry].get_vol(strike)

        # Interpolate across expiry
        exp_lo, exp_hi = self._find_bracket(expiry)

        if exp_lo is None and exp_hi is None:
            return 0.0

        if exp_lo is None or exp_hi is None or abs(exp_hi - exp_lo) < 1e-12:
            if exp_lo is not None:
                return self._smiles[exp_lo].get_vol(strike) if exp_lo in self._smiles else 0.0
            elif exp_hi is not None:
                return self._smiles[exp_hi].get_vol(strike) if exp_hi in self._smiles else 0.0
            return 0.0

        # Linear interpolation in vol
        vol_lo = self._smiles[exp_lo].get_vol(strike)
        vol_hi = self._smiles[exp_hi].get_vol(strike)

        w = (expiry - exp_lo) / (exp_hi - exp_lo)
        return vol_lo * (1 - w) + vol_hi * w

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        forward = self._forward_inflations.get(expiry)
        if forward is None:
            # Use average of available forwards
            if self._forward_inflations:
                forward = np.mean(list(self._forward_inflations.values()))
            else:
                forward = 0.02  # Default 2%

        return self.get_vol(expiry, forward)

    def get_forward_inflation(self, expiry: float) -> float:
        """Get forward inflation rate for expiry."""
        if expiry in self._forward_inflations:
            return self._forward_inflations[expiry]

        # Interpolate
        if not self._forward_inflations:
            return 0.02  # Default 2%

        expiries = sorted(self._forward_inflations.keys())
        forwards = [self._forward_inflations[e] for e in expiries]
        return float(np.interp(expiry, expiries, forwards))

    def smile(
        self,
        expiry: float,
        strikes: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get volatility smile at expiry.

        Args:
            expiry: Time to expiry
            strikes: Strike grid

        Returns:
            Strike -> vol mapping
        """
        forward = self.get_forward_inflation(expiry)

        if strikes is None:
            # Standard strikes: -1%, 0%, 1%, 2%, 3%, 4%, 5%
            strikes = [-0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05]

        return {k: self.get_vol(expiry, k) for k in strikes}

    def term_structure(
        self,
        expiries: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get ATM volatility term structure.

        Args:
            expiries: Expiry grid

        Returns:
            Expiry -> ATM vol mapping
        """
        if expiries is None:
            expiries = self._expiries if self._expiries else [1, 2, 3, 5, 7, 10]

        return {t: self.atm_vol(t) for t in expiries}

    def skew(self, expiry: float, delta_k: float = 0.01) -> float:
        """
        Get volatility skew at expiry.

        Args:
            expiry: Time to expiry
            delta_k: Strike spread

        Returns:
            Skew (vol difference per 1% strike)
        """
        if delta_k <= 0:
            raise ValueError(f"delta_k must be positive, got {delta_k}")

        forward = self.get_forward_inflation(expiry)
        vol_lo = self.get_vol(expiry, forward - delta_k)
        vol_hi = self.get_vol(expiry, forward + delta_k)
        return (vol_lo - vol_hi) / (2 * delta_k)

    def _find_bracket(
        self,
        expiry: float,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Find bracketing expiries."""
        if not self._expiries:
            return None, None
        if expiry <= self._expiries[0]:
            return self._expiries[0], self._expiries[0]
        if expiry >= self._expiries[-1]:
            return self._expiries[-1], self._expiries[-1]

        for i in range(len(self._expiries) - 1):
            if self._expiries[i] <= expiry <= self._expiries[i + 1]:
                return self._expiries[i], self._expiries[i + 1]

        return None, None

    @property
    def expiries(self) -> List[float]:
        """Available expiries."""
        return self._expiries


class YoYVolSurface(InflationVolSurface):
    """
    Year-on-Year inflation volatility surface.

    Specialized for YoY caps/floors pricing.
    """

    def __init__(
        self,
        reference_date: date,
        index_name: str = "CPI",
    ):
        super().__init__(reference_date, index_name)

    def caplet_vol(self, expiry: float, strike: float) -> float:
        """Get YoY caplet volatility."""
        return self.get_vol(expiry, strike)

    def floorlet_vol(self, expiry: float, strike: float) -> float:
        """Get YoY floorlet volatility."""
        return self.get_vol(expiry, strike)

    def cap_vol(
        self,
        maturity: float,
        strike: float,
        caplet_schedule: Optional[List[float]] = None,
    ) -> float:
        """
        Get flat cap volatility (variance average of caplets).

        Args:
            maturity: Cap maturity
            strike: Cap strike
            caplet_schedule: Caplet fixing times

        Returns:
            Flat cap volatility
        """
        if caplet_schedule is None:
            caplet_schedule = list(range(1, int(maturity) + 1))

        if not caplet_schedule:
            return self.get_vol(maturity, strike)

        # Variance average
        total_var = 0.0
        for t in caplet_schedule:
            vol = self.get_vol(t, strike)
            total_var += vol**2 * t

        total_time = sum(caplet_schedule)
        return np.sqrt(total_var / total_time) if total_time > 0 else 0.0


class ZCVolSurface(InflationVolSurface):
    """
    Zero-Coupon inflation volatility surface.

    For pricing zero-coupon inflation caps/floors.
    """

    def __init__(
        self,
        reference_date: date,
        index_name: str = "CPI",
        base_index: float = 100.0,
    ):
        super().__init__(reference_date, index_name, base_index)

    def get_vol_for_index(
        self,
        expiry: float,
        strike_index: float,
    ) -> float:
        """
        Get volatility for index strike.

        Args:
            expiry: Time to expiry
            strike_index: Strike index level

        Returns:
            Normal volatility
        """
        # Convert index strike to inflation rate
        # Validate expiry > 0 and strike_index > 0 before calculation
        if expiry > 0 and self.base_index > 0 and strike_index > 0:
            strike_rate = (strike_index / self.base_index) ** (1 / expiry) - 1
        else:
            strike_rate = 0.0

        return self.get_vol(expiry, strike_rate)


def build_inflation_vol_surface(
    reference_date: date,
    expiries: List[float],
    atm_vols: List[float],
    forward_inflations: List[float],
    index_name: str = "CPI",
) -> InflationVolSurface:
    """
    Build inflation vol surface from ATM quotes.

    Args:
        reference_date: Valuation date
        expiries: List of expiries
        atm_vols: ATM normal volatilities
        forward_inflations: Forward inflation rates
        index_name: Inflation index name

    Returns:
        InflationVolSurface
    """
    surface = InflationVolSurface(reference_date, index_name)

    for exp, vol, fwd in zip(expiries, atm_vols, forward_inflations):
        surface.add_atm_vol(exp, vol, fwd)

    return surface


def build_yoy_vol_surface(
    reference_date: date,
    quotes: List[InflationVolQuote],
    index_name: str = "CPI",
) -> YoYVolSurface:
    """
    Build YoY vol surface from market quotes.

    Args:
        reference_date: Valuation date
        quotes: List of vol quotes
        index_name: Inflation index name

    Returns:
        YoYVolSurface
    """
    surface = YoYVolSurface(reference_date, index_name)

    # Group by expiry
    by_expiry: Dict[float, List[InflationVolQuote]] = {}
    for q in quotes:
        if q.expiry not in by_expiry:
            by_expiry[q.expiry] = []
        by_expiry[q.expiry].append(q)

    # Add smiles
    for expiry, exp_quotes in by_expiry.items():
        strikes = np.array([q.strike for q in exp_quotes])
        vols = np.array([q.vol for q in exp_quotes])
        forward = exp_quotes[0].forward_inflation if exp_quotes[0].forward_inflation else 0.02

        surface.add_smile(expiry, strikes, vols, forward)

    return surface


# Standard inflation vol expiries
STANDARD_INFLATION_EXPIRIES = [1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 30]

# Standard inflation strikes
STANDARD_INFLATION_STRIKES = [-0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05]


def sample_cpi_vol_surface(reference_date: date) -> YoYVolSurface:
    """Create sample US CPI vol surface for testing."""
    surface = YoYVolSurface(reference_date, "US_CPI")

    # Sample ATM vols (in normal terms, ~1% normal vol)
    expiries = [1, 2, 3, 5, 7, 10, 15, 20, 30]
    atm_vols = [0.008, 0.009, 0.010, 0.011, 0.012, 0.012, 0.012, 0.011, 0.010]
    forward_inflations = [0.025, 0.024, 0.023, 0.022, 0.022, 0.022, 0.022, 0.022, 0.022]

    for exp, vol, fwd in zip(expiries, atm_vols, forward_inflations):
        # Add smile with modest skew
        strikes = np.array([-0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
        # Slight premium for floors (negative skew in inflation)
        vols = vol + 0.001 * (0.02 - strikes)
        surface.add_smile(exp, strikes, vols, fwd)

    return surface
