"""
FX Volatility Surface.

Implements FX volatility surface construction with delta-space quoting:
- ATM (at-the-money) volatility
- Risk Reversal (RR) - skew measure
- Butterfly (BF) - smile curvature
- Delta-to-strike conversion

Market Conventions:
- Quote in delta-space: 10D, 25D, ATM, 25D, 10D
- ATM conventions: DNS (delta-neutral straddle), Forward, Spot
- Delta conventions: Spot delta, Forward delta, Premium-adjusted
- Premium currency: Domestic or foreign

Standard FX Vol Quote Structure:
    ATM: σ_ATM
    25D Risk Reversal: σ_25DC - σ_25DP (call vol - put vol)
    25D Butterfly: 0.5*(σ_25DC + σ_25DP) - σ_ATM
    10D Risk Reversal: σ_10DC - σ_10DP
    10D Butterfly: 0.5*(σ_10DC + σ_10DP) - σ_ATM

References:
    - Reiswich, D. & Wystup, U. (2010) "FX Volatility Smile Construction"
    - Clark, I. (2011) "Foreign Exchange Option Pricing"
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from quantpricer.core.volatility import VolSurface, VolType, VolPoint


class ATMConvention(Enum):
    """ATM strike convention."""
    DNS = "dns"          # Delta-neutral straddle
    FORWARD = "forward"  # ATM forward
    SPOT = "spot"        # ATM spot


class DeltaConvention(Enum):
    """Delta quoting convention."""
    SPOT = "spot"
    SPOT_PA = "spot_pa"      # Premium-adjusted
    FORWARD = "forward"
    FORWARD_PA = "forward_pa"


class PremiumCurrency(Enum):
    """Premium payment currency."""
    DOMESTIC = "domestic"
    FOREIGN = "foreign"


@dataclass
class FXVolQuote:
    """
    FX volatility quote at one expiry.

    Standard market convention with ATM + RR + BF.
    """
    expiry: float
    atm: float
    rr_25d: float = 0.0
    bf_25d: float = 0.0
    rr_10d: float = 0.0
    bf_10d: float = 0.0
    forward: float = 0.0
    spot: float = 0.0

    @property
    def vol_25d_call(self) -> float:
        """25-delta call volatility."""
        return self.atm + self.bf_25d + 0.5 * self.rr_25d

    @property
    def vol_25d_put(self) -> float:
        """25-delta put volatility."""
        return self.atm + self.bf_25d - 0.5 * self.rr_25d

    @property
    def vol_10d_call(self) -> float:
        """10-delta call volatility."""
        return self.atm + self.bf_10d + 0.5 * self.rr_10d

    @property
    def vol_10d_put(self) -> float:
        """10-delta put volatility."""
        return self.atm + self.bf_10d - 0.5 * self.rr_10d


@dataclass
class FXSmile:
    """
    Interpolated FX smile at one expiry.

    Contains delta-vol mapping and interpolation.
    """
    expiry: float
    forward: float
    domestic_rate: float
    foreign_rate: float
    delta_vols: Dict[float, float] = field(default_factory=dict)  # delta -> vol
    atm_convention: ATMConvention = ATMConvention.DNS
    delta_convention: DeltaConvention = DeltaConvention.SPOT

    def get_vol(self, delta: float) -> float:
        """Get volatility for given delta (interpolated)."""
        if delta in self.delta_vols:
            return self.delta_vols[delta]

        # Linear interpolation
        deltas = sorted(self.delta_vols.keys())
        vols = [self.delta_vols[d] for d in deltas]

        return float(np.interp(delta, deltas, vols))

    def get_strike(self, delta: float, is_call: bool = True) -> float:
        """Convert delta to strike."""
        vol = self.get_vol(delta if is_call else -delta)
        return delta_to_strike_fx(
            self.forward, delta, vol, self.expiry,
            self.domestic_rate, self.foreign_rate,
            is_call, self.delta_convention
        )


class FXVolSurface(VolSurface):
    """
    FX volatility surface.

    Builds surface from market quotes (ATM + RR + BF) and provides:
    - Volatility lookup by expiry and strike
    - Volatility lookup by expiry and delta
    - Smile interpolation at any expiry
    """

    def __init__(
        self,
        reference_date: date,
        spot: float,
        domestic_rate: float,
        foreign_rate: float,
        atm_convention: ATMConvention = ATMConvention.DNS,
        delta_convention: DeltaConvention = DeltaConvention.SPOT,
        premium_currency: PremiumCurrency = PremiumCurrency.DOMESTIC,
    ):
        """
        Initialize FX vol surface.

        Args:
            reference_date: Valuation date
            spot: Spot FX rate (domestic/foreign)
            domestic_rate: Domestic risk-free rate
            foreign_rate: Foreign risk-free rate
            atm_convention: ATM strike convention
            delta_convention: Delta quoting convention
            premium_currency: Premium payment currency
        """
        super().__init__(reference_date, VolType.LOGNORMAL, 0.0)
        self.spot = spot
        self.domestic_rate = domestic_rate
        self.foreign_rate = foreign_rate
        self.atm_convention = atm_convention
        self.delta_convention = delta_convention
        self.premium_currency = premium_currency

        self._quotes: Dict[float, FXVolQuote] = {}
        self._smiles: Dict[float, FXSmile] = {}
        self._expiries: List[float] = []

    def add_quote(self, quote: FXVolQuote) -> None:
        """
        Add volatility quote.

        Args:
            quote: FXVolQuote at one expiry
        """
        expiry = quote.expiry
        self._quotes[expiry] = quote

        # Build smile
        forward = quote.forward if quote.forward > 0 else self._calc_forward(expiry)
        smile = self._build_smile(quote, forward)
        self._smiles[expiry] = smile

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()

    def _calc_forward(self, expiry: float) -> float:
        """Calculate forward rate."""
        return self.spot * np.exp(
            (self.domestic_rate - self.foreign_rate) * expiry
        )

    def _build_smile(self, quote: FXVolQuote, forward: float) -> FXSmile:
        """Build smile from market quote."""
        smile = FXSmile(
            expiry=quote.expiry,
            forward=forward,
            domestic_rate=self.domestic_rate,
            foreign_rate=self.foreign_rate,
            atm_convention=self.atm_convention,
            delta_convention=self.delta_convention,
        )

        # Map delta to volatility
        # Calls: positive delta, Puts: negative delta
        smile.delta_vols[0.50] = quote.atm  # ATM is ~50 delta
        smile.delta_vols[0.25] = quote.vol_25d_call
        smile.delta_vols[-0.25] = quote.vol_25d_put

        if quote.rr_10d != 0 or quote.bf_10d != 0:
            smile.delta_vols[0.10] = quote.vol_10d_call
            smile.delta_vols[-0.10] = quote.vol_10d_put

        return smile

    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: Optional[float] = None,
    ) -> float:
        """
        Get volatility for given expiry and strike.

        Args:
            expiry: Time to expiry
            strike: Strike rate
            forward: Forward rate (uses internal if None)

        Returns:
            Implied volatility
        """
        if forward is None:
            forward = self._calc_forward(expiry)

        # Convert strike to delta
        delta = self._strike_to_delta(strike, forward, expiry)

        return self.get_vol_by_delta(expiry, delta)

    def get_vol_by_delta(self, expiry: float, delta: float) -> float:
        """
        Get volatility for given expiry and delta.

        Args:
            expiry: Time to expiry
            delta: Option delta (-1 to 1)

        Returns:
            Implied volatility
        """
        # Find bracketing expiries
        if expiry in self._smiles:
            return self._smiles[expiry].get_vol(delta)

        # Interpolate in variance space across expiry
        exp_lo, exp_hi = self._find_bracket(expiry)

        if exp_lo is None or exp_hi is None:
            if self._smiles:
                closest = min(self._smiles.keys(), key=lambda x: abs(x - expiry))
                return self._smiles[closest].get_vol(delta)
            return 0.0

        vol_lo = self._smiles[exp_lo].get_vol(delta)
        vol_hi = self._smiles[exp_hi].get_vol(delta)

        # Variance interpolation
        if abs(exp_hi - exp_lo) < 1e-10:
            return vol_lo

        var_lo = vol_lo**2 * exp_lo
        var_hi = vol_hi**2 * exp_hi
        var_interp = var_lo + (var_hi - var_lo) * (expiry - exp_lo) / (exp_hi - exp_lo)

        if var_interp <= 0 or expiry <= 0:
            return 0.0

        result = np.sqrt(var_interp / expiry)
        if not np.isfinite(result):
            return 0.0
        return result

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        return self.get_vol_by_delta(expiry, 0.5)

    def smile(
        self,
        expiry: float,
        strikes: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get volatility smile at expiry.

        Args:
            expiry: Time to expiry
            strikes: Strike grid (default: around forward)

        Returns:
            Strike -> vol mapping
        """
        forward = self._calc_forward(expiry)
        atm_vol = self.atm_vol(expiry)

        if strikes is None:
            # Generate strikes from deltas
            deltas = [-0.10, -0.25, 0.50, 0.25, 0.10]
            strikes = []
            for d in deltas:
                is_call = d > 0
                vol = self.get_vol_by_delta(expiry, d)
                k = delta_to_strike_fx(
                    forward, abs(d), vol, expiry,
                    self.domestic_rate, self.foreign_rate,
                    is_call, self.delta_convention
                )
                strikes.append(k)
            strikes = sorted(set(strikes))

        return {k: self.get_vol(expiry, k, forward) for k in strikes}

    def risk_reversal(self, expiry: float, delta: float = 0.25) -> float:
        """Get risk reversal at expiry."""
        vol_call = self.get_vol_by_delta(expiry, delta)
        vol_put = self.get_vol_by_delta(expiry, -delta)
        return vol_call - vol_put

    def butterfly(self, expiry: float, delta: float = 0.25) -> float:
        """Get butterfly at expiry."""
        vol_call = self.get_vol_by_delta(expiry, delta)
        vol_put = self.get_vol_by_delta(expiry, -delta)
        vol_atm = self.atm_vol(expiry)
        return 0.5 * (vol_call + vol_put) - vol_atm

    def _strike_to_delta(
        self,
        strike: float,
        forward: float,
        expiry: float,
        vol: Optional[float] = None,
    ) -> float:
        """Convert strike to delta."""
        if vol is None:
            vol = self.atm_vol(expiry)

        # Validate inputs to prevent division by zero
        if vol <= 0 or expiry <= 0:
            return 0.5  # Return ATM delta as fallback
        if strike <= 0 or forward <= 0:
            return 0.5  # Return ATM delta as fallback

        sqrt_t = np.sqrt(expiry)
        d1 = (np.log(forward / strike) + 0.5 * vol**2 * expiry) / (vol * sqrt_t)

        df_for = np.exp(-self.foreign_rate * expiry)

        if self.delta_convention == DeltaConvention.SPOT:
            delta = df_for * stats.norm.cdf(d1)
        elif self.delta_convention == DeltaConvention.FORWARD:
            delta = stats.norm.cdf(d1)
        else:
            delta = stats.norm.cdf(d1)

        # Negative delta for puts (ITM)
        if strike > forward:
            return delta
        else:
            return delta - 1  # Put delta

    def _find_bracket(self, expiry: float) -> Tuple[Optional[float], Optional[float]]:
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


def delta_to_strike_fx(
    forward: float,
    delta: float,
    vol: float,
    expiry: float,
    domestic_rate: float,
    foreign_rate: float,
    is_call: bool = True,
    delta_convention: DeltaConvention = DeltaConvention.SPOT,
) -> float:
    """
    Convert delta to strike for FX option.

    Args:
        forward: Forward FX rate
        delta: Target delta (absolute value)
        vol: Volatility
        expiry: Time to expiry
        domestic_rate: Domestic rate
        foreign_rate: Foreign rate
        is_call: True for call, False for put
        delta_convention: Delta convention

    Returns:
        Strike corresponding to delta
    """
    sqrt_t = np.sqrt(expiry)
    df_for = np.exp(-foreign_rate * expiry)

    # Convert delta to d1
    # For puts, if delta is given as absolute value (positive), convert to put delta
    put_delta = delta if is_call else -abs(delta)

    if delta_convention == DeltaConvention.SPOT:
        if is_call:
            d1 = stats.norm.ppf(delta / df_for)
        else:
            d1 = stats.norm.ppf((put_delta + 1) / df_for)
    elif delta_convention == DeltaConvention.FORWARD:
        if is_call:
            d1 = stats.norm.ppf(delta)
        else:
            d1 = stats.norm.ppf(put_delta + 1)
    else:
        if is_call:
            d1 = stats.norm.ppf(delta / df_for)
        else:
            d1 = stats.norm.ppf((put_delta + 1) / df_for)

    # d1 = [ln(F/K) + 0.5σ²T] / (σ√T)
    # K = F * exp(-d1 * σ√T + 0.5σ²T)
    strike = forward * np.exp(-d1 * vol * sqrt_t + 0.5 * vol**2 * expiry)

    return strike


def strike_to_delta_fx(
    strike: float,
    forward: float,
    vol: float,
    expiry: float,
    foreign_rate: float,
    is_call: bool = True,
    delta_convention: DeltaConvention = DeltaConvention.SPOT,
) -> float:
    """
    Convert strike to delta for FX option.

    Args:
        strike: Strike rate
        forward: Forward FX rate
        vol: Volatility
        expiry: Time to expiry
        foreign_rate: Foreign rate
        is_call: True for call, False for put
        delta_convention: Delta convention

    Returns:
        Option delta
    """
    sqrt_t = np.sqrt(expiry)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * expiry) / (vol * sqrt_t)

    df_for = np.exp(-foreign_rate * expiry)

    if delta_convention == DeltaConvention.SPOT:
        if is_call:
            return df_for * stats.norm.cdf(d1)
        else:
            return -df_for * stats.norm.cdf(-d1)
    elif delta_convention == DeltaConvention.FORWARD:
        if is_call:
            return stats.norm.cdf(d1)
        else:
            return stats.norm.cdf(d1) - 1
    else:
        if is_call:
            return df_for * stats.norm.cdf(d1)
        else:
            return -df_for * stats.norm.cdf(-d1)


def build_fx_vol_surface(
    reference_date: date,
    spot: float,
    domestic_rate: float,
    foreign_rate: float,
    quotes: List[FXVolQuote],
    atm_convention: ATMConvention = ATMConvention.DNS,
    delta_convention: DeltaConvention = DeltaConvention.SPOT,
) -> FXVolSurface:
    """
    Build FX vol surface from market quotes.

    Args:
        reference_date: Valuation date
        spot: Spot FX rate
        domestic_rate: Domestic rate
        foreign_rate: Foreign rate
        quotes: List of FXVolQuote at different expiries
        atm_convention: ATM convention
        delta_convention: Delta convention

    Returns:
        FXVolSurface
    """
    surface = FXVolSurface(
        reference_date=reference_date,
        spot=spot,
        domestic_rate=domestic_rate,
        foreign_rate=foreign_rate,
        atm_convention=atm_convention,
        delta_convention=delta_convention,
    )

    for quote in quotes:
        surface.add_quote(quote)

    return surface


# Standard FX vol expiries
STANDARD_FX_EXPIRIES = [
    1/52,    # 1W
    2/52,    # 2W
    1/12,    # 1M
    2/12,    # 2M
    3/12,    # 3M
    6/12,    # 6M
    9/12,    # 9M
    1.0,     # 1Y
    2.0,     # 2Y
    3.0,     # 3Y
    5.0,     # 5Y
]

# Standard delta pillars
STANDARD_FX_DELTAS = [0.10, 0.25, 0.50]


def sample_eurusd_surface(reference_date: date) -> FXVolSurface:
    """Create sample EUR/USD vol surface for testing."""
    quotes = [
        FXVolQuote(expiry=1/12, atm=0.08, rr_25d=-0.004, bf_25d=0.002),
        FXVolQuote(expiry=3/12, atm=0.085, rr_25d=-0.005, bf_25d=0.003),
        FXVolQuote(expiry=6/12, atm=0.09, rr_25d=-0.006, bf_25d=0.004),
        FXVolQuote(expiry=1.0, atm=0.095, rr_25d=-0.007, bf_25d=0.005),
        FXVolQuote(expiry=2.0, atm=0.10, rr_25d=-0.008, bf_25d=0.006),
    ]

    return build_fx_vol_surface(
        reference_date=reference_date,
        spot=1.10,
        domestic_rate=0.05,
        foreign_rate=0.03,
        quotes=quotes,
    )
