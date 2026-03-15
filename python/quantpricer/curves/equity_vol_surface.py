"""
Equity Volatility Surface.

Implements equity volatility surface construction:
- Strike-space or moneyness-space representation
- SVI parameterization for smile
- Variance interpolation across expiry
- Support for discrete dividends

Market Conventions:
- Quote by strike or moneyness (K/S, K/F, log-moneyness)
- Listed options: specific strikes
- OTC: ATM + skew quotes

Key Features:
- Sticky strike vs sticky delta
- Term structure of ATM vol
- Skew term structure (slope of smile)
- Variance swap levels

References:
    - Gatheral, J. (2006) "The Volatility Surface"
    - Bergomi, L. (2016) "Stochastic Volatility Modeling"
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import interpolate

from typing import TYPE_CHECKING

from quantpricer.core.logging import get_logger
from quantpricer.core.volatility import VolSurface, VolType, VolPoint

if TYPE_CHECKING:
    from quantpricer.numerics.volatility.svi import SVIParams

logger = get_logger(__name__)


class MoneynessType(Enum):
    """Moneyness representation."""
    ABSOLUTE = "absolute"        # K
    SIMPLE = "simple"            # K/S or K/F
    LOG = "log"                  # ln(K/F)
    STANDARDIZED = "standardized"  # ln(K/F) / (σ√T)


class StickinessRule(Enum):
    """Smile stickiness convention."""
    STICKY_STRIKE = "sticky_strike"    # Vol stays with strike
    STICKY_DELTA = "sticky_delta"      # Vol stays with delta
    STICKY_MONEYNESS = "sticky_moneyness"  # Vol stays with K/F


@dataclass
class EquityVolQuote:
    """
    Single equity volatility quote.
    """
    expiry: float
    strike: float
    vol: float
    forward: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None

    @property
    def log_moneyness(self) -> float:
        """Log-moneyness ln(K/F)."""
        if self.forward and self.forward > 0 and self.strike > 0:
            return np.log(self.strike / self.forward)
        return 0.0


@dataclass
class EquitySmile:
    """
    Equity volatility smile at one expiry.

    Can be parameterized or point-based.
    """
    expiry: float
    forward: float
    strikes: np.ndarray = field(default_factory=lambda: np.array([]))
    vols: np.ndarray = field(default_factory=lambda: np.array([]))
    svi_params: Optional["SVIParams"] = None
    interpolator: Optional[Callable] = None

    def get_vol(self, strike: float) -> float:
        """Get volatility at strike."""
        if self.svi_params is not None:
            from quantpricer.numerics.volatility.svi import svi_implied_vol
            return svi_implied_vol(
                self.forward, strike, self.expiry,
                self.svi_params.a, self.svi_params.b,
                self.svi_params.rho, self.svi_params.m,
                self.svi_params.sigma
            )

        if self.interpolator is not None:
            return float(self.interpolator(strike))

        if len(self.strikes) > 0:
            return float(np.interp(strike, self.strikes, self.vols))

        return 0.0

    def atm_vol(self) -> float:
        """Get ATM volatility."""
        return self.get_vol(self.forward)


class EquityVolSurface(VolSurface):
    """
    Equity volatility surface.

    2D surface: expiry × strike
    Supports multiple interpolation methods.
    """

    def __init__(
        self,
        reference_date: date,
        spot: float,
        risk_free_rate: float = 0.0,
        dividend_yield: float = 0.0,
        moneyness_type: MoneynessType = MoneynessType.LOG,
        stickiness: StickinessRule = StickinessRule.STICKY_STRIKE,
    ):
        """
        Initialize equity vol surface.

        Args:
            reference_date: Valuation date
            spot: Current spot price
            risk_free_rate: Risk-free rate (continuous)
            dividend_yield: Continuous dividend yield
            moneyness_type: How to represent strikes
            stickiness: Smile stickiness convention
        """
        super().__init__(reference_date, VolType.LOGNORMAL, 0.0)
        self.spot = spot
        self.risk_free_rate = risk_free_rate
        self.dividend_yield = dividend_yield
        self.moneyness_type = moneyness_type
        self.stickiness = stickiness

        self._smiles: Dict[float, EquitySmile] = {}
        self._expiries: List[float] = []
        self._forwards: Dict[float, float] = {}

    def forward(self, expiry: float) -> float:
        """Get forward price for expiry."""
        if expiry in self._forwards:
            return self._forwards[expiry]
        return self.spot * np.exp(
            (self.risk_free_rate - self.dividend_yield) * expiry
        )

    def add_smile(
        self,
        expiry: float,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward: Optional[float] = None,
        use_svi: bool = True,
    ) -> None:
        """
        Add volatility smile at expiry.

        Args:
            expiry: Time to expiry
            strikes: Array of strikes
            vols: Array of volatilities
            forward: Forward price (computed if None)
            use_svi: Use SVI parameterization
        """
        if forward is None:
            forward = self.forward(expiry)
        self._forwards[expiry] = forward

        # Sort by strike
        idx = np.argsort(strikes)
        strikes = strikes[idx]
        vols = vols[idx]

        smile = EquitySmile(
            expiry=expiry,
            forward=forward,
            strikes=strikes,
            vols=vols,
        )

        if use_svi and len(strikes) >= 5:
            try:
                from quantpricer.numerics.volatility.svi import calibrate_svi
                svi_params = calibrate_svi(forward, strikes, vols, expiry)
                smile.svi_params = svi_params
            except (ValueError, RuntimeError) as e:
                # Fall back to spline if SVI calibration fails
                logger.debug(f"SVI calibration failed for expiry {expiry}, using spline: {e}")
                smile.interpolator = interpolate.CubicSpline(
                    strikes, vols, bc_type='natural'
                )
        else:
            # Use cubic spline
            if len(strikes) >= 2:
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
        forward: Optional[float] = None,
    ) -> None:
        """
        Add single ATM volatility point.

        Args:
            expiry: Time to expiry
            vol: ATM volatility
            forward: Forward price
        """
        if forward is None:
            forward = self.forward(expiry)
        self._forwards[expiry] = forward

        smile = EquitySmile(
            expiry=expiry,
            forward=forward,
            strikes=np.array([forward]),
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
            strike: Strike price
            forward: Forward price (uses internal if None)

        Returns:
            Implied volatility
        """
        if forward is None:
            forward = self.forward(expiry)

        # Exact expiry match
        if expiry in self._smiles:
            return self._smiles[expiry].get_vol(strike)

        # Interpolate across expiry using variance
        exp_lo, exp_hi = self._find_bracket(expiry)

        if exp_lo is None and exp_hi is None:
            return 0.0

        if exp_lo == exp_hi or exp_lo is None:
            return self._smiles[exp_hi].get_vol(strike) if exp_hi else 0.0
        if exp_hi is None:
            return self._smiles[exp_lo].get_vol(strike)

        # Get vols at bracket
        vol_lo = self._smiles[exp_lo].get_vol(strike)
        vol_hi = self._smiles[exp_hi].get_vol(strike)

        # Variance interpolation
        from quantpricer.numerics.volatility.svi import interpolate_variance
        return interpolate_variance(exp_lo, vol_lo, exp_hi, vol_hi, expiry)

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        forward = self.forward(expiry)
        return self.get_vol(expiry, forward, forward)

    def skew(self, expiry: float, delta_k: float = 0.10) -> float:
        """
        Get volatility skew at expiry.

        Skew = (σ(K_put) - σ(K_call)) / (2 * delta_k)
        where K_put = F*(1-delta_k), K_call = F*(1+delta_k)

        Args:
            expiry: Time to expiry
            delta_k: Strike spread as fraction of forward

        Returns:
            Skew (vol per 100% move in strike)
        """
        if delta_k <= 0:
            raise ValueError(f"delta_k must be positive, got {delta_k}")

        forward = self.forward(expiry)
        k_put = forward * (1 - delta_k)
        k_call = forward * (1 + delta_k)

        vol_put = self.get_vol(expiry, k_put)
        vol_call = self.get_vol(expiry, k_call)

        return (vol_put - vol_call) / (2 * delta_k)

    def convexity(self, expiry: float, delta_k: float = 0.10) -> float:
        """
        Get volatility convexity (curvature) at expiry.

        Convexity = σ(K_put) + σ(K_call) - 2*σ(ATM)

        Args:
            expiry: Time to expiry
            delta_k: Strike spread as fraction of forward

        Returns:
            Convexity
        """
        forward = self.forward(expiry)
        k_put = forward * (1 - delta_k)
        k_call = forward * (1 + delta_k)

        vol_put = self.get_vol(expiry, k_put)
        vol_call = self.get_vol(expiry, k_call)
        vol_atm = self.get_vol(expiry, forward)

        return vol_put + vol_call - 2 * vol_atm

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
        forward = self.forward(expiry)

        if strikes is None:
            # Default: 70% to 130% of forward
            strikes = [forward * m for m in [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3]]

        return {k: self.get_vol(expiry, k, forward) for k in strikes}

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
            expiries = self._expiries if self._expiries else [0.25, 0.5, 1.0, 2.0]

        return {t: self.atm_vol(t) for t in expiries}

    def variance_swap_strike(self, expiry: float) -> float:
        """
        Calculate variance swap fair strike.

        Integrates over strike using smile.

        Args:
            expiry: Variance swap maturity

        Returns:
            Fair variance strike (σ²)
        """
        forward = self.forward(expiry)

        # Integrate over strikes
        # Using simple midpoint rule
        k_min = forward * 0.5
        k_max = forward * 2.0
        n_points = 100

        strikes = np.linspace(k_min, k_max, n_points)
        dk = strikes[1] - strikes[0]

        total_var = 0.0
        for k in strikes:
            vol = self.get_vol(expiry, k, forward)
            # Weight by 1/K² for variance swap replication
            total_var += vol**2 * dk / k**2

        return total_var * 2 / expiry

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


def build_equity_vol_surface(
    reference_date: date,
    spot: float,
    quotes: List[EquityVolQuote],
    risk_free_rate: float = 0.0,
    dividend_yield: float = 0.0,
    use_svi: bool = True,
) -> EquityVolSurface:
    """
    Build equity vol surface from quotes.

    Args:
        reference_date: Valuation date
        spot: Current spot price
        quotes: List of vol quotes
        risk_free_rate: Risk-free rate
        dividend_yield: Dividend yield
        use_svi: Use SVI parameterization

    Returns:
        EquityVolSurface
    """
    surface = EquityVolSurface(
        reference_date=reference_date,
        spot=spot,
        risk_free_rate=risk_free_rate,
        dividend_yield=dividend_yield,
    )

    # Group quotes by expiry
    by_expiry: Dict[float, List[EquityVolQuote]] = {}
    for q in quotes:
        if q.expiry not in by_expiry:
            by_expiry[q.expiry] = []
        by_expiry[q.expiry].append(q)

    # Add each smile
    for expiry, exp_quotes in by_expiry.items():
        strikes = np.array([q.strike for q in exp_quotes])
        vols = np.array([q.vol for q in exp_quotes])
        forward = exp_quotes[0].forward if exp_quotes[0].forward else None

        surface.add_smile(expiry, strikes, vols, forward, use_svi)

    return surface


def flat_vol_surface(
    reference_date: date,
    spot: float,
    flat_vol: float,
    expiries: Optional[List[float]] = None,
) -> EquityVolSurface:
    """
    Create flat volatility surface.

    Args:
        reference_date: Valuation date
        spot: Current spot price
        flat_vol: Flat volatility level
        expiries: Expiry grid

    Returns:
        EquityVolSurface with flat vol
    """
    if expiries is None:
        expiries = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]

    surface = EquityVolSurface(reference_date, spot)

    for exp in expiries:
        surface.add_atm_vol(exp, flat_vol)

    return surface


# Standard equity vol expiries
STANDARD_EQUITY_EXPIRIES = [
    1/12,    # 1M
    2/12,    # 2M
    3/12,    # 3M
    6/12,    # 6M
    9/12,    # 9M
    1.0,     # 1Y
    18/12,   # 18M
    2.0,     # 2Y
    3.0,     # 3Y
    5.0,     # 5Y
]


def sample_spx_surface(reference_date: date) -> EquityVolSurface:
    """Create sample S&P 500 vol surface for testing."""
    spot = 4500
    risk_free = 0.05
    div_yield = 0.015

    surface = EquityVolSurface(
        reference_date=reference_date,
        spot=spot,
        risk_free_rate=risk_free,
        dividend_yield=div_yield,
    )

    # Sample SPX-like smile (negative skew)
    for exp in [0.25, 0.5, 1.0, 2.0]:
        forward = spot * np.exp((risk_free - div_yield) * exp)
        atm_vol = 0.16 + 0.02 * np.sqrt(exp)  # Term structure

        # Strikes from 80% to 120% of forward
        moneyness = np.array([0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20])
        strikes = forward * moneyness

        # Typical negative skew
        skew_per_pct = -0.015  # 1.5% vol per 10% OTM
        vols = atm_vol + skew_per_pct * (1 - moneyness) * 10

        # Add some convexity
        vols += 0.001 * (moneyness - 1)**2 * 100

        # Ensure volatilities stay positive (minimum 1%)
        vols = np.maximum(vols, 0.01)

        surface.add_smile(exp, strikes, vols, forward)

    return surface
