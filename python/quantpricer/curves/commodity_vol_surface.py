"""
Commodity Volatility Surface.

Implements commodity volatility surface construction:
- Volatility by contract month (term structure)
- Smile by contract month
- Seasonal volatility patterns
- Spread option volatility

Key Features:
- Contract month structure (not calendar time)
- Samuelson effect (vol increases as expiry approaches)
- Seasonal patterns (e.g., natural gas winter premium)
- Correlation structure for spread options

Market Conventions:
- Energy: Quote by contract month (CLZ24, NGF25, etc.)
- Metals: Quote by expiry date
- Agriculture: Quote by contract month with delivery period

References:
    - Clewlow & Strickland "Energy Derivatives"
    - Geman, H. "Commodities and Commodity Derivatives"
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import interpolate

from quantpricer.core.logging import get_logger
from quantpricer.core.volatility import VolSurface, VolType, VolPoint
from quantpricer.numerics.volatility.sabr import (
    SABRParams,
    sabr_implied_vol,
    calibrate_sabr,
)

logger = get_logger(__name__)


class CommodityVolType(Enum):
    """Type of commodity for vol structure."""
    ENERGY = "energy"          # Oil, gas - strong seasonality
    METALS = "metals"          # Gold, copper - less seasonal
    AGRICULTURE = "agriculture"  # Grains, softs - harvest seasonality


@dataclass
class ContractMonth:
    """
    Commodity futures contract month.
    """
    year: int
    month: int

    MONTH_CODES = {
        1: 'F', 2: 'G', 3: 'H', 4: 'J', 5: 'K', 6: 'M',
        7: 'N', 8: 'Q', 9: 'U', 10: 'V', 11: 'X', 12: 'Z'
    }

    @property
    def code(self) -> str:
        """Month code (F, G, H, ...)."""
        return self.MONTH_CODES.get(self.month, '?')

    @property
    def ticker(self) -> str:
        """Standard ticker format (e.g., 'Z24' for Dec 2024)."""
        return f"{self.code}{self.year % 100:02d}"

    def to_expiry(self, reference_date: date) -> float:
        """Convert to time to expiry in years."""
        contract_date = date(self.year, self.month, 1)
        days = (contract_date - reference_date).days
        return max(days / 365.0, 0.0)

    @classmethod
    def from_date(cls, d: date) -> 'ContractMonth':
        """Create from date."""
        return cls(year=d.year, month=d.month)


@dataclass
class CommodityVolQuote:
    """
    Commodity volatility quote.
    """
    contract: Optional[ContractMonth] = None
    strike: float = 0.0
    vol: float = 0.0
    forward: float = 0.0
    expiry: Optional[float] = None


@dataclass
class CommoditySmile:
    """
    Volatility smile for one contract month.

    Supports SABR or spline interpolation.
    """
    contract: ContractMonth
    expiry: float
    forward: float
    strikes: np.ndarray = field(default_factory=lambda: np.array([]))
    vols: np.ndarray = field(default_factory=lambda: np.array([]))
    sabr_params: Optional[SABRParams] = None
    interpolator: Optional[Callable] = None

    def get_vol(self, strike: float) -> float:
        """Get volatility at strike."""
        if self.sabr_params is not None:
            return sabr_implied_vol(
                self.forward, strike, self.expiry,
                self.sabr_params.alpha, self.sabr_params.beta,
                self.sabr_params.rho, self.sabr_params.nu
            )

        if self.interpolator is not None:
            return float(self.interpolator(strike))

        if len(self.strikes) > 0:
            return float(np.interp(strike, self.strikes, self.vols))

        return 0.0

    def atm_vol(self) -> float:
        """Get ATM volatility."""
        return self.get_vol(self.forward)


class CommodityVolSurface(VolSurface):
    """
    Commodity volatility surface.

    Structure: Contract month × Strike
    Includes Samuelson effect and seasonality.
    """

    def __init__(
        self,
        reference_date: date,
        commodity_type: CommodityVolType = CommodityVolType.ENERGY,
        samuelson_alpha: float = 0.0,
        seasonal_factors: Optional[Dict[int, float]] = None,
    ):
        """
        Initialize commodity vol surface.

        Args:
            reference_date: Valuation date
            commodity_type: Type of commodity
            samuelson_alpha: Samuelson effect decay rate
            seasonal_factors: Month -> vol multiplier
        """
        super().__init__(reference_date, VolType.LOGNORMAL, 0.0)
        self.commodity_type = commodity_type
        self.samuelson_alpha = samuelson_alpha
        self.seasonal_factors = seasonal_factors or {}

        self._smiles: Dict[str, CommoditySmile] = {}  # contract ticker -> smile
        self._contracts: List[ContractMonth] = []
        self._forwards: Dict[str, float] = {}

    def add_smile(
        self,
        contract: ContractMonth,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward: float,
        beta: float = 0.5,
    ) -> None:
        """
        Add volatility smile for contract.

        Args:
            contract: Contract month
            strikes: Array of strikes
            vols: Array of volatilities
            forward: Forward/futures price
            beta: SABR beta
        """
        expiry = contract.to_expiry(self.reference_date)
        ticker = contract.ticker

        self._forwards[ticker] = forward

        # Sort by strike
        idx = np.argsort(strikes)
        strikes = strikes[idx]
        vols = vols[idx]

        smile = CommoditySmile(
            contract=contract,
            expiry=expiry,
            forward=forward,
            strikes=strikes,
            vols=vols,
        )

        # Calibrate SABR if enough points
        if len(strikes) >= 5:
            try:
                sabr_params = calibrate_sabr(
                    forward, strikes, vols, expiry,
                    beta=beta, vol_type="lognormal"
                )
                smile.sabr_params = sabr_params
            except (ValueError, RuntimeError) as e:
                logger.debug(f"SABR calibration failed for {contract}, using spline: {e}")
                smile.interpolator = interpolate.CubicSpline(
                    strikes, vols, bc_type='natural'
                )
        elif len(strikes) >= 2:
            smile.interpolator = interpolate.CubicSpline(
                strikes, vols, bc_type='natural'
            )

        self._smiles[ticker] = smile

        if contract not in self._contracts:
            self._contracts.append(contract)
            self._contracts.sort(key=lambda c: (c.year, c.month))

    def add_atm_vol(
        self,
        contract: ContractMonth,
        vol: float,
        forward: float,
    ) -> None:
        """
        Add ATM volatility for contract.

        Args:
            contract: Contract month
            vol: ATM volatility
            forward: Forward price
        """
        expiry = contract.to_expiry(self.reference_date)
        ticker = contract.ticker

        self._forwards[ticker] = forward

        smile = CommoditySmile(
            contract=contract,
            expiry=expiry,
            forward=forward,
            strikes=np.array([forward]),
            vols=np.array([vol]),
        )
        self._smiles[ticker] = smile

        if contract not in self._contracts:
            self._contracts.append(contract)
            self._contracts.sort(key=lambda c: (c.year, c.month))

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
            forward: Forward price

        Returns:
            Implied volatility
        """
        # Find contract(s) for this expiry
        contract_lo, contract_hi = self._find_contract_bracket(expiry)

        if contract_lo is None and contract_hi is None:
            return 0.0

        # Get vol from surrounding contracts
        if contract_lo is not None:
            ticker_lo = contract_lo.ticker
            exp_lo = contract_lo.to_expiry(self.reference_date)
            vol_lo = self._smiles[ticker_lo].get_vol(strike) if ticker_lo in self._smiles else 0.0
        else:
            vol_lo = None
            exp_lo = None

        if contract_hi is not None:
            ticker_hi = contract_hi.ticker
            exp_hi = contract_hi.to_expiry(self.reference_date)
            vol_hi = self._smiles[ticker_hi].get_vol(strike) if ticker_hi in self._smiles else 0.0
        else:
            vol_hi = None
            exp_hi = None

        # Interpolate
        if vol_lo is not None and vol_hi is not None and exp_lo != exp_hi:
            # Linear interpolation in vol space (or variance if preferred)
            w = (expiry - exp_lo) / (exp_hi - exp_lo)
            vol = vol_lo * (1 - w) + vol_hi * w
        elif vol_lo is not None:
            vol = vol_lo
        elif vol_hi is not None:
            vol = vol_hi
        else:
            vol = 0.0

        # Apply Samuelson effect
        vol = self._apply_samuelson(vol, expiry)

        return vol

    def get_vol_by_contract(
        self,
        contract: ContractMonth,
        strike: float,
    ) -> float:
        """
        Get volatility for specific contract.

        Args:
            contract: Contract month
            strike: Strike price

        Returns:
            Implied volatility
        """
        ticker = contract.ticker
        if ticker in self._smiles:
            return self._smiles[ticker].get_vol(strike)
        return 0.0

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        # Find nearest contract
        contract = self._find_nearest_contract(expiry)
        if contract is None:
            return 0.0

        ticker = contract.ticker
        if ticker in self._smiles:
            vol = self._smiles[ticker].atm_vol()
            return self._apply_samuelson(vol, expiry)

        return 0.0

    def atm_vol_by_contract(self, contract: ContractMonth) -> float:
        """Get ATM volatility for contract."""
        ticker = contract.ticker
        if ticker in self._smiles:
            return self._smiles[ticker].atm_vol()
        return 0.0

    def _apply_samuelson(self, vol: float, expiry: float) -> float:
        """
        Apply Samuelson effect to volatility.

        σ(t,T) = σ_long * exp(-α * (T - t))

        Vol increases as contract approaches expiry.
        """
        if self.samuelson_alpha > 0 and expiry > 0:
            return vol * np.exp(-self.samuelson_alpha * expiry)
        return vol

    def _apply_seasonality(self, vol: float, month: int) -> float:
        """Apply seasonal adjustment to volatility."""
        if month in self.seasonal_factors:
            return vol * self.seasonal_factors[month]
        return vol

    def _find_contract_bracket(
        self,
        expiry: float,
    ) -> Tuple[Optional[ContractMonth], Optional[ContractMonth]]:
        """Find contracts bracketing expiry."""
        if not self._contracts:
            return None, None

        for i, contract in enumerate(self._contracts):
            exp = contract.to_expiry(self.reference_date)
            if exp >= expiry:
                if i == 0:
                    return contract, contract
                return self._contracts[i - 1], contract

        return self._contracts[-1], self._contracts[-1]

    def _find_nearest_contract(self, expiry: float) -> Optional[ContractMonth]:
        """Find nearest contract to expiry."""
        if not self._contracts:
            return None

        min_diff = float('inf')
        nearest = None
        for contract in self._contracts:
            exp = contract.to_expiry(self.reference_date)
            diff = abs(exp - expiry)
            if diff < min_diff:
                min_diff = diff
                nearest = contract

        return nearest

    def smile(
        self,
        contract: ContractMonth,
        strikes: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get volatility smile for contract.

        Args:
            contract: Contract month
            strikes: Strike grid

        Returns:
            Strike -> vol mapping
        """
        ticker = contract.ticker
        if ticker not in self._smiles:
            return {}

        smile = self._smiles[ticker]
        forward = smile.forward

        if strikes is None:
            strikes = [forward * m for m in [0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]]

        return {k: smile.get_vol(k) for k in strikes}

    def term_structure(self) -> Dict[str, float]:
        """Get ATM volatility by contract."""
        result = {}
        for contract in self._contracts:
            ticker = contract.ticker
            if ticker in self._smiles:
                result[ticker] = self._smiles[ticker].atm_vol()
        return result

    @property
    def contracts(self) -> List[ContractMonth]:
        """Available contracts."""
        return self._contracts


def spread_option_vol(
    vol1: float,
    vol2: float,
    correlation: float,
    weight1: float = 1.0,
    weight2: float = 1.0,
) -> float:
    """
    Calculate spread option volatility.

    For spread S = w1*F1 - w2*F2:
    σ²_spread = w1²σ1²F1² + w2²σ2²F2² - 2*w1*w2*ρ*σ1*σ2*F1*F2

    Simplified for ATM (F1 ≈ F2):
    σ_spread ≈ √(σ1² + σ2² - 2*ρ*σ1*σ2)

    Args:
        vol1: Volatility of first leg
        vol2: Volatility of second leg
        correlation: Correlation between legs
        weight1: Weight of first leg
        weight2: Weight of second leg

    Returns:
        Spread volatility
    """
    var = (weight1**2 * vol1**2 +
           weight2**2 * vol2**2 -
           2 * weight1 * weight2 * correlation * vol1 * vol2)

    return np.sqrt(max(var, 0.0))


def calendar_spread_vol(
    vol_near: float,
    vol_far: float,
    correlation: float,
) -> float:
    """
    Calculate calendar spread volatility.

    For calendar spread = F_far - F_near

    Args:
        vol_near: Near contract volatility
        vol_far: Far contract volatility
        correlation: Term correlation

    Returns:
        Calendar spread volatility
    """
    return spread_option_vol(vol_near, vol_far, correlation)


# Pre-defined seasonality patterns

NATURAL_GAS_SEASONALITY = {
    1: 1.15,   # January - high winter
    2: 1.10,   # February
    3: 1.00,   # March - shoulder
    4: 0.90,   # April - low shoulder
    5: 0.85,   # May
    6: 0.90,   # June - summer demand
    7: 0.95,   # July
    8: 0.95,   # August
    9: 0.95,   # September - injection season
    10: 1.00,  # October
    11: 1.05,  # November - winter prep
    12: 1.10,  # December - winter
}

HEATING_OIL_SEASONALITY = {
    1: 1.10,   # Winter heating demand
    2: 1.05,
    3: 0.95,
    4: 0.90,
    5: 0.90,
    6: 0.90,
    7: 0.95,
    8: 0.95,
    9: 1.00,
    10: 1.05,
    11: 1.10,
    12: 1.10,
}

CORN_SEASONALITY = {
    1: 0.95,
    2: 0.95,
    3: 1.00,   # Planting uncertainty
    4: 1.05,
    5: 1.10,   # Weather premium
    6: 1.15,   # Peak growing season
    7: 1.10,
    8: 1.00,   # Harvest clarity
    9: 0.95,   # Harvest
    10: 0.90,
    11: 0.90,
    12: 0.90,
}


def build_energy_vol_surface(
    reference_date: date,
    contracts: List[ContractMonth],
    atm_vols: List[float],
    forwards: List[float],
    samuelson_alpha: float = 0.1,
    seasonal_factors: Optional[Dict[int, float]] = None,
) -> CommodityVolSurface:
    """
    Build energy commodity vol surface.

    Args:
        reference_date: Valuation date
        contracts: List of contract months
        atm_vols: ATM volatilities by contract
        forwards: Forward prices by contract
        samuelson_alpha: Samuelson decay rate
        seasonal_factors: Seasonal adjustments

    Returns:
        CommodityVolSurface
    """
    surface = CommodityVolSurface(
        reference_date=reference_date,
        commodity_type=CommodityVolType.ENERGY,
        samuelson_alpha=samuelson_alpha,
        seasonal_factors=seasonal_factors,
    )

    for contract, vol, fwd in zip(contracts, atm_vols, forwards):
        surface.add_atm_vol(contract, vol, fwd)

    return surface


def sample_wti_surface(reference_date: date) -> CommodityVolSurface:
    """Create sample WTI crude oil vol surface."""
    # Generate next 12 months of contracts
    contracts = []
    year = reference_date.year
    month = reference_date.month

    for i in range(12):
        m = (month + i - 1) % 12 + 1
        y = year + (month + i - 1) // 12
        contracts.append(ContractMonth(year=y, month=m))

    # Sample ATM vols (slight backwardation in vol)
    base_vol = 0.35
    atm_vols = [base_vol * (1 - 0.02 * i) for i in range(12)]

    # Sample forwards (slight backwardation)
    spot = 75.0
    forwards = [spot * (1 - 0.005 * i) for i in range(12)]

    return build_energy_vol_surface(
        reference_date=reference_date,
        contracts=contracts,
        atm_vols=atm_vols,
        forwards=forwards,
        samuelson_alpha=0.1,
    )
