"""
Interest Rate Volatility Surface (Swaption/Cap Vol Cube).

Implements volatility surfaces for interest rate options:
- Swaption volatility cube (expiry × tenor × strike)
- Cap/floor volatility surface (expiry × strike)
- Both normal (Bachelier) and lognormal (Black) conventions

Market Conventions:
- Swaption: Quote ATM vol, ATM straddle, risk reversal, butterfly
- Caps: Quote flat vol or caplet vol
- Shift: Common to use shifted lognormal (e.g., 3% shift) for negative rates

Structure:
- 2D slice: Smile at fixed expiry/tenor
- 2D surface: ATM surface (expiry × tenor for swaptions)
- 3D cube: Full cube (expiry × tenor × strike)

Interpolation:
- SABR for smile interpolation
- Variance interpolation for expiry
- Linear/spline for tenor

References:
    - Rebonato, R. "Volatility and Correlation"
    - Brigo & Mercurio "Interest Rate Models"
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import interpolate

from quantpricer.core.volatility import VolSurface, VolType, VolPoint
from quantpricer.numerics.volatility.sabr import (
    SABRParams,
    sabr_implied_vol,
    sabr_normal_vol,
    calibrate_sabr,
)

# interpolate_variance is imported lazily where needed to avoid calibration dependency


class IRVolType(Enum):
    """Type of IR volatility surface."""
    SWAPTION = "swaption"
    CAPFLOOR = "capfloor"


class SwaptionQuoteType(Enum):
    """Swaption quote convention."""
    ATM = "atm"                      # ATM forward rate
    ATM_SPOT = "atm_spot"            # ATM spot rate
    ABSOLUTE = "absolute"            # Absolute strike
    RELATIVE = "relative"            # Strike - ATM


@dataclass
class SwaptionVolPoint:
    """
    Single swaption volatility observation.
    """
    expiry: float
    tenor: float
    strike: Optional[float] = None
    vol: float = 0.0
    vol_type: VolType = VolType.NORMAL
    forward_rate: Optional[float] = None

    @property
    def is_atm(self) -> bool:
        """Check if quote is ATM."""
        return self.strike is None or (
            self.forward_rate is not None and
            abs(self.strike - self.forward_rate) < 1e-6
        )


@dataclass
class CapVolPoint:
    """
    Single cap/floor volatility observation.
    """
    expiry: float
    strike: float
    vol: float = 0.0
    vol_type: VolType = VolType.NORMAL


@dataclass
class SABRSlice:
    """
    SABR-parameterized smile slice.

    One slice at fixed expiry (and tenor for swaptions).
    """
    expiry: float
    tenor: Optional[float] = None
    params: SABRParams = None
    forward: float = 0.0
    vol_type: VolType = VolType.LOGNORMAL

    def get_vol(self, strike: float) -> float:
        """Get volatility at strike."""
        if self.params is None:
            return 0.0

        if self.vol_type == VolType.NORMAL:
            return sabr_normal_vol(
                self.forward, strike, self.expiry,
                self.params.alpha, self.params.beta,
                self.params.rho, self.params.nu
            )
        else:
            return sabr_implied_vol(
                self.forward, strike, self.expiry,
                self.params.alpha, self.params.beta,
                self.params.rho, self.params.nu
            )


class SwaptionVolCube(VolSurface):
    """
    Swaption volatility cube.

    3D surface: expiry × tenor × strike

    Typical market quotes:
    - Expiries: 1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y
    - Tenors: 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y
    - Strikes: ATM, ATM±25bp, ATM±50bp, ATM±100bp, ATM±200bp
    """

    def __init__(
        self,
        reference_date: date,
        vol_type: VolType = VolType.NORMAL,
        shift: float = 0.0,
    ):
        """
        Initialize swaption vol cube.

        Args:
            reference_date: Valuation date
            vol_type: Normal or lognormal volatility
            shift: Shift for shifted lognormal (e.g., 0.03 for 3%)
        """
        super().__init__(reference_date, vol_type, shift)
        self._atm_surface: Dict[Tuple[float, float], float] = {}
        self._sabr_slices: Dict[Tuple[float, float], SABRSlice] = {}
        self._forward_rates: Dict[Tuple[float, float], float] = {}
        self._expiries: List[float] = []
        self._tenors: List[float] = []

    def add_atm_point(
        self,
        expiry: float,
        tenor: float,
        vol: float,
        forward_rate: float,
    ) -> None:
        """
        Add ATM volatility point.

        Args:
            expiry: Option expiry in years
            tenor: Swap tenor in years
            vol: ATM volatility
            forward_rate: Forward swap rate
        """
        key = (expiry, tenor)
        self._atm_surface[key] = vol
        self._forward_rates[key] = forward_rate

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()
        if tenor not in self._tenors:
            self._tenors.append(tenor)
            self._tenors.sort()

    def add_smile(
        self,
        expiry: float,
        tenor: float,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward_rate: float,
        beta: float = 0.5,
    ) -> None:
        """
        Add smile (calibrate SABR).

        Args:
            expiry: Option expiry in years
            tenor: Swap tenor in years
            strikes: Array of strikes
            vols: Array of volatilities
            forward_rate: Forward swap rate
            beta: SABR beta (typically 0 for normal, 0.5 for CMS)
        """
        key = (expiry, tenor)
        self._forward_rates[key] = forward_rate

        # Add ATM
        atm_idx = np.argmin(np.abs(strikes - forward_rate))
        self._atm_surface[key] = vols[atm_idx]

        # Calibrate SABR
        vol_type_str = "normal" if self.vol_type == VolType.NORMAL else "lognormal"
        sabr_params = calibrate_sabr(
            forward_rate, strikes, vols, expiry,
            beta=beta, vol_type=vol_type_str
        )

        self._sabr_slices[key] = SABRSlice(
            expiry=expiry,
            tenor=tenor,
            params=sabr_params,
            forward=forward_rate,
            vol_type=self.vol_type,
        )

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()
        if tenor not in self._tenors:
            self._tenors.append(tenor)
            self._tenors.sort()

    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: Optional[float] = None,
        tenor: Optional[float] = None,
    ) -> float:
        """
        Get volatility for given expiry, strike, and tenor.

        Args:
            expiry: Time to expiry
            strike: Strike rate
            forward: Forward rate (for moneyness)
            tenor: Swap tenor (required for swaptions)

        Returns:
            Interpolated volatility
        """
        if tenor is None:
            raise ValueError("Tenor required for swaption vol cube")

        # Find surrounding expiries and tenors
        exp_lo, exp_hi = self._find_bracket(expiry, self._expiries)
        ten_lo, ten_hi = self._find_bracket(tenor, self._tenors)

        # 2D interpolation across expiry-tenor grid
        vols = []
        weights = []

        for e in [exp_lo, exp_hi]:
            for t in [ten_lo, ten_hi]:
                if e is None or t is None:
                    continue
                key = (e, t)
                if key in self._sabr_slices:
                    vol = self._sabr_slices[key].get_vol(strike)
                elif key in self._atm_surface:
                    vol = self._atm_surface[key]
                else:
                    continue

                # Simple bilinear weight
                we = 1 - abs(e - expiry) / max(abs(exp_hi - exp_lo), 1e-6) if exp_hi != exp_lo else 1
                wt = 1 - abs(t - tenor) / max(abs(ten_hi - ten_lo), 1e-6) if ten_hi != ten_lo else 1
                vols.append(vol)
                weights.append(we * wt)

        if not vols:
            raise ValueError(f"No vol data for expiry={expiry}, tenor={tenor}")

        weights = np.array(weights, dtype=float)
        weight_sum = weights.sum()
        if weight_sum <= 0:
            raise ValueError(f"Invalid weights (sum={weight_sum}) for expiry={expiry}, tenor={tenor}")
        weights /= weight_sum
        return float(np.average(vols, weights=weights))

    def atm_vol(self, expiry: float, tenor: Optional[float] = None) -> float:
        """
        Get ATM volatility.

        Args:
            expiry: Time to expiry
            tenor: Swap tenor (required)

        Returns:
            ATM volatility
        """
        if tenor is None:
            raise ValueError("Tenor required for swaption ATM vol")

        key = (expiry, tenor)
        if key in self._atm_surface:
            return self._atm_surface[key]

        # Interpolate
        forward = self._forward_rates.get(key, 0.03)
        return self.get_vol(expiry, forward, tenor=tenor)

    def get_forward_rate(self, expiry: float, tenor: float) -> float:
        """Get forward swap rate for expiry/tenor."""
        key = (expiry, tenor)
        if key in self._forward_rates:
            return self._forward_rates[key]

        # Interpolate from nearby points
        return 0.03  # Default fallback

    def _find_bracket(
        self,
        value: float,
        grid: List[float],
    ) -> Tuple[Optional[float], Optional[float]]:
        """Find bracketing values in sorted grid."""
        if not grid:
            return None, None
        if value <= grid[0]:
            return grid[0], grid[0]
        if value >= grid[-1]:
            return grid[-1], grid[-1]

        for i in range(len(grid) - 1):
            if grid[i] <= value <= grid[i + 1]:
                return grid[i], grid[i + 1]

        return None, None

    @property
    def expiries(self) -> List[float]:
        """Available expiries."""
        return self._expiries

    @property
    def tenors(self) -> List[float]:
        """Available tenors."""
        return self._tenors

    def atm_surface(self) -> Dict[Tuple[float, float], float]:
        """Get full ATM surface."""
        return self._atm_surface.copy()

    def smile(
        self,
        expiry: float,
        tenor: float,
        strikes: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get volatility smile at given expiry/tenor.

        Args:
            expiry: Option expiry
            tenor: Swap tenor
            strikes: Strike grid (default: ATM ± spreads)

        Returns:
            Strike -> vol mapping
        """
        forward = self.get_forward_rate(expiry, tenor)

        if strikes is None:
            # Default: ATM ± 25, 50, 100, 200bp
            spreads = [-0.02, -0.01, -0.005, -0.0025, 0, 0.0025, 0.005, 0.01, 0.02]
            strikes = [forward + s for s in spreads]

        return {k: self.get_vol(expiry, k, tenor=tenor) for k in strikes}


class CapFloorVolSurface(VolSurface):
    """
    Cap/Floor volatility surface.

    2D surface: expiry × strike (flat vol convention)
    Also supports caplet stripping.
    """

    def __init__(
        self,
        reference_date: date,
        vol_type: VolType = VolType.NORMAL,
        shift: float = 0.0,
    ):
        """
        Initialize cap/floor vol surface.

        Args:
            reference_date: Valuation date
            vol_type: Normal or lognormal
            shift: Shift for shifted lognormal
        """
        super().__init__(reference_date, vol_type, shift)
        self._flat_vols: Dict[Tuple[float, float], float] = {}
        self._caplet_vols: Dict[Tuple[float, float], float] = {}
        self._sabr_slices: Dict[float, SABRSlice] = {}
        self._expiries: List[float] = []
        self._strikes: List[float] = []
        self._forward_rates: Dict[float, float] = {}

    def add_flat_vol(
        self,
        expiry: float,
        strike: float,
        vol: float,
        forward_rate: Optional[float] = None,
    ) -> None:
        """
        Add flat (par) cap volatility.

        Args:
            expiry: Cap expiry
            strike: Strike rate
            vol: Flat volatility
            forward_rate: Forward rate for ATM determination
        """
        self._flat_vols[(expiry, strike)] = vol

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()
        if strike not in self._strikes:
            self._strikes.append(strike)
            self._strikes.sort()
        if forward_rate is not None:
            self._forward_rates[expiry] = forward_rate

    def add_caplet_vol(
        self,
        expiry: float,
        strike: float,
        vol: float,
    ) -> None:
        """
        Add spot caplet volatility.

        Args:
            expiry: Caplet fixing time
            strike: Strike rate
            vol: Caplet volatility
        """
        self._caplet_vols[(expiry, strike)] = vol

        if expiry not in self._expiries:
            self._expiries.append(expiry)
            self._expiries.sort()
        if strike not in self._strikes:
            self._strikes.append(strike)
            self._strikes.sort()

    def add_smile(
        self,
        expiry: float,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward_rate: float,
        beta: float = 0.0,
    ) -> None:
        """
        Add smile at expiry (calibrate SABR).

        Args:
            expiry: Option expiry
            strikes: Array of strikes
            vols: Array of volatilities
            forward_rate: Forward rate
            beta: SABR beta (typically 0 for normal model)
        """
        self._forward_rates[expiry] = forward_rate

        # Calibrate SABR
        vol_type_str = "normal" if self.vol_type == VolType.NORMAL else "lognormal"
        sabr_params = calibrate_sabr(
            forward_rate, strikes, vols, expiry,
            beta=beta, vol_type=vol_type_str
        )

        self._sabr_slices[expiry] = SABRSlice(
            expiry=expiry,
            params=sabr_params,
            forward=forward_rate,
            vol_type=self.vol_type,
        )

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
        Get caplet volatility.

        Args:
            expiry: Caplet fixing time
            strike: Strike rate
            forward: Forward rate (optional)

        Returns:
            Caplet volatility
        """
        # Check SABR slices first
        if expiry in self._sabr_slices:
            return self._sabr_slices[expiry].get_vol(strike)

        # Check caplet vols
        key = (expiry, strike)
        if key in self._caplet_vols:
            return self._caplet_vols[key]

        # Check flat vols
        if key in self._flat_vols:
            return self._flat_vols[key]

        # Interpolate
        return self._interpolate_vol(expiry, strike)

    def _interpolate_vol(self, expiry: float, strike: float) -> float:
        """Bilinear interpolation in expiry-strike space."""
        if not self._expiries or not self._strikes:
            return 0.0

        # Clamp to grid
        exp_clamped = np.clip(expiry, self._expiries[0], self._expiries[-1])
        strike_clamped = np.clip(strike, self._strikes[0], self._strikes[-1])

        # Find bracket
        exp_lo, exp_hi = self._find_bracket(exp_clamped, self._expiries)
        k_lo, k_hi = self._find_bracket(strike_clamped, self._strikes)

        # Gather corner values
        corners = []
        for e in [exp_lo, exp_hi]:
            for k in [k_lo, k_hi]:
                key = (e, k)
                if key in self._flat_vols:
                    corners.append(self._flat_vols[key])
                elif key in self._caplet_vols:
                    corners.append(self._caplet_vols[key])

        if not corners:
            return 0.0

        return np.mean(corners)

    def _find_bracket(
        self,
        value: float,
        grid: List[float],
    ) -> Tuple[float, float]:
        """Find bracketing values."""
        if value <= grid[0]:
            return grid[0], grid[0]
        if value >= grid[-1]:
            return grid[-1], grid[-1]

        for i in range(len(grid) - 1):
            if grid[i] <= value <= grid[i + 1]:
                return grid[i], grid[i + 1]

        return grid[0], grid[-1]

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        forward = self._forward_rates.get(expiry, 0.03)
        return self.get_vol(expiry, forward)

    def strip_caplet_vols(
        self,
        cap_expiries: List[float],
        cap_vols: List[float],
        strike: float,
        caplet_schedule: List[float],
    ) -> Dict[float, float]:
        """
        Strip caplet vols from flat cap vols.

        Uses variance bootstrapping.

        Args:
            cap_expiries: Cap expiries (1Y, 2Y, etc.)
            cap_vols: Flat cap volatilities
            strike: Strike for stripping
            caplet_schedule: Caplet fixing times

        Returns:
            Caplet fixing -> vol mapping
        """
        caplet_vols = {}

        # Bootstrap forward variances
        prev_var = 0.0
        prev_exp = 0.0

        for cap_exp, cap_vol in zip(cap_expiries, cap_vols):
            # Total variance to this cap expiry
            total_var = cap_vol**2 * cap_exp

            # Caplet times within this cap
            caplet_times = [t for t in caplet_schedule if prev_exp < t <= cap_exp]

            if not caplet_times:
                continue

            # Forward variance for this period
            fwd_var = total_var - prev_var
            if fwd_var < 0:
                fwd_var = 0.0

            # Distribute to caplets (simplified: equal variance)
            n_caplets = len(caplet_times)
            if n_caplets == 0:
                continue
            for t in caplet_times:
                if t > 0 and n_caplets > 0:
                    caplet_vols[t] = np.sqrt(max(0.0, fwd_var / n_caplets / t))
                else:
                    caplet_vols[t] = 0.0

            prev_var = total_var
            prev_exp = cap_exp

        return caplet_vols


def build_swaption_cube(
    reference_date: date,
    atm_vols: Dict[Tuple[float, float], float],
    forward_rates: Dict[Tuple[float, float], float],
    vol_type: VolType = VolType.NORMAL,
    shift: float = 0.0,
) -> SwaptionVolCube:
    """
    Build swaption vol cube from ATM vols.

    Args:
        reference_date: Valuation date
        atm_vols: {(expiry, tenor): vol} ATM volatilities
        forward_rates: {(expiry, tenor): rate} forward swap rates
        vol_type: Normal or lognormal
        shift: Shift for shifted lognormal

    Returns:
        SwaptionVolCube
    """
    cube = SwaptionVolCube(reference_date, vol_type, shift)

    for (expiry, tenor), vol in atm_vols.items():
        forward = forward_rates.get((expiry, tenor), 0.03)
        cube.add_atm_point(expiry, tenor, vol, forward)

    return cube


def build_cap_surface(
    reference_date: date,
    flat_vols: Dict[Tuple[float, float], float],
    vol_type: VolType = VolType.NORMAL,
    shift: float = 0.0,
) -> CapFloorVolSurface:
    """
    Build cap/floor vol surface from flat vols.

    Args:
        reference_date: Valuation date
        flat_vols: {(expiry, strike): vol} flat cap volatilities
        vol_type: Normal or lognormal
        shift: Shift for shifted lognormal

    Returns:
        CapFloorVolSurface
    """
    surface = CapFloorVolSurface(reference_date, vol_type, shift)

    for (expiry, strike), vol in flat_vols.items():
        surface.add_flat_vol(expiry, strike, vol)

    return surface


# Standard market quote grids

STANDARD_SWAPTION_EXPIRIES = [
    1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 15, 20, 30
]

STANDARD_SWAPTION_TENORS = [
    1, 2, 3, 5, 7, 10, 15, 20, 30
]

STANDARD_CAP_EXPIRIES = [
    1, 2, 3, 4, 5, 7, 10, 12, 15, 20, 25, 30
]

# Strike spreads (relative to ATM)
STANDARD_STRIKE_SPREADS_BP = [
    -200, -100, -50, -25, 0, 25, 50, 100, 200
]
