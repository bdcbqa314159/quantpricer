"""
SABR volatility surface interpolator.

Uses calibrated SABR parameters per expiry slice to interpolate vol smiles.
SABR is particularly good for capturing smile dynamics and is the market
standard for interest rate and FX options.

References:
    - Hagan et al. (2002) "Managing Smile Risk"
    - West (2005) "Calibration of the SABR Model"
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Callable

import numpy as np

from quantpricer.curves.vol_surface.protocol import VolSurfaceInterpolator
from quantpricer.numerics.volatility.sabr import (
    sabr_implied_vol,
    sabr_atm_vol,
    shifted_sabr_implied_vol,
    shifted_sabr_atm_vol,
)


@dataclass(frozen=True)
class SABRSliceParams:
    """
    SABR parameters for a single expiry slice.

    SABR dynamics:
        dF = σ * F^β dW_1
        dσ = α * σ dW_2
        dW_1 * dW_2 = ρ dt
    """
    expiry: float
    forward: float
    alpha: float  # Vol of vol
    beta: float   # CEV exponent (0=normal, 1=lognormal)
    rho: float    # Correlation between F and σ
    nu: float     # Initial vol (σ_0)
    shift: float = 0.0  # Shift for negative rates

    def __post_init__(self):
        """Validate parameters."""
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if not 0 <= self.beta <= 1:
            raise ValueError(f"beta must be in [0, 1], got {self.beta}")
        if not -1 < self.rho < 1:
            raise ValueError(f"rho must be in (-1, 1), got {self.rho}")
        if self.nu <= 0:
            raise ValueError(f"nu must be positive, got {self.nu}")
        if self.shift < 0:
            raise ValueError(f"shift must be non-negative, got {self.shift}")

    def implied_vol(self, strike: float, model_type: str = "lognormal") -> float:
        """
        Get implied vol at strike.

        Args:
            strike: Strike price/rate
            model_type: "lognormal" or "normal"

        Returns:
            Implied volatility
        """
        if self.shift > 0:
            return shifted_sabr_implied_vol(
                self.forward, strike, self.expiry,
                self.alpha, self.beta, self.rho, self.nu,
                shift=self.shift,
                model_type=model_type,
            )
        return sabr_implied_vol(
            self.forward, strike, self.expiry,
            self.alpha, self.beta, self.rho, self.nu,
            model_type=model_type,
        )

    def atm_vol(self, model_type: str = "lognormal") -> float:
        """Get ATM volatility."""
        if self.shift > 0:
            return shifted_sabr_atm_vol(
                self.forward, self.expiry,
                self.alpha, self.beta, self.rho, self.nu,
                shift=self.shift,
                model_type=model_type,
            )
        return sabr_atm_vol(
            self.forward, self.expiry,
            self.alpha, self.beta, self.rho, self.nu,
            model_type=model_type,
        )


class SABRSmileInterpolator(VolSurfaceInterpolator):
    """
    SABR volatility surface interpolator.

    Uses calibrated SABR parameters at each expiry slice.
    Interpolation between expiries is done on parameters with
    appropriate weighting.

    Features:
    - Captures smile dynamics through α (vol of vol)
    - Handles negative rates via shifted SABR
    - Per-expiry forward rates
    - Normal or lognormal output

    Example:
        >>> slices = [
        ...     SABRSliceParams(expiry=1.0, forward=0.03, alpha=0.3, beta=0.5,
        ...                    rho=-0.2, nu=0.2),
        ...     SABRSliceParams(expiry=5.0, forward=0.035, alpha=0.25, beta=0.5,
        ...                    rho=-0.15, nu=0.18),
        ... ]
        >>> interp = SABRSmileInterpolator(slices)
        >>> vol = interp(strike=0.04, expiry=3.0)
    """

    def __init__(
        self,
        slices: List[SABRSliceParams],
        model_type: str = "lognormal",
    ):
        """
        Initialize SABR smile interpolator.

        Args:
            slices: List of SABRSliceParams for each expiry
            model_type: "lognormal" (Black) or "normal" (Bachelier)
        """
        # Use forward from slices directly
        super().__init__(forward_curve=None)

        if not slices:
            raise ValueError("Must provide at least one SABR slice")

        # Sort by expiry
        self._slices = sorted(slices, key=lambda s: s.expiry)
        self._expiries = np.array([s.expiry for s in self._slices])
        self._model_type = model_type

        # Build forward lookup
        self._forwards = {s.expiry: s.forward for s in self._slices}

    @property
    def expiry_min(self) -> float:
        """Minimum expiry in the surface."""
        return float(self._expiries[0])

    @property
    def expiry_max(self) -> float:
        """Maximum expiry in the surface."""
        return float(self._expiries[-1])

    @property
    def slices(self) -> List[SABRSliceParams]:
        """SABR slices."""
        return self._slices

    @property
    def model_type(self) -> str:
        """Model type (lognormal or normal)."""
        return self._model_type

    def forward(self, expiry: float) -> float:
        """Get forward at expiry (interpolated if needed)."""
        # Exact match
        if expiry in self._forwards:
            return self._forwards[expiry]

        # Single slice
        if len(self._slices) == 1:
            return self._slices[0].forward

        # Interpolate
        return float(np.interp(
            expiry,
            self._expiries,
            [s.forward for s in self._slices]
        ))

    def _get_slice(self, expiry: float) -> SABRSliceParams:
        """Get or interpolate SABR slice at expiry."""
        # Exact match
        for s in self._slices:
            if abs(s.expiry - expiry) < 1e-10:
                return s

        # Single slice - use it for all expiries
        if len(self._slices) == 1:
            s = self._slices[0]
            return SABRSliceParams(
                expiry=expiry,
                forward=s.forward,
                alpha=s.alpha,
                beta=s.beta,
                rho=s.rho,
                nu=s.nu,
                shift=s.shift,
            )

        # Interpolate parameters
        idx = np.searchsorted(self._expiries, expiry)
        if idx == 0:
            s = self._slices[0]
            return SABRSliceParams(
                expiry=expiry,
                forward=s.forward,
                alpha=s.alpha,
                beta=s.beta,
                rho=s.rho,
                nu=s.nu,
                shift=s.shift,
            )
        if idx >= len(self._slices):
            s = self._slices[-1]
            return SABRSliceParams(
                expiry=expiry,
                forward=s.forward,
                alpha=s.alpha,
                beta=s.beta,
                rho=s.rho,
                nu=s.nu,
                shift=s.shift,
            )

        # Linear interpolation
        t0, t1 = self._expiries[idx - 1], self._expiries[idx]
        s0, s1 = self._slices[idx - 1], self._slices[idx]
        w = (expiry - t0) / (t1 - t0)

        return SABRSliceParams(
            expiry=expiry,
            forward=s0.forward * (1 - w) + s1.forward * w,
            alpha=s0.alpha * (1 - w) + s1.alpha * w,
            beta=s0.beta * (1 - w) + s1.beta * w,
            rho=s0.rho * (1 - w) + s1.rho * w,
            nu=s0.nu * (1 - w) + s1.nu * w,
            shift=s0.shift * (1 - w) + s1.shift * w,
        )

    def __call__(self, strike: float, expiry: float) -> float:
        """
        Get implied volatility at (strike, expiry).

        Args:
            strike: Strike price/rate
            expiry: Time to expiry

        Returns:
            Implied volatility
        """
        if expiry <= 0:
            return 0.0

        slice_params = self._get_slice(expiry)
        return slice_params.implied_vol(strike, self._model_type)

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        if expiry <= 0:
            return 0.0

        slice_params = self._get_slice(expiry)
        return slice_params.atm_vol(self._model_type)

    def smile_params(self, expiry: float) -> SABRSliceParams:
        """Get SABR parameters at expiry (interpolated if needed)."""
        return self._get_slice(expiry)
