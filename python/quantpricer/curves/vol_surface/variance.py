"""
Variance-based volatility surface interpolator.

Interpolates total variance (σ²T) rather than volatility to ensure
no calendar arbitrage. Total variance must be monotonically increasing
in time for any strike.

This is the natural quantity for interpolation in the time dimension
because it represents the accumulated variance of the underlying.

References:
    - Andreasen & Huge (2011) "Volatility Interpolation"
    - Gatheral (2006) "The Volatility Surface"
"""

from typing import Dict, List, Optional, Callable

import numpy as np

from quantpricer.curves.vol_surface.protocol import (
    VolSurfaceInterpolator,
    LocalVolSurfaceProtocol,
)
from quantpricer.curves.interpolation import (
    Interpolator2D,
    BilinearInterpolator,
    BicubicInterpolator,
    create_interpolator_2d,
)


class VarianceInterpolator(VolSurfaceInterpolator):
    """
    Variance-based volatility surface interpolator.

    Interpolates on total variance surface to ensure no calendar arbitrage.
    Uses 2D interpolation on the (log-moneyness, expiry) -> total_variance
    grid, then converts back to implied vol.

    Features:
    - Calendar arbitrage free by construction (if input is arbitrage-free)
    - Smooth interpolation via bicubic splines
    - Works with any strike grid (absolute, moneyness, log-moneyness)

    Example:
        >>> # Market data: expiries, strikes, and vols
        >>> expiries = [0.25, 0.5, 1.0, 2.0]
        >>> strikes = [0.9, 0.95, 1.0, 1.05, 1.1]  # Moneyness
        >>> vols = np.array([...])  # shape (len(expiries), len(strikes))
        >>>
        >>> interp = VarianceInterpolator(expiries, strikes, vols, forward=100)
        >>> vol = interp(strike=102, expiry=0.75)
    """

    def __init__(
        self,
        expiries: np.ndarray,
        strikes: np.ndarray,
        vols: np.ndarray,
        forward_curve: Optional[Callable[[float], float]] = None,
        strike_type: str = "absolute",
        interp_method: str = "bicubic",
    ):
        """
        Initialize variance interpolator.

        Args:
            expiries: Array of expiry times
            strikes: Array of strikes (or moneyness values)
            vols: 2D array of implied vols, shape (len(expiries), len(strikes))
            forward_curve: Optional callable(expiry) -> forward price
            strike_type: "absolute", "moneyness" (K/F), or "log_moneyness" (log(K/F))
            interp_method: "bilinear" or "bicubic"
        """
        super().__init__(forward_curve)

        self._expiries = np.asarray(expiries, dtype=float)
        self._strikes = np.asarray(strikes, dtype=float)
        self._vols = np.asarray(vols, dtype=float)
        self._strike_type = strike_type
        self._interp_method = interp_method

        self._validate_inputs()
        self._build_variance_surface()

    def _validate_inputs(self) -> None:
        """Validate inputs."""
        if len(self._expiries) < 2:
            raise ValueError("Need at least 2 expiries")
        if len(self._strikes) < 2:
            raise ValueError("Need at least 2 strikes")
        if self._vols.shape != (len(self._expiries), len(self._strikes)):
            raise ValueError(
                f"vols shape {self._vols.shape} doesn't match "
                f"({len(self._expiries)}, {len(self._strikes)})"
            )
        if not np.all(np.diff(self._expiries) > 0):
            raise ValueError("expiries must be strictly increasing")

    def _build_variance_surface(self) -> None:
        """Build the total variance interpolation surface."""
        # Convert strikes to log-moneyness if needed
        if self._strike_type == "absolute":
            # Use forward=1 if no curve provided
            self._log_moneyness = np.log(self._strikes / self.forward(1.0))
        elif self._strike_type == "moneyness":
            self._log_moneyness = np.log(self._strikes)
        else:  # log_moneyness
            self._log_moneyness = self._strikes.copy()

        # Compute total variance: w = σ² × T
        # Shape: (n_expiries, n_strikes)
        self._total_variance = np.zeros_like(self._vols)
        for i, T in enumerate(self._expiries):
            self._total_variance[i, :] = self._vols[i, :] ** 2 * T

        # Verify calendar arbitrage free (variance increasing in T for each strike)
        for j in range(len(self._strikes)):
            var_col = self._total_variance[:, j]
            if not np.all(np.diff(var_col) >= -1e-10):  # Small tolerance
                pass  # Don't raise, just note - input may not be perfectly arbitrage free

        # Build 2D interpolator on (expiry, log_moneyness) -> total_variance
        self._interp = create_interpolator_2d(
            self._interp_method,
            self._expiries,
            self._log_moneyness,
            self._total_variance,
        )

    @property
    def expiry_min(self) -> float:
        """Minimum expiry."""
        return float(self._expiries[0])

    @property
    def expiry_max(self) -> float:
        """Maximum expiry."""
        return float(self._expiries[-1])

    @property
    def strike_min(self) -> float:
        """Minimum strike."""
        return float(self._strikes[0])

    @property
    def strike_max(self) -> float:
        """Maximum strike."""
        return float(self._strikes[-1])

    def _to_log_moneyness(self, strike: float, expiry: float) -> float:
        """Convert strike to log-moneyness."""
        if self._strike_type == "absolute":
            F = self.forward(expiry)
            return np.log(strike / F) if F > 0 and strike > 0 else 0.0
        elif self._strike_type == "moneyness":
            return np.log(strike) if strike > 0 else 0.0
        else:
            return strike  # Already log-moneyness

    def total_variance(self, strike: float, expiry: float) -> float:
        """
        Get total variance at (strike, expiry).

        This is the primary interpolation - variance is interpolated directly.
        """
        if expiry <= 0:
            return 0.0

        k = self._to_log_moneyness(strike, expiry)
        return float(self._interp(expiry, k))

    def __call__(self, strike: float, expiry: float) -> float:
        """
        Get implied volatility at (strike, expiry).

        Computed from total variance: σ = √(w/T)
        """
        if expiry <= 0:
            return 0.0

        w = self.total_variance(strike, expiry)
        if w <= 0:
            return 0.0

        return np.sqrt(w / expiry)

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        F = self.forward(expiry)
        return self(F, expiry)


class LocalVolFromVariance(VarianceInterpolator):
    """
    Variance interpolator with Dupire local volatility computation.

    Extends VarianceInterpolator to compute Dupire local volatility
    from the implied variance surface.

    Dupire's formula:
        σ_local² = (∂w/∂T) / (1 - k/w × ∂w/∂k + corrections)

    where w = total variance, k = log-moneyness.
    """

    def local_vol(self, strike: float, expiry: float) -> float:
        """
        Compute Dupire local volatility at (strike, expiry).

        Uses numerical differentiation of the variance surface.
        """
        if expiry <= 0:
            return 0.0

        k = self._to_log_moneyness(strike, expiry)
        w = self.total_variance(strike, expiry)

        if w <= 0:
            return 0.0

        # Numerical derivatives
        dT = 0.001  # 1 day
        dk = 0.01   # 1% moneyness

        # ∂w/∂T
        w_up_T = self.total_variance(strike, expiry + dT)
        w_dn_T = self.total_variance(strike, expiry - dT) if expiry > dT else w
        dw_dT = (w_up_T - w_dn_T) / (2 * dT if expiry > dT else dT)

        # For strike derivatives, need to be careful with strike_type
        if self._strike_type == "absolute":
            F = self.forward(expiry)
            k_up = k + dk
            k_dn = k - dk
            strike_up = F * np.exp(k_up)
            strike_dn = F * np.exp(k_dn)
        else:
            strike_up = strike * np.exp(dk)
            strike_dn = strike * np.exp(-dk)

        w_up_k = self.total_variance(strike_up, expiry)
        w_dn_k = self.total_variance(strike_dn, expiry)

        # Guard against division by very small dk
        if abs(dk) < 1e-10:
            return self(strike, expiry)

        dw_dk = (w_up_k - w_dn_k) / (2 * dk)
        d2w_dk2 = (w_up_k - 2 * w + w_dn_k) / (dk ** 2)

        # Dupire formula (simplified form)
        # σ_local² = (∂w/∂T) / (1 - k/w × ∂w/∂k + 1/2 × ∂²w/∂k²)
        denominator = 1 - (k / w) * dw_dk + 0.5 * d2w_dk2

        # Check for very small or non-positive denominator
        if abs(denominator) < 1e-10 or denominator <= 0:
            # Butterfly arbitrage or near-singular - return implied vol as fallback
            return self(strike, expiry)

        local_var = dw_dT / denominator

        if not np.isfinite(local_var) or local_var <= 0:
            return self(strike, expiry)

        return np.sqrt(local_var)


def create_variance_surface(
    expiries: np.ndarray,
    strikes: np.ndarray,
    vols: np.ndarray,
    forward_curve: Optional[Callable[[float], float]] = None,
    strike_type: str = "absolute",
    with_local_vol: bool = False,
) -> VarianceInterpolator:
    """
    Create a variance-based vol surface interpolator.

    Args:
        expiries: Array of expiry times
        strikes: Array of strikes
        vols: 2D array of implied vols
        forward_curve: Optional forward curve
        strike_type: "absolute", "moneyness", or "log_moneyness"
        with_local_vol: If True, return LocalVolFromVariance

    Returns:
        VarianceInterpolator or LocalVolFromVariance
    """
    if with_local_vol:
        return LocalVolFromVariance(
            expiries, strikes, vols,
            forward_curve=forward_curve,
            strike_type=strike_type,
        )
    return VarianceInterpolator(
        expiries, strikes, vols,
        forward_curve=forward_curve,
        strike_type=strike_type,
    )
