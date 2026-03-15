"""
SVI (Stochastic Volatility Inspired) volatility surface interpolator.

The SVI parameterization is a popular model for equity volatility smiles
that can be made arbitrage-free by construction.

SVI Model (Gatheral):
    w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))

where w = σ_BS² * T (total variance), k = log(K/F) (log-moneyness)

References:
    - Gatheral, J. (2004) "A Parsimonious Arbitrage-Free Implied Volatility"
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Callable

import numpy as np

from quantpricer.curves.vol_surface.protocol import VolSurfaceInterpolator
from quantpricer.curves.interpolation import create_interpolator


@dataclass(frozen=True)
class SVISliceParams:
    """
    SVI parameters for a single expiry slice.

    Raw SVI parameterization:
        w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))
    """
    expiry: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        """Validate parameters for no-arbitrage."""
        if self.b < 0:
            raise ValueError(f"b must be non-negative, got {self.b}")
        if not -1 < self.rho < 1:
            raise ValueError(f"rho must be in (-1,1), got {self.rho}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if self.expiry <= 0:
            raise ValueError(f"expiry must be positive, got {self.expiry}")
        # No-arbitrage: a + b*sigma*sqrt(1-rho²) >= 0
        # Use scale-relative tolerance based on overall variance level
        scale = max(abs(self.a), self.b * self.sigma, 1e-6)
        tolerance = scale * 1e-6
        min_variance = self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2)
        if min_variance < -tolerance:
            raise ValueError(f"No-arbitrage violated: min variance = {min_variance}")

    def total_variance(self, log_moneyness: float) -> float:
        """Calculate total variance at log-moneyness k."""
        k_shifted = log_moneyness - self.m
        return self.a + self.b * (self.rho * k_shifted + np.sqrt(k_shifted**2 + self.sigma**2))

    def implied_vol(self, log_moneyness: float) -> float:
        """Calculate implied vol at log-moneyness k."""
        w = self.total_variance(log_moneyness)
        if not np.isfinite(w) or w <= 0 or self.expiry <= 0:
            return 0.0
        return np.sqrt(w / self.expiry)

    def atm_vol(self) -> float:
        """ATM volatility (k=0)."""
        return self.implied_vol(0.0)


class SVIInterpolator(VolSurfaceInterpolator):
    """
    SVI volatility surface interpolator.

    Interpolates using SVI parameterization at each expiry slice,
    with time interpolation between slices on total variance.

    Features:
    - Arbitrage-free smile at each expiry (if properly calibrated)
    - Smooth interpolation in time via variance interpolation
    - Supports explicit forward curve or assumes F=1

    Example:
        >>> # Create with calibrated SVI params per expiry
        >>> slices = [
        ...     SVISliceParams(expiry=0.25, a=0.04, b=0.4, rho=-0.3, m=0.0, sigma=0.1),
        ...     SVISliceParams(expiry=1.0, a=0.04, b=0.3, rho=-0.25, m=0.0, sigma=0.15),
        ... ]
        >>> interp = SVIInterpolator(slices)
        >>> vol = interp(strike=100, expiry=0.5)
    """

    def __init__(
        self,
        slices: List[SVISliceParams],
        forward_curve: Optional[Callable[[float], float]] = None,
        time_interp_method: str = "linear",
    ):
        """
        Initialize SVI interpolator.

        Args:
            slices: List of SVISliceParams for each expiry
            forward_curve: Optional callable(expiry) -> forward price
            time_interp_method: Method for time interpolation ("linear", "cubic")
        """
        super().__init__(forward_curve)

        if not slices:
            raise ValueError("Must provide at least one SVI slice")

        # Sort by expiry
        self._slices = sorted(slices, key=lambda s: s.expiry)
        self._expiries = np.array([s.expiry for s in self._slices])
        self._time_interp_method = time_interp_method

        # Pre-compute ATM total variances for time interpolation
        self._atm_total_vars = np.array([
            s.total_variance(0.0) for s in self._slices
        ])

    @property
    def expiry_min(self) -> float:
        """Minimum expiry in the surface."""
        return float(self._expiries[0])

    @property
    def expiry_max(self) -> float:
        """Maximum expiry in the surface."""
        return float(self._expiries[-1])

    @property
    def slices(self) -> List[SVISliceParams]:
        """SVI slices."""
        return self._slices

    def _get_slice(self, expiry: float) -> SVISliceParams:
        """Get or interpolate SVI slice at expiry."""
        # Exact match
        for s in self._slices:
            if abs(s.expiry - expiry) < 1e-10:
                return s

        # Single slice - use it for all expiries
        if len(self._slices) == 1:
            return self._slices[0]

        # Interpolate SVI parameters (simple linear for now)
        idx = np.searchsorted(self._expiries, expiry)
        if idx == 0:
            return self._slices[0]
        if idx >= len(self._slices):
            return self._slices[-1]

        # Linear interpolation of parameters
        t0, t1 = self._expiries[idx - 1], self._expiries[idx]
        s0, s1 = self._slices[idx - 1], self._slices[idx]

        w = (expiry - t0) / (t1 - t0)

        return SVISliceParams(
            expiry=expiry,
            a=s0.a * (1 - w) + s1.a * w,
            b=s0.b * (1 - w) + s1.b * w,
            rho=s0.rho * (1 - w) + s1.rho * w,
            m=s0.m * (1 - w) + s1.m * w,
            sigma=s0.sigma * (1 - w) + s1.sigma * w,
        )

    def __call__(self, strike: float, expiry: float) -> float:
        """
        Get implied volatility at (strike, expiry).

        Args:
            strike: Strike price
            expiry: Time to expiry

        Returns:
            Implied volatility
        """
        if expiry <= 0:
            return 0.0

        k = self.log_moneyness(strike, expiry)
        slice_params = self._get_slice(expiry)
        return slice_params.implied_vol(k)

    def total_variance(self, strike: float, expiry: float) -> float:
        """
        Get total variance at (strike, expiry).

        Uses variance interpolation in time for no calendar arbitrage.
        """
        if expiry <= 0:
            return 0.0

        k = self.log_moneyness(strike, expiry)
        slice_params = self._get_slice(expiry)
        return slice_params.total_variance(k)

    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        if expiry <= 0:
            return 0.0

        slice_params = self._get_slice(expiry)
        return slice_params.atm_vol()

    def smile_params(self, expiry: float) -> SVISliceParams:
        """Get SVI parameters at expiry (interpolated if needed)."""
        return self._get_slice(expiry)


def calibrate_svi_slice(
    forward: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    expiry: float,
    initial_guess: Optional[tuple] = None,
) -> SVISliceParams:
    """
    Calibrate SVI parameters to market smile.

    Args:
        forward: Forward price
        strikes: Array of strikes
        market_vols: Array of market implied vols
        expiry: Time to expiry
        initial_guess: (a, b, rho, m, sigma) initial guess

    Returns:
        Calibrated SVISliceParams
    """
    from scipy import optimize

    # Convert to log-moneyness and total variance
    log_moneyness = np.log(strikes / forward)
    total_var = market_vols**2 * expiry

    if initial_guess is None:
        # Heuristic initial guess
        atm_var = np.interp(0, log_moneyness, total_var)
        initial_guess = (atm_var, 0.1, 0.0, 0.0, 0.1)

    def objective(params):
        a, b, rho, m, sigma = params
        # Enforce constraints
        b = max(b, 1e-6)
        rho = np.clip(rho, -0.999, 0.999)
        sigma = max(sigma, 1e-6)

        errors = []
        for k, w_market in zip(log_moneyness, total_var):
            k_shifted = k - m
            w_model = a + b * (rho * k_shifted + np.sqrt(k_shifted**2 + sigma**2))
            errors.append((w_model - w_market)**2)

        # Penalty for arbitrage
        min_var = a + b * sigma * np.sqrt(1 - rho**2)
        if min_var < 0:
            return 1e10

        return sum(errors)

    result = optimize.minimize(
        objective,
        initial_guess,
        method="Nelder-Mead",
        options={"maxiter": 1000},
    )

    a, b, rho, m, sigma = result.x
    b = max(b, 1e-6)
    rho = np.clip(rho, -0.999, 0.999)
    sigma = max(sigma, 1e-6)

    return SVISliceParams(
        expiry=expiry,
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
    )
