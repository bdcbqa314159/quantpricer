"""
SVI (Stochastic Volatility Inspired) volatility model - Numerical Implementation.

Pure numerical algorithms for SVI volatility calculations.
These are low-level routines used by curves and engine modules.

SVI Model (Gatheral):
    w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))

where w = σ_BS² * T (total variance), k = log(K/F) (log-moneyness)

Parameters:
    a: Vertical translation
    b: Angle between asymptotes
    ρ (rho): Rotation
    m: Horizontal translation
    σ (sigma): ATM curvature

References:
    - Gatheral, J. (2004) "A Parsimonious Arbitrage-Free Implied Volatility"
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy import optimize


@dataclass
class SVIParams:
    """
    SVI (Stochastic Volatility Inspired) parameters.

    Raw SVI parameterization:
        w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))

    where w = σ_BS² * T (total variance), k = log(K/F)
    """
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        """Validate parameters for no-arbitrage."""
        # Basic parameter constraints
        if self.b < 0:
            raise ValueError(f"b must be non-negative, got {self.b}")
        if not -1 < self.rho < 1:
            raise ValueError(f"rho must be in (-1,1), got {self.rho}")
        if self.sigma <= 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        # No-arbitrage: a + b*sigma*sqrt(1-rho²) >= 0
        min_variance = self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2)
        if min_variance < 0:
            raise ValueError(f"No-arbitrage violated: min variance = {min_variance}")

    def to_dict(self):
        """Convert to dictionary."""
        return {
            "a": self.a,
            "b": self.b,
            "rho": self.rho,
            "m": self.m,
            "sigma": self.sigma,
        }


def svi_total_variance(
    log_moneyness: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """
    Calculate SVI total variance.

    Args:
        log_moneyness: k = log(K/F)
        a, b, rho, m, sigma: SVI parameters

    Returns:
        Total variance w = σ² * T
    """
    k_shifted = log_moneyness - m
    return a + b * (rho * k_shifted + np.sqrt(k_shifted**2 + sigma**2))


def svi_implied_vol(
    forward: float,
    strike: float,
    time_to_expiry: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """
    Calculate SVI implied volatility.

    Args:
        forward: Forward price
        strike: Strike price
        time_to_expiry: Time to expiry
        a, b, rho, m, sigma: SVI parameters

    Returns:
        Implied Black-Scholes volatility
    """
    if time_to_expiry <= 0 or strike <= 0 or forward <= 0:
        return 0.0

    log_moneyness = np.log(strike / forward)
    total_var = svi_total_variance(log_moneyness, a, b, rho, m, sigma)

    if total_var <= 0:
        return 0.0

    return np.sqrt(total_var / time_to_expiry)


def svi_atm_vol(
    time_to_expiry: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> float:
    """Calculate SVI ATM volatility (k=0)."""
    return svi_implied_vol(1.0, 1.0, time_to_expiry, a, b, rho, m, sigma)


def calibrate_svi(
    forward: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    time_to_expiry: float,
    initial_guess: Optional[Tuple[float, float, float, float, float]] = None,
) -> SVIParams:
    """
    Calibrate SVI parameters to market smile.

    Args:
        forward: Forward price
        strikes: Array of strikes
        market_vols: Array of market implied vols
        time_to_expiry: Time to expiry
        initial_guess: (a, b, rho, m, sigma) initial guess

    Returns:
        Calibrated SVIParams
    """
    # Convert to log-moneyness and total variance
    log_moneyness = np.log(strikes / forward)
    total_var = market_vols**2 * time_to_expiry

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
            w_model = svi_total_variance(k, a, b, rho, m, sigma)
            errors.append((w_model - w_market)**2)

        # Penalty for arbitrage
        min_var = a + b * sigma * np.sqrt(1 - rho**2)
        if min_var < 0:
            return 1e10

        return sum(errors)

    result = optimize.minimize(
        objective,
        initial_guess,
        method='L-BFGS-B',
        bounds=[
            (None, None),      # a
            (1e-6, None),      # b
            (-0.999, 0.999),   # rho
            (None, None),      # m
            (1e-6, None),      # sigma
        ],
    )

    a, b, rho, m, sigma = result.x
    return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma)


# =============================================================================
# Variance Interpolation (for calendar spreads)
# =============================================================================

def interpolate_variance(
    expiry1: float,
    vol1: float,
    expiry2: float,
    vol2: float,
    target_expiry: float,
) -> float:
    """
    Interpolate volatility using variance (no-arbitrage method).

    For calendar interpolation, total variance should be linear:
        σ²(T) = a + b*T

    Args:
        expiry1: First expiry
        vol1: First volatility
        expiry2: Second expiry
        vol2: Second volatility
        target_expiry: Target expiry

    Returns:
        Interpolated volatility
    """
    if target_expiry <= 0:
        return 0.0

    var1 = vol1**2 * expiry1
    var2 = vol2**2 * expiry2

    # Linear interpolation in variance
    if abs(expiry2 - expiry1) < 1e-10:
        target_var = var1
    else:
        slope = (var2 - var1) / (expiry2 - expiry1)
        target_var = var1 + slope * (target_expiry - expiry1)

    if target_var <= 0:
        return 0.0

    return np.sqrt(target_var / target_expiry)


def forward_variance(
    expiry1: float,
    vol1: float,
    expiry2: float,
    vol2: float,
) -> float:
    """
    Calculate forward variance between two expiries.

    σ²_fwd = (σ²₂*T₂ - σ²₁*T₁) / (T₂ - T₁)

    Args:
        expiry1: First expiry
        vol1: First spot vol
        expiry2: Second expiry
        vol2: Second spot vol

    Returns:
        Forward variance (σ²_fwd)

    Raises:
        ValueError: If forward variance is negative (arbitrage)
    """
    if expiry2 <= expiry1:
        raise ValueError("expiry2 must be greater than expiry1")

    var1 = vol1**2 * expiry1
    var2 = vol2**2 * expiry2

    fwd_var = (var2 - var1) / (expiry2 - expiry1)

    if fwd_var < 0:
        raise ValueError(f"Negative forward variance: calendar arbitrage detected")

    return fwd_var


def forward_volatility(
    expiry1: float,
    vol1: float,
    expiry2: float,
    vol2: float,
) -> float:
    """
    Calculate forward volatility between two expiries.

    Args:
        expiry1: First expiry
        vol1: First spot vol
        expiry2: Second expiry
        vol2: Second spot vol

    Returns:
        Forward volatility σ_fwd
    """
    return np.sqrt(forward_variance(expiry1, vol1, expiry2, vol2))


__all__ = [
    # SVI Parameters
    "SVIParams",
    # SVI Functions
    "svi_total_variance",
    "svi_implied_vol",
    "svi_atm_vol",
    "calibrate_svi",
    # Variance Interpolation
    "interpolate_variance",
    "forward_variance",
    "forward_volatility",
]
