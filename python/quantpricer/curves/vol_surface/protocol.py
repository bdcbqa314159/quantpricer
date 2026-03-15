"""
Volatility surface interpolation protocol.

Defines the interface for vol surface interpolation used across all asset classes.
"""

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable, Optional, Dict, List

import numpy as np


@runtime_checkable
class VolSurfaceInterpolatorProtocol(Protocol):
    """
    Protocol for volatility surface interpolation.

    Any class implementing this protocol can interpolate implied volatilities
    on a 2D surface (strike × expiry). This enables swapping implementations
    based on arbitrage-free requirements, smile dynamics, or performance.

    Example:
        >>> interp: VolSurfaceInterpolatorProtocol = SVIInterpolator(...)
        >>> vol = interp(strike=100, expiry=1.0)
        >>> total_var = interp.total_variance(strike=100, expiry=1.0)
    """

    @property
    def expiry_min(self) -> float:
        """Minimum expiry in the surface."""
        ...

    @property
    def expiry_max(self) -> float:
        """Maximum expiry in the surface."""
        ...

    def __call__(self, strike: float, expiry: float) -> float:
        """
        Get implied volatility at (strike, expiry).

        Args:
            strike: Strike price/rate
            expiry: Time to expiry in years

        Returns:
            Implied volatility (annualized)
        """
        ...

    def total_variance(self, strike: float, expiry: float) -> float:
        """
        Get total variance at (strike, expiry).

        Total variance = implied_vol² × expiry

        This is the natural quantity for interpolation as it must be
        monotonically increasing in time for no calendar arbitrage.

        Args:
            strike: Strike price/rate
            expiry: Time to expiry in years

        Returns:
            Total variance σ² × T
        """
        ...

    def atm_vol(self, expiry: float) -> float:
        """
        Get ATM implied volatility at expiry.

        Args:
            expiry: Time to expiry in years

        Returns:
            ATM implied volatility
        """
        ...


@runtime_checkable
class LocalVolSurfaceProtocol(VolSurfaceInterpolatorProtocol, Protocol):
    """
    Extended protocol for surfaces that can compute Dupire local volatility.

    Local vol is derived from the implied vol surface via Dupire's formula
    and is essential for local volatility models and Monte Carlo simulation.
    """

    def local_vol(self, strike: float, expiry: float) -> float:
        """
        Get Dupire local volatility at (strike, expiry).

        Uses Dupire's formula:
            σ_local² = (∂w/∂T) / (1 - k/w × ∂w/∂k + 1/4 × (-1/4 - 1/w + k²/w²) × (∂w/∂k)² + 1/2 × ∂²w/∂k²)

        where w = total variance, k = log-moneyness

        Args:
            strike: Strike price/rate
            expiry: Time to expiry in years

        Returns:
            Dupire local volatility
        """
        ...


class VolSurfaceInterpolator(ABC):
    """
    Abstract base class for vol surface interpolators.

    Provides common functionality for all vol surface interpolation methods.
    """

    def __init__(self, forward_curve: Optional[callable] = None):
        """
        Initialize vol surface interpolator.

        Args:
            forward_curve: Optional callable(expiry) -> forward price.
                          If None, assumes forward = 1.0 for all expiries.
        """
        self._forward_curve = forward_curve

    def forward(self, expiry: float) -> float:
        """Get forward price at expiry."""
        if self._forward_curve is not None:
            return self._forward_curve(expiry)
        return 1.0

    def log_moneyness(self, strike: float, expiry: float) -> float:
        """Compute log-moneyness k = log(K/F)."""
        F = self.forward(expiry)
        if F <= 0 or strike <= 0:
            return 0.0
        return np.log(strike / F)

    @property
    @abstractmethod
    def expiry_min(self) -> float:
        """Minimum expiry in the surface."""
        ...

    @property
    @abstractmethod
    def expiry_max(self) -> float:
        """Maximum expiry in the surface."""
        ...

    @abstractmethod
    def __call__(self, strike: float, expiry: float) -> float:
        """Get implied volatility at (strike, expiry)."""
        ...

    def total_variance(self, strike: float, expiry: float) -> float:
        """
        Get total variance at (strike, expiry).

        Default implementation: vol² × T
        """
        vol = self(strike, expiry)
        return vol * vol * expiry

    @abstractmethod
    def atm_vol(self, expiry: float) -> float:
        """Get ATM volatility at expiry."""
        ...

    def smile(
        self,
        expiry: float,
        strikes: Optional[List[float]] = None,
        n_points: int = 11,
    ) -> Dict[float, float]:
        """
        Get volatility smile at expiry.

        Args:
            expiry: Time to expiry
            strikes: Explicit strikes (if None, generates grid)
            n_points: Number of points if generating grid

        Returns:
            Dictionary mapping strike to vol
        """
        if strikes is None:
            F = self.forward(expiry)
            atm_vol = self.atm_vol(expiry)
            # Generate strikes around ATM (±2 std dev)
            std = atm_vol * np.sqrt(expiry)
            # Cap std to prevent overflow in exp
            std = min(std, 5.0)
            low = F * np.exp(-2 * std)
            high = F * np.exp(2 * std)
            strikes = np.linspace(low, high, n_points).tolist()

        return {k: self(k, expiry) for k in strikes}

    def term_structure(
        self,
        expiries: Optional[List[float]] = None,
    ) -> Dict[float, float]:
        """
        Get ATM volatility term structure.

        Args:
            expiries: List of expiries (default grid if None)

        Returns:
            Dictionary mapping expiry to ATM vol
        """
        if expiries is None:
            expiries = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
            expiries = [t for t in expiries if self.expiry_min <= t <= self.expiry_max]

        return {t: self.atm_vol(t) for t in expiries}
