"""
Forward Variance Curve.

Implements the term structure of forward variance for volatility derivatives pricing.

Forward variance is fundamental to:
- Variance swap fair value calculation
- VIX term structure modeling
- Forward volatility agreement pricing
- Vol-of-vol calibration

Key relationships:
- Total variance: V(T) = σ²(T) × T (integrated variance to time T)
- Forward variance: σ²(t1,t2) = [V(t2) - V(t1)] / (t2 - t1)
- Instantaneous variance: σ²(t) = dV(t)/dt

References:
    - Gatheral, J. (2006) "The Volatility Surface"
    - Bergomi, L. (2016) "Stochastic Volatility Modeling"
    - Carr, P. & Lee, R. (2009) "Volatility Derivatives"
"""

from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy import interpolate

from quantpricer.core.conventions import DayCount
from quantpricer.core.enums import DayCountConvention
from quantpricer.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ForwardVarianceCurve:
    """
    Term structure of forward variance.

    Stores the total variance curve and provides forward variance,
    instantaneous variance, and forward volatility calculations.

    The curve is built from variance swap fair values or can be
    bootstrapped from option prices via log-contract replication.

    Example:
        >>> from quantpricer.curves.forward_variance import ForwardVarianceCurve
        >>> from datetime import date
        >>> curve = ForwardVarianceCurve(
        ...     reference_date=date(2024, 1, 1),
        ...     expiries=[0.25, 0.5, 1.0, 2.0],
        ...     total_variances=[0.01, 0.02, 0.04, 0.08]  # σ²×T
        ... )
        >>> print(f"1Y ATM vol: {curve.atm_vol(1.0):.2%}")
    """

    reference_date: date
    expiries: List[float]  # Times in years
    total_variances: List[float]  # V(T) = σ²(T) × T
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED

    # Internal interpolator
    _interpolator: Optional[interpolate.interp1d] = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self):
        """Validate and build interpolator."""
        if len(self.expiries) != len(self.total_variances):
            raise ValueError(
                f"Expiries ({len(self.expiries)}) and total_variances "
                f"({len(self.total_variances)}) must have same length"
            )

        if len(self.expiries) < 2:
            raise ValueError("Need at least 2 points for interpolation")

        # Sort by expiry
        sorted_pairs = sorted(zip(self.expiries, self.total_variances))
        self.expiries = [t for t, v in sorted_pairs]
        self.total_variances = [v for t, v in sorted_pairs]

        # Validate non-decreasing total variance (no calendar arbitrage)
        # Use tolerance for floating-point comparison
        tolerance = 1e-10
        for i in range(1, len(self.total_variances)):
            if self.total_variances[i] < self.total_variances[i - 1] - tolerance:
                raise ValueError(
                    f"Total variance must be non-decreasing: "
                    f"V({self.expiries[i]})={self.total_variances[i]} < "
                    f"V({self.expiries[i-1]})={self.total_variances[i-1]}"
                )
            elif self.total_variances[i] < self.total_variances[i - 1]:
                # Equal within tolerance - adjust for numerical stability
                self.total_variances[i] = self.total_variances[i - 1]

        # Build linear interpolator on total variance
        # Linear in variance is standard (piecewise constant forward variance)
        self._interpolator = interpolate.interp1d(
            self.expiries,
            self.total_variances,
            kind="linear",
            bounds_error=False,
            fill_value=(self.total_variances[0], self.total_variances[-1]),
        )

    def total_variance(self, t: float) -> float:
        """
        Get total variance V(t) = σ²(t) × t at time t.

        Args:
            t: Time in years from reference date.

        Returns:
            Total (integrated) variance to time t.
        """
        if t <= 0:
            return 0.0

        # Extrapolate flat for times before first point
        if t < self.expiries[0]:
            # Use first instantaneous variance
            first_var = self.total_variances[0] / self.expiries[0]
            return first_var * t

        return float(self._interpolator(t))

    def instantaneous_variance(self, t: float) -> float:
        """
        Get instantaneous variance σ²(t) at time t.

        This is the spot variance, equivalent to the ATM variance
        at that expiry.

        Args:
            t: Time in years from reference date.

        Returns:
            Instantaneous variance at time t.
        """
        if t <= 0:
            # Return first point's implied variance
            if self.expiries and self.total_variances and self.expiries[0] > 0:
                return self.total_variances[0] / self.expiries[0]
            return 0.0

        # σ²(t) = V(t) / t - t already validated > 0 above
        return self.total_variance(t) / t

    def instantaneous_vol(self, t: float) -> float:
        """
        Get instantaneous volatility σ(t) at time t.

        Args:
            t: Time in years from reference date.

        Returns:
            Instantaneous volatility (annualized).
        """
        var = self.instantaneous_variance(t)
        return np.sqrt(max(0.0, var))

    def atm_vol(self, t: float) -> float:
        """
        Get ATM volatility for maturity t.

        This is the same as instantaneous_vol but named for clarity
        when working with option pricing.

        Args:
            t: Time to maturity in years.

        Returns:
            ATM implied volatility.
        """
        return self.instantaneous_vol(t)

    def forward_variance(self, t1: float, t2: float) -> float:
        """
        Get forward variance σ²(t1, t2) between two times.

        Forward variance is the variance rate that would apply
        for a variance swap starting at t1 and ending at t2.

        Args:
            t1: Forward period start (years).
            t2: Forward period end (years).

        Returns:
            Forward variance (annualized).

        Raises:
            ValueError: If t2 <= t1.
        """
        if t2 <= t1:
            raise ValueError(f"t2 ({t2}) must be > t1 ({t1})")

        V1 = self.total_variance(max(0.0, t1))
        V2 = self.total_variance(t2)

        return (V2 - V1) / (t2 - t1)

    def forward_vol(self, t1: float, t2: float) -> float:
        """
        Get forward volatility σ(t1, t2) between two times.

        Args:
            t1: Forward period start (years).
            t2: Forward period end (years).

        Returns:
            Forward volatility (annualized).
        """
        fwd_var = self.forward_variance(t1, t2)
        return np.sqrt(max(0.0, fwd_var))

    def variance_swap_fair_value(self, t: float) -> float:
        """
        Get fair value of variance swap strike (in variance terms).

        For a variance swap maturing at time t, this returns the
        fair strike K_var such that the swap has zero initial value.

        Args:
            t: Time to maturity.

        Returns:
            Fair variance strike.
        """
        return self.instantaneous_variance(t)

    def vol_swap_fair_value(self, t: float) -> float:
        """
        Get fair value of volatility swap strike.

        Note: Due to Jensen's inequality, E[σ] < √E[σ²].
        This returns √E[σ²] which is an upper bound.

        Args:
            t: Time to maturity.

        Returns:
            Approximate fair volatility strike.
        """
        return self.instantaneous_vol(t)

    def shift_parallel(self, variance_shift: float) -> "ForwardVarianceCurve":
        """
        Create a parallel-shifted variance curve.

        Args:
            variance_shift: Shift to add to all instantaneous variances.

        Returns:
            New shifted curve.
        """
        # Shift total variances: if σ² -> σ² + δ, then V(T) -> V(T) + δ×T
        shifted_total_variances = [
            v + variance_shift * t
            for t, v in zip(self.expiries, self.total_variances)
        ]

        return ForwardVarianceCurve(
            reference_date=self.reference_date,
            expiries=list(self.expiries),
            total_variances=shifted_total_variances,
            day_count=self.day_count,
        )

    def shift_vol_parallel(self, vol_shift: float) -> "ForwardVarianceCurve":
        """
        Create a parallel-shifted curve in volatility space.

        Args:
            vol_shift: Shift to add to all volatilities (e.g., 0.01 = 1 vol point).

        Returns:
            New shifted curve.
        """
        # σ_new = σ + δ => σ²_new = (σ + δ)² = σ² + 2σδ + δ²
        # This is an approximation using first-order expansion
        shifted_total_variances = []
        for t, v in zip(self.expiries, self.total_variances):
            if t > 0:
                current_vol = np.sqrt(v / t)
                new_vol = current_vol + vol_shift
                new_var = new_vol * new_vol
                shifted_total_variances.append(new_var * t)
            else:
                shifted_total_variances.append(v)

        return ForwardVarianceCurve(
            reference_date=self.reference_date,
            expiries=list(self.expiries),
            total_variances=shifted_total_variances,
            day_count=self.day_count,
        )

    def term_structure(self) -> List[Tuple[float, float]]:
        """
        Get the ATM volatility term structure.

        Returns:
            List of (expiry, volatility) tuples.
        """
        return [
            (t, self.atm_vol(t)) for t in self.expiries
        ]

    def to_dict(self) -> dict:
        """Convert to dictionary representation."""
        return {
            "reference_date": self.reference_date.isoformat(),
            "expiries": list(self.expiries),
            "total_variances": list(self.total_variances),
            "atm_vols": [self.atm_vol(t) for t in self.expiries],
        }

    @classmethod
    def from_atm_vols(
        cls,
        reference_date: date,
        expiries: List[float],
        atm_vols: List[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ) -> "ForwardVarianceCurve":
        """
        Create curve from ATM volatilities.

        Args:
            reference_date: Curve reference date.
            expiries: Times in years.
            atm_vols: ATM volatilities.
            day_count: Day count convention.

        Returns:
            ForwardVarianceCurve instance.
        """
        # Validate volatilities
        atm_vols_arr = np.array(atm_vols, dtype=float)
        if np.any(atm_vols_arr < 0):
            raise ValueError(f"Volatilities must be non-negative")
        if not np.all(np.isfinite(atm_vols_arr)):
            raise ValueError(f"Non-finite volatilities found")

        total_variances = [vol * vol * t for t, vol in zip(expiries, atm_vols)]
        return cls(
            reference_date=reference_date,
            expiries=expiries,
            total_variances=total_variances,
            day_count=day_count,
        )

    @classmethod
    def from_variance_swaps(
        cls,
        reference_date: date,
        expiries: List[float],
        variance_strikes: List[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ) -> "ForwardVarianceCurve":
        """
        Create curve from variance swap fair strikes.

        Args:
            reference_date: Curve reference date.
            expiries: Times in years.
            variance_strikes: Fair variance swap strikes (K²).
            day_count: Day count convention.

        Returns:
            ForwardVarianceCurve instance.
        """
        # Variance strike is the expected realized variance, which equals
        # the instantaneous variance: K_var = V(T)/T
        # Therefore V(T) = K_var × T
        total_variances = [k * t for t, k in zip(expiries, variance_strikes)]
        return cls(
            reference_date=reference_date,
            expiries=expiries,
            total_variances=total_variances,
            day_count=day_count,
        )

    @classmethod
    def flat(
        cls,
        reference_date: date,
        volatility: float,
        max_expiry: float = 10.0,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ) -> "ForwardVarianceCurve":
        """
        Create a flat variance curve.

        Args:
            reference_date: Curve reference date.
            volatility: Flat volatility level.
            max_expiry: Maximum expiry for curve.
            day_count: Day count convention.

        Returns:
            ForwardVarianceCurve with constant volatility.
        """
        expiries = [0.25, 0.5, 1.0, 2.0, 5.0, max_expiry]
        atm_vols = [volatility] * len(expiries)
        return cls.from_atm_vols(reference_date, expiries, atm_vols, day_count)


def bootstrap_forward_variance(
    expiries: List[float],
    option_total_variances: List[float],
) -> List[float]:
    """
    Bootstrap forward variances from option-implied total variances.

    Given total variance at each expiry (from option prices),
    extracts the piecewise constant forward variance.

    Args:
        expiries: Sorted list of expiries.
        option_total_variances: Total variance V(T) at each expiry.

    Returns:
        List of forward variances for each period.
    """
    if len(expiries) != len(option_total_variances):
        raise ValueError("Expiries and variances must have same length")

    forward_variances = []

    for i in range(len(expiries)):
        if i == 0:
            # First period: from 0 to expiries[0]
            fwd_var = option_total_variances[0] / expiries[0]
        else:
            # Subsequent periods
            dt = expiries[i] - expiries[i - 1]
            if dt <= 0:
                raise ValueError(f"Non-increasing expiries: {expiries[i-1]} >= {expiries[i]}")
            dV = option_total_variances[i] - option_total_variances[i - 1]
            fwd_var = dV / dt

        if fwd_var < 0:
            logger.warning(
                f"Negative forward variance at expiry {expiries[i]}: {fwd_var}. "
                "Setting to zero (calendar arbitrage present)."
            )
            fwd_var = 0.0

        forward_variances.append(fwd_var)

    return forward_variances


def compute_vix_from_variance_curve(
    curve: ForwardVarianceCurve,
    t: float = 30 / 365,  # 30-day VIX
) -> float:
    """
    Compute VIX-style index from variance curve.

    VIX = 100 × √(forward variance for next 30 days)

    Args:
        curve: Forward variance curve.
        t: Time horizon in years (default 30 days).

    Returns:
        VIX-style volatility index value.
    """
    if t <= 0:
        raise ValueError(f"VIX computation requires t > 0, got {t}")

    fwd_var = curve.forward_variance(0, t)
    if fwd_var < 0:
        logger.warning(f"Negative forward variance {fwd_var}, clamping to 0")
    return 100 * np.sqrt(max(0.0, fwd_var))
