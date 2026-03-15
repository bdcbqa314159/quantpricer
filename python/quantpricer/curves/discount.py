"""
Discount curve implementation.

Provides the core DiscountCurve class used for both single-curve
and multi-curve frameworks.

The discount curve stores discount factors P(0, T) and provides:
- Zero rates with various compounding conventions
- Forward rates for any period
- Instantaneous forward rates
- Parallel shifts for sensitivity analysis
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence
import math

import numpy as np
from quantpricer.core.enums import (
    Currency,
    DayCountConvention,
    Compounding,
    InterpolationMethod,
)
from quantpricer.core.conventions import DayCount
from quantpricer.curves.base import Curve
from quantpricer.curves.interpolation import (
    Interpolator,
    LogLinearInterpolator,
    create_interpolator,
)
from quantpricer.core.validation import validate_discount_factors
from quantpricer.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CurvePoint:
    """
    A single point on a yield curve.
    """
    date: date
    time: float
    discount_factor: float
    zero_rate: float | None = None


class DiscountCurve(Curve):
    """
    Discount factor curve.

    Stores discount factors at pillar dates and interpolates between them.
    Can be constructed from:
    - Discount factors directly
    - Zero rates
    - A set of market instruments (via bootstrapping)

    This is the fundamental curve used for present value calculations.
    """

    def __init__(
        self,
        reference_date: date,
        times: Sequence[float],
        discount_factors: Sequence[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: str = "log_linear",
        name: str = "",
        currency: Currency | None = None,
    ):
        """
        Initialize a discount curve.

        Args:
            reference_date: Curve reference date (t=0)
            times: Pillar times in years
            discount_factors: Discount factors at pillar times
            day_count: Day count convention
            interpolation: Interpolation method
            name: Optional curve name for identification
            currency: Curve currency (for validation in pricing)
        """
        super().__init__(reference_date, day_count)

        if len(times) != len(discount_factors):
            raise ValueError("times and discount_factors must have same length")

        # Store as numpy arrays for efficiency
        self._times = np.array(times, dtype=float)
        self._dfs = np.array(discount_factors, dtype=float)
        self._name = name
        self._currency = currency

        # Ensure times are sorted
        sort_idx = np.argsort(self._times)
        self._times = self._times[sort_idx]
        self._dfs = self._dfs[sort_idx]

        # Validate discount factors (bounds, monotonicity)
        # Use strict=False to log warnings instead of raising
        validate_discount_factors(
            self._times,
            self._dfs,
            strict=False,  # Log warnings for now
            allow_negative_times=False,
        )
        logger.debug(f"Created discount curve with {len(self._times)} points")

        # Prepend t=0, DF=1 if not present
        if len(self._times) == 0 or self._times[0] > 0:
            self._times = np.concatenate([[0.0], self._times])
            self._dfs = np.concatenate([[1.0], self._dfs])

        # Build interpolator
        self._interpolation_method = interpolation
        self._interpolator = create_interpolator(interpolation, self._times, self._dfs)

    @property
    def name(self) -> str:
        """Curve name."""
        return self._name

    @property
    def currency(self) -> Currency | None:
        """Curve currency."""
        return self._currency

    @classmethod
    def from_zero_rates(
        cls,
        reference_date: date,
        times: Sequence[float],
        zero_rates: Sequence[float],
        compounding: Compounding = Compounding.CONTINUOUS,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: str = "log_linear",
        name: str = "",
        currency: Currency | None = None,
    ) -> "DiscountCurve":
        """
        Create a discount curve from zero rates.

        Args:
            reference_date: Curve reference date
            times: Pillar times in years
            zero_rates: Zero rates at pillar times
            compounding: Compounding convention for input rates
            day_count: Day count convention
            interpolation: Interpolation method
            name: Optional curve name
            currency: Curve currency

        Returns:
            DiscountCurve instance
        """
        times = np.array(times, dtype=float)
        rates = np.array(zero_rates, dtype=float)

        # Validate rates are finite
        if not np.all(np.isfinite(rates)):
            raise ValueError("All zero rates must be finite (no NaN or inf)")

        # Convert zero rates to discount factors
        discount_factors = np.zeros_like(rates)

        for i, (t, r) in enumerate(zip(times, rates)):
            if t <= 0:
                discount_factors[i] = 1.0
            elif compounding == Compounding.CONTINUOUS:
                discount_factors[i] = math.exp(-r * t)
            elif compounding == Compounding.SIMPLE:
                denom = 1.0 + r * t
                if abs(denom) < 1e-10:
                    raise ValueError(f"Simple compounding: (1 + r*t) too close to zero at t={t}, r={r}")
                discount_factors[i] = 1.0 / denom
            elif compounding == Compounding.ANNUAL:
                base = 1.0 + r
                if base <= 0:
                    raise ValueError(f"Annual compounding: (1 + r) must be positive at t={t}, r={r}")
                discount_factors[i] = base ** (-t)
            elif compounding == Compounding.SEMI_ANNUAL:
                base = 1.0 + r / 2.0
                if base <= 0:
                    raise ValueError(f"Semi-annual compounding: (1 + r/2) must be positive at t={t}, r={r}")
                discount_factors[i] = base ** (-2.0 * t)
            elif compounding == Compounding.QUARTERLY:
                base = 1.0 + r / 4.0
                if base <= 0:
                    raise ValueError(f"Quarterly compounding: (1 + r/4) must be positive at t={t}, r={r}")
                discount_factors[i] = base ** (-4.0 * t)
            else:
                raise ValueError(f"Unsupported compounding: {compounding}")

        return cls(
            reference_date=reference_date,
            times=times,
            discount_factors=discount_factors,
            day_count=day_count,
            interpolation=interpolation,
            name=name,
            currency=currency,
        )

    @classmethod
    def from_dates_and_dfs(
        cls,
        reference_date: date,
        dates: Sequence[date],
        discount_factors: Sequence[float],
        zero_rates: Sequence[float] | None = None,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: str = "log_linear",
        name: str = "",
        currency: Currency | None = None,
    ) -> "DiscountCurve":
        """
        Create a discount curve from dates and discount factors.

        This is a flexible constructor that accepts dates in any format
        and converts them to year fractions internally.

        Args:
            reference_date: Curve reference date (t=0)
            dates: Pillar dates (ISO format or date objects)
            discount_factors: Discount factors at pillar dates
            zero_rates: Optional zero rates (if provided, used for validation)
            day_count: Day count convention for date-to-time conversion
            interpolation: Interpolation method (log_linear, flat_forward, etc.)
            name: Optional curve name
            currency: Curve currency

        Returns:
            DiscountCurve instance

        Example:
            >>> from datetime import date
            >>> curve = DiscountCurve.from_dates_and_dfs(
            ...     reference_date=date(2024, 1, 15),
            ...     dates=[date(2024, 1, 17), date(2025, 1, 15), date(2029, 1, 15)],
            ...     discount_factors=[0.9997, 0.9520, 0.8195],
            ... )
        """
        if len(dates) != len(discount_factors):
            raise ValueError("dates and discount_factors must have same length")

        # Convert dates to year fractions
        times = []
        for d in dates:
            t = DayCount.year_fraction(reference_date, d, day_count)
            times.append(t)

        # Validate against zero rates if provided
        # Tolerance of 10bp (0.001) for rate comparison
        rate_tolerance = 0.001
        if zero_rates is not None and len(zero_rates) == len(discount_factors):
            for i, (t, df, zr) in enumerate(zip(times, discount_factors, zero_rates)):
                if t > 0 and df > 0:
                    # DF = exp(-r * t) => r = -ln(DF) / t
                    implied_rate = -math.log(df) / t
                    if abs(implied_rate - zr) > rate_tolerance:
                        logger.debug(
                            f"Rate mismatch at t={t:.2f}: implied={implied_rate:.4f} vs provided={zr:.4f}"
                        )

        return cls(
            reference_date=reference_date,
            times=times,
            discount_factors=discount_factors,
            day_count=day_count,
            interpolation=interpolation,
            name=name,
            currency=currency,
        )

    @classmethod
    def flat(
        cls,
        reference_date: date,
        rate: float,
        max_time: float = 50.0,
        compounding: Compounding = Compounding.CONTINUOUS,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        name: str = "Flat",
        currency: Currency | None = None,
    ) -> "DiscountCurve":
        """
        Create a flat yield curve.

        Args:
            reference_date: Curve reference date
            rate: Flat rate level
            max_time: Maximum time for the curve
            compounding: Compounding convention
            day_count: Day count convention
            name: Optional curve name
            currency: Curve currency

        Returns:
            DiscountCurve with constant rate
        """
        times = [0.0, max_time]
        rates = [rate, rate]

        return cls.from_zero_rates(
            reference_date=reference_date,
            times=times,
            zero_rates=rates,
            compounding=compounding,
            day_count=day_count,
            interpolation="log_linear",
            name=name,
            currency=currency,
        )

    def discount_factor(self, d: date) -> float:
        """Get discount factor for a date."""
        t = DayCount.year_fraction(self.reference_date, d, self.day_count)
        return self.discount_factor_t(t)

    def discount_factor_t(self, t: float) -> float:
        """Get discount factor for a time."""
        if t <= 0:
            return 1.0
        return self._interpolator(t)

    def times(self) -> Sequence[float]:
        """Return pillar times."""
        return self._times.tolist()

    def discount_factors(self) -> Sequence[float]:
        """Return discount factors at pillar times."""
        return self._dfs.tolist()

    def pillar_points(self) -> list[CurvePoint]:
        """
        Get all pillar points with their data.

        Returns:
            List of CurvePoint objects
        """
        from datetime import timedelta

        points = []
        for t, df in zip(self._times, self._dfs):
            # Approximate date from time
            days = int(t * 365)
            d = self.reference_date + timedelta(days=days)

            # Compute zero rate
            if t > 0 and df > 0:
                zr = -math.log(df) / t
            elif t > 0:
                # Non-positive discount factor - log would fail
                logger.warning(f"Non-positive discount factor {df} at t={t}, cannot compute zero rate")
                zr = None
            else:
                zr = None

            points.append(CurvePoint(
                date=d,
                time=t,
                discount_factor=df,
                zero_rate=zr,
            ))

        return points

    def shift_parallel(self, basis_points: float) -> "DiscountCurve":
        """
        Create a parallel-shifted curve.

        Shifts all zero rates by the specified amount.

        Args:
            basis_points: Shift in basis points (1bp = 0.0001)

        Returns:
            New shifted DiscountCurve
        """
        if len(self._times) < 2:
            raise ValueError("Cannot shift curve with fewer than 2 points")

        shift = basis_points / 10000.0  # Convert bp to decimal

        # Compute shifted discount factors
        new_dfs = []
        for t, df in zip(self._times, self._dfs):
            if t <= 0:
                new_dfs.append(1.0)
            else:
                # r_new = r_old + shift
                # DF_new = exp(-r_new * t) = DF_old * exp(-shift * t)
                new_dfs.append(df * math.exp(-shift * t))

        return DiscountCurve(
            reference_date=self.reference_date,
            times=self._times[1:],  # Skip t=0 (will be added in __init__)
            discount_factors=new_dfs[1:],
            day_count=self.day_count,
            interpolation=self._interpolation_method,
            name=f"{self._name}_shifted_{basis_points}bp",
            currency=self._currency,
        )

    def to_dataframe(self):
        """
        Export curve to a pandas DataFrame.

        Returns:
            DataFrame with columns: time, discount_factor, zero_rate, forward_rate
        """
        import pandas as pd

        times = self._times
        dfs = self._dfs

        # Compute zero and forward rates
        zero_rates = []
        forward_rates = []

        for i, (t, df) in enumerate(zip(times, dfs)):
            if t <= 0:
                zero_rates.append(0.0)
                forward_rates.append(0.0)
            else:
                zr = -math.log(df) / t
                zero_rates.append(zr * 100)  # As percentage

                # Forward rate from previous point
                if i > 0 and times[i - 1] < t:
                    fwd = self.forward_rate_t(times[i - 1], t, Compounding.CONTINUOUS)
                    forward_rates.append(fwd * 100)
                else:
                    forward_rates.append(zr * 100)

        return pd.DataFrame({
            "time": times,
            "discount_factor": dfs,
            "zero_rate_pct": zero_rates,
            "forward_rate_pct": forward_rates,
        })

    def __repr__(self) -> str:
        """String representation."""
        n_points = len(self._times)
        max_t = self._times[-1] if n_points > 0 else 0
        return (f"DiscountCurve(name='{self._name}', "
                f"ref_date={self.reference_date}, "
                f"n_points={n_points}, max_time={max_t:.1f}y)")


class ForwardCurve:
    """
    Forward rate curve.

    Wraps a discount curve to provide forward rates for a specific tenor.
    Used in multi-curve framework for projection curves.
    """

    def __init__(
        self,
        discount_curve: DiscountCurve,
        tenor_months: int = 3,
        name: str = "",
    ):
        """
        Initialize forward curve.

        Args:
            discount_curve: Underlying discount curve
            tenor_months: Forward tenor in months (e.g., 3 for 3M LIBOR)
            name: Curve name
        """
        self._discount_curve = discount_curve
        self._tenor_months = tenor_months
        self._tenor_years = tenor_months / 12.0
        self._name = name or f"Forward_{tenor_months}M"

    @property
    def reference_date(self) -> date:
        """Reference date."""
        return self._discount_curve.reference_date

    @property
    def tenor_months(self) -> int:
        """Forward tenor in months."""
        return self._tenor_months

    def forward_rate(self, fixing_date: date) -> float:
        """
        Get forward rate for a fixing date.

        Args:
            fixing_date: The date at which the rate fixes

        Returns:
            Forward rate (simple compounding)
        """
        t = DayCount.year_fraction(
            self.reference_date,
            fixing_date,
            self._discount_curve.day_count,
        )
        return self.forward_rate_t(t)

    def forward_rate_t(self, t: float) -> float:
        """
        Get forward rate for a time.

        Args:
            t: Time in years to fixing

        Returns:
            Forward rate
        """
        t_end = t + self._tenor_years
        return self._discount_curve.forward_rate_t(t, t_end, Compounding.SIMPLE)

    def __repr__(self) -> str:
        return f"ForwardCurve(name='{self._name}', tenor={self._tenor_months}M)"
