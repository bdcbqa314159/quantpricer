"""
Abstract base class for all yield curves.

Defines the interface that all curve implementations must follow.

This module provides two main base classes:
1. Curve - for discount/projection curves that provide discount factors
2. SpreadCurve - for basis/spread curves that provide spread values

Both can be used polymorphically within their respective categories.
"""

from abc import ABC, abstractmethod
from datetime import date
from typing import Sequence, Protocol, runtime_checkable

from quantpricer.core.enums import Compounding, DayCountConvention


@runtime_checkable
class CurveProtocol(Protocol):
    """
    Protocol defining the minimum interface for discount/projection curves.

    This protocol enables duck-typing for any curve that can provide
    discount factors. Use this for type hints when you need any curve-like object.
    """

    @property
    def reference_date(self) -> date:
        """The curve's reference date."""
        ...

    def discount_factor(self, d: date) -> float:
        """Get the discount factor for a date."""
        ...

    def discount_factor_t(self, t: float) -> float:
        """Get the discount factor for a time in years."""
        ...


@runtime_checkable
class SpreadCurveProtocol(Protocol):
    """
    Protocol defining the interface for spread/basis curves.

    Spread curves represent the term structure of a spread (in decimal or bps)
    rather than discount factors. Examples include:
    - FX basis curves (cross-currency basis spreads)
    - Tenor basis curves (3M vs 6M spread)
    - Credit spread curves (CDS spreads)

    Use this protocol for type hints when accepting any spread curve.
    """

    @property
    def reference_date(self) -> date:
        """The curve's reference date."""
        ...

    def spread(self, t: float) -> float:
        """
        Get the spread at time t.

        Args:
            t: Time in years from reference date

        Returns:
            Spread in decimal (e.g., 0.001 = 10bp)
        """
        ...

    def spread_bps(self, t: float) -> float:
        """
        Get the spread at time t in basis points.

        Args:
            t: Time in years from reference date

        Returns:
            Spread in basis points
        """
        ...

    def shift_parallel(self, shift_bps: float) -> "SpreadCurveProtocol":
        """
        Create a new curve with parallel shift.

        Args:
            shift_bps: Shift in basis points

        Returns:
            New curve with shifted spreads
        """
        ...


class Curve(ABC):
    """
    Abstract base class for yield curves.

    All curve implementations (discount, forward, credit) derive from this.
    """

    def __init__(
        self,
        reference_date: date,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    ):
        """
        Initialize a curve.

        Args:
            reference_date: The curve's reference date (t=0)
            day_count: Day count convention for time calculations
        """
        self._reference_date = reference_date
        self._day_count = day_count

    @property
    def reference_date(self) -> date:
        """The curve's reference date."""
        return self._reference_date

    @property
    def day_count(self) -> DayCountConvention:
        """The curve's day count convention."""
        return self._day_count

    @abstractmethod
    def discount_factor(self, d: date) -> float:
        """
        Get the discount factor for a date.

        Args:
            d: Target date

        Returns:
            Discount factor P(0, T) where T is time to d
        """
        pass

    @abstractmethod
    def discount_factor_t(self, t: float) -> float:
        """
        Get the discount factor for a time.

        Args:
            t: Time in years from reference date

        Returns:
            Discount factor P(0, t)
        """
        pass

    def zero_rate(
        self,
        d: date,
        compounding: Compounding = Compounding.CONTINUOUS,
    ) -> float:
        """
        Get the zero rate for a date.

        Args:
            d: Target date
            compounding: Compounding convention

        Returns:
            Zero rate for the given compounding
        """
        from quantpricer.core.conventions import DayCount

        t = DayCount.year_fraction(self.reference_date, d, self.day_count)
        return self.zero_rate_t(t, compounding)

    def zero_rate_t(
        self,
        t: float,
        compounding: Compounding = Compounding.CONTINUOUS,
    ) -> float:
        """
        Get the zero rate for a time.

        Args:
            t: Time in years
            compounding: Compounding convention

        Returns:
            Zero rate
        """
        if t <= 0:
            return 0.0

        df = self.discount_factor_t(t)

        if df <= 0:
            return 0.0

        if compounding == Compounding.CONTINUOUS:
            return -1.0 * _safe_log(df, context=f"zero_rate_t(t={t})") / t

        if compounding == Compounding.SIMPLE:
            return (1.0 / df - 1.0) / t

        if compounding == Compounding.ANNUAL:
            return df ** (-1.0 / t) - 1.0

        if compounding == Compounding.SEMI_ANNUAL:
            return 2.0 * (df ** (-1.0 / (2.0 * t)) - 1.0)

        if compounding == Compounding.QUARTERLY:
            return 4.0 * (df ** (-1.0 / (4.0 * t)) - 1.0)

        if compounding == Compounding.MONTHLY:
            return 12.0 * (df ** (-1.0 / (12.0 * t)) - 1.0)

        raise ValueError(f"Unsupported compounding: {compounding}")

    def forward_rate(
        self,
        start: date,
        end: date,
        compounding: Compounding = Compounding.SIMPLE,
    ) -> float:
        """
        Get the forward rate between two dates.

        Args:
            start: Forward period start
            end: Forward period end
            compounding: Compounding convention

        Returns:
            Forward rate F(0; T1, T2)
        """
        from quantpricer.core.conventions import DayCount

        t1 = DayCount.year_fraction(self.reference_date, start, self.day_count)
        t2 = DayCount.year_fraction(self.reference_date, end, self.day_count)

        return self.forward_rate_t(t1, t2, compounding)

    def forward_rate_t(
        self,
        t1: float,
        t2: float,
        compounding: Compounding = Compounding.SIMPLE,
    ) -> float:
        """
        Get the forward rate between two times.

        Args:
            t1: Forward period start time
            t2: Forward period end time
            compounding: Compounding convention

        Returns:
            Forward rate
        """
        if t2 <= t1:
            return 0.0

        df1 = self.discount_factor_t(t1)
        df2 = self.discount_factor_t(t2)

        if df2 <= 0:
            return 0.0

        tau = t2 - t1

        if compounding == Compounding.SIMPLE:
            return (df1 / df2 - 1.0) / tau

        if compounding == Compounding.CONTINUOUS:
            return -_safe_log(df2 / df1, context=f"forward_rate_t({t1}, {t2})") / tau

        if compounding == Compounding.ANNUAL:
            return (df1 / df2) ** (1.0 / tau) - 1.0

        raise ValueError(f"Unsupported compounding for forward rate: {compounding}")

    def instantaneous_forward(self, t: float) -> float:
        """
        Get the instantaneous forward rate at time t.

        This is the limit of the forward rate as the period shrinks to zero.

        Args:
            t: Time in years

        Returns:
            Instantaneous forward rate f(0, t)
        """
        # Numerical differentiation: f(t) = -d/dt ln(P(t))
        epsilon = 1e-6
        t_plus = t + epsilon
        t_minus = max(0.0, t - epsilon)

        df_plus = self.discount_factor_t(t_plus)
        df_minus = self.discount_factor_t(t_minus)

        return -(
            _safe_log(df_plus, context=f"instantaneous_forward(t={t}) df_plus")
            - _safe_log(df_minus, context=f"instantaneous_forward(t={t}) df_minus")
        ) / (t_plus - t_minus)

    @abstractmethod
    def shift_parallel(self, basis_points: float) -> "Curve":
        """
        Create a parallel-shifted curve.

        Args:
            basis_points: Shift in basis points (1bp = 0.0001)

        Returns:
            New shifted curve
        """
        pass

    def times(self) -> Sequence[float]:
        """Return the pillar times (node points) of the curve."""
        return []

    def discount_factors(self) -> Sequence[float]:
        """Return the discount factors at pillar times."""
        return []


def _safe_log(x: float, context: str = "", strict: bool = True) -> float:
    """
    Safe logarithm that handles edge cases.

    Args:
        x: Value to compute log of
        context: Optional context for error messages
        strict: If True (default), raise NumericalError. If False, log warning and return fallback.

    Returns:
        log(x)

    Raises:
        NumericalError: If x <= 0 and strict=True (default)
    """
    import math
    from quantpricer.core.logging import get_logger
    from quantpricer.core.exceptions import NumericalError

    logger = get_logger("curves.base")

    if x <= 0:
        ctx_msg = f" ({context})" if context else ""
        msg = f"Cannot compute log of non-positive value {x}{ctx_msg}"

        if strict:
            raise NumericalError(msg, {"value": x, "context": context})

        # Log warning and return large negative value (fallback mode)
        logger.warning(f"{msg}, using fallback value -1e10")
        return -1e10

    return math.log(x)
