"""
Payment schedule generation.

Generates cash flow schedules for fixed income instruments with proper
date adjustments and stub handling.

References:
    - ISDA 2006 Definitions
    - QuantLib schedule generation conventions
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from dateutil.relativedelta import relativedelta
from typing import Iterator

from quantpricer.core.enums import BusinessDayConvention, Frequency
from quantpricer.core.calendar import Calendar, NullCalendar

# Type hints for forward reference (avoid circular import)
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from quantpricer.core.cashflow import CashflowSchedule, CashflowType


@dataclass(frozen=True)
class SchedulePeriod:
    """
    A single period in a payment schedule.
    """
    start_date: date
    end_date: date
    payment_date: date
    is_stub: bool = False

    @property
    def days(self) -> int:
        """Number of days in the period."""
        return (self.end_date - self.start_date).days

    def to_unified_cashflow(
        self,
        amount: float,
        cashflow_type: "CashflowType",
        currency: str = "USD",
        rate: float | None = None,
        period: int | None = None,
        day_count: str | None = None,
    ) -> "UnifiedCashflow":
        """
        Convert this period to a UnifiedCashflow.

        Args:
            amount: The cashflow amount.
            cashflow_type: Type of cashflow (COUPON, PRINCIPAL, etc.).
            currency: ISO currency code.
            rate: Optional interest/coupon rate.
            period: Optional period number.
            day_count: Optional day count convention string.

        Returns:
            UnifiedCashflow representing this period.
        """
        from quantpricer.core.cashflow import UnifiedCashflow

        return UnifiedCashflow(
            payment_date=self.payment_date,
            amount=amount,
            cashflow_type=cashflow_type,
            currency=currency,
            accrual_start=self.start_date,
            accrual_end=self.end_date,
            accrual_days=self.days,
            day_count=day_count,
            rate=rate,
            period=period,
            metadata={"is_stub": self.is_stub},
        )


@dataclass
class Schedule:
    """
    A complete payment schedule.

    Contains all periods from effective date to maturity.
    """
    periods: list[SchedulePeriod] = field(default_factory=list)

    def __iter__(self) -> Iterator[SchedulePeriod]:
        """Iterate over periods."""
        return iter(self.periods)

    def __len__(self) -> int:
        """Number of periods."""
        return len(self.periods)

    def __getitem__(self, index: int) -> SchedulePeriod:
        """Get period by index."""
        return self.periods[index]

    @property
    def dates(self) -> list[date]:
        """All unique dates in the schedule (start, ends, payments)."""
        all_dates = set()
        for period in self.periods:
            all_dates.add(period.start_date)
            all_dates.add(period.end_date)
            all_dates.add(period.payment_date)
        return sorted(all_dates)

    @property
    def payment_dates(self) -> list[date]:
        """All payment dates."""
        return [p.payment_date for p in self.periods]

    @property
    def accrual_start_dates(self) -> list[date]:
        """All accrual start dates."""
        return [p.start_date for p in self.periods]

    @property
    def accrual_end_dates(self) -> list[date]:
        """All accrual end dates."""
        return [p.end_date for p in self.periods]

    @property
    def effective_date(self) -> date:
        """Schedule effective date (first accrual start)."""
        if not self.periods:
            raise ValueError("Schedule has no periods")
        return self.periods[0].start_date

    @property
    def termination_date(self) -> date:
        """Schedule termination date (last accrual end)."""
        if not self.periods:
            raise ValueError("Schedule has no periods")
        return self.periods[-1].end_date

    def to_cashflow_schedule(
        self,
        notional: float,
        rate: float,
        cashflow_type: "CashflowType | None" = None,
        currency: str = "USD",
        day_count: str | None = None,
        include_principal: bool = False,
        instrument_id: str | None = None,
    ) -> "CashflowSchedule":
        """
        Convert this schedule to a CashflowSchedule with cashflow amounts.

        This is the primary integration point between Schedule (date generation)
        and CashflowSchedule (cashflow analytics).

        Args:
            notional: Principal/notional amount.
            rate: Annual coupon/interest rate (as decimal, e.g., 0.05 for 5%).
            cashflow_type: Type for coupon cashflows. Defaults to COUPON.
            currency: ISO currency code.
            day_count: Day count convention string (e.g., "ACT/360").
            include_principal: If True, adds a principal redemption at maturity.
            instrument_id: Optional identifier for the instrument.

        Returns:
            CashflowSchedule with calculated cashflow amounts.

        Example:
            >>> schedule = generate_schedule(
            ...     effective_date=date(2024, 1, 15),
            ...     termination_date=date(2029, 1, 15),
            ...     frequency=Frequency.SEMI_ANNUAL,
            ... )
            >>> cf_schedule = schedule.to_cashflow_schedule(
            ...     notional=1_000_000,
            ...     rate=0.05,
            ...     currency="USD",
            ...     include_principal=True,
            ... )
        """
        from quantpricer.core.cashflow import (
            CashflowSchedule,
            CashflowType,
            UnifiedCashflow,
        )

        if cashflow_type is None:
            cashflow_type = CashflowType.COUPON

        cashflows = []

        for i, period in enumerate(self.periods):
            # Calculate coupon amount: notional * rate * accrual_fraction
            accrual_fraction = period.days / 365.0  # Simplified; use day_count for precision
            coupon_amount = notional * rate * accrual_fraction

            cf = period.to_unified_cashflow(
                amount=coupon_amount,
                cashflow_type=cashflow_type,
                currency=currency,
                rate=rate,
                period=i,
                day_count=day_count,
            )
            cashflows.append(cf)

        # Add principal redemption at maturity if requested
        if include_principal and self.periods:
            last_period = self.periods[-1]
            principal_cf = UnifiedCashflow(
                payment_date=last_period.payment_date,
                amount=notional,
                cashflow_type=CashflowType.PRINCIPAL,
                currency=currency,
                period=len(self.periods) - 1,
            )
            cashflows.append(principal_cf)

        return CashflowSchedule(
            cashflows=cashflows,
            instrument_id=instrument_id,
            currency=currency,
        )


class StubPosition:
    """Stub period position."""
    NONE = "none"
    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    SHORT_BACK = "short_back"
    LONG_BACK = "long_back"


class ScheduleGenerator:
    """
    Generate payment schedules for fixed income instruments.

    Handles:
        - Regular periodic schedules
        - Front and back stubs
        - Business day adjustments
        - End-of-month conventions
    """

    def __init__(
        self,
        effective_date: date,
        termination_date: date,
        frequency: Frequency,
        calendar: Calendar | None = None,
        business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
        termination_convention: BusinessDayConvention | None = None,
        end_of_month: bool = False,
        first_date: date | None = None,
        next_to_last_date: date | None = None,
    ):
        """
        Initialize the schedule generator.

        Args:
            effective_date: When the schedule becomes effective
            termination_date: Final date of the schedule
            frequency: Payment frequency
            calendar: Holiday calendar for adjustments
            business_day_convention: How to adjust non-business days
            termination_convention: Convention for termination date (defaults to business_day_convention)
            end_of_month: If True and effective falls on EOM, keep all dates at EOM
            first_date: First regular period date (creates front stub if different from effective)
            next_to_last_date: Last regular period date (creates back stub if different from termination)
        """
        self.effective_date = effective_date
        self.termination_date = termination_date
        self.frequency = frequency
        self.calendar = calendar or NullCalendar()
        self.business_day_convention = business_day_convention
        self.termination_convention = termination_convention or business_day_convention
        self.end_of_month = end_of_month
        self.first_date = first_date
        self.next_to_last_date = next_to_last_date

        if effective_date >= termination_date:
            raise ValueError("Effective date must be before termination date")

    def generate(self) -> Schedule:
        """
        Generate the payment schedule.

        Returns:
            Schedule object with all periods
        """
        if self.frequency == Frequency.ZERO:
            # Zero coupon: single period from effective to termination
            return self._generate_zero_coupon()

        # Build the schedule backward from termination
        unadjusted_dates = self._generate_unadjusted_dates()

        # Adjust dates
        adjusted_dates = self._adjust_dates(unadjusted_dates)

        # Build periods
        periods = self._build_periods(adjusted_dates, unadjusted_dates)

        return Schedule(periods=periods)

    def _generate_zero_coupon(self) -> Schedule:
        """Generate schedule for zero-coupon instrument."""
        adj_effective = self.calendar.adjust(self.effective_date, self.business_day_convention)
        adj_termination = self.calendar.adjust(self.termination_date, self.termination_convention)

        period = SchedulePeriod(
            start_date=adj_effective,
            end_date=adj_termination,
            payment_date=adj_termination,
            is_stub=False,
        )
        return Schedule(periods=[period])

    def _generate_unadjusted_dates(self) -> list[date]:
        """Generate unadjusted schedule dates."""
        dates = []

        # Start building backwards from termination
        # (or next_to_last_date if specified)
        end_point = self.next_to_last_date or self.termination_date
        start_point = self.first_date or self.effective_date

        # Calculate period length in months
        months_per_period = 12 // self.frequency.value if self.frequency.value > 0 else 0

        # Generate dates backwards from end point
        backward_dates = [end_point]
        current = end_point

        while True:
            # Move back by one period
            previous = self._advance_months(current, -months_per_period)

            if previous <= start_point:
                break

            backward_dates.append(previous)
            current = previous

        backward_dates.reverse()

        # Add effective date at front
        dates = [self.effective_date]

        # Add first_date if it creates a stub
        if self.first_date and self.first_date != backward_dates[0]:
            dates.append(self.first_date)

        # Add regular dates
        for d in backward_dates:
            if d not in dates:
                dates.append(d)

        # Add termination date if it creates a back stub
        if self.next_to_last_date and self.termination_date not in dates:
            dates.append(self.termination_date)
        elif self.termination_date not in dates:
            dates.append(self.termination_date)  # pragma: no cover

        # Sort and deduplicate
        dates = sorted(set(dates))

        return dates

    def _advance_months(self, d: date, months: int) -> date:
        """Advance a date by a number of months, handling end-of-month."""
        result = d + relativedelta(months=months)

        if self.end_of_month and self._is_end_of_month(d):
            # Keep at end of month
            result = self._to_end_of_month(result)

        return result

    @staticmethod
    def _is_end_of_month(d: date) -> bool:
        """Check if date is the last day of its month."""
        next_month = d + relativedelta(months=1)
        return (d + timedelta(days=1)).month != d.month

    @staticmethod
    def _to_end_of_month(d: date) -> date:
        """Move date to end of its month."""
        next_month = d + relativedelta(months=1)
        return date(next_month.year, next_month.month, 1) - timedelta(days=1)

    def _adjust_dates(self, unadjusted_dates: list[date]) -> list[date]:
        """Apply business day adjustments to all dates."""
        if not unadjusted_dates:
            return []

        adjusted = []
        for i, d in enumerate(unadjusted_dates):
            if i == 0:
                # Effective date
                adjusted.append(self.calendar.adjust(d, self.business_day_convention))
            elif i == len(unadjusted_dates) - 1:
                # Termination date
                adjusted.append(self.calendar.adjust(d, self.termination_convention))
            else:
                # Regular dates
                adjusted.append(self.calendar.adjust(d, self.business_day_convention))

        return adjusted

    def _build_periods(
        self, adjusted_dates: list[date], unadjusted_dates: list[date]
    ) -> list[SchedulePeriod]:
        """Build schedule periods from adjusted dates."""
        if len(adjusted_dates) < 2:
            return []

        periods = []
        months_per_period = 12 // self.frequency.value if self.frequency.value > 0 else 0
        expected_days = months_per_period * 30  # Approximate

        # Use proportional threshold: 10% of expected period length
        # This handles all period lengths correctly:
        # - Monthly (30d): threshold = 3d
        # - Quarterly (90d): threshold = 9d
        # - Semi-annual (180d): threshold = 18d
        # - Annual (360d): threshold = 36d
        stub_threshold = max(expected_days * 0.10, 3)  # Minimum 3 days for very short periods

        for i in range(len(adjusted_dates) - 1):
            start = adjusted_dates[i]
            end = adjusted_dates[i + 1]

            # Determine if this is a stub period
            actual_days = (unadjusted_dates[i + 1] - unadjusted_dates[i]).days
            is_stub = abs(actual_days - expected_days) > stub_threshold

            period = SchedulePeriod(
                start_date=start,
                end_date=end,
                payment_date=end,  # Payment on end date by default
                is_stub=is_stub,
            )
            periods.append(period)

        return periods


def generate_schedule(
    effective_date: date,
    termination_date: date,
    frequency: Frequency,
    calendar: Calendar | None = None,
    convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
) -> Schedule:
    """
    Convenience function to generate a simple schedule.

    Args:
        effective_date: Schedule start
        termination_date: Schedule end
        frequency: Payment frequency
        calendar: Holiday calendar
        convention: Business day convention

    Returns:
        Generated schedule
    """
    generator = ScheduleGenerator(
        effective_date=effective_date,
        termination_date=termination_date,
        frequency=frequency,
        calendar=calendar,
        business_day_convention=convention,
    )
    return generator.generate()
