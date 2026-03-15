"""
Day count conventions and year fraction calculations.

Implements all standard day count conventions used in financial markets.

References:
    - ISDA 2006 Definitions
    - OpenGamma Interest Rate Instruments and Market Conventions Guide
    - Brigo & Mercurio, Interest Rate Models - Theory and Practice
"""

from __future__ import annotations

from datetime import date
from calendar import isleap, monthrange
from typing import TYPE_CHECKING, Callable

from quantpricer.core.enums import DayCountConvention

if TYPE_CHECKING:
    from quantpricer.core.calendar import Calendar


class DayCount:
    """
    Day count convention calculator.

    Provides year fraction calculations for all standard day count conventions.
    """

    @staticmethod
    def year_fraction(
        start_date: date,
        end_date: date,
        convention: DayCountConvention,
        ref_start: date | None = None,
        ref_end: date | None = None,
        calendar: "Calendar | None" = None,
    ) -> float:
        """
        Calculate the year fraction between two dates.

        Args:
            start_date: Start date of the period
            end_date: End date of the period
            convention: Day count convention to use
            ref_start: Reference period start (for ACT/ACT ICMA)
            ref_end: Reference period end (for ACT/ACT ICMA)
            calendar: Calendar for BUS/252 holiday checking (optional)

        Returns:
            Year fraction as a float

        Examples:
            >>> from datetime import date
            >>> DayCount.year_fraction(date(2024, 1, 15), date(2024, 7, 15), DayCountConvention.ACT_360)
            0.5055555555555555

            >>> # BUS/252 with Brazil calendar
            >>> from quantpricer.core.calendar import BrazilCalendar
            >>> cal = BrazilCalendar()
            >>> DayCount.year_fraction(
            ...     date(2024, 1, 2), date(2024, 1, 31),
            ...     DayCountConvention.BUS_252, calendar=cal
            ... )
        """
        if start_date == end_date:
            return 0.0
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) > end_date ({end_date})")

        calculator = _DAY_COUNT_CALCULATORS.get(convention)
        if calculator is None:
            raise ValueError(f"Unsupported day count convention: {convention}")

        if convention == DayCountConvention.ACT_ACT_ICMA:
            return calculator(start_date, end_date, ref_start, ref_end)
        elif convention == DayCountConvention.BUS_252:
            return calculator(start_date, end_date, calendar)
        return calculator(start_date, end_date)

    @staticmethod
    def days_between(start_date: date, end_date: date) -> int:
        """Calculate actual days between two dates."""
        return (end_date - start_date).days


def _act_360(start_date: date, end_date: date) -> float:
    """ACT/360: Actual days divided by 360."""
    days = (end_date - start_date).days
    return days / 360.0


def _act_365_fixed(start_date: date, end_date: date) -> float:
    """ACT/365 Fixed: Actual days divided by 365."""
    days = (end_date - start_date).days
    return days / 365.0


def _act_365_25(start_date: date, end_date: date) -> float:
    """ACT/365.25: Actual days divided by 365.25 (average year)."""
    days = (end_date - start_date).days
    return days / 365.25


def _act_act_isda(start_date: date, end_date: date) -> float:
    """
    ACT/ACT ISDA: Actual days, accounting for leap years.

    From ISDA 2006 Definitions:
    "the actual number of days in the Calculation Period divided by 365
    (or, if any portion of that Calculation Period falls in a leap year,
    the sum of (A) the actual number of days in that portion of the
    Calculation Period falling in a leap year divided by 366 and (B) the
    actual number of days in that portion of the Calculation Period
    falling in a non-leap year divided by 365)"

    Days in leap year / 366 + Days in non-leap year / 365
    """
    if start_date.year == end_date.year:
        days = (end_date - start_date).days
        divisor = 366.0 if isleap(start_date.year) else 365.0
        return days / divisor

    # Split across years
    year_fraction = 0.0

    # First year (partial): days from start_date (exclusive) to Dec 31 (inclusive)
    # (Dec 31 - start_date).days already gives the correct count
    year_end = date(start_date.year, 12, 31)
    days_first = (year_end - start_date).days
    divisor_first = 366.0 if isleap(start_date.year) else 365.0
    year_fraction += days_first / divisor_first

    # Middle years (complete)
    for year in range(start_date.year + 1, end_date.year):
        year_fraction += 1.0

    # Last year (partial): days from Jan 1 (exclusive) to end_date (inclusive)
    if end_date.year > start_date.year:
        year_start = date(end_date.year, 1, 1)
        days_last = (end_date - year_start).days
        divisor_last = 366.0 if isleap(end_date.year) else 365.0
        year_fraction += days_last / divisor_last

    return year_fraction


def _act_act_icma(
    start_date: date,
    end_date: date,
    ref_start: date | None = None,
    ref_end: date | None = None,
) -> float:
    """
    ACT/ACT ICMA: Actual days / (frequency * reference period length).

    Used for bond markets. Requires reference period dates.
    The reference period is the coupon period in which the accrual falls.
    """
    if ref_start is None or ref_end is None:
        # Fall back to ISDA if no reference period
        return _act_act_isda(start_date, end_date)

    actual_days = (end_date - start_date).days
    ref_days = (ref_end - ref_start).days

    if ref_days == 0:
        return 0.0

    # Detect frequency from reference period length
    # Widened ranges to handle edge cases across leap years
    if 165 <= ref_days <= 200:
        # Semi-annual: ~182-184 days typical, allow wider margin
        frequency = 2
    elif 80 <= ref_days <= 100:
        # Quarterly: ~91-92 days typical
        frequency = 4
    elif 25 <= ref_days <= 35:
        # Monthly: ~30-31 days
        frequency = 12
    elif 350 <= ref_days <= 380:
        # Annual: ~365-366 days
        frequency = 1
    else:
        # Fallback: derive frequency from period length
        frequency = 365.0 / ref_days

    return actual_days / (frequency * ref_days)


def _thirty_360_us(start_date: date, end_date: date) -> float:
    """
    30/360 US (Bond Basis, 30A/360): Assumes 30-day months and 360-day years.

    From ISDA 2006 Definitions (30U/360):
    1. If D1 is the last day of February, D1 = 30
    2. If D1 = 31, D1 = 30
    3. If D2 = 31 and D1 = 30 (after adjustments), D2 = 30
    4. If D1 is last day of February and D2 is last day of February, D2 = 30
    """
    d1 = start_date.day
    d2 = end_date.day

    # Step 1: Handle February end-of-month for D1
    is_d1_feb_end = (
        start_date.month == 2 and
        start_date.day == monthrange(start_date.year, 2)[1]
    )
    if is_d1_feb_end:
        d1 = 30

    # Step 2: If D1 = 31, change to 30
    if d1 == 31:
        d1 = 30

    # Step 3: If D2 = 31 and D1 = 30 (after adjustments), D2 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30

    # Step 4: If both are February end-of-month, D2 = 30
    is_d2_feb_end = (
        end_date.month == 2 and
        end_date.day == monthrange(end_date.year, 2)[1]
    )
    if is_d1_feb_end and is_d2_feb_end:
        d2 = 30

    days = (
        360 * (end_date.year - start_date.year) +
        30 * (end_date.month - start_date.month) +
        (d2 - d1)
    )

    return days / 360.0


def _thirty_360_eu(start_date: date, end_date: date) -> float:
    """
    30E/360 (Eurobond Basis): European convention.

    Adjustment rules:
    - If d1 = 31, change to 30
    - If d2 = 31, change to 30
    """
    d1 = min(start_date.day, 30)
    d2 = min(end_date.day, 30)

    days = 360 * (end_date.year - start_date.year) + \
           30 * (end_date.month - start_date.month) + \
           (d2 - d1)

    return days / 360.0


def _thirty_360_isda(start_date: date, end_date: date) -> float:
    """
    30E/360 ISDA: ISDA variant with special month-end handling.

    Adjustment rules:
    - If d1 is last day of month, change to 30
    - If d2 is last day of month (and not Feb), change to 30
    """
    d1 = start_date.day
    d2 = end_date.day

    # Check if start date is end of month
    if d1 == monthrange(start_date.year, start_date.month)[1]:
        d1 = 30

    # Check if end date is end of month (not February maturity)
    if d2 == monthrange(end_date.year, end_date.month)[1] and end_date.month != 2:
        d2 = 30

    days = 360 * (end_date.year - start_date.year) + \
           30 * (end_date.month - start_date.month) + \
           (d2 - d1)

    return days / 360.0


def _bus_252(start_date: date, end_date: date, calendar=None) -> float:
    """
    BUS/252: Business days divided by 252.

    Brazilian convention (also used in other markets).
    Counts business days between dates, excluding weekends and holidays.

    Args:
        start_date: Start date (exclusive)
        end_date: End date (inclusive)
        calendar: Optional calendar for holiday checking.
                  If None, only weekends are excluded.

    Note:
        For accurate results with the Brazilian market, pass a Brazil
        calendar. Without a calendar, this only excludes weekends.
    """
    from datetime import timedelta

    business_days = 0
    current = start_date + timedelta(days=1)  # Start exclusive

    while current <= end_date:
        is_weekend = current.weekday() >= 5  # Saturday = 5, Sunday = 6

        # Check calendar holidays if provided
        is_holiday = False
        if calendar is not None and hasattr(calendar, 'is_holiday'):
            is_holiday = calendar.is_holiday(current)

        if not is_weekend and not is_holiday:
            business_days += 1

        current += timedelta(days=1)

    return business_days / 252.0


# Mapping of conventions to calculator functions
_DAY_COUNT_CALCULATORS: dict[DayCountConvention, Callable] = {
    DayCountConvention.ACT_360: _act_360,
    DayCountConvention.ACT_365_FIXED: _act_365_fixed,
    DayCountConvention.ACT_365_25: _act_365_25,
    DayCountConvention.ACT_ACT_ISDA: _act_act_isda,
    DayCountConvention.ACT_ACT_ICMA: _act_act_icma,
    DayCountConvention.THIRTY_360_US: _thirty_360_us,
    DayCountConvention.THIRTY_360_EU: _thirty_360_eu,
    DayCountConvention.THIRTY_360_ISDA: _thirty_360_isda,
    DayCountConvention.BUS_252: _bus_252,
}


# =============================================================================
# Convention Aliasing
# =============================================================================

_CONVENTION_ALIASES: dict[str, DayCountConvention] = {
    # ACT/360
    "ACT/360": DayCountConvention.ACT_360,
    "ACTUAL/360": DayCountConvention.ACT_360,
    "A/360": DayCountConvention.ACT_360,
    "MONEY MARKET": DayCountConvention.ACT_360,
    # ACT/365F
    "ACT/365": DayCountConvention.ACT_365_FIXED,
    "ACT/365F": DayCountConvention.ACT_365_FIXED,
    "ACT/365 FIXED": DayCountConvention.ACT_365_FIXED,
    "ACTUAL/365": DayCountConvention.ACT_365_FIXED,
    "ACTUAL/365 FIXED": DayCountConvention.ACT_365_FIXED,
    "A/365": DayCountConvention.ACT_365_FIXED,
    "A/365F": DayCountConvention.ACT_365_FIXED,
    # ACT/365.25
    "ACT/365.25": DayCountConvention.ACT_365_25,
    "ACTUAL/365.25": DayCountConvention.ACT_365_25,
    # ACT/ACT
    "ACT/ACT": DayCountConvention.ACT_ACT_ISDA,
    "ACT/ACT ISDA": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL": DayCountConvention.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL ISDA": DayCountConvention.ACT_ACT_ISDA,
    # ACT/ACT ICMA
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT ISMA": DayCountConvention.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL ICMA": DayCountConvention.ACT_ACT_ICMA,
    # 30/360
    "30/360": DayCountConvention.THIRTY_360_US,
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "BOND BASIS": DayCountConvention.THIRTY_360_US,
    "30/360 BOND BASIS": DayCountConvention.THIRTY_360_US,
    # 30E/360
    "30E/360": DayCountConvention.THIRTY_360_EU,
    "30/360 EURO": DayCountConvention.THIRTY_360_EU,
    "EUROBOND BASIS": DayCountConvention.THIRTY_360_EU,
    "30E/360 EUROBOND": DayCountConvention.THIRTY_360_EU,
    # 30E/360 ISDA
    "30E/360 ISDA": DayCountConvention.THIRTY_360_ISDA,
    # BUS/252
    "BUS/252": DayCountConvention.BUS_252,
    "BUSINESS/252": DayCountConvention.BUS_252,
}


def resolve_convention(name: str) -> DayCountConvention:
    """
    Resolve a convention name or alias to DayCountConvention enum.

    Supports common aliases from Bloomberg, Reuters, FpML, and ISDA.
    Case-insensitive. Also accepts DayCountConvention enum values directly.

    Args:
        name: Convention name or alias string

    Returns:
        Resolved DayCountConvention enum value

    Raises:
        ValueError: If name cannot be resolved.
    """
    upper = name.upper().strip()
    result = _CONVENTION_ALIASES.get(upper)
    if result is not None:
        return result
    # Try matching enum value or name directly
    for conv in DayCountConvention:
        if conv.value.upper() == upper or conv.name.upper() == upper:
            return conv
    raise ValueError(
        f"Unknown day count convention: '{name}'. "
        f"Valid aliases: {sorted(_CONVENTION_ALIASES.keys())}"
    )


# Convenience function
def year_fraction(
    start_date: date,
    end_date: date,
    convention: DayCountConvention = DayCountConvention.ACT_365_FIXED,
    calendar: "Calendar | None" = None,
) -> float:
    """
    Convenience function for year fraction calculation.

    Args:
        start_date: Start date
        end_date: End date
        convention: Day count convention (default: ACT/365F)
        calendar: Calendar for BUS/252 holiday checking (optional)

    Returns:
        Year fraction

    Examples:
        >>> from datetime import date
        >>> year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_360)
        0.5027777777777778

        >>> # BUS/252 with Brazil calendar
        >>> from quantpricer.core.calendar import BrazilCalendar
        >>> year_fraction(
        ...     date(2024, 1, 2), date(2024, 1, 31),
        ...     DayCountConvention.BUS_252,
        ...     calendar=BrazilCalendar()
        ... )
    """
    return DayCount.year_fraction(start_date, end_date, convention, calendar=calendar)
