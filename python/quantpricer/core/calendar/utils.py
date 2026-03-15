"""
Calendar utility functions.

Helper functions for date calculations including spot dates and maturity dates.
"""

import calendar as cal_module
from datetime import date, timedelta

from quantpricer.core.enums import BusinessDayConvention
from quantpricer.core.calendar.base import Calendar


def spot_date(
    trade_date: date,
    calendar: Calendar,
    spot_lag: int = 2,
) -> date:
    """
    Calculate the spot date from a trade date.

    The spot date is the settlement date for most instruments.
    Standard convention is T+2 (two business days after trade date).

    From Ametrano & Bianchetti (2013), Section 4.3.1:
        "spot date = t₀ + 2 business days"

    Args:
        trade_date: Trade/reference date (t₀)
        calendar: Business calendar for the currency
        spot_lag: Number of business days to spot (default: 2)

    Returns:
        Spot date

    Example:
        >>> from quantpricer.core.calendar import spot_date, TargetCalendar
        >>> # If Tuesday Dec 11, 2012, spot is Thursday Dec 13, 2012
        >>> spot_date(date(2012, 12, 11), TargetCalendar())
        datetime.date(2012, 12, 13)
    """
    return calendar.advance(trade_date, days=spot_lag, business_days=True)


def maturity_date(
    spot: date,
    tenor: str,
    calendar: Calendar,
    convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING,
    end_of_month: bool = True,
) -> date:
    """
    Calculate maturity date from spot date and tenor.

    Args:
        spot: Spot date
        tenor: Tenor string (e.g., "3M", "1Y", "5Y")
        calendar: Business calendar
        convention: Business day convention
        end_of_month: Apply end-of-month rule

    Returns:
        Adjusted maturity date
    """
    tenor = tenor.upper().strip()
    is_eom = spot.day == cal_module.monthrange(spot.year, spot.month)[1]

    # Parse tenor
    # Special overnight/short tenors
    if tenor in ("ON", "O/N", "OVERNIGHT"):
        raw_date = spot + timedelta(days=1)
    elif tenor in ("TN", "T/N", "TOM/NEXT"):
        raw_date = spot + timedelta(days=2)
    elif tenor in ("SN", "S/N", "SPOT/NEXT"):
        raw_date = spot + timedelta(days=3)
    elif tenor.endswith("D"):
        days = int(tenor[:-1])
        raw_date = spot + timedelta(days=days)
    elif tenor.endswith("W"):
        weeks = int(tenor[:-1])
        raw_date = spot + timedelta(weeks=weeks)
    elif tenor.endswith("M"):
        months = int(tenor[:-1])
        raw_date = _add_months(spot, months, end_of_month and is_eom)
    elif tenor.endswith("Y"):
        years = int(tenor[:-1])
        raw_date = _add_months(spot, years * 12, end_of_month and is_eom)
    else:
        raise ValueError(f"Cannot parse tenor: {tenor}")

    return calendar.adjust(raw_date, convention)


def _add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add months to a date, handling end-of-month logic."""
    total_months = d.year * 12 + d.month - 1 + months
    new_year = total_months // 12
    new_month = total_months % 12 + 1

    last_day_new_month = cal_module.monthrange(new_year, new_month)[1]

    if preserve_eom:
        new_day = last_day_new_month
    else:
        new_day = min(d.day, last_day_new_month)

    return date(new_year, new_month, new_day)
