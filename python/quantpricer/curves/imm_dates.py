"""
IMM (International Money Market) date utilities.

IMM dates are the 3rd Wednesday of March, June, September, and December.
These dates are used for futures contract expiries and curve construction.

References:
    - CME Group IMM date conventions
    - ISDA documentation for interest rate derivatives
"""

from datetime import date, timedelta
from typing import Iterator, List, Optional

# IMM months: March, June, September, December
IMM_MONTHS = (3, 6, 9, 12)


def is_imm_date(d: date) -> bool:
    """
    Check if a date is an IMM date.

    IMM dates are the 3rd Wednesday of March, June, September, December.

    Args:
        d: Date to check

    Returns:
        True if the date is an IMM date

    Example:
        >>> is_imm_date(date(2024, 3, 20))  # 3rd Wednesday of March 2024
        True
        >>> is_imm_date(date(2024, 3, 21))
        False
    """
    # Must be March, June, September, or December
    if d.month not in IMM_MONTHS:
        return False

    # Must be a Wednesday
    if d.weekday() != 2:  # Wednesday = 2
        return False

    # Must be the 3rd Wednesday (days 15-21)
    if not (15 <= d.day <= 21):
        return False

    return True


def third_wednesday(year: int, month: int) -> date:
    """
    Get the 3rd Wednesday of a given month.

    Args:
        year: Year
        month: Month (1-12)

    Returns:
        Date of the 3rd Wednesday

    Example:
        >>> third_wednesday(2024, 3)
        date(2024, 3, 20)
    """
    # Start from the 1st of the month
    first = date(year, month, 1)

    # Find the first Wednesday
    days_until_wednesday = (2 - first.weekday()) % 7
    first_wednesday = first + timedelta(days=days_until_wednesday)

    # Third Wednesday is 14 days later
    return first_wednesday + timedelta(days=14)


def next_imm_date(from_date: date, include_from: bool = False) -> date:
    """
    Get the next IMM date on or after a given date.

    Args:
        from_date: Reference date
        include_from: If True and from_date is an IMM date, return from_date

    Returns:
        Next IMM date

    Example:
        >>> next_imm_date(date(2024, 1, 15))
        date(2024, 3, 20)  # March 2024 IMM
    """
    if include_from and is_imm_date(from_date):
        return from_date

    # Find the next IMM month
    year = from_date.year
    month = from_date.month

    # Check each IMM month starting from the current quarter
    for imm_month in IMM_MONTHS:
        if imm_month >= month:
            imm_date = third_wednesday(year, imm_month)
            if imm_date > from_date or (include_from and imm_date >= from_date):
                return imm_date

    # If none found in this year, return first IMM of next year
    return third_wednesday(year + 1, 3)


def prev_imm_date(from_date: date, include_from: bool = False) -> date:
    """
    Get the previous IMM date on or before a given date.

    Args:
        from_date: Reference date
        include_from: If True and from_date is an IMM date, return from_date

    Returns:
        Previous IMM date
    """
    if include_from and is_imm_date(from_date):
        return from_date

    # Find the previous IMM month
    year = from_date.year
    month = from_date.month

    # Check each IMM month in reverse
    for imm_month in reversed(IMM_MONTHS):
        if imm_month <= month:
            imm_date = third_wednesday(year, imm_month)
            if imm_date < from_date or (include_from and imm_date <= from_date):
                return imm_date

    # If none found in this year, return last IMM of previous year
    return third_wednesday(year - 1, 12)


def imm_dates(
    start: date,
    end: date,
    include_start: bool = True,
    include_end: bool = True,
) -> List[date]:
    """
    Get all IMM dates within a date range.

    Args:
        start: Start date
        end: End date
        include_start: Include start date if it's an IMM date
        include_end: Include end date if it's an IMM date

    Returns:
        List of IMM dates in the range

    Example:
        >>> imm_dates(date(2024, 1, 1), date(2024, 12, 31))
        [date(2024, 3, 20), date(2024, 6, 19), date(2024, 9, 18), date(2024, 12, 18)]
    """
    result = []

    # Start from the first IMM date >= start
    current = next_imm_date(start, include_from=include_start)

    while current <= end:
        if current < end or include_end:
            result.append(current)
        current = next_imm_date(current + timedelta(days=1))

    return result


def imm_date_iterator(start: date, count: int) -> Iterator[date]:
    """
    Generate a sequence of IMM dates.

    Args:
        start: Start date (first IMM date returned will be >= start)
        count: Number of IMM dates to generate (must be >= 0)

    Yields:
        IMM dates

    Example:
        >>> list(imm_date_iterator(date(2024, 1, 1), 4))
        [date(2024, 3, 20), date(2024, 6, 19), date(2024, 9, 18), date(2024, 12, 18)]
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count == 0:
        return

    current = next_imm_date(start, include_from=True)
    for _ in range(count):
        yield current
        current = next_imm_date(current + timedelta(days=1))


def imm_code(d: date) -> str:
    """
    Get the futures code for an IMM date.

    Convention: Month letter + last digit of year
    - March: H
    - June: M
    - September: U
    - December: Z

    Args:
        d: IMM date

    Returns:
        Futures code (e.g., 'H4' for March 2024)

    Example:
        >>> imm_code(date(2024, 3, 20))
        'H4'
        >>> imm_code(date(2025, 12, 17))
        'Z5'
    """
    month_codes = {3: 'H', 6: 'M', 9: 'U', 12: 'Z'}

    if d.month not in month_codes:
        raise ValueError(f"Date {d} is not in an IMM month")

    return f"{month_codes[d.month]}{d.year % 10}"


def imm_date_from_code(code: str, reference_year: Optional[int] = None) -> date:
    """
    Parse an IMM code to a date.

    Args:
        code: Futures code (e.g., 'H4', 'Z25', 'M2024')
        reference_year: Reference year for 1-digit year codes (defaults to current year)

    Returns:
        IMM date

    Example:
        >>> imm_date_from_code('H4', reference_year=2024)
        date(2024, 3, 20)
        >>> imm_date_from_code('Z25')
        date(2025, 12, 17)
    """
    code_to_month = {'H': 3, 'M': 6, 'U': 9, 'Z': 12}

    code = code.upper()
    if len(code) < 2:
        raise ValueError(f"Invalid IMM code: {code}")

    month_code = code[0]
    if month_code not in code_to_month:
        raise ValueError(f"Invalid month code: {month_code}")

    month = code_to_month[month_code]
    year_str = code[1:]

    if reference_year is None:
        reference_year = date.today().year

    # Parse year
    try:
        if len(year_str) == 1:
            # Single digit: use reference decade
            decade = (reference_year // 10) * 10
            year = decade + int(year_str)
            # Handle decade rollover (e.g., if ref=2029 and code=H0, means 2030)
            if year < reference_year:
                year += 10
        elif len(year_str) == 2:
            # Two digits: 20xx
            year = 2000 + int(year_str)
        elif len(year_str) == 4:
            # Full year
            year = int(year_str)
        else:
            raise ValueError(f"Invalid year in IMM code: {year_str}")
    except ValueError as e:
        if "invalid literal" in str(e):
            raise ValueError(f"Invalid year in IMM code: {year_str}") from e
        raise

    return third_wednesday(year, month)


def imm_month_offset(from_date: date, offset: int) -> date:
    """
    Get the IMM date that is a given number of IMM months away.

    Args:
        from_date: Reference date
        offset: Number of IMM months (positive = forward, negative = backward)

    Returns:
        Target IMM date

    Example:
        >>> imm_month_offset(date(2024, 1, 1), 0)  # Current/next IMM
        date(2024, 3, 20)
        >>> imm_month_offset(date(2024, 1, 1), 2)  # 2 IMM months forward
        date(2024, 9, 18)
    """
    if offset >= 0:
        # Forward from next IMM date
        current = next_imm_date(from_date, include_from=True)
        for _ in range(offset):
            current = next_imm_date(current + timedelta(days=1))
        return current
    else:
        # Backward from previous IMM date
        current = prev_imm_date(from_date, include_from=True)
        for _ in range(-offset):
            current = prev_imm_date(current - timedelta(days=1))
        return current


def years_to_imm_dates(num_years: int, start: Optional[date] = None) -> List[date]:
    """
    Get IMM dates for a number of years starting from a reference date.

    Useful for constructing futures strips for curve building.

    Args:
        num_years: Number of years of IMM dates
        start: Start date (defaults to today)

    Returns:
        List of IMM dates

    Example:
        >>> len(years_to_imm_dates(2, date(2024, 1, 1)))
        8  # 4 IMM dates per year
    """
    if start is None:
        start = date.today()

    end = date(start.year + num_years, start.month, start.day)
    return imm_dates(start, end)


def strip_schedule(
    start: date,
    num_contracts: int,
    skip_first: bool = False,
) -> List[tuple[date, date]]:
    """
    Generate an IMM strip schedule for futures-based curve building.

    Each tuple represents (start_date, end_date) for a futures contract.

    Args:
        start: Reference date
        num_contracts: Number of contracts in the strip
        skip_first: If True, skip the first (front) contract

    Returns:
        List of (start_date, end_date) tuples

    Example:
        >>> schedule = strip_schedule(date(2024, 1, 15), 4)
        >>> schedule[0]
        (date(2024, 1, 15), date(2024, 3, 20))  # Front contract
        >>> schedule[1]
        (date(2024, 3, 20), date(2024, 6, 19))  # Second contract
    """
    result = []

    imm_list = list(imm_date_iterator(start, num_contracts + 1))

    start_idx = 1 if skip_first else 0

    # First contract: from start to first IMM
    if not skip_first:
        result.append((start, imm_list[0]))

    # Subsequent contracts: IMM to IMM
    for i in range(start_idx, len(imm_list) - 1):
        result.append((imm_list[i], imm_list[i + 1]))

    return result[:num_contracts]
