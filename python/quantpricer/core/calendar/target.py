"""
TARGET (Trans-European) calendar implementation.

Used for EUR payments and ECB operations.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar


class TargetCalendar(Calendar):
    """
    TARGET (Trans-European Automated Real-time Gross Settlement Express Transfer) calendar.

    Used for EUR payments and ECB operations.

    Fixed holidays:
        - New Year's Day (Jan 1)
        - Good Friday
        - Easter Monday
        - Labour Day (May 1)
        - Christmas Day (Dec 25)
        - Boxing Day (Dec 26)
    """

    def __init__(self):
        """Initialize the TARGET calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a TARGET holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)

        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all TARGET holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))    # New Year's Day
        holidays.add(date(year, 5, 1))    # Labour Day
        holidays.add(date(year, 12, 25))  # Christmas
        holidays.add(date(year, 12, 26))  # Boxing Day

        # Easter-based holidays
        easter = self._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        return holidays

    @staticmethod
    def _easter_date(year: int) -> date:
        """
        Calculate Easter Sunday using the Anonymous Gregorian algorithm.

        This is the standard algorithm for computing Easter.
        """
        a = year % 19
        b = year // 100
        c = year % 100
        d = b // 4
        e = b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i = c // 4
        k = c % 4
        l = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * l) // 451
        month = (h + l - 7 * m + 114) // 31
        day = ((h + l - 7 * m + 114) % 31) + 1
        return date(year, month, day)
