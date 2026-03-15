"""
G10 developed market calendar implementations.

Includes: US, UK, Japan, Switzerland, Australia, Canada, New Zealand.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar
from quantpricer.core.calendar.target import TargetCalendar
from quantpricer.core.calendar.lunar import matariki


class USSettlementCalendar(Calendar):
    """
    US Settlement calendar (SIFMA/Federal Reserve).

    Used for USD payments and US government securities.

    Holidays:
        - New Year's Day
        - Martin Luther King Jr. Day (3rd Monday of January)
        - Presidents' Day (3rd Monday of February)
        - Memorial Day (Last Monday of May)
        - Juneteenth (June 19, observed)
        - Independence Day (July 4, observed)
        - Labor Day (1st Monday of September)
        - Columbus Day (2nd Monday of October)
        - Veterans Day (November 11, observed)
        - Thanksgiving (4th Thursday of November)
        - Christmas Day (observed)
    """

    def __init__(self):
        """Initialize the US Settlement calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a US Settlement holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)

        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all US Settlement holidays for a year."""
        holidays = set()

        # New Year's Day (observed)
        holidays.add(self._observe(date(year, 1, 1)))

        # MLK Day (3rd Monday of January)
        holidays.add(self._nth_weekday(year, 1, 0, 3))  # 3rd Monday

        # Presidents' Day (3rd Monday of February)
        holidays.add(self._nth_weekday(year, 2, 0, 3))

        # Memorial Day (last Monday of May)
        holidays.add(self._last_weekday(year, 5, 0))

        # Juneteenth (observed) - since 2021
        if year >= 2021:
            holidays.add(self._observe(date(year, 6, 19)))

        # Independence Day (observed)
        holidays.add(self._observe(date(year, 7, 4)))

        # Labor Day (1st Monday of September)
        holidays.add(self._nth_weekday(year, 9, 0, 1))

        # Columbus Day (2nd Monday of October)
        holidays.add(self._nth_weekday(year, 10, 0, 2))

        # Veterans Day (observed)
        holidays.add(self._observe(date(year, 11, 11)))

        # Thanksgiving (4th Thursday of November)
        holidays.add(self._nth_weekday(year, 11, 3, 4))  # 4th Thursday

        # Christmas (observed)
        holidays.add(self._observe(date(year, 12, 25)))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """Apply Saturday/Sunday observation rules."""
        if d.weekday() == 5:  # Saturday -> Friday
            return d - timedelta(days=1)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        first_weekday = first.weekday()

        # Days until first occurrence of weekday
        days_to_add = (weekday - first_weekday) % 7
        first_occurrence = first + timedelta(days=days_to_add)

        # Add (n-1) weeks
        return first_occurrence + timedelta(weeks=n - 1)

    @staticmethod
    def _last_weekday(year: int, month: int, weekday: int) -> date:
        """Find the last occurrence of a weekday in a month."""
        # Start from last day of month
        if month == 12:
            last = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last = date(year, month + 1, 1) - timedelta(days=1)

        # Go back to the weekday
        days_back = (last.weekday() - weekday) % 7
        return last - timedelta(days=days_back)


class UKCalendar(Calendar):
    """
    UK (London) Settlement calendar.

    Used for GBP payments and UK financial instruments.

    Holidays:
        - New Year's Day (observed)
        - Good Friday
        - Easter Monday
        - Early May Bank Holiday (1st Monday in May)
        - Spring Bank Holiday (last Monday in May)
        - Summer Bank Holiday (last Monday in August)
        - Christmas Day (observed)
        - Boxing Day (observed)
    """

    def __init__(self):
        """Initialize the UK calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a UK holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all UK holidays for a year."""
        holidays = set()

        # New Year's Day (observed)
        holidays.add(self._observe(date(year, 1, 1)))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        # Early May Bank Holiday (1st Monday in May)
        holidays.add(self._nth_weekday(year, 5, 0, 1))

        # Spring Bank Holiday (last Monday in May)
        holidays.add(self._last_weekday(year, 5, 0))

        # Summer Bank Holiday (last Monday in August)
        holidays.add(self._last_weekday(year, 8, 0))

        # Christmas Day (observed)
        holidays.add(self._observe_christmas(date(year, 12, 25)))

        # Boxing Day (observed)
        holidays.add(self._observe_boxing_day(date(year, 12, 25), date(year, 12, 26)))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """Apply Saturday/Sunday observation rules."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _observe_christmas(d: date) -> date:
        """Observe Christmas Day."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _observe_boxing_day(christmas: date, boxing: date) -> date:
        """Observe Boxing Day (must not clash with Christmas observation)."""
        if boxing.weekday() == 5:  # Saturday -> Monday
            return boxing + timedelta(days=2)
        if boxing.weekday() == 6:  # Sunday -> Tuesday (Monday is Christmas)
            return boxing + timedelta(days=2)
        if christmas.weekday() == 6:  # Christmas on Sunday -> Boxing observed Tuesday
            return boxing + timedelta(days=1)
        return boxing

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))

    @staticmethod
    def _last_weekday(year: int, month: int, weekday: int) -> date:
        """Find the last occurrence of a weekday in a month."""
        if month == 12:
            last = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last = date(year, month + 1, 1) - timedelta(days=1)
        days_back = (last.weekday() - weekday) % 7
        return last - timedelta(days=days_back)


class JapanCalendar(Calendar):
    """
    Japan (Tokyo) Settlement calendar.

    Used for JPY payments and Japanese financial instruments.

    Major holidays include:
        - New Year's Day (Jan 1)
        - Coming of Age Day (2nd Monday in January)
        - National Foundation Day (Feb 11)
        - Emperor's Birthday (Feb 23)
        - Vernal Equinox Day (~Mar 20-21)
        - Showa Day (Apr 29)
        - Constitution Day (May 3)
        - Greenery Day (May 4)
        - Children's Day (May 5)
        - Marine Day (3rd Monday in July)
        - Mountain Day (Aug 11)
        - Respect for the Aged Day (3rd Monday in September)
        - Autumnal Equinox Day (~Sep 22-23)
        - Sports Day (2nd Monday in October)
        - Culture Day (Nov 3)
        - Labor Thanksgiving Day (Nov 23)
    """

    def __init__(self):
        """Initialize the Japan calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Japanese holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Japanese holidays for a year."""
        holidays = set()

        # New Year's holidays (Jan 1-3)
        holidays.add(date(year, 1, 1))
        holidays.add(date(year, 1, 2))
        holidays.add(date(year, 1, 3))

        # Coming of Age Day (2nd Monday in January)
        holidays.add(self._nth_weekday(year, 1, 0, 2))

        # National Foundation Day (Feb 11)
        holidays.add(self._observe(date(year, 2, 11)))

        # Emperor's Birthday (Feb 23, since 2020)
        if year >= 2020:
            holidays.add(self._observe(date(year, 2, 23)))

        # Vernal Equinox (~Mar 20-21)
        holidays.add(self._observe(date(year, 3, self._vernal_equinox_day(year))))

        # Showa Day (Apr 29)
        holidays.add(self._observe(date(year, 4, 29)))

        # Constitution Day (May 3)
        holidays.add(date(year, 5, 3))

        # Greenery Day (May 4)
        holidays.add(date(year, 5, 4))

        # Children's Day (May 5)
        holidays.add(date(year, 5, 5))

        # Marine Day (3rd Monday in July)
        holidays.add(self._nth_weekday(year, 7, 0, 3))

        # Mountain Day (Aug 11, since 2016)
        if year >= 2016:
            holidays.add(self._observe(date(year, 8, 11)))

        # Respect for the Aged Day (3rd Monday in September)
        holidays.add(self._nth_weekday(year, 9, 0, 3))

        # Autumnal Equinox (~Sep 22-23)
        holidays.add(self._observe(date(year, 9, self._autumnal_equinox_day(year))))

        # Sports Day (2nd Monday in October)
        holidays.add(self._nth_weekday(year, 10, 0, 2))

        # Culture Day (Nov 3)
        holidays.add(self._observe(date(year, 11, 3)))

        # Labor Thanksgiving Day (Nov 23)
        holidays.add(self._observe(date(year, 11, 23)))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """Sunday holidays are observed on Monday in Japan."""
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))

    @staticmethod
    def _vernal_equinox_day(year: int) -> int:
        """Approximate the vernal equinox day for Japan."""
        # Simplified calculation
        if year <= 2099:
            return 20 if (year % 4 == 0) else 20
        return 20

    @staticmethod
    def _autumnal_equinox_day(year: int) -> int:
        """Approximate the autumnal equinox day for Japan."""
        # Simplified calculation
        if year <= 2099:
            return 23 if (year % 4 == 0) else 23
        return 23


class SwitzerlandCalendar(Calendar):
    """
    Switzerland (Zurich) Settlement calendar.

    Used for CHF payments and Swiss financial instruments.

    Holidays:
        - New Year's Day
        - Berchtold's Day (Jan 2)
        - Good Friday
        - Easter Monday
        - Ascension Day
        - Whit Monday
        - Swiss National Day (Aug 1)
        - Christmas Day
        - St. Stephen's Day (Dec 26)
    """

    def __init__(self):
        """Initialize the Switzerland calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Swiss holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Swiss holidays for a year."""
        holidays = set()

        # New Year's Day
        holidays.add(date(year, 1, 1))

        # Berchtold's Day (Jan 2)
        holidays.add(date(year, 1, 2))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday
        holidays.add(easter + timedelta(days=39))  # Ascension Day
        holidays.add(easter + timedelta(days=50))  # Whit Monday

        # Swiss National Day (Aug 1)
        holidays.add(date(year, 8, 1))

        # Christmas
        holidays.add(date(year, 12, 25))

        # St. Stephen's Day
        holidays.add(date(year, 12, 26))

        return holidays


class AustraliaCalendar(Calendar):
    """
    Australia (Sydney) Settlement calendar.

    Used for AUD payments and Australian financial instruments.

    Holidays:
        - New Year's Day (observed)
        - Australia Day (Jan 26, observed)
        - Good Friday
        - Easter Saturday
        - Easter Monday
        - Anzac Day (Apr 25)
        - Queen's Birthday (2nd Monday in June)
        - Christmas Day (observed)
        - Boxing Day (observed)
    """

    def __init__(self):
        """Initialize the Australia calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is an Australian holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Australian holidays for a year."""
        holidays = set()

        # New Year's Day (observed)
        holidays.add(self._observe(date(year, 1, 1)))

        # Australia Day (Jan 26, observed)
        holidays.add(self._observe(date(year, 1, 26)))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter - timedelta(days=1))  # Easter Saturday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        # Anzac Day (Apr 25)
        holidays.add(date(year, 4, 25))

        # Queen's Birthday (2nd Monday in June for most states)
        holidays.add(self._nth_weekday(year, 6, 0, 2))

        # Christmas Day (observed)
        holidays.add(self._observe(date(year, 12, 25)))

        # Boxing Day (observed)
        boxing = date(year, 12, 26)
        christmas = date(year, 12, 25)
        if boxing.weekday() == 5:  # Saturday
            holidays.add(boxing + timedelta(days=2))  # Monday
        elif boxing.weekday() == 6:  # Sunday
            holidays.add(boxing + timedelta(days=2))  # Tuesday
        elif christmas.weekday() == 6:  # Christmas on Sunday
            holidays.add(boxing + timedelta(days=1))  # Tuesday
        else:
            holidays.add(boxing)

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """Apply Saturday/Sunday observation rules."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))


class CanadaCalendar(Calendar):
    """
    Canada (Toronto) Settlement calendar.

    Used for CAD payments and Canadian financial instruments.

    Holidays:
        - New Year's Day (observed)
        - Family Day (3rd Monday in February)
        - Good Friday
        - Victoria Day (Monday before May 25)
        - Canada Day (July 1, observed)
        - Civic Holiday (1st Monday in August)
        - Labour Day (1st Monday in September)
        - National Day for Truth and Reconciliation (Sep 30, since 2021)
        - Thanksgiving (2nd Monday in October)
        - Remembrance Day (Nov 11)
        - Christmas Day (observed)
        - Boxing Day (observed)
    """

    def __init__(self):
        """Initialize the Canada calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Canadian holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Canadian holidays for a year."""
        holidays = set()

        # New Year's Day (observed)
        holidays.add(self._observe(date(year, 1, 1)))

        # Family Day (3rd Monday in February)
        holidays.add(self._nth_weekday(year, 2, 0, 3))

        # Good Friday
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))

        # Victoria Day (Monday before May 25)
        may25 = date(year, 5, 25)
        days_since_monday = (may25.weekday() - 0) % 7
        if days_since_monday == 0:
            days_since_monday = 7
        holidays.add(may25 - timedelta(days=days_since_monday))

        # Canada Day (July 1, observed)
        holidays.add(self._observe(date(year, 7, 1)))

        # Civic Holiday (1st Monday in August)
        holidays.add(self._nth_weekday(year, 8, 0, 1))

        # Labour Day (1st Monday in September)
        holidays.add(self._nth_weekday(year, 9, 0, 1))

        # National Day for Truth and Reconciliation (Sep 30, since 2021)
        if year >= 2021:
            holidays.add(self._observe(date(year, 9, 30)))

        # Thanksgiving (2nd Monday in October)
        holidays.add(self._nth_weekday(year, 10, 0, 2))

        # Remembrance Day (Nov 11)
        holidays.add(self._observe(date(year, 11, 11)))

        # Christmas Day (observed)
        holidays.add(self._observe(date(year, 12, 25)))

        # Boxing Day (observed)
        boxing = date(year, 12, 26)
        christmas = date(year, 12, 25)
        if boxing.weekday() == 5:  # Saturday
            holidays.add(boxing + timedelta(days=2))
        elif boxing.weekday() == 6:  # Sunday
            holidays.add(boxing + timedelta(days=2))
        elif christmas.weekday() == 6:
            holidays.add(boxing + timedelta(days=1))
        else:
            holidays.add(boxing)

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """Apply Saturday/Sunday observation rules."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))


class NewZealandCalendar(Calendar):
    """
    New Zealand (Wellington) Settlement calendar.

    Used for NZD payments and New Zealand financial instruments.

    Holidays:
        - New Year's Day (Jan 1, Mondayised since 2014)
        - Day after New Year (Jan 2, Mondayised since 2014)
        - Waitangi Day (Feb 6, Mondayised since 2014)
        - Good Friday
        - Easter Monday
        - Anzac Day (Apr 25, Mondayised since 2015)
        - King's Birthday (1st Monday in June)
        - Matariki (Maori New Year, since 2022, variable date)
        - Labour Day (4th Monday in October)
        - Christmas Day (observed)
        - Boxing Day (observed)
    """

    # Matariki dates (Maori New Year) - determined by astronomical observation
    # These are the official dates set by the NZ Government
    MATARIKI_DATES = {
        2022: date(2022, 6, 24),
        2023: date(2023, 7, 14),
        2024: date(2024, 6, 28),
        2025: date(2025, 6, 20),
        2026: date(2026, 7, 10),
        2027: date(2027, 6, 25),
        2028: date(2028, 7, 14),
        2029: date(2029, 7, 6),
        2030: date(2030, 6, 21),
        2031: date(2031, 7, 11),
        2032: date(2032, 7, 2),
        2033: date(2033, 6, 24),
        2034: date(2034, 7, 7),
        2035: date(2035, 6, 29),
    }

    def __init__(self):
        """Initialize the New Zealand calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a New Zealand holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all New Zealand holidays for a year."""
        holidays = set()

        # New Year's Day (Jan 1, Mondayised)
        holidays.add(self._mondayise(date(year, 1, 1)))

        # Day after New Year (Jan 2, Mondayised)
        # If Jan 1 is Friday, Jan 2 is Saturday -> observed Monday
        # If Jan 1 is Saturday, Jan 2 is Sunday -> observed Tuesday
        jan2 = date(year, 1, 2)
        jan2_observed = self._mondayise(jan2)
        # Ensure it doesn't clash with Jan 1 observed
        jan1_observed = self._mondayise(date(year, 1, 1))
        if jan2_observed == jan1_observed:
            jan2_observed = jan2_observed + timedelta(days=1)
        holidays.add(jan2_observed)

        # Waitangi Day (Feb 6, Mondayised since 2014)
        holidays.add(self._mondayise(date(year, 2, 6)))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        # Anzac Day (Apr 25, Mondayised since 2015)
        holidays.add(self._mondayise(date(year, 4, 25)))

        # King's/Queen's Birthday (1st Monday in June)
        holidays.add(self._nth_weekday(year, 6, 0, 1))

        # Matariki (since 2022)
        if year >= 2022:
            if year in self.MATARIKI_DATES:
                holidays.add(self.MATARIKI_DATES[year])
            else:
                # Use extended lookup from lunar module
                try:
                    holidays.add(matariki(year))
                except ValueError:
                    pass  # Year not available

        # Labour Day (4th Monday in October)
        holidays.add(self._nth_weekday(year, 10, 0, 4))

        # Christmas Day (observed)
        holidays.add(self._observe(date(year, 12, 25)))

        # Boxing Day (observed, must not clash with Christmas)
        boxing = date(year, 12, 26)
        christmas = date(year, 12, 25)
        if boxing.weekday() == 5:  # Saturday -> Monday
            holidays.add(boxing + timedelta(days=2))
        elif boxing.weekday() == 6:  # Sunday -> Tuesday
            holidays.add(boxing + timedelta(days=2))
        elif christmas.weekday() == 6:  # Christmas Sunday -> Boxing Tuesday
            holidays.add(boxing + timedelta(days=1))
        else:
            holidays.add(boxing)

        return holidays

    @staticmethod
    def _mondayise(d: date) -> date:
        """
        Apply Mondayisation rules (NZ specific since 2014).
        Saturday -> Monday, Sunday -> Monday.
        """
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _observe(d: date) -> date:
        """Apply Saturday/Sunday observation rules."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d

    @staticmethod
    def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
        """Find the nth occurrence of a weekday in a month."""
        first = date(year, month, 1)
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))
