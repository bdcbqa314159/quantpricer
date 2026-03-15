"""
European market calendar implementations.

Includes: Sweden, Norway, Denmark, Poland, Czech Republic, Turkey.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar
from quantpricer.core.calendar.target import TargetCalendar


class SwedenCalendar(Calendar):
    """
    Sweden (Stockholm) Settlement calendar.

    Used for SEK payments and Swedish financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Epiphany (Jan 6)
        - Good Friday
        - Easter Monday
        - May Day (May 1)
        - Ascension Day
        - National Day (Jun 6)
        - Midsummer Eve (Friday before Midsummer Day)
        - Christmas Eve (Dec 24)
        - Christmas Day (Dec 25)
        - Boxing Day (Dec 26)
        - New Year's Eve (Dec 31)
    """

    def __init__(self):
        """Initialize the Sweden calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Swedish holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Swedish holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))   # New Year's Day
        holidays.add(date(year, 1, 6))   # Epiphany
        holidays.add(date(year, 5, 1))   # May Day
        holidays.add(date(year, 6, 6))   # National Day
        holidays.add(date(year, 12, 24)) # Christmas Eve
        holidays.add(date(year, 12, 25)) # Christmas Day
        holidays.add(date(year, 12, 26)) # Boxing Day
        holidays.add(date(year, 12, 31)) # New Year's Eve

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))   # Good Friday
        holidays.add(easter + timedelta(days=1))   # Easter Monday
        holidays.add(easter + timedelta(days=39))  # Ascension Day

        # Midsummer Eve (Friday between Jun 19-25)
        # Midsummer Day is Saturday between Jun 20-26, Eve is Friday before
        jun19 = date(year, 6, 19)
        days_to_friday = (4 - jun19.weekday()) % 7  # 4 = Friday
        midsummer_eve = jun19 + timedelta(days=days_to_friday)
        holidays.add(midsummer_eve)

        return holidays


class NorwayCalendar(Calendar):
    """
    Norway (Oslo) Settlement calendar.

    Used for NOK payments and Norwegian financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Maundy Thursday
        - Good Friday
        - Easter Monday
        - May Day (May 1)
        - Constitution Day (May 17)
        - Ascension Day
        - Whit Monday
        - Christmas Day (Dec 25)
        - Boxing Day (Dec 26)
    """

    def __init__(self):
        """Initialize the Norway calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Norwegian holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Norwegian holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))   # New Year's Day
        holidays.add(date(year, 5, 1))   # May Day
        holidays.add(date(year, 5, 17))  # Constitution Day
        holidays.add(date(year, 12, 25)) # Christmas Day
        holidays.add(date(year, 12, 26)) # Boxing Day

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=3))   # Maundy Thursday
        holidays.add(easter - timedelta(days=2))   # Good Friday
        holidays.add(easter + timedelta(days=1))   # Easter Monday
        holidays.add(easter + timedelta(days=39))  # Ascension Day
        holidays.add(easter + timedelta(days=50))  # Whit Monday

        return holidays


class DenmarkCalendar(Calendar):
    """
    Denmark (Copenhagen) Settlement calendar.

    Used for DKK payments and Danish financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Maundy Thursday
        - Good Friday
        - Easter Monday
        - Great Prayer Day (Store Bededag - 4th Friday after Easter, until 2023)
        - Ascension Day
        - Whit Monday
        - Constitution Day (Jun 5) - bank holiday
        - Christmas Eve (Dec 24)
        - Christmas Day (Dec 25)
        - Boxing Day (Dec 26)
    """

    def __init__(self):
        """Initialize the Denmark calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Danish holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Danish holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))   # New Year's Day
        holidays.add(date(year, 6, 5))   # Constitution Day
        holidays.add(date(year, 12, 24)) # Christmas Eve
        holidays.add(date(year, 12, 25)) # Christmas Day
        holidays.add(date(year, 12, 26)) # Boxing Day

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=3))   # Maundy Thursday
        holidays.add(easter - timedelta(days=2))   # Good Friday
        holidays.add(easter + timedelta(days=1))   # Easter Monday
        holidays.add(easter + timedelta(days=39))  # Ascension Day
        holidays.add(easter + timedelta(days=50))  # Whit Monday

        # Great Prayer Day (Store Bededag) - 4th Friday after Easter
        # Abolished from 2024, but still a holiday until 2023
        if year <= 2023:
            great_prayer_day = easter + timedelta(days=26)  # 4th Friday = 26 days after Easter
            holidays.add(great_prayer_day)

        return holidays


class PolandCalendar(Calendar):
    """
    Poland (GPW - Warsaw Stock Exchange) Settlement calendar.

    Used for PLN payments and Polish financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Epiphany (Jan 6)
        - Easter Sunday
        - Easter Monday
        - Labour Day (May 1)
        - Constitution Day (May 3)
        - Whit Sunday (Pentecost)
        - Corpus Christi (60 days after Easter)
        - Assumption of Mary (Aug 15)
        - All Saints' Day (Nov 1)
        - Independence Day (Nov 11)
        - Christmas Day (Dec 25)
        - Second Day of Christmas (Dec 26)

    Note: No substitute holiday rules in Poland.
    """

    def __init__(self):
        """Initialize the Poland calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Polish holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Polish holidays for a year."""
        holidays = set()

        # Fixed holidays (no observation rules in Poland)
        holidays.add(date(year, 1, 1))    # New Year's Day
        holidays.add(date(year, 1, 6))    # Epiphany
        holidays.add(date(year, 5, 1))    # Labour Day
        holidays.add(date(year, 5, 3))    # Constitution Day
        holidays.add(date(year, 8, 15))   # Assumption of Mary
        holidays.add(date(year, 11, 1))   # All Saints' Day
        holidays.add(date(year, 11, 11))  # Independence Day
        holidays.add(date(year, 12, 25))  # Christmas Day
        holidays.add(date(year, 12, 26))  # Second Day of Christmas

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter)                             # Easter Sunday
        holidays.add(easter + timedelta(days=1))         # Easter Monday
        holidays.add(easter + timedelta(days=49))        # Whit Sunday (Pentecost)
        holidays.add(easter + timedelta(days=60))        # Corpus Christi

        return holidays


class CzechCalendar(Calendar):
    """
    Czech Republic (PSE - Prague Stock Exchange) Settlement calendar.

    Used for CZK payments and Czech financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Good Friday
        - Easter Monday
        - Labour Day (May 1)
        - Liberation Day (May 8)
        - Saints Cyril and Methodius Day (Jul 5)
        - Jan Hus Day (Jul 6)
        - Statehood Day / St. Wenceslas Day (Sep 28)
        - Independent Czechoslovak State Day (Oct 28)
        - Freedom and Democracy Day (Nov 17)
        - Christmas Eve (Dec 24)
        - Christmas Day (Dec 25)
        - St. Stephen's Day (Dec 26)

    Note: No substitute holiday rules in Czech Republic.
    """

    def __init__(self):
        """Initialize the Czech calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Czech holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Czech holidays for a year."""
        holidays = set()

        # Fixed holidays (no observation rules)
        holidays.add(date(year, 1, 1))    # New Year's Day
        holidays.add(date(year, 5, 1))    # Labour Day
        holidays.add(date(year, 5, 8))    # Liberation Day
        holidays.add(date(year, 7, 5))    # Saints Cyril and Methodius Day
        holidays.add(date(year, 7, 6))    # Jan Hus Day
        holidays.add(date(year, 9, 28))   # Statehood Day / St. Wenceslas Day
        holidays.add(date(year, 10, 28))  # Independent Czechoslovak State Day
        holidays.add(date(year, 11, 17))  # Freedom and Democracy Day
        holidays.add(date(year, 12, 24))  # Christmas Eve
        holidays.add(date(year, 12, 25))  # Christmas Day
        holidays.add(date(year, 12, 26))  # St. Stephen's Day

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        return holidays


class TurkeyCalendar(Calendar):
    """
    Turkey (Borsa Istanbul) Settlement calendar.

    Used for TRY payments and Turkish financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - National Sovereignty and Children's Day (Apr 23)
        - Labour and Solidarity Day (May 1)
        - Commemoration of Ataturk, Youth and Sports Day (May 19)
        - Democracy and National Unity Day (Jul 15)
        - Victory Day (Aug 30)
        - Republic Day (Oct 29)
        - Eid al-Fitr (Ramazan Bayrami, 3 days, Islamic calendar)
        - Eid al-Adha (Kurban Bayrami, 4 days, Islamic calendar)

    Note: Islamic holidays shift ~10-11 days earlier each Gregorian year.
    """

    # Eid al-Fitr (Ramazan Bayrami) - 3 days
    EID_AL_FITR: dict[int, tuple[date, date, date]] = {
        2020: (date(2020, 5, 24), date(2020, 5, 25), date(2020, 5, 26)),
        2021: (date(2021, 5, 13), date(2021, 5, 14), date(2021, 5, 15)),
        2022: (date(2022, 5, 2), date(2022, 5, 3), date(2022, 5, 4)),
        2023: (date(2023, 4, 21), date(2023, 4, 22), date(2023, 4, 23)),
        2024: (date(2024, 4, 10), date(2024, 4, 11), date(2024, 4, 12)),
        2025: (date(2025, 3, 30), date(2025, 3, 31), date(2025, 4, 1)),
        2026: (date(2026, 3, 20), date(2026, 3, 21), date(2026, 3, 22)),
        2027: (date(2027, 3, 9), date(2027, 3, 10), date(2027, 3, 11)),
        2028: (date(2028, 2, 26), date(2028, 2, 27), date(2028, 2, 28)),
        2029: (date(2029, 2, 14), date(2029, 2, 15), date(2029, 2, 16)),
        2030: (date(2030, 2, 4), date(2030, 2, 5), date(2030, 2, 6)),
    }

    # Eid al-Adha (Kurban Bayrami) - 4 days
    EID_AL_ADHA: dict[int, tuple[date, date, date, date]] = {
        2020: (date(2020, 7, 31), date(2020, 8, 1), date(2020, 8, 2), date(2020, 8, 3)),
        2021: (date(2021, 7, 20), date(2021, 7, 21), date(2021, 7, 22), date(2021, 7, 23)),
        2022: (date(2022, 7, 9), date(2022, 7, 10), date(2022, 7, 11), date(2022, 7, 12)),
        2023: (date(2023, 6, 28), date(2023, 6, 29), date(2023, 6, 30), date(2023, 7, 1)),
        2024: (date(2024, 6, 16), date(2024, 6, 17), date(2024, 6, 18), date(2024, 6, 19)),
        2025: (date(2025, 6, 6), date(2025, 6, 7), date(2025, 6, 8), date(2025, 6, 9)),
        2026: (date(2026, 5, 26), date(2026, 5, 27), date(2026, 5, 28), date(2026, 5, 29)),
        2027: (date(2027, 5, 16), date(2027, 5, 17), date(2027, 5, 18), date(2027, 5, 19)),
        2028: (date(2028, 5, 4), date(2028, 5, 5), date(2028, 5, 6), date(2028, 5, 7)),
        2029: (date(2029, 4, 23), date(2029, 4, 24), date(2029, 4, 25), date(2029, 4, 26)),
        2030: (date(2030, 4, 13), date(2030, 4, 14), date(2030, 4, 15), date(2030, 4, 16)),
    }

    def __init__(self):
        """Initialize the Turkey calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Turkish holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Turkish holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))    # New Year's Day
        holidays.add(date(year, 4, 23))   # National Sovereignty and Children's Day
        holidays.add(date(year, 5, 1))    # Labour and Solidarity Day
        holidays.add(date(year, 5, 19))   # Commemoration of Ataturk, Youth and Sports Day
        holidays.add(date(year, 7, 15))   # Democracy and National Unity Day
        holidays.add(date(year, 8, 30))   # Victory Day
        holidays.add(date(year, 10, 29))  # Republic Day

        # Eid al-Fitr (3 days)
        if year in self.EID_AL_FITR:
            for day in self.EID_AL_FITR[year]:
                holidays.add(day)

        # Eid al-Adha (4 days)
        if year in self.EID_AL_ADHA:
            for day in self.EID_AL_ADHA[year]:
                holidays.add(day)

        return holidays
