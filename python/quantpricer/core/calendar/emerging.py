"""
Emerging market calendar implementations.

Includes: Mexico, Brazil, China, South Africa, India.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar
from quantpricer.core.calendar.target import TargetCalendar


class MexicoCalendar(Calendar):
    """
    Mexico (BMV - Bolsa Mexicana de Valores) Settlement calendar.

    Used for MXN payments and Mexican financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Constitution Day (1st Monday in February)
        - Benito Juarez's Birthday (3rd Monday in March)
        - Maundy Thursday
        - Good Friday
        - Labour Day (May 1)
        - Independence Day (Sep 16)
        - Revolution Day (3rd Monday in November)
        - Presidential Transition (Dec 1, every 6 years)
        - Banking Holiday (Nov 2, Dec 12 if Mon-Sat)
        - Christmas Day (Dec 25)

    Note: Saturday holidays observed on Friday, Sunday holidays on Monday.
    """

    def __init__(self):
        """Initialize the Mexico calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Mexican holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Mexican holidays for a year."""
        holidays = set()

        # New Year's Day (observed)
        holidays.add(self._observe(date(year, 1, 1)))

        # Constitution Day (1st Monday in February)
        holidays.add(self._nth_weekday(year, 2, 0, 1))

        # Benito Juarez's Birthday (3rd Monday in March)
        holidays.add(self._nth_weekday(year, 3, 0, 3))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=3))  # Maundy Thursday
        holidays.add(easter - timedelta(days=2))  # Good Friday

        # Labour Day (May 1, observed)
        holidays.add(self._observe(date(year, 5, 1)))

        # Independence Day (Sep 16, observed)
        holidays.add(self._observe(date(year, 9, 16)))

        # Day of the Dead (Nov 2) - bank holiday
        holidays.add(self._observe(date(year, 11, 2)))

        # Revolution Day (3rd Monday in November)
        holidays.add(self._nth_weekday(year, 11, 0, 3))

        # Presidential Transition Day (Dec 1, every 6 years: 2018, 2024, 2030...)
        if (year - 2018) % 6 == 0:
            holidays.add(date(year, 12, 1))

        # Our Lady of Guadalupe (Dec 12) - bank holiday, not observed if Sunday
        dec12 = date(year, 12, 12)
        if dec12.weekday() != 6:  # Not Sunday
            holidays.add(dec12)

        # Christmas Day (observed)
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
        days_to_add = (weekday - first.weekday()) % 7
        return first + timedelta(days=days_to_add + 7 * (n - 1))


class BrazilCalendar(Calendar):
    """
    Brazil (B3 - Brasil Bolsa Balcao) Settlement calendar.

    Used for BRL payments and Brazilian financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Carnival Monday (47 days before Easter)
        - Carnival Tuesday (46 days before Easter)
        - Good Friday
        - Tiradentes Day (Apr 21)
        - Labour Day (May 1)
        - Corpus Christi (60 days after Easter)
        - Independence Day (Sep 7)
        - Our Lady of Aparecida (Oct 12)
        - All Souls' Day (Nov 2)
        - Republic Day (Nov 15)
        - Black Consciousness Day (Nov 20, since 2024)
        - Christmas (Dec 25)

    Note: Brazilian holidays generally don't have observation rules.
    Uses BUS/252 day count convention (business days / 252).
    """

    def __init__(self):
        """Initialize the Brazil calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Brazilian holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Brazilian holidays for a year."""
        holidays = set()

        # Fixed holidays (no observation rules in Brazil)
        holidays.add(date(year, 1, 1))    # New Year's Day
        holidays.add(date(year, 4, 21))   # Tiradentes Day
        holidays.add(date(year, 5, 1))    # Labour Day
        holidays.add(date(year, 9, 7))    # Independence Day
        holidays.add(date(year, 10, 12))  # Our Lady of Aparecida
        holidays.add(date(year, 11, 2))   # All Souls' Day
        holidays.add(date(year, 11, 15))  # Republic Day
        holidays.add(date(year, 12, 25))  # Christmas

        # Black Consciousness Day (national holiday since 2024)
        if year >= 2024:
            holidays.add(date(year, 11, 20))

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=48))  # Carnival Monday
        holidays.add(easter - timedelta(days=47))  # Carnival Tuesday
        holidays.add(easter - timedelta(days=2))   # Good Friday
        holidays.add(easter + timedelta(days=60))  # Corpus Christi

        return holidays


class ChinaCalendar(Calendar):
    """
    China (SSE/SZSE) Settlement calendar.

    Used for CNY payments and Chinese financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Spring Festival (Chinese New Year, 7 days)
        - Qingming Festival (Tomb Sweeping Day)
        - Labour Day (May 1)
        - Dragon Boat Festival
        - Mid-Autumn Festival
        - National Day (Oct 1-7)

    Note: Chinese holidays include substitute working days (weekend swap).
    Lunar calendar dates are pre-computed for known years.
    """

    # Chinese New Year (Spring Festival) - typically a week around lunar new year
    # Market closes for extended periods, here we use the 3 main days
    SPRING_FESTIVAL: dict[int, tuple[date, date, date]] = {
        2020: (date(2020, 1, 24), date(2020, 1, 25), date(2020, 1, 27)),
        2021: (date(2021, 2, 11), date(2021, 2, 12), date(2021, 2, 15)),
        2022: (date(2022, 1, 31), date(2022, 2, 1), date(2022, 2, 2)),
        2023: (date(2023, 1, 21), date(2023, 1, 22), date(2023, 1, 23)),
        2024: (date(2024, 2, 9), date(2024, 2, 10), date(2024, 2, 12)),
        2025: (date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30)),
        2026: (date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18)),
        2027: (date(2027, 2, 5), date(2027, 2, 6), date(2027, 2, 8)),
        2028: (date(2028, 1, 25), date(2028, 1, 26), date(2028, 1, 27)),
        2029: (date(2029, 2, 12), date(2029, 2, 13), date(2029, 2, 14)),
        2030: (date(2030, 2, 2), date(2030, 2, 3), date(2030, 2, 4)),
    }

    # Qingming Festival (Tomb Sweeping Day) - around April 4-6
    QINGMING: dict[int, date] = {
        2020: date(2020, 4, 4),
        2021: date(2021, 4, 4),
        2022: date(2022, 4, 4),
        2023: date(2023, 4, 5),
        2024: date(2024, 4, 4),
        2025: date(2025, 4, 4),
        2026: date(2026, 4, 5),
        2027: date(2027, 4, 5),
        2028: date(2028, 4, 4),
        2029: date(2029, 4, 4),
        2030: date(2030, 4, 5),
    }

    # Dragon Boat Festival (Duanwu)
    DRAGON_BOAT: dict[int, date] = {
        2020: date(2020, 6, 25),
        2021: date(2021, 6, 14),
        2022: date(2022, 6, 3),
        2023: date(2023, 6, 22),
        2024: date(2024, 6, 10),
        2025: date(2025, 5, 31),
        2026: date(2026, 6, 19),
        2027: date(2027, 6, 9),
        2028: date(2028, 5, 28),
        2029: date(2029, 6, 16),
        2030: date(2030, 6, 5),
    }

    # Mid-Autumn Festival
    MID_AUTUMN: dict[int, date] = {
        2020: date(2020, 10, 1),  # Coincides with National Day in 2020
        2021: date(2021, 9, 21),
        2022: date(2022, 9, 10),
        2023: date(2023, 9, 29),
        2024: date(2024, 9, 17),
        2025: date(2025, 10, 6),  # Coincides with National Day period
        2026: date(2026, 9, 25),
        2027: date(2027, 9, 15),
        2028: date(2028, 10, 3),
        2029: date(2029, 9, 22),
        2030: date(2030, 9, 12),
    }

    def __init__(self):
        """Initialize the China calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Chinese holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Chinese holidays for a year."""
        holidays = set()

        # New Year's Day (Jan 1)
        holidays.add(date(year, 1, 1))

        # Spring Festival (Chinese New Year - 3 days)
        if year in self.SPRING_FESTIVAL:
            for day in self.SPRING_FESTIVAL[year]:
                holidays.add(day)

        # Qingming Festival
        if year in self.QINGMING:
            holidays.add(self.QINGMING[year])

        # Labour Day (May 1)
        holidays.add(date(year, 5, 1))

        # Dragon Boat Festival
        if year in self.DRAGON_BOAT:
            holidays.add(self.DRAGON_BOAT[year])

        # Mid-Autumn Festival
        if year in self.MID_AUTUMN:
            holidays.add(self.MID_AUTUMN[year])

        # National Day (Oct 1-3 at minimum, often extended)
        holidays.add(date(year, 10, 1))
        holidays.add(date(year, 10, 2))
        holidays.add(date(year, 10, 3))

        return holidays


class SouthAfricaCalendar(Calendar):
    """
    South Africa (JSE) Settlement calendar.

    Used for ZAR payments and South African financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Human Rights Day (Mar 21)
        - Good Friday
        - Family Day (Easter Monday)
        - Freedom Day (Apr 27)
        - Workers' Day (May 1)
        - Youth Day (Jun 16)
        - National Women's Day (Aug 9)
        - Heritage Day (Sep 24)
        - Day of Reconciliation (Dec 16)
        - Christmas Day (Dec 25)
        - Day of Goodwill (Dec 26)

    Note: Sunday holidays observed on Monday.
    """

    def __init__(self):
        """Initialize the South Africa calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a South African holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all South African holidays for a year."""
        holidays = set()

        # Fixed holidays (with Sunday observation)
        holidays.add(self._observe(date(year, 1, 1)))    # New Year's Day
        holidays.add(self._observe(date(year, 3, 21)))   # Human Rights Day
        holidays.add(self._observe(date(year, 4, 27)))   # Freedom Day
        holidays.add(self._observe(date(year, 5, 1)))    # Workers' Day
        holidays.add(self._observe(date(year, 6, 16)))   # Youth Day
        holidays.add(self._observe(date(year, 8, 9)))    # National Women's Day
        holidays.add(self._observe(date(year, 9, 24)))   # Heritage Day
        holidays.add(self._observe(date(year, 12, 16)))  # Day of Reconciliation
        holidays.add(self._observe(date(year, 12, 25)))  # Christmas Day
        holidays.add(self._observe(date(year, 12, 26)))  # Day of Goodwill

        # Easter-based holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter + timedelta(days=1))  # Family Day (Easter Monday)

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Sunday, observed on Monday."""
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d


class IndiaCalendar(Calendar):
    """
    India (NSE/BSE) Settlement calendar.

    Used for INR payments and Indian financial instruments.

    Holidays:
        - Republic Day (Jan 26)
        - Holi (Hindu, lunar calendar)
        - Good Friday
        - Mahavir Jayanti (Jain)
        - Buddha Purnima (Buddhist)
        - Independence Day (Aug 15)
        - Gandhi Jayanti (Oct 2)
        - Dussehra (Hindu)
        - Diwali / Deepavali (Hindu)
        - Eid ul-Fitr (Islamic)
        - Eid ul-Adha (Islamic)
        - Guru Nanak Jayanti (Sikh)
        - Christmas Day (Dec 25)

    Note: Indian holidays follow multiple religious calendars.
    """

    # Holi (Hindu festival, lunar calendar)
    HOLI: dict[int, date] = {
        2020: date(2020, 3, 10),
        2021: date(2021, 3, 29),
        2022: date(2022, 3, 18),
        2023: date(2023, 3, 8),
        2024: date(2024, 3, 25),
        2025: date(2025, 3, 14),
        2026: date(2026, 3, 4),
        2027: date(2027, 3, 22),
        2028: date(2028, 3, 11),
        2029: date(2029, 2, 28),
        2030: date(2030, 3, 20),
    }

    # Dussehra / Vijayadashami (Hindu festival)
    DUSSEHRA: dict[int, date] = {
        2020: date(2020, 10, 25),
        2021: date(2021, 10, 15),
        2022: date(2022, 10, 5),
        2023: date(2023, 10, 24),
        2024: date(2024, 10, 12),
        2025: date(2025, 10, 2),
        2026: date(2026, 10, 20),
        2027: date(2027, 10, 9),
        2028: date(2028, 9, 27),
        2029: date(2029, 10, 16),
        2030: date(2030, 10, 6),
    }

    # Diwali / Deepavali (Hindu festival, main day)
    DIWALI: dict[int, date] = {
        2020: date(2020, 11, 14),
        2021: date(2021, 11, 4),
        2022: date(2022, 10, 24),
        2023: date(2023, 11, 12),
        2024: date(2024, 11, 1),
        2025: date(2025, 10, 20),
        2026: date(2026, 11, 8),
        2027: date(2027, 10, 29),
        2028: date(2028, 10, 17),
        2029: date(2029, 11, 5),
        2030: date(2030, 10, 26),
    }

    # Eid ul-Fitr (Islamic calendar)
    EID_UL_FITR: dict[int, date] = {
        2020: date(2020, 5, 25),
        2021: date(2021, 5, 13),
        2022: date(2022, 5, 3),
        2023: date(2023, 4, 22),
        2024: date(2024, 4, 11),
        2025: date(2025, 3, 31),
        2026: date(2026, 3, 21),
        2027: date(2027, 3, 10),
        2028: date(2028, 2, 27),
        2029: date(2029, 2, 15),
        2030: date(2030, 2, 5),
    }

    # Eid ul-Adha (Islamic calendar)
    EID_UL_ADHA: dict[int, date] = {
        2020: date(2020, 8, 1),
        2021: date(2021, 7, 21),
        2022: date(2022, 7, 10),
        2023: date(2023, 6, 29),
        2024: date(2024, 6, 17),
        2025: date(2025, 6, 7),
        2026: date(2026, 5, 27),
        2027: date(2027, 5, 17),
        2028: date(2028, 5, 5),
        2029: date(2029, 4, 24),
        2030: date(2030, 4, 14),
    }

    # Mahavir Jayanti (Jain festival)
    MAHAVIR_JAYANTI: dict[int, date] = {
        2020: date(2020, 4, 6),
        2021: date(2021, 4, 25),
        2022: date(2022, 4, 14),
        2023: date(2023, 4, 4),
        2024: date(2024, 4, 21),
        2025: date(2025, 4, 10),
        2026: date(2026, 3, 31),
        2027: date(2027, 4, 18),
        2028: date(2028, 4, 7),
        2029: date(2029, 3, 27),
        2030: date(2030, 4, 15),
    }

    # Buddha Purnima (Buddhist festival)
    BUDDHA_PURNIMA: dict[int, date] = {
        2020: date(2020, 5, 7),
        2021: date(2021, 5, 26),
        2022: date(2022, 5, 16),
        2023: date(2023, 5, 5),
        2024: date(2024, 5, 23),
        2025: date(2025, 5, 12),
        2026: date(2026, 5, 31),
        2027: date(2027, 5, 20),
        2028: date(2028, 5, 9),
        2029: date(2029, 5, 27),
        2030: date(2030, 5, 17),
    }

    # Guru Nanak Jayanti (Sikh festival)
    GURU_NANAK_JAYANTI: dict[int, date] = {
        2020: date(2020, 11, 30),
        2021: date(2021, 11, 19),
        2022: date(2022, 11, 8),
        2023: date(2023, 11, 27),
        2024: date(2024, 11, 15),
        2025: date(2025, 11, 5),
        2026: date(2026, 11, 24),
        2027: date(2027, 11, 13),
        2028: date(2028, 11, 2),
        2029: date(2029, 11, 20),
        2030: date(2030, 11, 10),
    }

    def __init__(self):
        """Initialize the India calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is an Indian holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Indian holidays for a year."""
        holidays = set()

        # Fixed national holidays
        holidays.add(date(year, 1, 26))   # Republic Day
        holidays.add(date(year, 8, 15))   # Independence Day
        holidays.add(date(year, 10, 2))   # Gandhi Jayanti
        holidays.add(date(year, 12, 25))  # Christmas Day

        # Easter-based holiday
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday

        # Hindu festivals
        if year in self.HOLI:
            holidays.add(self.HOLI[year])
        if year in self.DUSSEHRA:
            holidays.add(self.DUSSEHRA[year])
        if year in self.DIWALI:
            holidays.add(self.DIWALI[year])

        # Islamic festivals
        if year in self.EID_UL_FITR:
            holidays.add(self.EID_UL_FITR[year])
        if year in self.EID_UL_ADHA:
            holidays.add(self.EID_UL_ADHA[year])

        # Jain festival
        if year in self.MAHAVIR_JAYANTI:
            holidays.add(self.MAHAVIR_JAYANTI[year])

        # Buddhist festival
        if year in self.BUDDHA_PURNIMA:
            holidays.add(self.BUDDHA_PURNIMA[year])

        # Sikh festival
        if year in self.GURU_NANAK_JAYANTI:
            holidays.add(self.GURU_NANAK_JAYANTI[year])

        return holidays
