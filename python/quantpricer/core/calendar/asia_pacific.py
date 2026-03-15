"""
Asia-Pacific market calendar implementations.

Includes: Singapore, Hong Kong, Taiwan, South Korea, Thailand.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar
from quantpricer.core.calendar.target import TargetCalendar
from quantpricer.core.calendar.lunar import (
    chinese_new_year_days,
    eid_al_fitr,
    eid_al_adha,
)


class SingaporeCalendar(Calendar):
    """
    Singapore (SGX) Settlement calendar.

    Used for SGD payments and Singapore financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Chinese New Year (2 days, lunar calendar)
        - Good Friday
        - Labour Day (May 1)
        - Vesak Day (lunar calendar)
        - Hari Raya Puasa (Islamic calendar)
        - Hari Raya Haji (Islamic calendar)
        - National Day (Aug 9)
        - Deepavali (Hindu calendar)
        - Christmas Day (Dec 25)

    Note: Lunar and Islamic calendar dates are pre-computed for known years.
    If holiday falls on Sunday, observed on Monday.
    """

    # Chinese New Year dates (lunar calendar - 1st and 2nd day of lunar new year)
    CHINESE_NEW_YEAR: dict[int, tuple[date, date]] = {
        2020: (date(2020, 1, 25), date(2020, 1, 26)),
        2021: (date(2021, 2, 12), date(2021, 2, 13)),
        2022: (date(2022, 2, 1), date(2022, 2, 2)),
        2023: (date(2023, 1, 22), date(2023, 1, 23)),
        2024: (date(2024, 2, 10), date(2024, 2, 11)),
        2025: (date(2025, 1, 29), date(2025, 1, 30)),
        2026: (date(2026, 2, 17), date(2026, 2, 18)),
        2027: (date(2027, 2, 6), date(2027, 2, 7)),
        2028: (date(2028, 1, 26), date(2028, 1, 27)),
        2029: (date(2029, 2, 13), date(2029, 2, 14)),
        2030: (date(2030, 2, 3), date(2030, 2, 4)),
    }

    # Vesak Day (Buddha's birthday, lunar calendar)
    VESAK_DAY: dict[int, date] = {
        2020: date(2020, 5, 7),
        2021: date(2021, 5, 26),
        2022: date(2022, 5, 15),
        2023: date(2023, 6, 2),
        2024: date(2024, 5, 22),
        2025: date(2025, 5, 12),
        2026: date(2026, 5, 31),
        2027: date(2027, 5, 20),
        2028: date(2028, 5, 9),
        2029: date(2029, 5, 27),
        2030: date(2030, 5, 16),
    }

    # Hari Raya Puasa (Eid al-Fitr, Islamic calendar)
    HARI_RAYA_PUASA: dict[int, date] = {
        2020: date(2020, 5, 24),
        2021: date(2021, 5, 13),
        2022: date(2022, 5, 3),
        2023: date(2023, 4, 22),
        2024: date(2024, 4, 10),
        2025: date(2025, 3, 31),
        2026: date(2026, 3, 20),
        2027: date(2027, 3, 10),
        2028: date(2028, 2, 27),
        2029: date(2029, 2, 14),
        2030: date(2030, 2, 4),
    }

    # Hari Raya Haji (Eid al-Adha, Islamic calendar)
    HARI_RAYA_HAJI: dict[int, date] = {
        2020: date(2020, 7, 31),
        2021: date(2021, 7, 20),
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

    # Deepavali (Hindu calendar)
    DEEPAVALI: dict[int, date] = {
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

    def __init__(self):
        """Initialize the Singapore calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Singapore holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Singapore holidays for a year."""
        holidays = set()

        # Fixed holidays (with Sunday observation)
        holidays.add(self._observe(date(year, 1, 1)))   # New Year's Day
        holidays.add(self._observe(date(year, 5, 1)))   # Labour Day
        holidays.add(self._observe(date(year, 8, 9)))   # National Day
        holidays.add(self._observe(date(year, 12, 25))) # Christmas Day

        # Good Friday
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))

        # Chinese New Year (2 days)
        if year in self.CHINESE_NEW_YEAR:
            cny1, cny2 = self.CHINESE_NEW_YEAR[year]
        else:
            # Use lunar algorithm for years not in lookup table
            cny1, cny2 = chinese_new_year_days(year)
        holidays.add(self._observe(cny1))
        # If CNY1 is Sunday, CNY2 observed Tuesday
        if cny1.weekday() == 6:
            holidays.add(cny2 + timedelta(days=1))
        else:
            holidays.add(self._observe(cny2))

        # Vesak Day
        if year in self.VESAK_DAY:
            holidays.add(self._observe(self.VESAK_DAY[year]))

        # Hari Raya Puasa (Eid al-Fitr)
        if year in self.HARI_RAYA_PUASA:
            hrp = self.HARI_RAYA_PUASA[year]
        else:
            # Use Islamic calendar algorithm
            hrp = eid_al_fitr(year)
        holidays.add(self._observe(hrp))

        # Hari Raya Haji (Eid al-Adha)
        if year in self.HARI_RAYA_HAJI:
            hrh = self.HARI_RAYA_HAJI[year]
        else:
            # Use Islamic calendar algorithm
            hrh = eid_al_adha(year)
        holidays.add(self._observe(hrh))

        # Deepavali
        if year in self.DEEPAVALI:
            holidays.add(self._observe(self.DEEPAVALI[year]))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Sunday, observed on Monday."""
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d


class HongKongCalendar(Calendar):
    """
    Hong Kong (HKEX) Settlement calendar.

    Used for HKD payments and Hong Kong financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Chinese New Year (3 days)
        - Ching Ming Festival
        - Good Friday, Easter Saturday, Easter Monday
        - Labour Day (May 1)
        - Buddha's Birthday
        - Tuen Ng Festival (Dragon Boat)
        - HKSAR Establishment Day (Jul 1)
        - Mid-Autumn Festival (day after)
        - National Day (Oct 1)
        - Chung Yeung Festival
        - Christmas Day, Boxing Day

    Note: Lunar calendar dates pre-computed. Sunday holidays observed Monday.
    """

    # Chinese New Year (3 days in HK)
    CHINESE_NEW_YEAR: dict[int, tuple[date, date, date]] = {
        2020: (date(2020, 1, 25), date(2020, 1, 27), date(2020, 1, 28)),  # CNY1 Sat
        2021: (date(2021, 2, 12), date(2021, 2, 13), date(2021, 2, 15)),  # CNY2 Sun
        2022: (date(2022, 2, 1), date(2022, 2, 2), date(2022, 2, 3)),
        2023: (date(2023, 1, 23), date(2023, 1, 24), date(2023, 1, 25)),  # CNY1 Sun
        2024: (date(2024, 2, 10), date(2024, 2, 12), date(2024, 2, 13)),  # CNY2 Sun
        2025: (date(2025, 1, 29), date(2025, 1, 30), date(2025, 1, 31)),
        2026: (date(2026, 2, 17), date(2026, 2, 18), date(2026, 2, 19)),
        2027: (date(2027, 2, 6), date(2027, 2, 8), date(2027, 2, 9)),     # CNY2 Sun
        2028: (date(2028, 1, 26), date(2028, 1, 27), date(2028, 1, 28)),
        2029: (date(2029, 2, 13), date(2029, 2, 14), date(2029, 2, 15)),
        2030: (date(2030, 2, 4), date(2030, 2, 5), date(2030, 2, 6)),
    }

    # Ching Ming Festival
    CHING_MING: dict[int, date] = {
        2020: date(2020, 4, 4),
        2021: date(2021, 4, 4),
        2022: date(2022, 4, 5),
        2023: date(2023, 4, 5),
        2024: date(2024, 4, 4),
        2025: date(2025, 4, 4),
        2026: date(2026, 4, 5),
        2027: date(2027, 4, 5),
        2028: date(2028, 4, 4),
        2029: date(2029, 4, 4),
        2030: date(2030, 4, 5),
    }

    # Buddha's Birthday (lunar calendar)
    BUDDHA_BIRTHDAY: dict[int, date] = {
        2020: date(2020, 4, 30),
        2021: date(2021, 5, 19),
        2022: date(2022, 5, 8),
        2023: date(2023, 5, 26),
        2024: date(2024, 5, 15),
        2025: date(2025, 5, 5),
        2026: date(2026, 5, 24),
        2027: date(2027, 5, 13),
        2028: date(2028, 5, 2),
        2029: date(2029, 5, 20),
        2030: date(2030, 5, 9),
    }

    # Tuen Ng Festival (Dragon Boat)
    TUEN_NG: dict[int, date] = {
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

    # Mid-Autumn Festival (day after - the actual holiday in HK)
    MID_AUTUMN: dict[int, date] = {
        2020: date(2020, 10, 2),
        2021: date(2021, 9, 22),
        2022: date(2022, 9, 12),
        2023: date(2023, 9, 30),
        2024: date(2024, 9, 18),
        2025: date(2025, 10, 7),
        2026: date(2026, 9, 26),
        2027: date(2027, 9, 16),
        2028: date(2028, 10, 4),
        2029: date(2029, 9, 23),
        2030: date(2030, 9, 13),
    }

    # Chung Yeung Festival
    CHUNG_YEUNG: dict[int, date] = {
        2020: date(2020, 10, 26),
        2021: date(2021, 10, 14),
        2022: date(2022, 10, 4),
        2023: date(2023, 10, 23),
        2024: date(2024, 10, 11),
        2025: date(2025, 10, 29),
        2026: date(2026, 10, 18),
        2027: date(2027, 10, 8),
        2028: date(2028, 10, 26),
        2029: date(2029, 10, 16),
        2030: date(2030, 10, 5),
    }

    def __init__(self):
        """Initialize the Hong Kong calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Hong Kong holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Hong Kong holidays for a year."""
        holidays = set()

        # Fixed holidays (with Sunday observation)
        holidays.add(self._observe(date(year, 1, 1)))   # New Year's Day
        holidays.add(self._observe(date(year, 5, 1)))   # Labour Day
        holidays.add(self._observe(date(year, 7, 1)))   # HKSAR Establishment Day
        holidays.add(self._observe(date(year, 10, 1)))  # National Day
        holidays.add(self._observe(date(year, 12, 25))) # Christmas Day
        holidays.add(self._observe(date(year, 12, 26))) # Boxing Day

        # Easter holidays
        easter = TargetCalendar._easter_date(year)
        holidays.add(easter - timedelta(days=2))  # Good Friday
        holidays.add(easter - timedelta(days=1))  # Easter Saturday
        holidays.add(easter + timedelta(days=1))  # Easter Monday

        # Chinese New Year (3 days)
        if year in self.CHINESE_NEW_YEAR:
            for cny_day in self.CHINESE_NEW_YEAR[year]:
                holidays.add(self._observe(cny_day))

        # Ching Ming Festival
        if year in self.CHING_MING:
            holidays.add(self._observe(self.CHING_MING[year]))

        # Buddha's Birthday
        if year in self.BUDDHA_BIRTHDAY:
            holidays.add(self._observe(self.BUDDHA_BIRTHDAY[year]))

        # Tuen Ng Festival
        if year in self.TUEN_NG:
            holidays.add(self._observe(self.TUEN_NG[year]))

        # Mid-Autumn Festival (day after)
        if year in self.MID_AUTUMN:
            holidays.add(self._observe(self.MID_AUTUMN[year]))

        # Chung Yeung Festival
        if year in self.CHUNG_YEUNG:
            holidays.add(self._observe(self.CHUNG_YEUNG[year]))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Sunday, observed on Monday."""
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d


class ThailandCalendar(Calendar):
    """
    Thailand (SET - Stock Exchange of Thailand) Settlement calendar.

    Used for THB payments and Thai financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Makha Bucha Day (Buddhist, lunar calendar)
        - Chakri Memorial Day (Apr 6)
        - Songkran (Thai New Year, Apr 13-15)
        - Labour Day (May 1)
        - Coronation Day (May 4)
        - Visakha Bucha Day (Buddhist, lunar calendar)
        - H.M. Queen's Birthday (Jun 3)
        - Asanha Bucha Day (Buddhist, lunar calendar)
        - H.M. King's Birthday (Jul 28)
        - H.M. Queen Mother's Birthday / Mother's Day (Aug 12)
        - H.M. King Bhumibol Memorial Day (Oct 13)
        - Chulalongkorn Day (Oct 23)
        - H.M. King Bhumibol's Birthday / Father's Day (Dec 5)
        - Constitution Day (Dec 10)
        - New Year's Eve (Dec 31)

    Note: Saturday/Sunday holidays observed on next working day.
    """

    # Makha Bucha Day (Buddhist lunar calendar)
    MAKHA_BUCHA: dict[int, date] = {
        2020: date(2020, 2, 8),
        2021: date(2021, 2, 26),
        2022: date(2022, 2, 16),
        2023: date(2023, 3, 6),
        2024: date(2024, 2, 24),
        2025: date(2025, 2, 12),
        2026: date(2026, 3, 3),
        2027: date(2027, 2, 21),
        2028: date(2028, 2, 10),
        2029: date(2029, 2, 27),
        2030: date(2030, 2, 17),
    }

    # Visakha Bucha Day (Buddhist lunar calendar)
    VISAKHA_BUCHA: dict[int, date] = {
        2020: date(2020, 5, 6),
        2021: date(2021, 5, 26),
        2022: date(2022, 5, 15),
        2023: date(2023, 6, 3),
        2024: date(2024, 5, 22),
        2025: date(2025, 5, 11),
        2026: date(2026, 5, 31),
        2027: date(2027, 5, 20),
        2028: date(2028, 5, 8),
        2029: date(2029, 5, 27),
        2030: date(2030, 5, 16),
    }

    # Asanha Bucha Day (Buddhist lunar calendar)
    ASANHA_BUCHA: dict[int, date] = {
        2020: date(2020, 7, 5),
        2021: date(2021, 7, 24),
        2022: date(2022, 7, 13),
        2023: date(2023, 8, 1),
        2024: date(2024, 7, 20),
        2025: date(2025, 7, 10),
        2026: date(2026, 7, 29),
        2027: date(2027, 7, 18),
        2028: date(2028, 7, 6),
        2029: date(2029, 7, 25),
        2030: date(2030, 7, 14),
    }

    def __init__(self):
        """Initialize the Thailand calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Thai holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Thai holidays for a year."""
        holidays = set()

        # Fixed holidays (with weekend observation)
        holidays.add(self._observe(date(year, 1, 1)))    # New Year's Day
        holidays.add(self._observe(date(year, 4, 6)))    # Chakri Memorial Day
        holidays.add(self._observe(date(year, 4, 13)))   # Songkran Day 1
        holidays.add(self._observe(date(year, 4, 14)))   # Songkran Day 2
        holidays.add(self._observe(date(year, 4, 15)))   # Songkran Day 3
        holidays.add(self._observe(date(year, 5, 1)))    # Labour Day
        holidays.add(self._observe(date(year, 5, 4)))    # Coronation Day
        holidays.add(self._observe(date(year, 6, 3)))    # H.M. Queen's Birthday
        holidays.add(self._observe(date(year, 7, 28)))   # H.M. King's Birthday
        holidays.add(self._observe(date(year, 8, 12)))   # H.M. Queen Mother's Birthday
        holidays.add(self._observe(date(year, 10, 13)))  # H.M. King Bhumibol Memorial Day
        holidays.add(self._observe(date(year, 10, 23)))  # Chulalongkorn Day
        holidays.add(self._observe(date(year, 12, 5)))   # H.M. King Bhumibol's Birthday
        holidays.add(self._observe(date(year, 12, 10)))  # Constitution Day
        holidays.add(self._observe(date(year, 12, 31)))  # New Year's Eve

        # Buddhist holidays (lunar calendar)
        if year in self.MAKHA_BUCHA:
            holidays.add(self._observe(self.MAKHA_BUCHA[year]))

        if year in self.VISAKHA_BUCHA:
            holidays.add(self._observe(self.VISAKHA_BUCHA[year]))

        if year in self.ASANHA_BUCHA:
            holidays.add(self._observe(self.ASANHA_BUCHA[year]))

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Saturday or Sunday, observed on next Monday."""
        if d.weekday() == 5:  # Saturday -> Monday
            return d + timedelta(days=2)
        if d.weekday() == 6:  # Sunday -> Monday
            return d + timedelta(days=1)
        return d


class TaiwanCalendar(Calendar):
    """
    Taiwan (TWSE - Taiwan Stock Exchange) Settlement calendar.

    Used for TWD payments and Taiwanese financial instruments.

    Holidays:
        - Founding Day / Republic Day (Jan 1)
        - Chinese New Year (multiple days)
        - Peace Memorial Day (Feb 28)
        - Children's Day / Tomb Sweeping Day (Apr 4-5)
        - Dragon Boat Festival (lunar calendar)
        - Mid-Autumn Festival (lunar calendar)
        - National Day (Oct 10)

    Note: Lunar calendar dates are pre-computed.
    """

    # Chinese New Year (multiple days around lunar new year)
    CHINESE_NEW_YEAR: dict[int, tuple[date, ...]] = {
        2020: (date(2020, 1, 23), date(2020, 1, 24), date(2020, 1, 27), date(2020, 1, 28), date(2020, 1, 29)),
        2021: (date(2021, 2, 10), date(2021, 2, 11), date(2021, 2, 12), date(2021, 2, 15), date(2021, 2, 16)),
        2022: (date(2022, 1, 31), date(2022, 2, 1), date(2022, 2, 2), date(2022, 2, 3), date(2022, 2, 4)),
        2023: (date(2023, 1, 20), date(2023, 1, 21), date(2023, 1, 23), date(2023, 1, 24), date(2023, 1, 25), date(2023, 1, 26), date(2023, 1, 27)),
        2024: (date(2024, 2, 8), date(2024, 2, 9), date(2024, 2, 12), date(2024, 2, 13), date(2024, 2, 14)),
        2025: (date(2025, 1, 27), date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30), date(2025, 1, 31)),
        2026: (date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18), date(2026, 2, 19), date(2026, 2, 20)),
        2027: (date(2027, 2, 5), date(2027, 2, 8), date(2027, 2, 9), date(2027, 2, 10), date(2027, 2, 11)),
        2028: (date(2028, 1, 25), date(2028, 1, 26), date(2028, 1, 27), date(2028, 1, 28)),
        2029: (date(2029, 2, 12), date(2029, 2, 13), date(2029, 2, 14), date(2029, 2, 15), date(2029, 2, 16)),
        2030: (date(2030, 2, 4), date(2030, 2, 5), date(2030, 2, 6), date(2030, 2, 7)),
    }

    # Dragon Boat Festival (lunar calendar)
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

    # Mid-Autumn Festival (lunar calendar)
    MID_AUTUMN: dict[int, date] = {
        2020: date(2020, 10, 1),
        2021: date(2021, 9, 21),
        2022: date(2022, 9, 10),
        2023: date(2023, 9, 29),
        2024: date(2024, 9, 17),
        2025: date(2025, 10, 6),
        2026: date(2026, 9, 25),
        2027: date(2027, 9, 15),
        2028: date(2028, 10, 3),
        2029: date(2029, 9, 22),
        2030: date(2030, 9, 12),
    }

    # Tomb Sweeping Day (Qingming)
    QINGMING: dict[int, date] = {
        2020: date(2020, 4, 4),
        2021: date(2021, 4, 4),
        2022: date(2022, 4, 5),
        2023: date(2023, 4, 5),
        2024: date(2024, 4, 4),
        2025: date(2025, 4, 4),
        2026: date(2026, 4, 5),
        2027: date(2027, 4, 5),
        2028: date(2028, 4, 4),
        2029: date(2029, 4, 4),
        2030: date(2030, 4, 5),
    }

    def __init__(self):
        """Initialize the Taiwan calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Taiwanese holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Taiwanese holidays for a year."""
        holidays = set()

        # Fixed holidays
        holidays.add(date(year, 1, 1))    # Founding Day / Republic Day
        holidays.add(date(year, 2, 28))   # Peace Memorial Day
        holidays.add(date(year, 4, 4))    # Children's Day
        holidays.add(date(year, 10, 10))  # National Day

        # Tomb Sweeping Day (Qingming)
        if year in self.QINGMING:
            holidays.add(self.QINGMING[year])

        # Chinese New Year
        if year in self.CHINESE_NEW_YEAR:
            for day in self.CHINESE_NEW_YEAR[year]:
                holidays.add(day)

        # Dragon Boat Festival
        if year in self.DRAGON_BOAT:
            holidays.add(self.DRAGON_BOAT[year])

        # Mid-Autumn Festival
        if year in self.MID_AUTUMN:
            holidays.add(self.MID_AUTUMN[year])

        return holidays


class SouthKoreaCalendar(Calendar):
    """
    South Korea (KRX - Korea Exchange) Settlement calendar.

    Used for KRW payments and Korean financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Seollal (Lunar New Year, 3 days)
        - Independence Movement Day (Mar 1)
        - Children's Day (May 5)
        - Buddha's Birthday (lunar calendar)
        - Memorial Day (Jun 6)
        - Liberation Day (Aug 15)
        - Chuseok (Korean Thanksgiving, 3 days)
        - National Foundation Day (Oct 3)
        - Hangul Day (Oct 9)
        - Christmas Day (Dec 25)

    Note: Substitute holiday rules apply for major holidays since 2014.
    """

    # Seollal (Lunar New Year) - 3 days: day before, day of, day after
    SEOLLAL: dict[int, tuple[date, date, date]] = {
        2020: (date(2020, 1, 24), date(2020, 1, 25), date(2020, 1, 26)),
        2021: (date(2021, 2, 11), date(2021, 2, 12), date(2021, 2, 13)),
        2022: (date(2022, 1, 31), date(2022, 2, 1), date(2022, 2, 2)),
        2023: (date(2023, 1, 21), date(2023, 1, 22), date(2023, 1, 23)),
        2024: (date(2024, 2, 9), date(2024, 2, 10), date(2024, 2, 11)),
        2025: (date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30)),
        2026: (date(2026, 2, 16), date(2026, 2, 17), date(2026, 2, 18)),
        2027: (date(2027, 2, 5), date(2027, 2, 6), date(2027, 2, 7)),
        2028: (date(2028, 1, 25), date(2028, 1, 26), date(2028, 1, 27)),
        2029: (date(2029, 2, 12), date(2029, 2, 13), date(2029, 2, 14)),
        2030: (date(2030, 2, 2), date(2030, 2, 3), date(2030, 2, 4)),
    }

    # Chuseok (Korean Thanksgiving) - 3 days: day before, day of, day after
    CHUSEOK: dict[int, tuple[date, date, date]] = {
        2020: (date(2020, 9, 30), date(2020, 10, 1), date(2020, 10, 2)),
        2021: (date(2021, 9, 20), date(2021, 9, 21), date(2021, 9, 22)),
        2022: (date(2022, 9, 9), date(2022, 9, 10), date(2022, 9, 11)),
        2023: (date(2023, 9, 28), date(2023, 9, 29), date(2023, 9, 30)),
        2024: (date(2024, 9, 16), date(2024, 9, 17), date(2024, 9, 18)),
        2025: (date(2025, 10, 5), date(2025, 10, 6), date(2025, 10, 7)),
        2026: (date(2026, 9, 24), date(2026, 9, 25), date(2026, 9, 26)),
        2027: (date(2027, 9, 14), date(2027, 9, 15), date(2027, 9, 16)),
        2028: (date(2028, 10, 2), date(2028, 10, 3), date(2028, 10, 4)),
        2029: (date(2029, 9, 21), date(2029, 9, 22), date(2029, 9, 23)),
        2030: (date(2030, 9, 11), date(2030, 9, 12), date(2030, 9, 13)),
    }

    # Buddha's Birthday (lunar calendar)
    BUDDHA_BIRTHDAY: dict[int, date] = {
        2020: date(2020, 4, 30),
        2021: date(2021, 5, 19),
        2022: date(2022, 5, 8),
        2023: date(2023, 5, 27),
        2024: date(2024, 5, 15),
        2025: date(2025, 5, 5),
        2026: date(2026, 5, 24),
        2027: date(2027, 5, 13),
        2028: date(2028, 5, 2),
        2029: date(2029, 5, 20),
        2030: date(2030, 5, 9),
    }

    def __init__(self):
        """Initialize the South Korea calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a South Korean holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all South Korean holidays for a year."""
        holidays = set()

        # Fixed holidays (with substitute rules)
        holidays.add(self._observe(date(year, 1, 1)))    # New Year's Day
        holidays.add(self._observe(date(year, 3, 1)))    # Independence Movement Day
        holidays.add(self._observe(date(year, 5, 5)))    # Children's Day
        holidays.add(self._observe(date(year, 6, 6)))    # Memorial Day
        holidays.add(self._observe(date(year, 8, 15)))   # Liberation Day
        holidays.add(self._observe(date(year, 10, 3)))   # National Foundation Day
        holidays.add(self._observe(date(year, 10, 9)))   # Hangul Day
        holidays.add(self._observe(date(year, 12, 25)))  # Christmas Day

        # Seollal (Lunar New Year, 3 days with substitute)
        if year in self.SEOLLAL:
            seollal_days = self.SEOLLAL[year]
            for day in seollal_days:
                holidays.add(day)
            # Substitute holiday if any day falls on Sunday
            for day in seollal_days:
                if day.weekday() == 6:  # Sunday
                    # Add substitute on day after the 3-day period
                    holidays.add(seollal_days[-1] + timedelta(days=1))
                    break

        # Buddha's Birthday
        if year in self.BUDDHA_BIRTHDAY:
            holidays.add(self._observe(self.BUDDHA_BIRTHDAY[year]))

        # Chuseok (Korean Thanksgiving, 3 days with substitute)
        if year in self.CHUSEOK:
            chuseok_days = self.CHUSEOK[year]
            for day in chuseok_days:
                holidays.add(day)
            # Substitute holiday if any day falls on Sunday
            for day in chuseok_days:
                if day.weekday() == 6:  # Sunday
                    # Add substitute on day after the 3-day period
                    holidays.add(chuseok_days[-1] + timedelta(days=1))
                    break

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Sunday, observed on Monday (substitute holiday rule since 2014)."""
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d
