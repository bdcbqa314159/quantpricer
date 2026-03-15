"""
Middle East calendar implementations.

Includes: Israel (ILS), Saudi Arabia (SAR), United Arab Emirates (AED).

Note: Israel uses the Hebrew calendar for religious holidays, while
Saudi Arabia and UAE use the Islamic (Hijri) calendar.
"""

from datetime import date, timedelta

from quantpricer.core.calendar.base import Calendar
from quantpricer.core.calendar.target import TargetCalendar


class IsraelCalendar(Calendar):
    """
    Israel (TASE - Tel Aviv Stock Exchange) Settlement calendar.

    Used for ILS payments and Israeli financial instruments.

    Holidays:
        - Purim (Hebrew calendar, ~Feb/Mar)
        - Passover (Pesach) - 1st and 7th day (Hebrew calendar, ~Mar/Apr)
        - Independence Day (Yom Ha'atzmaut, ~Apr/May)
        - Shavuot (~May/Jun)
        - Rosh Hashanah (Jewish New Year, 2 days, ~Sep/Oct)
        - Yom Kippur (Day of Atonement, ~Sep/Oct)
        - Sukkot - 1st day (~Sep/Oct)
        - Simchat Torah (~Oct)

    Note: Hebrew calendar dates shift by ~11 days each year relative to
    Gregorian calendar. Pre-computed for 2020-2035.
    Weekend: Friday-Saturday (markets closed Friday afternoon and Saturday).
    """

    # Purim dates (14th of Adar in Hebrew calendar)
    PURIM: dict[int, date] = {
        2020: date(2020, 3, 10),
        2021: date(2021, 2, 26),
        2022: date(2022, 3, 17),
        2023: date(2023, 3, 7),
        2024: date(2024, 3, 24),
        2025: date(2025, 3, 14),
        2026: date(2026, 3, 3),
        2027: date(2027, 3, 23),
        2028: date(2028, 3, 12),
        2029: date(2029, 3, 1),
        2030: date(2030, 3, 19),
        2031: date(2031, 3, 9),
        2032: date(2032, 2, 26),
        2033: date(2033, 3, 15),
        2034: date(2034, 3, 5),
        2035: date(2035, 3, 25),
    }

    # Passover (Pesach) first day dates (15th of Nisan)
    PASSOVER_FIRST: dict[int, date] = {
        2020: date(2020, 4, 9),
        2021: date(2021, 3, 28),
        2022: date(2022, 4, 16),
        2023: date(2023, 4, 6),
        2024: date(2024, 4, 23),
        2025: date(2025, 4, 13),
        2026: date(2026, 4, 2),
        2027: date(2027, 4, 22),
        2028: date(2028, 4, 11),
        2029: date(2029, 3, 31),
        2030: date(2030, 4, 18),
        2031: date(2031, 4, 8),
        2032: date(2032, 3, 27),
        2033: date(2033, 4, 14),
        2034: date(2034, 4, 4),
        2035: date(2035, 4, 24),
    }

    # Independence Day (Yom Ha'atzmaut) - 5th of Iyar, may shift to avoid Shabbat
    INDEPENDENCE_DAY: dict[int, date] = {
        2020: date(2020, 4, 29),
        2021: date(2021, 4, 15),
        2022: date(2022, 5, 5),
        2023: date(2023, 4, 26),
        2024: date(2024, 5, 14),
        2025: date(2025, 5, 1),
        2026: date(2026, 4, 22),
        2027: date(2027, 5, 12),
        2028: date(2028, 5, 2),
        2029: date(2029, 4, 19),
        2030: date(2030, 5, 8),
        2031: date(2031, 4, 28),
        2032: date(2032, 4, 15),
        2033: date(2033, 5, 4),
        2034: date(2034, 4, 24),
        2035: date(2035, 5, 14),
    }

    # Shavuot dates (6th of Sivan)
    SHAVUOT: dict[int, date] = {
        2020: date(2020, 5, 29),
        2021: date(2021, 5, 17),
        2022: date(2022, 6, 5),
        2023: date(2023, 5, 26),
        2024: date(2024, 6, 12),
        2025: date(2025, 6, 2),
        2026: date(2026, 5, 22),
        2027: date(2027, 6, 11),
        2028: date(2028, 5, 31),
        2029: date(2029, 5, 20),
        2030: date(2030, 6, 7),
        2031: date(2031, 5, 28),
        2032: date(2032, 5, 16),
        2033: date(2033, 6, 3),
        2034: date(2034, 5, 24),
        2035: date(2035, 6, 13),
    }

    # Rosh Hashanah (Jewish New Year) first day (1st of Tishrei)
    ROSH_HASHANAH: dict[int, date] = {
        2020: date(2020, 9, 19),
        2021: date(2021, 9, 7),
        2022: date(2022, 9, 26),
        2023: date(2023, 9, 16),
        2024: date(2024, 10, 3),
        2025: date(2025, 9, 23),
        2026: date(2026, 9, 12),
        2027: date(2027, 10, 2),
        2028: date(2028, 9, 21),
        2029: date(2029, 9, 10),
        2030: date(2030, 9, 28),
        2031: date(2031, 9, 18),
        2032: date(2032, 9, 6),
        2033: date(2033, 9, 24),
        2034: date(2034, 9, 14),
        2035: date(2035, 10, 4),
    }

    # Yom Kippur (Day of Atonement) - 10th of Tishrei
    YOM_KIPPUR: dict[int, date] = {
        2020: date(2020, 9, 28),
        2021: date(2021, 9, 16),
        2022: date(2022, 10, 5),
        2023: date(2023, 9, 25),
        2024: date(2024, 10, 12),
        2025: date(2025, 10, 2),
        2026: date(2026, 9, 21),
        2027: date(2027, 10, 11),
        2028: date(2028, 9, 30),
        2029: date(2029, 9, 19),
        2030: date(2030, 10, 7),
        2031: date(2031, 9, 27),
        2032: date(2032, 9, 15),
        2033: date(2033, 10, 3),
        2034: date(2034, 9, 23),
        2035: date(2035, 10, 13),
    }

    # Sukkot first day (15th of Tishrei)
    SUKKOT: dict[int, date] = {
        2020: date(2020, 10, 3),
        2021: date(2021, 9, 21),
        2022: date(2022, 10, 10),
        2023: date(2023, 9, 30),
        2024: date(2024, 10, 17),
        2025: date(2025, 10, 7),
        2026: date(2026, 9, 26),
        2027: date(2027, 10, 16),
        2028: date(2028, 10, 5),
        2029: date(2029, 9, 24),
        2030: date(2030, 10, 12),
        2031: date(2031, 10, 2),
        2032: date(2032, 9, 20),
        2033: date(2033, 10, 8),
        2034: date(2034, 9, 28),
        2035: date(2035, 10, 18),
    }

    # Simchat Torah (22nd/23rd of Tishrei)
    SIMCHAT_TORAH: dict[int, date] = {
        2020: date(2020, 10, 10),
        2021: date(2021, 9, 28),
        2022: date(2022, 10, 17),
        2023: date(2023, 10, 7),
        2024: date(2024, 10, 24),
        2025: date(2025, 10, 14),
        2026: date(2026, 10, 3),
        2027: date(2027, 10, 23),
        2028: date(2028, 10, 12),
        2029: date(2029, 10, 1),
        2030: date(2030, 10, 19),
        2031: date(2031, 10, 9),
        2032: date(2032, 9, 27),
        2033: date(2033, 10, 15),
        2034: date(2034, 10, 5),
        2035: date(2035, 10, 25),
    }

    def __init__(self):
        """Initialize the Israel calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def is_weekend(self, d: date) -> bool:
        """Check if date is a weekend (Friday or Saturday in Israel)."""
        return d.weekday() in (4, 5)  # Friday=4, Saturday=5

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is an Israeli holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Israeli holidays for a year."""
        holidays = set()

        # Purim
        if year in self.PURIM:
            holidays.add(self.PURIM[year])

        # Passover (first and seventh days)
        if year in self.PASSOVER_FIRST:
            first = self.PASSOVER_FIRST[year]
            holidays.add(first)
            holidays.add(first + timedelta(days=6))  # 7th day

        # Independence Day
        if year in self.INDEPENDENCE_DAY:
            holidays.add(self.INDEPENDENCE_DAY[year])

        # Shavuot
        if year in self.SHAVUOT:
            holidays.add(self.SHAVUOT[year])

        # Rosh Hashanah (2 days)
        if year in self.ROSH_HASHANAH:
            rh = self.ROSH_HASHANAH[year]
            holidays.add(rh)
            holidays.add(rh + timedelta(days=1))

        # Yom Kippur
        if year in self.YOM_KIPPUR:
            holidays.add(self.YOM_KIPPUR[year])

        # Sukkot (first day)
        if year in self.SUKKOT:
            holidays.add(self.SUKKOT[year])

        # Simchat Torah
        if year in self.SIMCHAT_TORAH:
            holidays.add(self.SIMCHAT_TORAH[year])

        return holidays


class SaudiArabiaCalendar(Calendar):
    """
    Saudi Arabia (Tadawul - Saudi Stock Exchange) Settlement calendar.

    Used for SAR payments and Saudi financial instruments.

    Holidays:
        - Eid al-Fitr (End of Ramadan, ~4-5 days, Islamic calendar)
        - Eid al-Adha (Festival of Sacrifice, ~4-5 days, Islamic calendar)
        - Saudi National Day (Sep 23)
        - Founding Day (Feb 22, since 2022)

    Note: Islamic calendar is lunar-based, ~11 days shorter than Gregorian.
    Weekend: Friday-Saturday.
    """

    # Eid al-Fitr start dates (1st of Shawwal in Hijri calendar)
    # Extended holiday typically 4-5 days
    EID_UL_FITR: dict[int, tuple[date, date]] = {
        2020: (date(2020, 5, 24), date(2020, 5, 28)),
        2021: (date(2021, 5, 13), date(2021, 5, 17)),
        2022: (date(2022, 5, 2), date(2022, 5, 6)),
        2023: (date(2023, 4, 21), date(2023, 4, 25)),
        2024: (date(2024, 4, 10), date(2024, 4, 14)),
        2025: (date(2025, 3, 30), date(2025, 4, 3)),
        2026: (date(2026, 3, 20), date(2026, 3, 24)),
        2027: (date(2027, 3, 9), date(2027, 3, 13)),
        2028: (date(2028, 2, 26), date(2028, 3, 1)),
        2029: (date(2029, 2, 14), date(2029, 2, 18)),
        2030: (date(2030, 2, 4), date(2030, 2, 8)),
        2031: (date(2031, 1, 24), date(2031, 1, 28)),
        2032: (date(2032, 1, 13), date(2032, 1, 17)),
        2033: (date(2033, 1, 2), date(2033, 1, 6)),
        2034: (date(2034, 12, 22), date(2034, 12, 26)),
        2035: (date(2035, 12, 12), date(2035, 12, 16)),
    }

    # Eid al-Adha start dates (10th of Dhul Hijjah)
    # Extended holiday typically 4-5 days
    EID_UL_ADHA: dict[int, tuple[date, date]] = {
        2020: (date(2020, 7, 31), date(2020, 8, 4)),
        2021: (date(2021, 7, 20), date(2021, 7, 24)),
        2022: (date(2022, 7, 9), date(2022, 7, 13)),
        2023: (date(2023, 6, 28), date(2023, 7, 2)),
        2024: (date(2024, 6, 16), date(2024, 6, 20)),
        2025: (date(2025, 6, 6), date(2025, 6, 10)),
        2026: (date(2026, 5, 26), date(2026, 5, 30)),
        2027: (date(2027, 5, 16), date(2027, 5, 20)),
        2028: (date(2028, 5, 4), date(2028, 5, 8)),
        2029: (date(2029, 4, 23), date(2029, 4, 27)),
        2030: (date(2030, 4, 13), date(2030, 4, 17)),
        2031: (date(2031, 4, 2), date(2031, 4, 6)),
        2032: (date(2032, 3, 21), date(2032, 3, 25)),
        2033: (date(2033, 3, 11), date(2033, 3, 15)),
        2034: (date(2034, 2, 28), date(2034, 3, 4)),
        2035: (date(2035, 2, 17), date(2035, 2, 21)),
    }

    def __init__(self):
        """Initialize the Saudi Arabia calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def is_weekend(self, d: date) -> bool:
        """Check if date is a weekend (Friday or Saturday in Saudi Arabia)."""
        return d.weekday() in (4, 5)  # Friday=4, Saturday=5

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a Saudi holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all Saudi holidays for a year."""
        holidays = set()

        # Founding Day (Feb 22, since 2022)
        if year >= 2022:
            holidays.add(self._observe(date(year, 2, 22)))

        # Saudi National Day (Sep 23)
        holidays.add(self._observe(date(year, 9, 23)))

        # Eid al-Fitr (typically 4-5 days)
        if year in self.EID_UL_FITR:
            start, end = self.EID_UL_FITR[year]
            current = start
            while current <= end:
                holidays.add(current)
                current += timedelta(days=1)

        # Eid al-Adha (typically 4-5 days)
        if year in self.EID_UL_ADHA:
            start, end = self.EID_UL_ADHA[year]
            current = start
            while current <= end:
                holidays.add(current)
                current += timedelta(days=1)

        return holidays

    @staticmethod
    def _observe(d: date) -> date:
        """If Friday/Saturday, observed on Thursday/Sunday."""
        if d.weekday() == 4:  # Friday -> Thursday
            return d - timedelta(days=1)
        if d.weekday() == 5:  # Saturday -> Sunday
            return d + timedelta(days=1)
        return d


class UAECalendar(Calendar):
    """
    United Arab Emirates (ADX/DFM - Abu Dhabi/Dubai exchanges) Settlement calendar.

    Used for AED payments and UAE financial instruments.

    Holidays:
        - New Year's Day (Jan 1)
        - Eid al-Fitr (End of Ramadan, ~4 days, Islamic calendar)
        - Eid al-Adha (Festival of Sacrifice, ~4 days, Islamic calendar)
        - Islamic New Year (1st of Muharram)
        - Prophet's Birthday (12th of Rabi al-Awwal)
        - Commemoration Day (Nov 30, since 2015)
        - National Day (Dec 2-3)

    Note: Islamic calendar is lunar-based, ~11 days shorter than Gregorian.
    Weekend: Saturday-Sunday (changed from Friday-Saturday in 2022).
    """

    # Eid al-Fitr dates (same as Saudi, ~4 days)
    EID_UL_FITR: dict[int, tuple[date, date]] = {
        2020: (date(2020, 5, 24), date(2020, 5, 27)),
        2021: (date(2021, 5, 13), date(2021, 5, 16)),
        2022: (date(2022, 5, 2), date(2022, 5, 5)),
        2023: (date(2023, 4, 21), date(2023, 4, 24)),
        2024: (date(2024, 4, 10), date(2024, 4, 13)),
        2025: (date(2025, 3, 30), date(2025, 4, 2)),
        2026: (date(2026, 3, 20), date(2026, 3, 23)),
        2027: (date(2027, 3, 9), date(2027, 3, 12)),
        2028: (date(2028, 2, 26), date(2028, 2, 29)),
        2029: (date(2029, 2, 14), date(2029, 2, 17)),
        2030: (date(2030, 2, 4), date(2030, 2, 7)),
        2031: (date(2031, 1, 24), date(2031, 1, 27)),
        2032: (date(2032, 1, 13), date(2032, 1, 16)),
        2033: (date(2033, 1, 2), date(2033, 1, 5)),
        2034: (date(2034, 12, 22), date(2034, 12, 25)),
        2035: (date(2035, 12, 12), date(2035, 12, 15)),
    }

    # Eid al-Adha dates (~4 days)
    EID_UL_ADHA: dict[int, tuple[date, date]] = {
        2020: (date(2020, 7, 31), date(2020, 8, 3)),
        2021: (date(2021, 7, 20), date(2021, 7, 23)),
        2022: (date(2022, 7, 9), date(2022, 7, 12)),
        2023: (date(2023, 6, 28), date(2023, 7, 1)),
        2024: (date(2024, 6, 16), date(2024, 6, 19)),
        2025: (date(2025, 6, 6), date(2025, 6, 9)),
        2026: (date(2026, 5, 26), date(2026, 5, 29)),
        2027: (date(2027, 5, 16), date(2027, 5, 19)),
        2028: (date(2028, 5, 4), date(2028, 5, 7)),
        2029: (date(2029, 4, 23), date(2029, 4, 26)),
        2030: (date(2030, 4, 13), date(2030, 4, 16)),
        2031: (date(2031, 4, 2), date(2031, 4, 5)),
        2032: (date(2032, 3, 21), date(2032, 3, 24)),
        2033: (date(2033, 3, 11), date(2033, 3, 14)),
        2034: (date(2034, 2, 28), date(2034, 3, 3)),
        2035: (date(2035, 2, 17), date(2035, 2, 20)),
    }

    # Islamic New Year (1st of Muharram)
    ISLAMIC_NEW_YEAR: dict[int, date] = {
        2020: date(2020, 8, 20),
        2021: date(2021, 8, 10),
        2022: date(2022, 7, 30),
        2023: date(2023, 7, 19),
        2024: date(2024, 7, 7),
        2025: date(2025, 6, 27),
        2026: date(2026, 6, 17),
        2027: date(2027, 6, 6),
        2028: date(2028, 5, 25),
        2029: date(2029, 5, 15),
        2030: date(2030, 5, 4),
        2031: date(2031, 4, 23),
        2032: date(2032, 4, 12),
        2033: date(2033, 4, 1),
        2034: date(2034, 3, 22),
        2035: date(2035, 3, 11),
    }

    # Prophet's Birthday (12th of Rabi al-Awwal)
    PROPHETS_BIRTHDAY: dict[int, date] = {
        2020: date(2020, 10, 29),
        2021: date(2021, 10, 18),
        2022: date(2022, 10, 8),
        2023: date(2023, 9, 27),
        2024: date(2024, 9, 16),
        2025: date(2025, 9, 5),
        2026: date(2026, 8, 25),
        2027: date(2027, 8, 15),
        2028: date(2028, 8, 3),
        2029: date(2029, 7, 24),
        2030: date(2030, 7, 13),
        2031: date(2031, 7, 2),
        2032: date(2032, 6, 21),
        2033: date(2033, 6, 10),
        2034: date(2034, 5, 30),
        2035: date(2035, 5, 20),
    }

    def __init__(self):
        """Initialize the UAE calendar."""
        super().__init__()
        self._holiday_cache: dict[int, set[date]] = {}

    def is_weekend(self, d: date) -> bool:
        """
        Check if date is a weekend.

        Note: UAE changed from Fri-Sat to Sat-Sun weekend in Jan 2022.
        """
        if d.year >= 2022:
            return d.weekday() in (5, 6)  # Sat=5, Sun=6
        else:
            return d.weekday() in (4, 5)  # Fri=4, Sat=5

    def _is_computed_holiday(self, d: date) -> bool:
        """Check if date is a UAE holiday."""
        if d.year not in self._holiday_cache:
            self._holiday_cache[d.year] = self._compute_holidays(d.year)
        return d in self._holiday_cache[d.year]

    def _compute_holidays(self, year: int) -> set[date]:
        """Compute all UAE holidays for a year."""
        holidays = set()

        # New Year's Day (Jan 1)
        holidays.add(date(year, 1, 1))

        # Commemoration Day (Nov 30, since 2015, was Dec 1 before 2019)
        if year >= 2019:
            holidays.add(date(year, 11, 30))
        elif year >= 2015:
            holidays.add(date(year, 12, 1))

        # National Day (Dec 2-3)
        holidays.add(date(year, 12, 2))
        holidays.add(date(year, 12, 3))

        # Eid al-Fitr (~4 days)
        if year in self.EID_UL_FITR:
            start, end = self.EID_UL_FITR[year]
            current = start
            while current <= end:
                holidays.add(current)
                current += timedelta(days=1)

        # Eid al-Adha (~4 days)
        if year in self.EID_UL_ADHA:
            start, end = self.EID_UL_ADHA[year]
            current = start
            while current <= end:
                holidays.add(current)
                current += timedelta(days=1)

        # Islamic New Year
        if year in self.ISLAMIC_NEW_YEAR:
            holidays.add(self.ISLAMIC_NEW_YEAR[year])

        # Prophet's Birthday
        if year in self.PROPHETS_BIRTHDAY:
            holidays.add(self.PROPHETS_BIRTHDAY[year])

        return holidays
