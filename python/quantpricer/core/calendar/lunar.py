"""
Lunar and lunisolar calendar calculations.

Provides algorithms for computing dates that depend on lunar cycles:
- Chinese New Year (lunisolar calendar)
- Islamic holidays (Hijri calendar)
- Easter (for reference, though also in base calendar)

References:
    - Meeus, J. "Astronomical Algorithms" (1991)
    - USNO astronomical calculations
"""

from datetime import date, timedelta
from typing import Tuple
import math


def julian_day(d: date) -> float:
    """
    Convert Gregorian date to Julian Day Number.

    Julian Day is a continuous count of days since the beginning of the Julian
    Period (January 1, 4713 BC in the proleptic Julian calendar).

    Args:
        d: Gregorian date

    Returns:
        Julian Day Number
    """
    y = d.year
    m = d.month
    day = d.day

    if m <= 2:
        y -= 1
        m += 12

    a = int(y / 100)
    b = 2 - a + int(a / 4)

    jd = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + day + b - 1524.5
    return jd


def julian_day_to_date(jd: float) -> date:
    """
    Convert Julian Day Number to Gregorian date.

    Args:
        jd: Julian Day Number

    Returns:
        Gregorian date
    """
    jd = jd + 0.5
    z = int(jd)
    f = jd - z

    if z < 2299161:
        a = z
    else:
        alpha = int((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - int(alpha / 4)

    b = a + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)

    day = b - d - int(30.6001 * e)

    if e < 14:
        month = e - 1
    else:
        month = e - 13

    if month > 2:
        year = c - 4716
    else:
        year = c - 4715

    return date(year, month, day)


def new_moon(k: float) -> float:
    """
    Calculate the Julian Day of a new moon.

    Uses Meeus' algorithm for computing lunar phases.

    Args:
        k: Lunation number (0 = new moon of Jan 6, 2000)
           Use k = 0, 1, 2, ... for successive new moons after 2000
           Use k = -1, -2, ... for new moons before 2000

    Returns:
        Julian Day of the new moon
    """
    # Time in Julian centuries from J2000.0
    t = k / 1236.85

    # Mean phase of the moon
    jde = (2451550.09766 + 29.530588861 * k
           + 0.00015437 * t**2
           - 0.000000150 * t**3
           + 0.00000000073 * t**4)

    # Sun's mean anomaly
    m = (2.5534 + 29.10535670 * k
         - 0.0000014 * t**2
         - 0.00000011 * t**3)
    m = math.radians(m % 360)

    # Moon's mean anomaly
    mp = (201.5643 + 385.81693528 * k
          + 0.0107582 * t**2
          + 0.00001238 * t**3
          - 0.000000058 * t**4)
    mp = math.radians(mp % 360)

    # Moon's argument of latitude
    f = (160.7108 + 390.67050284 * k
         - 0.0016118 * t**2
         - 0.00000227 * t**3
         + 0.000000011 * t**4)
    f = math.radians(f % 360)

    # Longitude of ascending node
    omega = (124.7746 - 1.56375588 * k
             + 0.0020672 * t**2
             + 0.00000215 * t**3)
    omega = math.radians(omega % 360)

    # Corrections for new moon
    correction = (
        -0.40720 * math.sin(mp)
        + 0.17241 * math.sin(m)
        + 0.01608 * math.sin(2 * mp)
        + 0.01039 * math.sin(2 * f)
        + 0.00739 * math.sin(mp - m)
        - 0.00514 * math.sin(mp + m)
        + 0.00208 * math.sin(2 * m)
        - 0.00111 * math.sin(mp - 2 * f)
        - 0.00057 * math.sin(mp + 2 * f)
        + 0.00056 * math.sin(2 * mp + m)
        - 0.00042 * math.sin(3 * mp)
        + 0.00042 * math.sin(m + 2 * f)
        + 0.00038 * math.sin(m - 2 * f)
        - 0.00024 * math.sin(2 * mp - m)
        - 0.00017 * math.sin(omega)
    )

    return jde + correction


def chinese_new_year(year: int) -> date:
    """
    Calculate Chinese New Year date for a given Gregorian year.

    Chinese New Year falls on the second new moon after the winter solstice
    (approximately December 21), which places it between January 21 and
    February 20.

    Args:
        year: Gregorian year

    Returns:
        Date of Chinese New Year
    """
    # Winter solstice is around Dec 21 of previous year
    # We need to find the second new moon after that

    # Start searching from December of previous year
    # Approximate lunation number for January of the target year
    # k = 0 corresponds to new moon of Jan 6, 2000
    # Each lunation is ~29.53 days, ~12.37 lunations per year

    k_approx = (year - 2000) * 12.3685

    # Search for new moons around this time
    winter_solstice_jd = julian_day(date(year - 1, 12, 21))

    # Find the first new moon after winter solstice
    k = int(k_approx) - 2
    while True:
        nm_jd = new_moon(k)
        if nm_jd > winter_solstice_jd:
            break
        k += 1

    # Chinese New Year is the second new moon after winter solstice
    # But there's a rule: if there are 13 new moons between successive
    # winter solstices, the first one is a leap month and CNY is the third

    # For simplicity, we use the standard rule: second new moon after solstice
    # This is accurate for most years
    cny_jd = new_moon(k + 1)
    cny_date = julian_day_to_date(cny_jd)

    # Sanity check: CNY should be between Jan 21 and Feb 20
    if cny_date.month == 1 and cny_date.day < 21:
        cny_jd = new_moon(k + 2)
        cny_date = julian_day_to_date(cny_jd)
    elif cny_date.month == 2 and cny_date.day > 20:
        cny_jd = new_moon(k)
        cny_date = julian_day_to_date(cny_jd)

    return cny_date


def chinese_new_year_days(year: int) -> Tuple[date, date]:
    """
    Get Chinese New Year days (typically 2-day holiday).

    Args:
        year: Gregorian year

    Returns:
        Tuple of (CNY day 1, CNY day 2)
    """
    cny = chinese_new_year(year)
    return (cny, cny + timedelta(days=1))


# Islamic calendar calculations
# Note: Islamic calendar is purely lunar, 12 months of 29-30 days
# Year is ~354 days, so dates shift ~11 days earlier each Gregorian year

def islamic_to_gregorian(hijri_year: int, hijri_month: int, hijri_day: int) -> date:
    """
    Convert Islamic (Hijri) date to Gregorian date.

    Uses the arithmetic Islamic calendar (tabular calendar).
    Note: Actual Islamic dates may vary by 1-2 days based on moon sighting.

    Args:
        hijri_year: Hijri year
        hijri_month: Hijri month (1-12)
        hijri_day: Hijri day

    Returns:
        Gregorian date
    """
    # Number of days from the epoch
    # Using the "civil" or "tabular" Islamic calendar

    # Months alternate 30, 29 days; month 12 has 30 days in leap years
    # Leap years: 2, 5, 7, 10, 13, 16, 18, 21, 24, 26, 29 in 30-year cycle

    def is_islamic_leap_year(y: int) -> bool:
        return (11 * y + 14) % 30 < 11

    # Days in each month
    def days_in_islamic_month(y: int, m: int) -> int:
        if m % 2 == 1:  # Odd months have 30 days
            return 30
        elif m == 12 and is_islamic_leap_year(y):
            return 30
        else:
            return 29

    # Calculate total days from Islamic epoch (July 16, 622 CE Julian)
    # We'll use a direct formula

    # Number of 30-year cycles
    cycles = (hijri_year - 1) // 30
    remaining_years = (hijri_year - 1) % 30

    # Days in complete 30-year cycles (10631 days each)
    days = cycles * 10631

    # Days in remaining complete years
    for y in range(1, remaining_years + 1):
        days += 355 if is_islamic_leap_year(y) else 354

    # Days in complete months of current year
    for m in range(1, hijri_month):
        days += days_in_islamic_month(hijri_year, m)

    # Add remaining days
    days += hijri_day

    # Islamic epoch in Julian Day
    islamic_epoch_jd = 1948439.5  # July 16, 622 CE (Julian)

    jd = islamic_epoch_jd + days - 1

    return julian_day_to_date(jd)


def eid_al_fitr(gregorian_year: int) -> date:
    """
    Approximate date of Eid al-Fitr (end of Ramadan) for a Gregorian year.

    Eid al-Fitr is on Shawwal 1 (month 10, day 1) of the Islamic calendar.
    Note: Actual dates depend on moon sighting and may vary by 1-2 days.

    Args:
        gregorian_year: Gregorian year

    Returns:
        Approximate date of Eid al-Fitr
    """
    # Approximate Hijri year
    # Islamic year is ~354 days, starts ~622 CE
    hijri_year = int((gregorian_year - 622) * (33 / 32)) + 1

    # Find the Eid that falls in this Gregorian year
    for hy in range(hijri_year - 1, hijri_year + 2):
        eid = islamic_to_gregorian(hy, 10, 1)  # Shawwal 1
        if eid.year == gregorian_year:
            return eid

    # Fallback
    return islamic_to_gregorian(hijri_year, 10, 1)


def eid_al_adha(gregorian_year: int) -> date:
    """
    Approximate date of Eid al-Adha for a Gregorian year.

    Eid al-Adha is on Dhul Hijjah 10 (month 12, day 10) of the Islamic calendar.
    Note: Actual dates depend on moon sighting and may vary by 1-2 days.

    Args:
        gregorian_year: Gregorian year

    Returns:
        Approximate date of Eid al-Adha
    """
    # Approximate Hijri year
    hijri_year = int((gregorian_year - 622) * (33 / 32)) + 1

    # Find the Eid that falls in this Gregorian year
    for hy in range(hijri_year - 1, hijri_year + 2):
        eid = islamic_to_gregorian(hy, 12, 10)  # Dhul Hijjah 10
        if eid.year == gregorian_year:
            return eid

    # Fallback
    return islamic_to_gregorian(hijri_year, 12, 10)


# Matariki (Maori New Year) - based on Pleiades visibility
# This is complex and depends on lunar/stellar calculations
# For now, we extend the lookup table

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
    # Extended dates (2036-2050)
    2036: date(2036, 7, 18),
    2037: date(2037, 7, 10),
    2038: date(2038, 6, 25),
    2039: date(2039, 7, 15),
    2040: date(2040, 7, 6),
    2041: date(2041, 6, 21),
    2042: date(2042, 7, 11),
    2043: date(2043, 7, 3),
    2044: date(2044, 6, 24),
    2045: date(2045, 7, 7),
    2046: date(2046, 6, 29),
    2047: date(2047, 7, 19),
    2048: date(2048, 7, 3),
    2049: date(2049, 6, 25),
    2050: date(2050, 7, 15),
}


def matariki(year: int) -> date:
    """
    Get Matariki (Maori New Year) date for a given year.

    Matariki is a public holiday in New Zealand since 2022.
    The date is based on the Maori lunar calendar and the heliacal
    rising of the Matariki (Pleiades) star cluster.

    Args:
        year: Gregorian year

    Returns:
        Date of Matariki public holiday

    Raises:
        ValueError: If year is not in the lookup table
    """
    if year in MATARIKI_DATES:
        return MATARIKI_DATES[year]

    if year < 2022:
        raise ValueError(f"Matariki holiday started in 2022, not applicable for {year}")

    raise ValueError(
        f"Matariki date for {year} not available. "
        f"Available years: 2022-{max(MATARIKI_DATES.keys())}"
    )
