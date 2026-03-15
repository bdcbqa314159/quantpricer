"""
Central bank meeting dates for OIS curve construction.

Provides scheduled rate decision dates for major central banks.
These dates are important for OIS curve construction where rate
expectations create "jumps" in the overnight rate around meetings.

Supported central banks:
    - FOMC (Federal Reserve, USD)
    - ECB (European Central Bank, EUR)
    - BoE (Bank of England, GBP)
    - BoJ (Bank of Japan, JPY)
    - SNB (Swiss National Bank, CHF)
    - RBA (Reserve Bank of Australia, AUD)
    - BoC (Bank of Canada, CAD)
    - RBNZ (Reserve Bank of New Zealand, NZD)
    - Riksbank (Sweden, SEK)
    - Norges Bank (Norway, NOK)

References:
    - Central bank websites for official schedules
    - Ametrano & Bianchetti (2013) Section 4.10 on meeting date jumps
"""

from datetime import date, timedelta
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Dict


class CentralBank(Enum):
    """Enumeration of major central banks."""
    FOMC = "FOMC"       # Federal Reserve (USD)
    ECB = "ECB"         # European Central Bank (EUR)
    BOE = "BoE"         # Bank of England (GBP)
    BOJ = "BoJ"         # Bank of Japan (JPY)
    SNB = "SNB"         # Swiss National Bank (CHF)
    RBA = "RBA"         # Reserve Bank of Australia (AUD)
    BOC = "BoC"         # Bank of Canada (CAD)
    RBNZ = "RBNZ"       # Reserve Bank of New Zealand (NZD)
    RIKSBANK = "Riksbank"  # Sweden (SEK)
    NORGES = "Norges"   # Norges Bank (NOK)


@dataclass
class MeetingDate:
    """
    Central bank meeting date information.

    Attributes:
        date: Date of the rate decision announcement
        central_bank: Which central bank
        is_scheduled: True if regularly scheduled, False if emergency
        description: Optional description (e.g., "with projections")
    """
    date: date
    central_bank: CentralBank
    is_scheduled: bool = True
    description: str = ""


# Pre-computed meeting dates for major central banks
# Updated through 2026

FOMC_DATES: Dict[int, List[date]] = {
    2024: [
        date(2024, 1, 31),
        date(2024, 3, 20),
        date(2024, 5, 1),
        date(2024, 6, 12),
        date(2024, 7, 31),
        date(2024, 9, 18),
        date(2024, 11, 7),
        date(2024, 12, 18),
    ],
    2025: [
        date(2025, 1, 29),
        date(2025, 3, 19),
        date(2025, 5, 7),
        date(2025, 6, 18),
        date(2025, 7, 30),
        date(2025, 9, 17),
        date(2025, 11, 5),
        date(2025, 12, 17),
    ],
    2026: [
        date(2026, 1, 28),
        date(2026, 3, 18),
        date(2026, 4, 29),
        date(2026, 6, 17),
        date(2026, 7, 29),
        date(2026, 9, 16),
        date(2026, 11, 4),
        date(2026, 12, 16),
    ],
}

ECB_DATES: Dict[int, List[date]] = {
    2024: [
        date(2024, 1, 25),
        date(2024, 3, 7),
        date(2024, 4, 11),
        date(2024, 6, 6),
        date(2024, 7, 18),
        date(2024, 9, 12),
        date(2024, 10, 17),
        date(2024, 12, 12),
    ],
    2025: [
        date(2025, 1, 30),
        date(2025, 3, 6),
        date(2025, 4, 17),
        date(2025, 6, 5),
        date(2025, 7, 24),
        date(2025, 9, 11),
        date(2025, 10, 30),
        date(2025, 12, 18),
    ],
    2026: [
        date(2026, 1, 22),
        date(2026, 3, 5),
        date(2026, 4, 2),
        date(2026, 6, 4),
        date(2026, 7, 16),
        date(2026, 9, 10),
        date(2026, 10, 29),
        date(2026, 12, 10),
    ],
}

BOE_DATES: Dict[int, List[date]] = {
    2024: [
        date(2024, 2, 1),
        date(2024, 3, 21),
        date(2024, 5, 9),
        date(2024, 6, 20),
        date(2024, 8, 1),
        date(2024, 9, 19),
        date(2024, 11, 7),
        date(2024, 12, 19),
    ],
    2025: [
        date(2025, 2, 6),
        date(2025, 3, 20),
        date(2025, 5, 8),
        date(2025, 6, 19),
        date(2025, 8, 7),
        date(2025, 9, 18),
        date(2025, 11, 6),
        date(2025, 12, 18),
    ],
    2026: [
        date(2026, 2, 5),
        date(2026, 3, 19),
        date(2026, 5, 7),
        date(2026, 6, 18),
        date(2026, 8, 6),
        date(2026, 9, 17),
        date(2026, 11, 5),
        date(2026, 12, 17),
    ],
}

BOJ_DATES: Dict[int, List[date]] = {
    2024: [
        date(2024, 1, 23),
        date(2024, 3, 19),
        date(2024, 4, 26),
        date(2024, 6, 14),
        date(2024, 7, 31),
        date(2024, 9, 20),
        date(2024, 10, 31),
        date(2024, 12, 19),
    ],
    2025: [
        date(2025, 1, 24),
        date(2025, 3, 14),
        date(2025, 4, 30),
        date(2025, 6, 13),
        date(2025, 7, 31),
        date(2025, 9, 19),
        date(2025, 10, 31),
        date(2025, 12, 19),
    ],
    2026: [
        date(2026, 1, 22),
        date(2026, 3, 13),
        date(2026, 4, 28),
        date(2026, 6, 12),
        date(2026, 7, 17),
        date(2026, 9, 18),
        date(2026, 10, 30),
        date(2026, 12, 18),
    ],
}

SNB_DATES: Dict[int, List[date]] = {
    # SNB meets quarterly
    2024: [
        date(2024, 3, 21),
        date(2024, 6, 20),
        date(2024, 9, 26),
        date(2024, 12, 12),
    ],
    2025: [
        date(2025, 3, 20),
        date(2025, 6, 19),
        date(2025, 9, 25),
        date(2025, 12, 11),
    ],
    2026: [
        date(2026, 3, 19),
        date(2026, 6, 18),
        date(2026, 9, 24),
        date(2026, 12, 10),
    ],
}

RBA_DATES: Dict[int, List[date]] = {
    # RBA meets ~8 times per year
    2024: [
        date(2024, 2, 6),
        date(2024, 3, 19),
        date(2024, 5, 7),
        date(2024, 6, 18),
        date(2024, 8, 6),
        date(2024, 9, 24),
        date(2024, 11, 5),
        date(2024, 12, 10),
    ],
    2025: [
        date(2025, 2, 18),
        date(2025, 4, 1),
        date(2025, 5, 20),
        date(2025, 7, 8),
        date(2025, 8, 12),
        date(2025, 9, 30),
        date(2025, 11, 4),
        date(2025, 12, 9),
    ],
    2026: [
        date(2026, 2, 17),
        date(2026, 3, 31),
        date(2026, 5, 5),
        date(2026, 6, 16),
        date(2026, 8, 4),
        date(2026, 9, 22),
        date(2026, 11, 3),
        date(2026, 12, 8),
    ],
}

BOC_DATES: Dict[int, List[date]] = {
    # Bank of Canada meets 8 times per year
    2024: [
        date(2024, 1, 24),
        date(2024, 3, 6),
        date(2024, 4, 10),
        date(2024, 6, 5),
        date(2024, 7, 24),
        date(2024, 9, 4),
        date(2024, 10, 23),
        date(2024, 12, 11),
    ],
    2025: [
        date(2025, 1, 29),
        date(2025, 3, 12),
        date(2025, 4, 16),
        date(2025, 6, 4),
        date(2025, 7, 30),
        date(2025, 9, 3),
        date(2025, 10, 22),
        date(2025, 12, 10),
    ],
    2026: [
        date(2026, 1, 21),
        date(2026, 3, 4),
        date(2026, 4, 15),
        date(2026, 6, 3),
        date(2026, 7, 15),
        date(2026, 9, 9),
        date(2026, 10, 28),
        date(2026, 12, 9),
    ],
}

RBNZ_DATES: Dict[int, List[date]] = {
    # Reserve Bank of NZ meets 7 times per year
    2024: [
        date(2024, 2, 28),
        date(2024, 4, 10),
        date(2024, 5, 22),
        date(2024, 7, 10),
        date(2024, 8, 14),
        date(2024, 10, 9),
        date(2024, 11, 27),
    ],
    2025: [
        date(2025, 2, 19),
        date(2025, 4, 9),
        date(2025, 5, 28),
        date(2025, 7, 9),
        date(2025, 8, 20),
        date(2025, 10, 8),
        date(2025, 11, 26),
    ],
    2026: [
        date(2026, 2, 18),
        date(2026, 4, 8),
        date(2026, 5, 27),
        date(2026, 7, 8),
        date(2026, 8, 12),
        date(2026, 10, 7),
        date(2026, 11, 25),
    ],
}

RIKSBANK_DATES: Dict[int, List[date]] = {
    # Swedish Riksbank meets ~8 times per year
    2024: [
        date(2024, 1, 31),
        date(2024, 3, 27),
        date(2024, 5, 8),
        date(2024, 6, 27),
        date(2024, 8, 20),
        date(2024, 9, 25),
        date(2024, 11, 7),
        date(2024, 12, 19),
    ],
    2025: [
        date(2025, 1, 29),
        date(2025, 3, 20),
        date(2025, 5, 7),
        date(2025, 6, 26),
        date(2025, 9, 4),
        date(2025, 10, 23),
        date(2025, 12, 18),
    ],
    2026: [
        date(2026, 2, 12),
        date(2026, 3, 26),
        date(2026, 5, 6),
        date(2026, 6, 25),
        date(2026, 9, 3),
        date(2026, 10, 22),
        date(2026, 12, 17),
    ],
}

NORGES_DATES: Dict[int, List[date]] = {
    # Norges Bank meets ~8 times per year
    2024: [
        date(2024, 1, 25),
        date(2024, 3, 21),
        date(2024, 5, 2),
        date(2024, 6, 20),
        date(2024, 8, 15),
        date(2024, 9, 19),
        date(2024, 11, 7),
        date(2024, 12, 19),
    ],
    2025: [
        date(2025, 1, 23),
        date(2025, 3, 27),
        date(2025, 5, 8),
        date(2025, 6, 19),
        date(2025, 8, 14),
        date(2025, 9, 25),
        date(2025, 11, 6),
        date(2025, 12, 18),
    ],
    2026: [
        date(2026, 1, 22),
        date(2026, 3, 26),
        date(2026, 5, 7),
        date(2026, 6, 18),
        date(2026, 9, 3),
        date(2026, 10, 22),
        date(2026, 12, 17),
    ],
}


# Central bank to meeting dates mapping
_CENTRAL_BANK_DATES: Dict[CentralBank, Dict[int, List[date]]] = {
    CentralBank.FOMC: FOMC_DATES,
    CentralBank.ECB: ECB_DATES,
    CentralBank.BOE: BOE_DATES,
    CentralBank.BOJ: BOJ_DATES,
    CentralBank.SNB: SNB_DATES,
    CentralBank.RBA: RBA_DATES,
    CentralBank.BOC: BOC_DATES,
    CentralBank.RBNZ: RBNZ_DATES,
    CentralBank.RIKSBANK: RIKSBANK_DATES,
    CentralBank.NORGES: NORGES_DATES,
}


# Currency to central bank mapping
CURRENCY_CENTRAL_BANK: Dict[str, CentralBank] = {
    "USD": CentralBank.FOMC,
    "EUR": CentralBank.ECB,
    "GBP": CentralBank.BOE,
    "JPY": CentralBank.BOJ,
    "CHF": CentralBank.SNB,
    "AUD": CentralBank.RBA,
    "CAD": CentralBank.BOC,
    "NZD": CentralBank.RBNZ,
    "SEK": CentralBank.RIKSBANK,
    "NOK": CentralBank.NORGES,
}


def get_meeting_dates(
    central_bank: CentralBank,
    start: date,
    end: date,
) -> List[MeetingDate]:
    """
    Get all meeting dates for a central bank within a date range.

    Args:
        central_bank: Central bank to query
        start: Start date (inclusive)
        end: End date (inclusive)

    Returns:
        List of MeetingDate objects
    """
    result = []
    dates_dict = _CENTRAL_BANK_DATES.get(central_bank, {})

    for year in range(start.year, end.year + 1):
        if year in dates_dict:
            for meeting_date in dates_dict[year]:
                if start <= meeting_date <= end:
                    result.append(MeetingDate(
                        date=meeting_date,
                        central_bank=central_bank,
                    ))

    return result


def get_meeting_dates_for_currency(
    currency: str,
    start: date,
    end: date,
) -> List[MeetingDate]:
    """
    Get all meeting dates for a currency's central bank.

    Args:
        currency: Currency code (USD, EUR, GBP, etc.)
        start: Start date (inclusive)
        end: End date (inclusive)

    Returns:
        List of MeetingDate objects

    Raises:
        ValueError: If currency not supported
    """
    currency = currency.upper()
    if currency not in CURRENCY_CENTRAL_BANK:
        raise ValueError(
            f"Unknown currency: {currency}. "
            f"Supported: {list(CURRENCY_CENTRAL_BANK.keys())}"
        )

    return get_meeting_dates(CURRENCY_CENTRAL_BANK[currency], start, end)


def next_meeting_date(
    central_bank: CentralBank,
    from_date: date,
    include_from: bool = False,
) -> Optional[date]:
    """
    Get the next meeting date for a central bank.

    Args:
        central_bank: Central bank to query
        from_date: Reference date
        include_from: If True, include from_date if it's a meeting date

    Returns:
        Next meeting date, or None if not found
    """
    dates_dict = _CENTRAL_BANK_DATES.get(central_bank, {})

    for year in range(from_date.year, from_date.year + 3):
        if year in dates_dict:
            for meeting_date in dates_dict[year]:
                if meeting_date > from_date:
                    return meeting_date
                if include_from and meeting_date == from_date:
                    return meeting_date

    return None


def is_meeting_date(d: date, central_bank: Optional[CentralBank] = None) -> bool:
    """
    Check if a date is a central bank meeting date.

    Args:
        d: Date to check
        central_bank: Specific central bank, or None to check all

    Returns:
        True if the date is a meeting date
    """
    if central_bank is not None:
        dates_dict = _CENTRAL_BANK_DATES.get(central_bank, {})
        year_dates = dates_dict.get(d.year, [])
        return d in year_dates

    # Check all central banks
    for cb in CentralBank:
        if is_meeting_date(d, cb):
            return True
    return False


def meeting_date_jumps(
    currency: str,
    start: date,
    end: date,
    expected_move_bps: float = 25.0,
    probabilities: Optional[Dict[date, float]] = None,
) -> Dict[date, float]:
    """
    Calculate expected rate jumps around central bank meeting dates.

    Used for OIS curve construction to model rate expectations.

    Args:
        currency: Currency code
        start: Start date
        end: End date
        expected_move_bps: Expected move size in basis points
        probabilities: Optional dict of meeting date -> probability of move

    Returns:
        Dictionary of meeting date -> expected jump (in rate terms)

    Example:
        >>> jumps = meeting_date_jumps("USD", date(2024, 1, 1), date(2024, 6, 30))
        >>> # Returns expected OIS jumps around FOMC dates
    """
    meetings = get_meeting_dates_for_currency(currency, start, end)

    result = {}
    for meeting in meetings:
        prob = 1.0
        if probabilities is not None:
            prob = probabilities.get(meeting.date, 1.0)

        # Convert bps to rate
        expected_jump = prob * expected_move_bps / 10000.0
        result[meeting.date] = expected_jump

    return result


def get_next_n_meetings(
    central_bank: CentralBank,
    from_date: date,
    n: int = 8,
) -> List[date]:
    """
    Get the next N meeting dates for a central bank.

    Args:
        central_bank: Central bank to query
        from_date: Reference date
        n: Number of meetings to return (must be >= 0)

    Returns:
        List of next N meeting dates
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return []

    result = []
    current = from_date

    while len(result) < n:
        next_mtg = next_meeting_date(central_bank, current)
        if next_mtg is None:
            break
        result.append(next_mtg)
        current = next_mtg

    return result
