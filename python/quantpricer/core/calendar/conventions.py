"""
Calendar registry and currency conventions.

Provides factory functions and standard market conventions for each currency.
"""

from typing import TYPE_CHECKING

from quantpricer.core.calendar.base import Calendar, NullCalendar
from quantpricer.core.calendar.target import TargetCalendar
from quantpricer.core.calendar.g10 import (
    USSettlementCalendar,
    UKCalendar,
    JapanCalendar,
    SwitzerlandCalendar,
    AustraliaCalendar,
    CanadaCalendar,
    NewZealandCalendar,
)
from quantpricer.core.calendar.europe import (
    SwedenCalendar,
    NorwayCalendar,
    DenmarkCalendar,
    PolandCalendar,
    CzechCalendar,
    TurkeyCalendar,
)
from quantpricer.core.calendar.asia_pacific import (
    SingaporeCalendar,
    HongKongCalendar,
    ThailandCalendar,
    TaiwanCalendar,
    SouthKoreaCalendar,
)
from quantpricer.core.calendar.emerging import (
    MexicoCalendar,
    BrazilCalendar,
    ChinaCalendar,
    SouthAfricaCalendar,
    IndiaCalendar,
)
from quantpricer.core.calendar.middle_east import (
    IsraelCalendar,
    SaudiArabiaCalendar,
    UAECalendar,
)


# Calendar factory registry
_CALENDARS: dict[str, type[Calendar]] = {
    "TARGET": TargetCalendar,
    "EUR": TargetCalendar,
    "US": USSettlementCalendar,
    "USD": USSettlementCalendar,
    "UK": UKCalendar,
    "GBP": UKCalendar,
    "JAPAN": JapanCalendar,
    "JPY": JapanCalendar,
    "SWITZERLAND": SwitzerlandCalendar,
    "CHF": SwitzerlandCalendar,
    "AUSTRALIA": AustraliaCalendar,
    "AUD": AustraliaCalendar,
    "CANADA": CanadaCalendar,
    "CAD": CanadaCalendar,
    "NEWZEALAND": NewZealandCalendar,
    "NZD": NewZealandCalendar,
    "SWEDEN": SwedenCalendar,
    "SEK": SwedenCalendar,
    "NORWAY": NorwayCalendar,
    "NOK": NorwayCalendar,
    "DENMARK": DenmarkCalendar,
    "DKK": DenmarkCalendar,
    "SINGAPORE": SingaporeCalendar,
    "SGD": SingaporeCalendar,
    "HONGKONG": HongKongCalendar,
    "HKD": HongKongCalendar,
    "MEXICO": MexicoCalendar,
    "MXN": MexicoCalendar,
    "BRAZIL": BrazilCalendar,
    "BRL": BrazilCalendar,
    "CHINA": ChinaCalendar,
    "CNY": ChinaCalendar,
    # Tier 3 currencies
    "SOUTHAFRICA": SouthAfricaCalendar,
    "ZAR": SouthAfricaCalendar,
    "POLAND": PolandCalendar,
    "PLN": PolandCalendar,
    "CZECH": CzechCalendar,
    "CZK": CzechCalendar,
    "TURKEY": TurkeyCalendar,
    "TRY": TurkeyCalendar,
    "THAILAND": ThailandCalendar,
    "THB": ThailandCalendar,
    "TAIWAN": TaiwanCalendar,
    "TWD": TaiwanCalendar,
    "SOUTHKOREA": SouthKoreaCalendar,
    "KRW": SouthKoreaCalendar,
    "INDIA": IndiaCalendar,
    "INR": IndiaCalendar,
    # Middle East currencies
    "ISRAEL": IsraelCalendar,
    "ILS": IsraelCalendar,
    "SAUDIARABIA": SaudiArabiaCalendar,
    "SAR": SaudiArabiaCalendar,
    "UAE": UAECalendar,
    "AED": UAECalendar,
    "NULL": NullCalendar,
}


# Currency conventions
# Reference: Standard market conventions for each currency
_CURRENCY_CONVENTIONS: dict[str, dict] = {
    "EUR": {
        "calendar": "TARGET",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 2,  # Semi-annual (6M Euribor)
    },
    "USD": {
        "calendar": "USD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 4,  # Quarterly (3M SOFR/LIBOR)
    },
    "GBP": {
        "calendar": "GBP",
        "spot_lag": 0,  # T+0 for GBP SONIA
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 1,  # Annual (SONIA compounded)
    },
    "JPY": {
        "calendar": "JPY",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 2,  # Semi-annual (6M TONA/TIBOR)
    },
    "CHF": {
        "calendar": "CHF",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 2,  # Semi-annual (6M SARON)
    },
    "AUD": {
        "calendar": "AUD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 4,  # Quarterly (3M BBSW)
    },
    "CAD": {
        "calendar": "CAD",
        "spot_lag": 1,  # T+1 for CAD
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 4,  # Quarterly (3M CORRA)
    },
    "NZD": {
        "calendar": "NZD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 4,  # Quarterly (3M BKBM)
    },
    "SEK": {
        "calendar": "SEK",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 4,  # Quarterly (3M STIBOR / SWESTR)
    },
    "NOK": {
        "calendar": "NOK",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 2,  # Semi-annual (6M NIBOR / NOWA)
    },
    "DKK": {
        "calendar": "DKK",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "30/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 2,  # Semi-annual (6M CIBOR / DESTR)
    },
    "SGD": {
        "calendar": "SGD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 4,  # Quarterly (3M SORA)
    },
    "HKD": {
        "calendar": "HKD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M HIBOR)
    },
    "MXN": {
        "calendar": "MXN",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/360",
        "swap_fixed_frequency": 13,  # 28-day TIIE periods (13 per year)
        "swap_float_frequency": 13,  # 28-day TIIE
    },
    "BRL": {
        "calendar": "BRL",
        "spot_lag": 1,  # T+1 for BRL (domestic)
        "deposit_day_count": "BUS/252",
        "swap_fixed_day_count": "BUS/252",
        "swap_fixed_frequency": 1,  # Annual (CDI swaps)
        "swap_float_frequency": 1,  # Annual (CDI compounded)
    },
    "CNY": {
        "calendar": "CNY",
        "spot_lag": 1,  # T+1 for CNY (domestic)
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M SHIBOR/FR007)
    },
    # Tier 3 currencies
    "KRW": {
        "calendar": "KRW",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M CD/KORIBOR/KOFR)
    },
    "INR": {
        "calendar": "INR",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 2,  # Semi-annual
        "swap_float_frequency": 1,  # Annual (MIBOR OIS compounded)
    },
    "ZAR": {
        "calendar": "ZAR",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M JIBAR)
    },
    "PLN": {
        "calendar": "PLN",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/ACT",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 2,  # Semi-annual (6M WIBOR)
    },
    "CZK": {
        "calendar": "CZK",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/360",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M PRIBOR)
    },
    "TRY": {
        "calendar": "TRY",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/360",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 1,  # Annual (TLREF compounded)
    },
    "TWD": {
        "calendar": "TWD",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M TAIBOR)
    },
    "THB": {
        "calendar": "THB",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (THOR compounded)
    },
    # Middle East currencies
    "ILS": {
        "calendar": "ILS",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/365",
        "swap_fixed_day_count": "ACT/365",
        "swap_fixed_frequency": 1,  # Annual
        "swap_float_frequency": 4,  # Quarterly (3M TELBOR)
    },
    "SAR": {
        "calendar": "SAR",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/360",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M SAIBOR)
    },
    "AED": {
        "calendar": "AED",
        "spot_lag": 2,  # T+2
        "deposit_day_count": "ACT/360",
        "swap_fixed_day_count": "ACT/360",
        "swap_fixed_frequency": 4,  # Quarterly
        "swap_float_frequency": 4,  # Quarterly (3M EIBOR)
    },
}


def get_calendar(name: str) -> Calendar:
    """
    Get a calendar instance by name.

    Args:
        name: Calendar name (TARGET, EUR, US, USD, NULL)

    Returns:
        Calendar instance
    """
    calendar_cls = _CALENDARS.get(name.upper())
    if calendar_cls is None:
        raise ValueError(f"Unknown calendar: {name}. Available: {list(_CALENDARS.keys())}")
    return calendar_cls()


def register_calendar(
    name: str,
    calendar_class: type[Calendar],
    aliases: list[str] | None = None,
    override: bool = False,
) -> None:
    """
    Register a custom calendar class.

    This allows users to add their own calendar implementations for markets
    not covered by the built-in calendars, or to override built-in calendars.

    Args:
        name: Primary name for the calendar (e.g., "CUSTOM_MARKET")
        calendar_class: Calendar subclass to register
        aliases: Optional list of alternative names (e.g., currency codes)
        override: If True, allows overwriting existing calendars

    Raises:
        ValueError: If name exists and override=False, or if class is not a Calendar

    Example:
        >>> from quantpricer.core.calendar import Calendar, register_calendar
        >>> class MyCustomCalendar(Calendar):
        ...     def _is_computed_holiday(self, d):
        ...         # Custom holiday logic
        ...         return d.month == 12 and d.day == 25
        >>> register_calendar("MYCUSTOM", MyCustomCalendar, aliases=["MYC"])
        >>> cal = get_calendar("MYCUSTOM")
    """
    if not isinstance(calendar_class, type) or not issubclass(calendar_class, Calendar):
        raise ValueError(f"calendar_class must be a Calendar subclass, got {calendar_class}")

    name_upper = name.upper()

    if name_upper in _CALENDARS and not override:
        raise ValueError(
            f"Calendar '{name}' already exists. Use override=True to replace."
        )

    _CALENDARS[name_upper] = calendar_class

    # Register aliases
    if aliases:
        for alias in aliases:
            alias_upper = alias.upper()
            if alias_upper in _CALENDARS and not override:
                raise ValueError(
                    f"Calendar alias '{alias}' already exists. Use override=True to replace."
                )
            _CALENDARS[alias_upper] = calendar_class


def unregister_calendar(name: str) -> bool:
    """
    Unregister a calendar by name.

    Args:
        name: Calendar name to unregister

    Returns:
        True if calendar was removed, False if not found
    """
    name_upper = name.upper()
    if name_upper in _CALENDARS:
        del _CALENDARS[name_upper]
        return True
    return False


def list_calendars() -> list[str]:
    """
    List all registered calendar names.

    Returns:
        Sorted list of calendar names
    """
    return sorted(_CALENDARS.keys())


def get_spot_lag(currency: str) -> int:
    """
    Get the standard spot lag for a currency.

    Args:
        currency: Currency code (EUR, USD, GBP, etc.)

    Returns:
        Spot lag in business days (typically 2 for most currencies)
    """
    conventions = _CURRENCY_CONVENTIONS.get(currency.upper(), {})
    return conventions.get("spot_lag", 2)  # Default T+2


def get_currency_conventions(currency: str) -> dict:
    """
    Get all market conventions for a currency.

    Args:
        currency: Currency code

    Returns:
        Dictionary of conventions
    """
    return _CURRENCY_CONVENTIONS.get(currency.upper(), _CURRENCY_CONVENTIONS["USD"])
