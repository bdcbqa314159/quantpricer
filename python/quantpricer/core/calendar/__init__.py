"""
Holiday calendars and business day adjustments.

Provides calendar implementations for major financial markets.

References:
    - TARGET calendar: ECB definitions
    - US calendar: NYSE/SIFMA conventions
"""

# Base classes
from quantpricer.core.calendar.base import (
    Calendar,
    NullCalendar,
    WeekendOnlyCalendar,
    JointCalendar,
    joint_calendar,
)

# Calendar implementations - split by region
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

# Conventions and registry
from quantpricer.core.calendar.conventions import (
    get_calendar,
    get_spot_lag,
    get_currency_conventions,
    register_calendar,
    unregister_calendar,
    list_calendars,
)

# Utility functions
from quantpricer.core.calendar.utils import (
    spot_date,
    maturity_date,
)

__all__ = [
    # Base classes
    "Calendar",
    "NullCalendar",
    "WeekendOnlyCalendar",
    "JointCalendar",
    "joint_calendar",
    # Calendar implementations
    "TargetCalendar",
    "USSettlementCalendar",
    "UKCalendar",
    "JapanCalendar",
    "SwitzerlandCalendar",
    "AustraliaCalendar",
    "CanadaCalendar",
    "NewZealandCalendar",
    "SwedenCalendar",
    "NorwayCalendar",
    "DenmarkCalendar",
    "SingaporeCalendar",
    "HongKongCalendar",
    "MexicoCalendar",
    "BrazilCalendar",
    "ChinaCalendar",
    # Tier 3 currencies
    "SouthAfricaCalendar",
    "PolandCalendar",
    "CzechCalendar",
    "TurkeyCalendar",
    "ThailandCalendar",
    "TaiwanCalendar",
    "SouthKoreaCalendar",
    "IndiaCalendar",
    # Middle East currencies
    "IsraelCalendar",
    "SaudiArabiaCalendar",
    "UAECalendar",
    # Factory and conventions
    "get_calendar",
    "get_spot_lag",
    "get_currency_conventions",
    # Custom calendar registration
    "register_calendar",
    "unregister_calendar",
    "list_calendars",
    # Utilities
    "spot_date",
    "maturity_date",
]
