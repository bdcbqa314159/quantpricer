"""
Market and curve-related enumerations.

This module contains enums related to:
- Currencies and their conventions
- Curve types
- Interpolation methods
- Extrapolation methods
- Volatility types
"""

from enum import Enum, auto

from quantpricer.core.rate_enums import DayCountConvention


class Currency(Enum):
    """
    Supported currencies with their standard conventions.
    """
    # G10 currencies
    USD = "USD"  # US Dollar
    EUR = "EUR"  # Euro
    GBP = "GBP"  # British Pound
    JPY = "JPY"  # Japanese Yen
    CHF = "CHF"  # Swiss Franc
    AUD = "AUD"  # Australian Dollar
    CAD = "CAD"  # Canadian Dollar
    NZD = "NZD"  # New Zealand Dollar
    SEK = "SEK"  # Swedish Krona
    NOK = "NOK"  # Norwegian Krone
    DKK = "DKK"  # Danish Krone
    # Tier 2 - Major EM
    SGD = "SGD"  # Singapore Dollar
    HKD = "HKD"  # Hong Kong Dollar
    MXN = "MXN"  # Mexican Peso
    BRL = "BRL"  # Brazilian Real
    CNY = "CNY"  # Chinese Yuan
    # Tier 3 - Other significant
    KRW = "KRW"  # South Korean Won
    INR = "INR"  # Indian Rupee
    ZAR = "ZAR"  # South African Rand
    PLN = "PLN"  # Polish Zloty
    CZK = "CZK"  # Czech Koruna
    TRY = "TRY"  # Turkish Lira
    TWD = "TWD"  # Taiwan Dollar
    THB = "THB"  # Thai Baht
    # Tier 4 - Middle East
    ILS = "ILS"  # Israeli Shekel
    SAR = "SAR"  # Saudi Riyal (pegged to USD)
    AED = "AED"  # UAE Dirham (pegged to USD)

    @property
    def standard_day_count(self) -> DayCountConvention:
        """Return the standard money market day count for this currency."""
        if self == Currency.BRL:
            return DayCountConvention.BUS_252
        if self in (
            Currency.GBP, Currency.AUD, Currency.CAD, Currency.NZD,
            Currency.SGD, Currency.HKD, Currency.CNY,
            # Tier 3 ACT/365 currencies
            Currency.KRW, Currency.INR, Currency.ZAR, Currency.PLN,
            Currency.TWD, Currency.THB,
            # Tier 4 Middle East ACT/365 currencies
            Currency.ILS,
        ):
            return DayCountConvention.ACT_365_FIXED
        # EUR, USD, CHF, JPY, SEK, NOK, DKK, MXN, CZK, TRY, SAR, AED use ACT/360
        return DayCountConvention.ACT_360

    @property
    def standard_spot_days(self) -> int:
        """
        Return the standard spot settlement days for FX transactions.

        Note: These are standard FX spot conventions. OIS/SONIA trades may
        have different conventions (e.g., GBP SONIA is T+0 for sterling OIS).
        For instrument-specific settlement, use the appropriate trade convention.
        """
        # T+1 currencies (same-day or next-day settlement)
        if self in (Currency.BRL, Currency.CNY):
            return 1  # BRL, CNY are T+1 for FX
        # All other major currencies are T+2 (market standard post-2017)
        return 2  # USD, EUR, GBP, JPY, CAD, CHF, AUD, NZD, etc.


class CurveType(Enum):
    """
    Types of yield curves.
    """
    DISCOUNT = auto()             # Discount factors / risk-free rate
    PROJECTION = auto()           # Forward rate projection (e.g., LIBOR/SOFR)
    CREDIT = auto()               # Credit/survival curve
    VOLATILITY = auto()           # Volatility term structure


class InterpolationMethod(Enum):
    """
    Interpolation methods for curve construction.
    """
    LINEAR = auto()               # Linear interpolation
    LOG_LINEAR = auto()           # Log-linear (linear on log values)
    LINEAR_ZERO = auto()          # Linear on zero rates
    CUBIC_SPLINE = auto()         # Natural cubic spline
    MONOTONE_CUBIC = auto()       # Monotone-preserving cubic (Hyman filter)
    FLAT_FORWARD = auto()         # Piecewise constant forward rates


class ExtrapolationMethod(Enum):
    """
    Extrapolation methods for curves beyond defined range.

    Controls behavior when querying points outside the curve's pillar range.
    Consistent extrapolation is critical for avoiding surprises in pricing
    when dates fall outside the original curve construction range.

    Usage:
        Short end (t < first pillar): Typically FLAT or NONE
        Long end (t > last pillar): Flat rate, flat forward, or linear extension
    """
    NONE = auto()                 # Raise error outside bounds
    FLAT = auto()                 # Return boundary value (flat rate extrapolation)
    FLAT_FORWARD = auto()         # Extend with last forward rate (constant forward)
    LINEAR = auto()               # Linear extension using last segment slope


class VolType(Enum):
    """
    Volatility type/quoting convention.

    Used to specify whether volatility is quoted as:
    - LOGNORMAL: Relative (Black-Scholes style, percentage)
    - NORMAL: Absolute (Bachelier style, often in bps)
    - SHIFTED_LOGNORMAL: For negative rates with a shift parameter
    """
    LOGNORMAL = "lognormal"
    NORMAL = "normal"
    SHIFTED_LOGNORMAL = "shifted_lognormal"


__all__ = [
    "Currency",
    "CurveType",
    "InterpolationMethod",
    "ExtrapolationMethod",
    "VolType",
]
