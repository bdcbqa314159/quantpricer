"""
Rate and time convention enumerations.

This module contains enums related to:
- Day count conventions
- Business day adjustments
- Compounding methods
- Payment frequencies
- Interest rate types
- Rate model types
"""

from enum import Enum, auto


class DayCountConvention(Enum):
    """
    Day count conventions for calculating year fractions.

    References:
        - ISDA 2006 Definitions
        - OpenGamma Interest Rate Instruments and Market Conventions Guide
    """
    # Actual day counts
    ACT_360 = "ACT/360"          # Money market convention (USD LIBOR, EURIBOR, SOFR)
    ACT_365_FIXED = "ACT/365F"   # Fixed 365 days (GBP SONIA, some bonds)
    ACT_365 = "ACT/365F"         # Alias for ACT_365_FIXED
    ACT_365_25 = "ACT/365.25"    # Average year length
    ACT_ACT_ISDA = "ACT/ACT"     # True actual/actual (Treasury bonds)
    ACT_ACT_ICMA = "ACT/ACT_ICMA"  # Bond market convention

    # 30/360 variants
    THIRTY_360_US = "30/360"         # US (Bond Basis)
    THIRTY_360_EU = "30E/360"        # European (Eurobond Basis)
    THIRTY_360_ISDA = "30E/360_ISDA" # ISDA variant

    # Business day counts
    BUS_252 = "BUS/252"          # Brazilian convention


class BusinessDayConvention(Enum):
    """
    Business day adjustment conventions.

    Determines how to adjust dates that fall on holidays or weekends.
    """
    UNADJUSTED = auto()           # No adjustment
    FOLLOWING = auto()            # Next business day
    MODIFIED_FOLLOWING = auto()   # Next business day unless crosses month
    PRECEDING = auto()            # Previous business day
    MODIFIED_PRECEDING = auto()   # Previous business day unless crosses month
    END_OF_MONTH = auto()         # End of month


class Compounding(Enum):
    """
    Interest compounding conventions.
    """
    CONTINUOUS = auto()           # exp(r*t)
    SIMPLE = auto()               # 1 + r*t (money market)
    ANNUAL = auto()               # (1 + r)^t
    SEMI_ANNUAL = auto()          # (1 + r/2)^(2t)
    QUARTERLY = auto()            # (1 + r/4)^(4t)
    MONTHLY = auto()              # (1 + r/12)^(12t)
    DAILY = auto()                # (1 + r/365)^(365t)


class Frequency(Enum):
    """
    Payment/coupon frequency.
    """
    ZERO = 0                      # Zero-coupon (no payments)
    ANNUAL = 1                    # Once per year
    SEMI_ANNUAL = 2               # Twice per year
    QUARTERLY = 4                 # Four times per year
    MONTHLY = 12                  # Monthly
    WEEKLY = 52                   # Weekly
    DAILY = 365                   # Daily

    @property
    def periods_per_year(self) -> int:
        """Return the number of periods per year."""
        return self.value


class RateType(Enum):
    """Interest rate types for loans."""
    FIXED = auto()                # Fixed rate for life
    FLOATING = auto()             # Floating rate (spread over index)
    HYBRID = auto()               # Fixed then floating (e.g., 5/1 ARM)


class RateModelType(Enum):
    """Types of short-rate models."""
    VASICEK = "vasicek"
    CIR = "cir"
    HULL_WHITE = "hull_white"
    BLACK_KARASINSKI = "black_karasinski"
    HO_LEE = "ho_lee"


__all__ = [
    "DayCountConvention",
    "BusinessDayConvention",
    "Compounding",
    "Frequency",
    "RateType",
    "RateModelType",
]
