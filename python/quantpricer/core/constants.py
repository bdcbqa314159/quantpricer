"""
Centralized constants and configuration for quantpricer.

This module provides default values for commonly used parameters across
the library. Using centralized constants ensures consistency and makes
it easy to update defaults.

Usage:
    >>> from quantpricer.core.constants import RECOVERY_RATES, CREDIT_SPREADS
    >>>
    >>> # Use default recovery rate for senior unsecured
    >>> recovery = RECOVERY_RATES["SENIOR_UNSECURED"]  # 0.40
    >>>
    >>> # Use for function defaults
    >>> def calculate_loss(pd: float, recovery: float = RECOVERY_RATES["DEFAULT"]) -> float:
    ...     return pd * (1 - recovery)

References:
    - Moody's Annual Default Study (historical recovery rates)
    - S&P Global Credit Research
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


# =============================================================================
# Recovery Rate Constants
# =============================================================================

@dataclass(frozen=True)
class RecoveryRates:
    """
    Standard recovery rate assumptions.

    Based on historical averages from Moody's and S&P default studies.
    These are used as defaults throughout the quantpricer library.
    """
    DEFAULT: float = 0.40
    SENIOR_SECURED: float = 0.50
    SENIOR_UNSECURED: float = 0.40
    SUBORDINATED: float = 0.25
    SOVEREIGN: float = 0.30
    BANK_LOAN: float = 0.70
    HIGH_YIELD: float = 0.35
    INVESTMENT_GRADE: float = 0.45
    GUARANTOR: float = 0.45  # Recovery if guarantor defaults


# Singleton instance for easy access
RECOVERY_RATES = RecoveryRates()

# Recovery rate defaults by seniority
RECOVERY_RATE_DEFAULTS: Dict[str, float] = {
    "DEFAULT": 0.40,
    "SENIOR_SECURED": 0.50,
    "SENIOR_UNSECURED": 0.40,
    "SUBORDINATED": 0.25,
    "SOVEREIGN": 0.30,
    "BANK_LOAN": 0.70,
    "HIGH_YIELD": 0.35,
    "INVESTMENT_GRADE": 0.45,
    "GUARANTOR": 0.45,
}


# =============================================================================
# Credit Spread Constants
# =============================================================================

@dataclass(frozen=True)
class CreditSpreadDefaults:
    """
    Reference credit spreads by rating and tenor.

    These are approximate market levels for indicative pricing.
    For actual trading, use live market data.

    Spreads are in decimal (e.g., 0.0050 = 50 basis points).

    Note: These are illustrative defaults. Actual spreads vary
    significantly based on market conditions, sector, and issuer.
    """
    # Investment Grade (1Y, 5Y, 10Y spreads in decimal)
    AAA_1Y: float = 0.0005  # 5bp
    AAA_5Y: float = 0.0010  # 10bp
    AAA_10Y: float = 0.0015  # 15bp

    AA_1Y: float = 0.0015  # 15bp
    AA_5Y: float = 0.0025  # 25bp
    AA_10Y: float = 0.0035  # 35bp

    A_1Y: float = 0.0025  # 25bp
    A_5Y: float = 0.0045  # 45bp
    A_10Y: float = 0.0060  # 60bp

    BBB_1Y: float = 0.0050  # 50bp
    BBB_5Y: float = 0.0090  # 90bp
    BBB_10Y: float = 0.0120  # 120bp

    # High Yield
    BB_1Y: float = 0.0150  # 150bp
    BB_5Y: float = 0.0250  # 250bp
    BB_10Y: float = 0.0320  # 320bp

    B_1Y: float = 0.0350  # 350bp
    B_5Y: float = 0.0500  # 500bp
    B_10Y: float = 0.0600  # 600bp

    CCC_1Y: float = 0.0800  # 800bp
    CCC_5Y: float = 0.1000  # 1000bp
    CCC_10Y: float = 0.1200  # 1200bp


CREDIT_SPREAD_DEFAULTS = CreditSpreadDefaults()

# Nested dict structure for programmatic access
CREDIT_SPREADS_BY_RATING: Dict[str, Dict[str, float]] = {
    "AAA": {"1Y": 0.0005, "5Y": 0.0010, "10Y": 0.0015},
    "AA": {"1Y": 0.0015, "5Y": 0.0025, "10Y": 0.0035},
    "A": {"1Y": 0.0025, "5Y": 0.0045, "10Y": 0.0060},
    "BBB": {"1Y": 0.0050, "5Y": 0.0090, "10Y": 0.0120},
    "BB": {"1Y": 0.0150, "5Y": 0.0250, "10Y": 0.0320},
    "B": {"1Y": 0.0350, "5Y": 0.0500, "10Y": 0.0600},
    "CCC": {"1Y": 0.0800, "5Y": 0.1000, "10Y": 0.1200},
}


def get_recovery_rate(seniority: str = "DEFAULT") -> float:
    """
    Get recovery rate for a given seniority.

    Args:
        seniority: Debt seniority (SENIOR_SECURED, SENIOR_UNSECURED, etc.)

    Returns:
        Recovery rate as decimal (e.g., 0.40 for 40%)
    """
    return RECOVERY_RATE_DEFAULTS.get(seniority.upper(), RECOVERY_RATES.DEFAULT)


def get_credit_spread(rating: str, tenor: str = "5Y") -> float:
    """
    Get credit spread for a given rating and tenor.

    Args:
        rating: Credit rating (AAA, AA, A, BBB, BB, B, CCC)
        tenor: Tenor string (1Y, 5Y, 10Y)

    Returns:
        Credit spread as decimal (e.g., 0.0050 for 50bp)
    """
    rating_spreads = CREDIT_SPREADS_BY_RATING.get(rating.upper(), {})
    return rating_spreads.get(tenor.upper(), 0.01)  # Default 100bp


# =============================================================================
# Numerical Constants
# =============================================================================

# Tolerance for numerical comparisons
EPSILON = 1e-12

# Basis point conversion
BP_TO_DECIMAL = 0.0001  # 1bp = 0.0001
DECIMAL_TO_BP = 10000.0

# Year fractions
DAYS_PER_YEAR = 365.0
MONTHS_PER_YEAR = 12.0


# =============================================================================
# Rate Bounds
# =============================================================================

# Maximum/minimum reasonable interest rates
MAX_INTEREST_RATE = 1.0  # 100%
MIN_INTEREST_RATE = -0.10  # -10% (for negative rate environments)

# Maximum/minimum reasonable volatility
MAX_VOLATILITY = 5.0  # 500%
MIN_VOLATILITY = 0.0001  # 0.01%

# Maximum/minimum time horizon
MAX_TIME_YEARS = 100.0
MIN_TIME_YEARS = 1 / 365.0  # 1 day

# Default bond term when issue date is not provided
# Used to infer effective date from maturity
DEFAULT_BOND_TERM_YEARS = 5  # 5 years is common for benchmark bonds
DEFAULT_BOND_TERM_MONTHS = 60  # Same as above in months
