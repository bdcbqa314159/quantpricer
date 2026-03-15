"""
Credit and risk-related enumerations.

This module contains enums related to:
- Credit ratings
- Debt seniority
- Basel capital approaches
- IFRS 9 staging
- Collateral and guarantees
- PD methodology
"""

from enum import Enum, auto


class Rating(Enum):
    """
    Credit ratings with numeric ordering.

    Lower value = better credit quality.
    """
    AAA = 1
    AA = 2
    A = 3
    BBB = 4
    BB = 5
    B = 6
    CCC = 7
    CC = 8
    C = 9
    D = 10

    @classmethod
    def from_string(cls, s: str) -> "Rating":
        """Parse rating from string."""
        s = s.upper().strip()
        # Handle modifiers like AA+, AA-, A1, A2
        base = s.rstrip("+-123")
        try:
            return cls[base]
        except KeyError:
            raise ValueError(f"Unknown rating: {s}")

    def is_investment_grade(self) -> bool:
        """Check if rating is investment grade (BBB or better)."""
        return self.value <= 4

    def is_speculative(self) -> bool:
        """Check if rating is speculative grade (BB or worse)."""
        return self.value > 4 and self.value < 10

    def is_defaulted(self) -> bool:
        """Check if rating indicates default."""
        return self.value == 10


class Seniority(Enum):
    """
    Debt seniority levels.

    Affects recovery rate assumptions.
    """
    SENIOR_SECURED = auto()       # First lien, secured
    SENIOR_UNSECURED = auto()     # Senior but unsecured
    SUBORDINATED = auto()         # Junior to senior debt
    JUNIOR = auto()               # Junior/mezzanine
    EQUITY = auto()               # Equity-like (e.g., preferred)

    @property
    def typical_lgd(self) -> float:
        """Return typical LGD (loss given default) for this seniority."""
        lgd_map = {
            Seniority.SENIOR_SECURED: 0.35,
            Seniority.SENIOR_UNSECURED: 0.45,
            Seniority.SUBORDINATED: 0.65,
            Seniority.JUNIOR: 0.75,
            Seniority.EQUITY: 0.95,
        }
        return lgd_map.get(self, 0.45)


class BaselApproach(Enum):
    """Basel capital calculation approach."""
    STANDARDIZED = auto()         # Standardized approach
    FIRB = auto()                 # Foundation IRB
    AIRB = auto()                 # Advanced IRB


class ExposureClass(Enum):
    """Basel exposure classes for RWA calculation."""
    CORPORATE = auto()
    SME = auto()                  # Small/medium enterprise
    RETAIL_MORTGAGE = auto()
    RETAIL_REVOLVING = auto()
    RETAIL_OTHER = auto()
    SOVEREIGN = auto()
    BANK = auto()
    SPECIALIZED_LENDING = auto()


class IFRS9Stage(Enum):
    """
    IFRS 9 impairment stages.

    Determines ECL (Expected Credit Loss) calculation method.
    """
    STAGE_1 = 1                   # Performing - 12 month ECL
    STAGE_2 = 2                   # SICR - Lifetime ECL
    STAGE_3 = 3                   # Credit impaired - Lifetime ECL
    POCI = 4                      # Purchased or originated credit-impaired


class SICRIndicator(Enum):
    """SICR (Significant Increase in Credit Risk) assessment indicators."""
    RATING_DOWNGRADE = "rating_downgrade"
    PD_INCREASE = "pd_increase"
    DAYS_PAST_DUE = "days_past_due"
    WATCHLIST = "watchlist"
    FORBEARANCE = "forbearance"
    QUALITATIVE = "qualitative"


class ECLScenarioType(Enum):
    """Macroeconomic scenario types for ECL calculation."""
    BASELINE = "baseline"
    UPSIDE = "upside"
    DOWNSIDE = "downside"
    SEVERE_DOWNSIDE = "severe_downside"


class CyclePhase(Enum):
    """Economic cycle phase for PD adjustment."""
    EXPANSION = "expansion"
    PEAK = "peak"
    CONTRACTION = "contraction"
    TROUGH = "trough"


class PDType(Enum):
    """PD estimation methodology."""
    THROUGH_THE_CYCLE = "ttc"
    POINT_IN_TIME = "pit"
    HYBRID = "hybrid"


class GuaranteeType(Enum):
    """Types of credit guarantees."""
    PARENT_COMPANY = auto()       # Corporate parent guarantee
    SOVEREIGN = auto()            # Government/sovereign guarantee
    BANK_LC = auto()              # Bank letter of credit
    INSURANCE = auto()            # Credit insurance
    EXPORT_CREDIT = auto()        # Export credit agency guarantee
    PARTIAL = auto()              # Partial guarantee (e.g., DFI)


class GuaranteeCoverage(Enum):
    """Guarantee coverage structure."""
    FULL = auto()                 # 100% coverage of principal and interest
    PARTIAL = auto()              # Partial percentage coverage
    FIRST_LOSS = auto()           # First-loss piece only
    PRO_RATA = auto()             # Proportional sharing with lender


class GuaranteeStatus(Enum):
    """Guarantee status in the lifecycle."""
    ACTIVE = auto()               # Guarantee is in force
    EXPIRED = auto()              # Guarantee has expired
    CALLED = auto()               # Guarantee has been called
    PENDING = auto()              # Guarantee pending activation


class CollateralType(Enum):
    """Types of collateral assets (for loan collateral)."""
    CASH = auto()                 # Cash deposits
    REAL_ESTATE = auto()          # Real property
    RECEIVABLES = auto()          # Accounts receivable
    INVENTORY = auto()            # Inventory/stock
    EQUIPMENT = auto()            # Plant and equipment
    SECURITIES = auto()           # Marketable securities
    INTELLECTUAL_PROPERTY = auto() # IP, patents, trademarks


class SecuritiesCollateralType(Enum):
    """Types of securities used as collateral (for repo/reverse repo)."""
    CASH = "cash"                       # Cash deposits
    GOVERNMENT_BONDS = "government_bonds"  # Government/sovereign bonds
    AGENCY_BONDS = "agency_bonds"       # Agency bonds (Fannie Mae, etc.)
    CORPORATE_BONDS = "corporate_bonds" # Corporate bonds
    EQUITIES = "equities"               # Equities/stocks
    OTHER = "other"                     # Other securities


class LienPosition(Enum):
    """Lien priority position."""
    FIRST = 1                     # First lien (senior secured)
    SECOND = 2                    # Second lien
    THIRD = 3                     # Third lien
    PARI_PASSU = 0                # Equal ranking with other liens


class CollateralStatus(Enum):
    """Collateral status in the lifecycle."""
    PLEDGED = auto()              # Currently pledged as security
    RELEASED = auto()             # Released from pledge
    SUBSTITUTED = auto()          # Substituted with other collateral
    LIQUIDATED = auto()           # Liquidated/realized


class ValuationType(Enum):
    """Valuation methodology for collateral."""
    MARKET = auto()               # Mark-to-market
    BOOK = auto()                 # Book/historical cost
    APPRAISAL = auto()            # Independent appraisal
    DISCOUNTED_CASH_FLOW = auto() # DCF valuation


__all__ = [
    # Credit ratings
    "Rating",
    "Seniority",
    # Basel
    "BaselApproach",
    "ExposureClass",
    # IFRS 9
    "IFRS9Stage",
    "SICRIndicator",
    "ECLScenarioType",
    # PD methodology
    "CyclePhase",
    "PDType",
    # Guarantees
    "GuaranteeType",
    "GuaranteeCoverage",
    "GuaranteeStatus",
    # Collateral
    "CollateralType",
    "SecuritiesCollateralType",
    "LienPosition",
    "CollateralStatus",
    "ValuationType",
]
