"""
Instrument-related enumerations.

This module contains enums related to:
- Instrument types
- Loan types and amortization
- CDS contract types
- Settlement types
- Trade lifecycle states
"""

from enum import Enum, auto


class InstrumentType(Enum):
    """
    Types of instruments used in curve building.
    """
    DEPOSIT = auto()              # Money market deposit
    FRA = auto()                  # Forward Rate Agreement
    FUTURE = auto()               # Interest rate future
    SWAP = auto()                 # Interest rate swap
    OIS = auto()                  # Overnight Index Swap
    BASIS_SWAP = auto()           # Basis swap
    BOND = auto()                 # Fixed rate bond
    LOAN = auto()                 # Loan


class LoanType(Enum):
    """Types of loan products."""
    TERM_LOAN = auto()            # Standard term loan
    REVOLVER = auto()             # Revolving credit facility
    MORTGAGE = auto()             # Mortgage loan
    BRIDGE = auto()               # Bridge loan
    CONSTRUCTION = auto()         # Construction loan
    DELAYED_DRAW = auto()         # Delayed draw term loan (DDTL)


class AmortizationType(Enum):
    """
    Loan amortization schedules.

    Determines how principal is repaid over the life of the loan.
    """
    BULLET = auto()               # Single principal payment at maturity
    LEVEL_PAYMENT = auto()        # Equal total payments (mortgage-style)
    LINEAR = auto()               # Equal principal payments
    INTEREST_ONLY = auto()        # Interest only, then principal
    BALLOON = auto()              # Partial amortization with balloon at end
    CUSTOM = auto()               # User-defined schedule


class CDSContractType(Enum):
    """Types of CDS contracts (single-name vs index vs tranched)."""
    SINGLE_NAME = auto()          # Single reference entity
    INDEX = auto()                # CDS index (e.g., CDX, iTraxx)
    TRANCHED = auto()             # Tranched index (bespoke)


class CDSTenor(Enum):
    """Standard CDS tenors."""
    CDS_1Y = 1
    CDS_2Y = 2
    CDS_3Y = 3
    CDS_5Y = 5
    CDS_7Y = 7
    CDS_10Y = 10

    @property
    def years(self) -> int:
        """Return tenor in years."""
        return self.value


class ProtectionLeg(Enum):
    """CDS protection leg types."""
    PREMIUM = auto()              # Premium leg (fee payments)
    DEFAULT = auto()              # Default/contingent leg


class SettlementType(Enum):
    """
    Unified settlement type for all instruments.

    Settlement type affects pricing through:
    - PHYSICAL: Delivery of underlying asset (delivery costs, optionality)
    - CASH: Cash settlement = mark-to-market or formula-based
    - AUCTION: ISDA auction settlement (CDS-specific, but cash-like)

    Examples:
        >>> from quantpricer.core.enums import SettlementType
        >>> settlement = SettlementType.PHYSICAL
        >>> settlement.is_physical
        True
        >>> SettlementType.AUCTION.is_cash_equivalent
        True
    """
    # Core settlement types (universal)
    PHYSICAL = "physical"         # Physical delivery of underlying
    CASH = "cash"                 # Cash settlement (mark-to-market)

    # Credit-specific
    AUCTION = "auction"           # ISDA auction settlement (CDS)

    # Interest rate-specific (caps/floors)
    IN_ARREARS = "in_arrears"     # Payment at end of period (standard)
    IN_ADVANCE = "in_advance"     # Payment at start of period (rare)

    # Risk participation-specific
    PAY_AS_YOU_GO = "pay_as_you_go"  # Pro-rata as losses realized

    @property
    def is_physical(self) -> bool:
        """True if physical delivery of underlying."""
        return self == SettlementType.PHYSICAL

    @property
    def is_cash_equivalent(self) -> bool:
        """True if effectively cash-settled (CASH or AUCTION)."""
        return self in (SettlementType.CASH, SettlementType.AUCTION)

    @classmethod
    def default_for_cds(cls) -> "SettlementType":
        """Default settlement for CDS (AUCTION per ISDA standard)."""
        return cls.AUCTION

    @classmethod
    def default_for_option(cls, is_index: bool = False) -> "SettlementType":
        """Default settlement for options (index=CASH, single-name=PHYSICAL)."""
        return cls.CASH if is_index else cls.PHYSICAL


class TradeState(Enum):
    """
    Trade lifecycle state based on observation date.

    The state determines how exposure/XVA is calculated:
    - FORWARD: Trade not yet executed, no exposure
    - PENDING: Traded but not started, may have forward exposure
    - LIVE: Active trade with full exposure
    - EXPIRED: Trade has settled, no exposure
    """
    FORWARD = "forward"      # obs_date < trade_date
    PENDING = "pending"      # trade_date <= obs_date < start_date
    LIVE = "live"            # start_date <= obs_date < end_date
    EXPIRED = "expired"      # obs_date >= end_date

    @classmethod
    def from_dates(
        cls,
        obs_date,  # date type, but avoiding import here
        trade_date,
        start_date,
        end_date,
    ) -> "TradeState":
        """
        Determine trade state from observation date and trade dates.

        Args:
            obs_date: Current observation/valuation date
            trade_date: Date trade was executed
            start_date: Date trade becomes effective (e.g., cash exchanged)
            end_date: Date trade matures/expires

        Returns:
            TradeState enum value
        """
        if obs_date < trade_date:
            return cls.FORWARD
        elif obs_date < start_date:
            return cls.PENDING
        elif obs_date < end_date:
            return cls.LIVE
        else:
            return cls.EXPIRED


__all__ = [
    "InstrumentType",
    "LoanType",
    "AmortizationType",
    "CDSContractType",
    "CDSTenor",
    "ProtectionLeg",
    "SettlementType",
    "TradeState",
]
