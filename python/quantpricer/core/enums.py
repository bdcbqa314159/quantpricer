"""
Core enumerations for QuantPricer.

This module re-exports all enums from domain-specific modules for backwards
compatibility. Users can import from here or directly from the specific modules.

Domain Modules:
- rate_enums: Day count, compounding, frequency, rate types
- market_enums: Currency, curves, interpolation, volatility
- instrument_enums: Instrument types, loan types, CDS, settlement, trade state
- credit_enums: Ratings, seniority, Basel, IFRS9, collateral, guarantees

Examples:
    # Import from this module (backwards compatible)
    from quantpricer.core.enums import Currency, Rating, DayCountConvention

    # Or import from domain-specific modules
    from quantpricer.core.rate_enums import DayCountConvention
    from quantpricer.core.market_enums import Currency
    from quantpricer.core.credit_enums import Rating
"""

# Rate and time conventions
from quantpricer.core.rate_enums import (
    DayCountConvention,
    BusinessDayConvention,
    Compounding,
    Frequency,
    RateType,
    RateModelType,
)

# Market and curve types
from quantpricer.core.market_enums import (
    Currency,
    CurveType,
    InterpolationMethod,
    ExtrapolationMethod,
    VolType,
)

# Instrument types
from quantpricer.core.instrument_enums import (
    InstrumentType,
    LoanType,
    AmortizationType,
    CDSContractType,
    CDSTenor,
    ProtectionLeg,
    SettlementType,
    TradeState,
)

# Credit and risk enums
from quantpricer.core.credit_enums import (
    Rating,
    Seniority,
    BaselApproach,
    ExposureClass,
    IFRS9Stage,
    SICRIndicator,
    ECLScenarioType,
    CyclePhase,
    PDType,
    GuaranteeType,
    GuaranteeCoverage,
    GuaranteeStatus,
    CollateralType,
    SecuritiesCollateralType,
    LienPosition,
    CollateralStatus,
    ValuationType,
)


__all__ = [
    # Rate enums
    "DayCountConvention",
    "BusinessDayConvention",
    "Compounding",
    "Frequency",
    "RateType",
    "RateModelType",
    # Market enums
    "Currency",
    "CurveType",
    "InterpolationMethod",
    "ExtrapolationMethod",
    "VolType",
    # Instrument enums
    "InstrumentType",
    "LoanType",
    "AmortizationType",
    "CDSContractType",
    "CDSTenor",
    "ProtectionLeg",
    "SettlementType",
    "TradeState",
    # Credit enums
    "Rating",
    "Seniority",
    "BaselApproach",
    "ExposureClass",
    "IFRS9Stage",
    "SICRIndicator",
    "ECLScenarioType",
    "CyclePhase",
    "PDType",
    "GuaranteeType",
    "GuaranteeCoverage",
    "GuaranteeStatus",
    "CollateralType",
    "SecuritiesCollateralType",
    "LienPosition",
    "CollateralStatus",
    "ValuationType",
]
