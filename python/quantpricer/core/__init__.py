"""
Core module - Foundation layer for QuantPricer.

Contains conventions, calendars, schedules, protocols, and fundamental enumerations.

Key Components:

- Enums: DayCountConvention, Currency, Frequency, etc.
- Protocols: Instrument, Underlying, PricingContext, PricingMethodology, etc.
- Conventions: DayCount calculations
- Calendar: Business day calendars
- Schedule: Payment schedule generation
- Cashflow: Unified cashflow framework (CashflowType, UnifiedCashflow, CashflowSchedule)
- Exceptions: Custom exception hierarchy
- Logging: Logging utilities
- Validation: Input validation utilities
"""

from quantpricer.core.enums import (
    DayCountConvention,
    BusinessDayConvention,
    Compounding,
    Frequency,
    Currency,
    CurveType,
    InterpolationMethod,
    ExtrapolationMethod,
    IFRS9Stage,
    SICRIndicator,
    ECLScenarioType,
    # Phase 7 enums
    RateModelType,
    CyclePhase,
    PDType,
    # Phase 8 enums - Credit Enhancements
    GuaranteeType,
    GuaranteeCoverage,
    GuaranteeStatus,
    CollateralType,
    SecuritiesCollateralType,
    LienPosition,
    CollateralStatus,
    ValuationType,
    SettlementType,
    CDSTenor,
    ProtectionLeg,
    TradeState,
)
from quantpricer.core.conventions import DayCount, year_fraction, resolve_convention
from quantpricer.core.calendar import Calendar, TargetCalendar, NullCalendar
from quantpricer.core.schedule import Schedule, ScheduleGenerator
from quantpricer.core.protocols import (
    # Instrument protocols
    Instrument,
    HasCashflows,
    HasMaturity,
    HasStartDate,
    Collateralizable,
    # Underlying/Derivative protocols
    Underlying,
    DefaultableUnderlying,
    CompositeInstrument,
    # Pricing protocols
    Priceable,
    HasNPV,
    HasGreeks,
    HasDuration,
    # Curve protocols
    DiscountCurveProtocol,
    CreditCurveProtocol,
    VolatilitySurfaceProtocol,
    # Context and methodology protocols
    PricingContext,
    PricingMethodology,
    PricingMethodType,
    MonteCarloMethodology,
    TreeMethodology,
    PDEMethodology,
    # Model protocols
    StochasticModel,
    Calibratable,
    # Numerical methods mixin
    NumericsAware,
)

# Exceptions
from quantpricer.core.exceptions import (
    QuantPricerError,
    ValidationError,
    DataError,
    CurveError,
    MarketDataError,
    NumericalError,
    CalibrationError,
    ConfigurationError,
    CurrencyMismatchError,
    InstrumentError,
    PricingError,
)

# Logging
from quantpricer.core.logging import (
    get_logger,
    configure_logging,
    set_debug_mode,
    LogContext,
)

# Validation
from quantpricer.core.validation import (
    Validator,
    validate_discount_factors,
    validate_rate,
    safe_log,
    safe_divide,
    safe_sqrt,
    safe_exp,
    safe_power,
    CorrelationCheckResult,
    validate_correlation_matrix,
)

# Core Types (fundamental dataclasses used across modules)
from quantpricer.core.types import (
    VarianceReductionMethod,
    SimulationConfig,
    SimulationPaths,
)

# Greeks (data structures only - for calculations use quantpricer.engine.risk.greeks)
from quantpricer.core.greeks import (
    Greeks,
    FXGreeks,
    RatesGreeks,
    BucketedGreeks,
    GreeksCalculator,  # Protocol for type checking
    aggregate_greeks,
    delta_hedge_ratio,
    gamma_hedged_position,
)

# Pricing Conventions (convention-driven model selection)
# Note: PricingConventions dataclass lives here in core
# The get_*_conventions() factory functions are in quantpricer.engine.pricing.conventions
from quantpricer.core.pricing_conventions import PricingConventions

# Representation utilities
from quantpricer.core.repr import (
    ReprMixin,
    format_number,
    format_rate,
    format_currency,
    format_date,
    format_tenor,
    parse_tenor,
)

# Volatility base types
from quantpricer.core.volatility import (
    VolType,
    VolQuoteType,
    VolPoint,
    VolSurface,
)

# Unified Cashflow Framework
from quantpricer.core.cashflow import (
    CashflowType,
    UnifiedCashflow,
    CashflowSchedule,
    from_legacy_cashflow,
    from_loan_cashflow,
    from_cds_cashflow,
)

# Serialization Framework
from quantpricer.core.serialization import (
    Serializable,
    serialize,
    deserialize,
    to_json,
    from_json,
    register_serializer,
    unregister_serializer,
)

# Infrastructure (consolidated from separate modules)
from quantpricer.core import config
from quantpricer.core import cache
from quantpricer.core import async_
from quantpricer.core import plugins

# Note: stochastic module moved to quantpricer.models.stochastic

# Cost of Carry Protocol (for asset-class agnostic option pricing)
from quantpricer.core.cost_of_carry import (
    CostOfCarry,
    EquityCostOfCarry,
    FXCostOfCarry,
    CommodityCostOfCarry,
    FuturesCostOfCarry,
    RatesCostOfCarry,
    equity_cost_of_carry,
    fx_cost_of_carry,
    commodity_cost_of_carry,
    futures_cost_of_carry,
    rates_cost_of_carry,
)

__all__ = [
    # Enums
    "DayCountConvention",
    "BusinessDayConvention",
    "Compounding",
    "Frequency",
    "Currency",
    "CurveType",
    "InterpolationMethod",
    "ExtrapolationMethod",
    "IFRS9Stage",
    "SICRIndicator",
    "ECLScenarioType",
    # Phase 7 enums
    "RateModelType",
    "CyclePhase",
    "PDType",
    # Phase 8 enums - Credit Enhancements
    "GuaranteeType",
    "GuaranteeCoverage",
    "GuaranteeStatus",
    "CollateralType",
    "SecuritiesCollateralType",
    "LienPosition",
    "CollateralStatus",
    "ValuationType",
    "SettlementType",
    "CDSTenor",
    "ProtectionLeg",
    "TradeState",
    # Conventions
    "DayCount",
    "year_fraction",
    "resolve_convention",
    # Calendar
    "Calendar",
    "TargetCalendar",
    "NullCalendar",
    # Schedule
    "Schedule",
    "ScheduleGenerator",
    # Protocols - Instruments
    "Instrument",
    "HasCashflows",
    "HasMaturity",
    "HasStartDate",
    "Collateralizable",
    # Protocols - Underlying/Derivative
    "Underlying",
    "DefaultableUnderlying",
    "CompositeInstrument",
    # Protocols - Pricing
    "Priceable",
    "HasNPV",
    "HasGreeks",
    "HasDuration",
    # Protocols - Curves
    "DiscountCurveProtocol",
    "CreditCurveProtocol",
    "VolatilitySurfaceProtocol",
    # Protocols - Context and Methodology
    "PricingContext",
    "PricingMethodology",
    "PricingMethodType",
    "MonteCarloMethodology",
    "TreeMethodology",
    "PDEMethodology",
    # Protocols - Models
    "StochasticModel",
    "Calibratable",
    # Numerical methods mixin
    "NumericsAware",
    # Exceptions
    "QuantPricerError",
    "ValidationError",
    "DataError",
    "CurveError",
    "MarketDataError",
    "NumericalError",
    "CalibrationError",
    "ConfigurationError",
    "CurrencyMismatchError",
    "InstrumentError",
    "PricingError",
    # Logging
    "get_logger",
    "configure_logging",
    "set_debug_mode",
    "LogContext",
    # Validation
    "Validator",
    "validate_discount_factors",
    "validate_rate",
    "safe_log",
    "safe_divide",
    "safe_sqrt",
    "safe_exp",
    "safe_power",
    "CorrelationCheckResult",
    "validate_correlation_matrix",
    # Core Types
    "VarianceReductionMethod",
    "SimulationConfig",
    "SimulationPaths",
    # Greeks (data structures - for calculations use quantpricer.engine.risk.greeks)
    "Greeks",
    "FXGreeks",
    "RatesGreeks",
    "BucketedGreeks",
    "GreeksCalculator",  # Protocol for type checking
    "aggregate_greeks",
    "delta_hedge_ratio",
    "gamma_hedged_position",
    # Pricing Conventions
    "PricingConventions",
    # Representation utilities
    "ReprMixin",
    "format_number",
    "format_rate",
    "format_currency",
    "format_date",
    "format_tenor",
    # Unified Cashflow Framework
    "CashflowType",
    "UnifiedCashflow",
    "CashflowSchedule",
    "from_legacy_cashflow",
    "from_loan_cashflow",
    "from_cds_cashflow",
    # Infrastructure submodules
    "config",
    "cache",
    "async_",
    "plugins",
    # Note: stochastic moved to models.stochastic
    # Cost of Carry Protocol
    "CostOfCarry",
    "EquityCostOfCarry",
    "FXCostOfCarry",
    "CommodityCostOfCarry",
    "FuturesCostOfCarry",
    "RatesCostOfCarry",
    "equity_cost_of_carry",
    "fx_cost_of_carry",
    "commodity_cost_of_carry",
    "futures_cost_of_carry",
    "rates_cost_of_carry",
]
