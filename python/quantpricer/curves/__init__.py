"""
Curves module - Yield curve construction and manipulation.

Provides discount curves, forward rate projection, and bootstrapping
for both single-curve (pre-2008) and multi-curve (post-2008) frameworks.
Also includes credit curves for CDS pricing.

Round 2 Volatility Surfaces:
- IR: Swaption/cap volatility cube with SABR
- FX: Delta-space volatility surface with RR/BF
- Equity: Strike-space surface with SVI
- Commodity: Contract-month structure with seasonality
- Inflation: Normal vol term structure

Commodity Forward Curves:
- Forward curve construction from futures quotes
- Seasonal adjustment and deseasonalization
- Curve dynamics models (Schwartz, Gibson-Schwartz)
"""

from quantpricer.curves.base import Curve, CurveProtocol, SpreadCurveProtocol
from quantpricer.curves.discount import DiscountCurve
from quantpricer.curves.credit import CreditCurve, CreditCurvePoint
from quantpricer.curves.interpolation import (
    InterpolatorProtocol,
    DifferentiableInterpolatorProtocol,
    Interpolator,
    LinearInterpolator,
    LogLinearInterpolator,
    CubicSplineInterpolator,
    FlatForwardInterpolator,
    LinearZeroInterpolator,
    MonotoneCubicInterpolator,
    BSplineInterpolator,
    TensionSplineInterpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
    DEFAULT_LONG_END_EXTRAPOLATION,
    create_interpolator,
)
# IMM dates and central bank meetings (yield curve advanced features)
from quantpricer.curves.imm_dates import (
    is_imm_date,
    third_wednesday,
    next_imm_date,
    prev_imm_date,
    imm_dates,
    imm_date_iterator,
    imm_code,
    imm_date_from_code,
    imm_month_offset,
    years_to_imm_dates,
    strip_schedule,
    IMM_MONTHS,
)
from quantpricer.curves.central_bank_dates import (
    CentralBank,
    MeetingDate,
    get_meeting_dates,
    get_meeting_dates_for_currency,
    next_meeting_date,
    is_meeting_date,
    meeting_date_jumps,
    get_next_n_meetings,
    CURRENCY_CENTRAL_BANK,
    FOMC_DATES,
    ECB_DATES,
    BOE_DATES,
)
# Note: Bootstrapping functions are in quantpricer.engine.calibration.curves
# Import them directly from there:
#   from quantpricer.engine.calibration.curves import (
#       CurveBootstrapper, SingleCurveBootstrapper, MultiCurveBootstrapper,
#       build_single_curve, build_multi_curve, ...
#   )
from quantpricer.curves.basis_spread import (
    BasisSpreadCurve,
    BasisSpreadPoint,
    BasisSpreadInterpolation,
    BasisSpreadScenario,
    HistoricalBasisAnalysis,
    calibrate_basis_spread_curve,
    implied_basis_spread_curve,
    generate_basis_scenarios,
    analyze_historical_basis,
)
from quantpricer.curves.fx_basis import (
    FXBasisCurve,
    FXBasisPoint,
    FXBasisInterpolation,
    FXBasisScenario,
    bootstrap_fx_basis_curve,
    implied_fx_basis,
    generate_fx_basis_scenarios,
    usd_eur_basis_curve,
    usd_jpy_basis_curve,
)
# IR volatility surface (Round 2)
from quantpricer.curves.ir_vol_surface import (
    IRVolType,
    SwaptionQuoteType,
    SwaptionVolPoint,
    CapVolPoint,
    SABRSlice,
    SwaptionVolCube,
    CapFloorVolSurface,
    build_swaption_cube,
    build_cap_surface,
    STANDARD_SWAPTION_EXPIRIES,
    STANDARD_SWAPTION_TENORS,
    STANDARD_CAP_EXPIRIES,
    STANDARD_STRIKE_SPREADS_BP,
)
# FX volatility surface (Round 2)
from quantpricer.curves.fx_vol_surface import (
    ATMConvention,
    DeltaConvention as FXDeltaConvention,
    PremiumCurrency,
    FXVolQuote,
    FXSmile,
    FXVolSurface,
    delta_to_strike_fx,
    strike_to_delta_fx,
    build_fx_vol_surface,
    STANDARD_FX_EXPIRIES,
    STANDARD_FX_DELTAS,
    sample_eurusd_surface,
)
# Equity volatility surface (Round 2)
from quantpricer.curves.equity_vol_surface import (
    MoneynessType,
    StickinessRule,
    EquityVolQuote,
    EquitySmile,
    EquityVolSurface,
    build_equity_vol_surface,
    flat_vol_surface,
    STANDARD_EQUITY_EXPIRIES,
    sample_spx_surface,
)
# Commodity volatility surface (Round 2)
from quantpricer.curves.commodity_vol_surface import (
    CommodityVolType,
    ContractMonth,
    CommodityVolQuote,
    CommoditySmile,
    CommodityVolSurface,
    spread_option_vol,
    calendar_spread_vol,
    NATURAL_GAS_SEASONALITY,
    HEATING_OIL_SEASONALITY,
    CORN_SEASONALITY,
    build_energy_vol_surface,
    sample_wti_surface,
)
# Inflation volatility surface (Round 2)
from quantpricer.curves.inflation_vol_surface import (
    InflationOptionType,
    InflationVolQuote,
    InflationSmile,
    InflationVolSurface,
    YoYVolSurface,
    ZCVolSurface,
    build_inflation_vol_surface,
    build_yoy_vol_surface,
    STANDARD_INFLATION_EXPIRIES,
    STANDARD_INFLATION_STRIKES,
    sample_cpi_vol_surface,
)
# Turn of Year Effect (from multiCurve paper)
from quantpricer.curves.turn_of_year import (
    TurnOfYearMethod,
    TurnOfYearJump,
    TurnOfYearConfig,
    TurnOfYearEstimator,
    TurnOfYearAdjuster,
    get_turn_of_year_date,
    get_upcoming_turn_of_years,
    is_affected_by_turn_of_year,
    create_default_adjustments,
    PAPER_TOY_JUMPS_DEC_2012,
)
# Forward Variance Curve (Phase 9)
from quantpricer.curves.forward_variance import (
    ForwardVarianceCurve,
    bootstrap_forward_variance,
    compute_vix_from_variance_curve,
)
# Correlation Surface (Credit)
from quantpricer.curves.correlation import (
    CorrelationSmileType,
    CorrelationSurfacePoint,
    CorrelationSurface,
)
# Convenience Yield Curve (Commodities P2)
from quantpricer.curves.convenience_yield import (
    ConvenienceYieldModel,
    InterpolationMethod as CYInterpolationMethod,
    ConvenienceYieldPoint,
    ForwardQuote,
    InventoryData,
    SeasonalPattern,
    ConvenienceYieldCurveResult,
    ConvenienceYieldCurve,
    MeanRevertingCYParams,
    MeanRevertingConvenienceYield,
    bootstrap_convenience_yield,
    calculate_basis,
    is_backwardated,
    is_contango,
    analyze_curve_shape,
    NATURAL_GAS_SEASONAL,
    HEATING_OIL_SEASONAL,
    AGRICULTURAL_SEASONAL,
)
# Commodity forward curve sub-package
from quantpricer.curves import commodity as commodity_curves

__all__ = [
    # Base and protocols
    "Curve",
    "CurveProtocol",
    "SpreadCurveProtocol",
    # Discount curve
    "DiscountCurve",
    # Credit curve
    "CreditCurve",
    "CreditCurvePoint",
    # Interpolation
    "InterpolatorProtocol",
    "DifferentiableInterpolatorProtocol",
    "Interpolator",
    "LinearInterpolator",
    "LogLinearInterpolator",
    "CubicSplineInterpolator",
    "FlatForwardInterpolator",
    "LinearZeroInterpolator",
    "MonotoneCubicInterpolator",
    "BSplineInterpolator",
    "TensionSplineInterpolator",
    "DEFAULT_SHORT_END_EXTRAPOLATION",
    "DEFAULT_LONG_END_EXTRAPOLATION",
    "create_interpolator",
    # IMM dates
    "is_imm_date",
    "third_wednesday",
    "next_imm_date",
    "prev_imm_date",
    "imm_dates",
    "imm_date_iterator",
    "imm_code",
    "imm_date_from_code",
    "imm_month_offset",
    "years_to_imm_dates",
    "strip_schedule",
    "IMM_MONTHS",
    # Central bank meetings
    "CentralBank",
    "MeetingDate",
    "get_meeting_dates",
    "get_meeting_dates_for_currency",
    "next_meeting_date",
    "is_meeting_date",
    "meeting_date_jumps",
    "get_next_n_meetings",
    "CURRENCY_CENTRAL_BANK",
    "FOMC_DATES",
    "ECB_DATES",
    "BOE_DATES",
    # Bootstrapping
    "CurveBootstrapper",
    "SingleCurveBootstrapper",
    "MultiCurveBootstrapper",
    "TenorBasisQuote",
    "bootstrap_tenor_basis_curve",
    "build_multi_tenor_curves",
    "build_single_curve",
    "build_multi_curve",
    # XCCY Bootstrapping
    "XCCYBasisQuote",
    "bootstrap_xccy_basis_curve",
    "build_xccy_curves",
    "implied_fx_basis_from_curves",
    # Basis spread curve
    "BasisSpreadCurve",
    "BasisSpreadPoint",
    "BasisSpreadInterpolation",
    "BasisSpreadScenario",
    "HistoricalBasisAnalysis",
    "calibrate_basis_spread_curve",
    "implied_basis_spread_curve",
    "generate_basis_scenarios",
    "analyze_historical_basis",
    # FX basis curve
    "FXBasisCurve",
    "FXBasisPoint",
    "FXBasisInterpolation",
    "FXBasisScenario",
    "bootstrap_fx_basis_curve",
    "implied_fx_basis",
    "generate_fx_basis_scenarios",
    "usd_eur_basis_curve",
    "usd_jpy_basis_curve",
    # IR volatility surface (Round 2)
    "IRVolType",
    "SwaptionQuoteType",
    "SwaptionVolPoint",
    "CapVolPoint",
    "SABRSlice",
    "SwaptionVolCube",
    "CapFloorVolSurface",
    "build_swaption_cube",
    "build_cap_surface",
    "STANDARD_SWAPTION_EXPIRIES",
    "STANDARD_SWAPTION_TENORS",
    "STANDARD_CAP_EXPIRIES",
    "STANDARD_STRIKE_SPREADS_BP",
    # FX volatility surface (Round 2)
    "ATMConvention",
    "FXDeltaConvention",
    "PremiumCurrency",
    "FXVolQuote",
    "FXSmile",
    "FXVolSurface",
    "delta_to_strike_fx",
    "strike_to_delta_fx",
    "build_fx_vol_surface",
    "STANDARD_FX_EXPIRIES",
    "STANDARD_FX_DELTAS",
    "sample_eurusd_surface",
    # Equity volatility surface (Round 2)
    "MoneynessType",
    "StickinessRule",
    "EquityVolQuote",
    "EquitySmile",
    "EquityVolSurface",
    "build_equity_vol_surface",
    "flat_vol_surface",
    "STANDARD_EQUITY_EXPIRIES",
    "sample_spx_surface",
    # Commodity volatility surface (Round 2)
    "CommodityVolType",
    "ContractMonth",
    "CommodityVolQuote",
    "CommoditySmile",
    "CommodityVolSurface",
    "spread_option_vol",
    "calendar_spread_vol",
    "NATURAL_GAS_SEASONALITY",
    "HEATING_OIL_SEASONALITY",
    "CORN_SEASONALITY",
    "build_energy_vol_surface",
    "sample_wti_surface",
    # Inflation volatility surface (Round 2)
    "InflationOptionType",
    "InflationVolQuote",
    "InflationSmile",
    "InflationVolSurface",
    "YoYVolSurface",
    "ZCVolSurface",
    "build_inflation_vol_surface",
    "build_yoy_vol_surface",
    "STANDARD_INFLATION_EXPIRIES",
    "STANDARD_INFLATION_STRIKES",
    "sample_cpi_vol_surface",
    # Turn of Year Effect
    "TurnOfYearMethod",
    "TurnOfYearJump",
    "TurnOfYearConfig",
    "TurnOfYearEstimator",
    "TurnOfYearAdjuster",
    "get_turn_of_year_date",
    "get_upcoming_turn_of_years",
    "is_affected_by_turn_of_year",
    "create_default_adjustments",
    "PAPER_TOY_JUMPS_DEC_2012",
    # Forward Variance Curve (Phase 9)
    "ForwardVarianceCurve",
    "bootstrap_forward_variance",
    "compute_vix_from_variance_curve",
    # Convenience Yield Curve (Commodities P2)
    "ConvenienceYieldModel",
    "CYInterpolationMethod",
    "ConvenienceYieldPoint",
    "ForwardQuote",
    "InventoryData",
    "SeasonalPattern",
    "ConvenienceYieldCurveResult",
    "ConvenienceYieldCurve",
    "MeanRevertingCYParams",
    "MeanRevertingConvenienceYield",
    "bootstrap_convenience_yield",
    "calculate_basis",
    "is_backwardated",
    "is_contango",
    "analyze_curve_shape",
    "NATURAL_GAS_SEASONAL",
    "HEATING_OIL_SEASONAL",
    "AGRICULTURAL_SEASONAL",
    # Correlation Surface (Credit)
    "CorrelationSmileType",
    "CorrelationSurfacePoint",
    "CorrelationSurface",
    # Commodity forward curve sub-package
    "commodity_curves",
]
