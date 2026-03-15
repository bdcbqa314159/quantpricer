"""
Commodity Forward Curve Module.

Provides comprehensive commodity forward curve functionality:
- Forward curve construction from futures prices
- Multiple interpolation/extrapolation methods
- Seasonal adjustment and deseasonalization
- Curve dynamics models (Schwartz, Gibson-Schwartz)

Example:
    >>> from quantpricer.curves.commodity import (
    ...     CommodityForwardCurve,
    ...     ForwardQuote,
    ...     build_forward_curve,
    ...     SeasonalAdjuster,
    ...     SchwartzOneFactorModel,
    ... )
    >>>
    >>> # Build curve from futures quotes
    >>> quotes = [
    ...     ForwardQuote(expiry=date(2025, 2, 1), price=72.50),
    ...     ForwardQuote(expiry=date(2025, 3, 1), price=73.00),
    ... ]
    >>> curve = build_forward_curve("WTI", date(2025, 1, 15), quotes)
    >>>
    >>> # Apply seasonal adjustment
    >>> adjuster = SeasonalAdjuster(NATURAL_GAS_SEASONAL_FACTORS)
    >>> deseasonalized = adjuster.deseasonalize(ng_curve)
    >>>
    >>> # Model-based curve
    >>> model = SchwartzOneFactorModel(kappa=1.5, sigma=0.35)
    >>> model_curve = model.to_forward_curve("WTI", today, spot=72)

References:
    - Geman "Commodities and Commodity Derivatives"
    - Clewlow & Strickland "Energy Derivatives"
    - Schwartz (1997) "The Stochastic Behavior of Commodity Prices"
"""

# Forward curve construction
from quantpricer.curves.commodity.forward_curve import (
    # Enums
    InterpolationMethod,
    ExtrapolationMethod,
    # Protocols
    ForwardCurveProtocol,
    # Data structures
    ForwardQuote,
    CurvePoint,
    CurveShape,
    # Main curve class
    CommodityForwardCurve,
    # Builder
    ForwardCurveBuilder,
    # Convenience functions
    build_forward_curve,
    create_flat_curve,
    create_contango_curve,
    create_backwardation_curve,
)

# Seasonal adjustment
from quantpricer.curves.commodity.seasonal_adjustment import (
    # Enums
    SeasonalityType,
    SeasonalEstimationMethod,
    # Data structures
    SeasonalFactors,
    SeasonalDecomposition,
    # Adjusters
    SeasonalAdjuster,
    SeasonalFactorEstimator,
    # Pre-defined factors
    NATURAL_GAS_SEASONAL_FACTORS,
    HEATING_OIL_SEASONAL_FACTORS,
    GASOLINE_SEASONAL_FACTORS,
    CORN_SEASONAL_FACTORS,
    WHEAT_SEASONAL_FACTORS,
    SOYBEAN_SEASONAL_FACTORS,
    POWER_SEASONAL_FACTORS,
    # Convenience functions
    get_seasonal_factors,
)

# Curve models
from quantpricer.curves.commodity.curve_models import (
    # Enums
    CurveModelType,
    # Base class
    CommodityCurveModel,
    # Model implementations
    SchwartzOneFactorModel,
    SchwartzTwoFactorModel,
    GibsonSchwartzModel,
    BlackModel,
    # Calibration
    ModelCalibrationResult,
    ModelCalibrator,
    # Convenience functions
    create_schwartz_model,
    # Default parameters
    DEFAULT_CRUDE_OIL_PARAMS,
    DEFAULT_NATURAL_GAS_PARAMS,
    DEFAULT_GOLD_PARAMS,
)

# Basis Curves
from quantpricer.curves.commodity.basis_curve import (
    # Enums
    BasisType,
    BasisQuoteType,
    # Data structures
    BasisQuote,
    BasisCurvePoint,
    BasisCurve,
    SeasonalBasisAdjustment,
    # Builder
    BasisCurveBuilder,
    BasisForwardModel,
    # Functions
    build_location_basis,
    calculate_basis_from_forwards,
)

# Interpolation
from quantpricer.curves.commodity.interpolation import (
    # Enums (use alias to avoid conflict with forward_curve)
    InterpolationMethod as CurveInterpolationMethod,
    ExtrapolationMethod as CurveExtrapolationMethod,
    # Data structures
    InterpolationConfig,
    InterpolatedCurve,
    # Interpolators
    CommodityCurveInterpolator,
    ArbitrageFreeInterpolator,
    # Functions
    interpolate_forward_curve,
)

# Curve Scenarios
from quantpricer.curves.commodity.curve_scenarios import (
    # Enums
    ScenarioType,
    ShockDirection,
    # Data structures
    CurveShock,
    CurveScenario,
    ScenarioSet,
    # Generator
    CurveScenarioGenerator,
    # Functions
    generate_curve_scenarios,
)

__all__ = [
    # === Forward Curve Construction ===
    "InterpolationMethod",
    "ExtrapolationMethod",
    "ForwardCurveProtocol",
    "ForwardQuote",
    "CurvePoint",
    "CurveShape",
    "CommodityForwardCurve",
    "ForwardCurveBuilder",
    "build_forward_curve",
    "create_flat_curve",
    "create_contango_curve",
    "create_backwardation_curve",
    # === Seasonal Adjustment ===
    "SeasonalityType",
    "SeasonalEstimationMethod",
    "SeasonalFactors",
    "SeasonalDecomposition",
    "SeasonalAdjuster",
    "SeasonalFactorEstimator",
    "NATURAL_GAS_SEASONAL_FACTORS",
    "HEATING_OIL_SEASONAL_FACTORS",
    "GASOLINE_SEASONAL_FACTORS",
    "CORN_SEASONAL_FACTORS",
    "WHEAT_SEASONAL_FACTORS",
    "SOYBEAN_SEASONAL_FACTORS",
    "POWER_SEASONAL_FACTORS",
    "get_seasonal_factors",
    # === Curve Models ===
    "CurveModelType",
    "CommodityCurveModel",
    "SchwartzOneFactorModel",
    "SchwartzTwoFactorModel",
    "GibsonSchwartzModel",
    "BlackModel",
    "ModelCalibrationResult",
    "ModelCalibrator",
    "create_schwartz_model",
    "DEFAULT_CRUDE_OIL_PARAMS",
    "DEFAULT_NATURAL_GAS_PARAMS",
    "DEFAULT_GOLD_PARAMS",
    # === Basis Curves ===
    "BasisType",
    "BasisQuoteType",
    "BasisQuote",
    "BasisCurvePoint",
    "BasisCurve",
    "SeasonalBasisAdjustment",
    "BasisCurveBuilder",
    "BasisForwardModel",
    "build_location_basis",
    "calculate_basis_from_forwards",
    # === Interpolation ===
    "CurveInterpolationMethod",
    "CurveExtrapolationMethod",
    "InterpolationConfig",
    "InterpolatedCurve",
    "CommodityCurveInterpolator",
    "ArbitrageFreeInterpolator",
    "interpolate_forward_curve",
    # === Curve Scenarios ===
    "ScenarioType",
    "ShockDirection",
    "CurveShock",
    "CurveScenario",
    "ScenarioSet",
    "CurveScenarioGenerator",
    "generate_curve_scenarios",
]
