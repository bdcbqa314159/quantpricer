"""
Commodity Seasonal Adjustment Module.

Handles seasonality in commodity forward curves:
- Seasonal factor estimation
- Deseasonalization of forward prices
- Reseasonalization for forecasting
- Commodity-specific seasonal patterns

Key features:
- Monthly seasonal factors
- Additive and multiplicative seasonality
- Historical pattern extraction
- Seasonal spread analysis

Example:
    >>> from quantpricer.curves.commodity import (
    ...     SeasonalAdjuster,
    ...     NATURAL_GAS_SEASONAL_FACTORS,
    ... )
    >>>
    >>> adjuster = SeasonalAdjuster(
    ...     seasonal_factors=NATURAL_GAS_SEASONAL_FACTORS
    ... )
    >>> deseasonalized = adjuster.deseasonalize(forward_curve)
    >>> reseasonalized = adjuster.reseasonalize(flat_curve)

References:
    - Pilipovic "Energy Risk" - Seasonality Chapter
    - Clewlow & Strickland "Energy Derivatives"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver

from quantpricer.core.repr import ReprMixin
from quantpricer.curves.commodity.forward_curve import (
    CommodityForwardCurve,
    CurvePoint,
    ForwardQuote,
)


class SeasonalityType(Enum):
    """Types of seasonality adjustments."""
    MULTIPLICATIVE = "multiplicative"   # Price × factor
    ADDITIVE = "additive"               # Price + factor


class SeasonalEstimationMethod(Enum):
    """Methods for estimating seasonal factors."""
    RATIO_TO_MOVING_AVG = "ratio_to_ma"     # X-11 style
    HISTORICAL_AVERAGE = "historical_avg"   # Simple average by month
    REGRESSION = "regression"               # Dummy variable regression
    STL = "stl"                             # STL decomposition


@dataclass(frozen=True, repr=False)
class SeasonalFactors(ReprMixin):
    """
    Monthly seasonal factors for a commodity.
    """
    _repr_fields_compact = ('commodity', 'seasonality_type', 'peak_month')

    commodity: str
    seasonality_type: SeasonalityType = SeasonalityType.MULTIPLICATIVE

    # Monthly factors (1-12)
    jan: float = 1.0
    feb: float = 1.0
    mar: float = 1.0
    apr: float = 1.0
    may: float = 1.0
    jun: float = 1.0
    jul: float = 1.0
    aug: float = 1.0
    sep: float = 1.0
    oct: float = 1.0
    nov: float = 1.0
    dec: float = 1.0

    def get_factor(self, month: int) -> float:
        """Get seasonal factor for a month (1-12)."""
        factors = [
            self.jan, self.feb, self.mar, self.apr,
            self.may, self.jun, self.jul, self.aug,
            self.sep, self.oct, self.nov, self.dec
        ]
        if 1 <= month <= 12:
            return factors[month - 1]
        raise ValueError(f"Invalid month: {month}")

    def get_factor_for_date(self, d: date) -> float:
        """Get seasonal factor for a specific date."""
        return self.get_factor(d.month)

    @property
    def peak_month(self) -> int:
        """Month with highest factor."""
        factors = [
            self.jan, self.feb, self.mar, self.apr,
            self.may, self.jun, self.jul, self.aug,
            self.sep, self.oct, self.nov, self.dec
        ]
        return factors.index(max(factors)) + 1

    @property
    def trough_month(self) -> int:
        """Month with lowest factor."""
        factors = [
            self.jan, self.feb, self.mar, self.apr,
            self.may, self.jun, self.jul, self.aug,
            self.sep, self.oct, self.nov, self.dec
        ]
        return factors.index(min(factors)) + 1

    @property
    def peak_to_trough(self) -> float:
        """Ratio of peak to trough factor."""
        factors = [
            self.jan, self.feb, self.mar, self.apr,
            self.may, self.jun, self.jul, self.aug,
            self.sep, self.oct, self.nov, self.dec
        ]
        return max(factors) / min(factors) if min(factors) > 0 else 0

    def to_dict(self) -> Dict[int, float]:
        """Convert to dict of month -> factor."""
        return {
            1: self.jan, 2: self.feb, 3: self.mar, 4: self.apr,
            5: self.may, 6: self.jun, 7: self.jul, 8: self.aug,
            9: self.sep, 10: self.oct, 11: self.nov, 12: self.dec,
        }

    @classmethod
    def from_dict(
        cls,
        factors: Dict[int, float],
        commodity: str,
        seasonality_type: SeasonalityType = SeasonalityType.MULTIPLICATIVE,
    ) -> "SeasonalFactors":
        """Create from dict of month -> factor."""
        return cls(
            commodity=commodity,
            seasonality_type=seasonality_type,
            jan=factors.get(1, 1.0),
            feb=factors.get(2, 1.0),
            mar=factors.get(3, 1.0),
            apr=factors.get(4, 1.0),
            may=factors.get(5, 1.0),
            jun=factors.get(6, 1.0),
            jul=factors.get(7, 1.0),
            aug=factors.get(8, 1.0),
            sep=factors.get(9, 1.0),
            oct=factors.get(10, 1.0),
            nov=factors.get(11, 1.0),
            dec=factors.get(12, 1.0),
        )


@dataclass(repr=False)
class SeasonalDecomposition(ReprMixin):
    """
    Result of seasonal decomposition.
    """
    _repr_fields_compact = ('commodity', 'trend_level', 'seasonal_amplitude')

    commodity: str
    reference_date: date

    # Decomposed components
    trend: List[float] = field(default_factory=list)
    seasonal: List[float] = field(default_factory=list)
    residual: List[float] = field(default_factory=list)

    # Dates corresponding to components
    dates: List[date] = field(default_factory=list)

    # Estimated seasonal factors
    estimated_factors: Optional[SeasonalFactors] = None

    @property
    def trend_level(self) -> float:
        """Average trend level."""
        return np.mean(self.trend) if self.trend else 0.0

    @property
    def seasonal_amplitude(self) -> float:
        """Amplitude of seasonal component."""
        if not self.seasonal:
            return 0.0
        return max(self.seasonal) - min(self.seasonal)


class SeasonalAdjuster:
    """
    Adjuster for commodity seasonal patterns.

    Provides methods to:
    - Deseasonalize forward curves
    - Reseasonalize flat curves
    - Estimate seasonal factors from historical data

    Example:
        >>> adjuster = SeasonalAdjuster(NATURAL_GAS_SEASONAL_FACTORS)
        >>>
        >>> # Deseasonalize a curve
        >>> deseas_curve = adjuster.deseasonalize(forward_curve)
        >>>
        >>> # Reseasonalize a flat curve
        >>> seas_curve = adjuster.reseasonalize(flat_curve)
    """

    def __init__(
        self,
        seasonal_factors: Optional[SeasonalFactors] = None,
    ):
        """
        Initialize adjuster.

        Args:
            seasonal_factors: Pre-defined seasonal factors
        """
        self.seasonal_factors = seasonal_factors

    def deseasonalize(
        self,
        curve: CommodityForwardCurve,
        factors: Optional[SeasonalFactors] = None,
    ) -> CommodityForwardCurve:
        """
        Remove seasonal component from forward curve.

        Args:
            curve: Forward curve to deseasonalize
            factors: Seasonal factors (uses instance default if None)

        Returns:
            Deseasonalized forward curve
        """
        factors = factors or self.seasonal_factors
        if factors is None:
            raise ValueError("No seasonal factors provided")

        deseasonalized_points = []
        for point in curve.points:
            factor = factors.get_factor_for_date(point.expiry)

            if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
                new_price = point.price / factor if factor != 0 else point.price
            else:
                new_price = point.price - factor

            deseasonalized_points.append(CurvePoint(
                time=point.time,
                price=new_price,
                expiry=point.expiry,
                is_interpolated=point.is_interpolated,
            ))

        # Deseasonalize spot price
        spot_factor = factors.get_factor_for_date(curve.reference_date)
        if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            new_spot = curve.spot_price / spot_factor if spot_factor != 0 else curve.spot_price
        else:
            new_spot = curve.spot_price - spot_factor

        return CommodityForwardCurve(
            commodity=curve.commodity,
            reference_date=curve.reference_date,
            spot_price=new_spot,
            unit=curve.unit,
            points=deseasonalized_points,
            interpolation_method=curve.interpolation_method,
            extrapolation_method=curve.extrapolation_method,
        )

    def reseasonalize(
        self,
        curve: CommodityForwardCurve,
        factors: Optional[SeasonalFactors] = None,
    ) -> CommodityForwardCurve:
        """
        Add seasonal component to forward curve.

        Args:
            curve: Deseasonalized curve
            factors: Seasonal factors (uses instance default if None)

        Returns:
            Reseasonalized forward curve
        """
        factors = factors or self.seasonal_factors
        if factors is None:
            raise ValueError("No seasonal factors provided")

        seasonalized_points = []
        for point in curve.points:
            factor = factors.get_factor_for_date(point.expiry)

            if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
                new_price = point.price * factor
            else:
                new_price = point.price + factor

            seasonalized_points.append(CurvePoint(
                time=point.time,
                price=new_price,
                expiry=point.expiry,
                is_interpolated=point.is_interpolated,
            ))

        # Seasonalize spot price
        spot_factor = factors.get_factor_for_date(curve.reference_date)
        if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            new_spot = curve.spot_price * spot_factor
        else:
            new_spot = curve.spot_price + spot_factor

        return CommodityForwardCurve(
            commodity=curve.commodity,
            reference_date=curve.reference_date,
            spot_price=new_spot,
            unit=curve.unit,
            points=seasonalized_points,
            interpolation_method=curve.interpolation_method,
            extrapolation_method=curve.extrapolation_method,
        )

    def adjust_factor(
        self,
        price: float,
        target_date: date,
        factors: Optional[SeasonalFactors] = None,
        deseasonalize: bool = True,
    ) -> float:
        """
        Apply seasonal adjustment to a single price.

        Args:
            price: Price to adjust
            target_date: Date for seasonal factor
            factors: Seasonal factors
            deseasonalize: If True, remove seasonality; if False, add it

        Returns:
            Adjusted price
        """
        factors = factors or self.seasonal_factors
        if factors is None:
            return price

        factor = factors.get_factor_for_date(target_date)

        if deseasonalize:
            if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
                return price / factor if factor != 0 else price
            return price - factor
        else:
            if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
                return price * factor
            return price + factor


class SeasonalFactorEstimator:
    """
    Estimates seasonal factors from historical data.

    Supports multiple estimation methods:
    - Ratio to moving average
    - Historical average by month
    - Regression with dummy variables

    Example:
        >>> estimator = SeasonalFactorEstimator()
        >>> factors = estimator.estimate_from_prices(
        ...     prices=historical_prices,
        ...     dates=historical_dates,
        ...     commodity="Natural Gas",
        ... )
    """

    def __init__(
        self,
        method: SeasonalEstimationMethod = SeasonalEstimationMethod.RATIO_TO_MOVING_AVG,
        seasonality_type: SeasonalityType = SeasonalityType.MULTIPLICATIVE,
        linalg: Optional["LinearAlgebraSolver"] = None,
    ):
        """
        Initialize estimator.

        Args:
            method: Estimation method
            seasonality_type: Type of seasonality
            linalg: Linear algebra backend (default: scipy)
        """
        from quantpricer.numerics.linalg import get_default_linalg_backend

        self.method = method
        self.seasonality_type = seasonality_type
        self._linalg = linalg or get_default_linalg_backend()

    def estimate_from_prices(
        self,
        prices: Sequence[float],
        dates: Sequence[date],
        commodity: str,
    ) -> SeasonalFactors:
        """
        Estimate seasonal factors from historical prices.

        Args:
            prices: Historical prices
            dates: Corresponding dates
            commodity: Commodity name

        Returns:
            Estimated SeasonalFactors
        """
        if len(prices) != len(dates):
            raise ValueError("Prices and dates must have same length")

        if self.method == SeasonalEstimationMethod.HISTORICAL_AVERAGE:
            factors = self._estimate_historical_average(prices, dates)
        elif self.method == SeasonalEstimationMethod.RATIO_TO_MOVING_AVG:
            factors = self._estimate_ratio_to_ma(prices, dates)
        elif self.method == SeasonalEstimationMethod.REGRESSION:
            factors = self._estimate_regression(prices, dates)
        else:
            factors = self._estimate_historical_average(prices, dates)

        return SeasonalFactors.from_dict(
            factors=factors,
            commodity=commodity,
            seasonality_type=self.seasonality_type,
        )

    def _estimate_historical_average(
        self,
        prices: Sequence[float],
        dates: Sequence[date],
    ) -> Dict[int, float]:
        """Estimate using simple monthly averages."""
        monthly_prices: Dict[int, List[float]] = {m: [] for m in range(1, 13)}

        for price, d in zip(prices, dates):
            monthly_prices[d.month].append(price)

        # Calculate monthly averages
        monthly_avg = {
            m: np.mean(vals) if vals else 0.0
            for m, vals in monthly_prices.items()
        }

        overall_avg = np.mean(prices)

        if self.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            factors = {
                m: avg / overall_avg if overall_avg > 0 else 1.0
                for m, avg in monthly_avg.items()
            }
        else:
            factors = {
                m: avg - overall_avg
                for m, avg in monthly_avg.items()
            }

        return factors

    def _estimate_ratio_to_ma(
        self,
        prices: Sequence[float],
        dates: Sequence[date],
    ) -> Dict[int, float]:
        """Estimate using ratio-to-moving-average method."""
        prices_arr = np.array(prices)
        n = len(prices_arr)

        if n < 13:
            return self._estimate_historical_average(prices, dates)

        # 12-month centered moving average
        ma = np.convolve(prices_arr, np.ones(12) / 12, mode='valid')

        # Ratios
        start_idx = 6
        end_idx = n - 6

        monthly_ratios: Dict[int, List[float]] = {m: [] for m in range(1, 13)}

        for i in range(start_idx, min(end_idx, len(ma) + start_idx)):
            if ma[i - start_idx] > 0:
                ratio = prices_arr[i] / ma[i - start_idx]
                month = dates[i].month
                monthly_ratios[month].append(ratio)

        # Average ratios by month
        factors = {
            m: np.mean(ratios) if ratios else 1.0
            for m, ratios in monthly_ratios.items()
        }

        # Normalize to average 1.0
        avg_factor = np.mean(list(factors.values()))
        if avg_factor > 0:
            factors = {m: f / avg_factor for m, f in factors.items()}

        return factors

    def _estimate_regression(
        self,
        prices: Sequence[float],
        dates: Sequence[date],
    ) -> Dict[int, float]:
        """Estimate using regression with monthly dummies."""
        n = len(prices)

        # Build design matrix with monthly dummies
        X = np.zeros((n, 12))
        for i, d in enumerate(dates):
            X[i, d.month - 1] = 1

        y = np.array(prices)

        # OLS estimation (no intercept, so all months get coefficients)
        try:
            coeffs = self._linalg.lstsq(X, y)[0]
        except (np.linalg.LinAlgError, ValueError):
            # Fall back to historical average for regression failures
            return self._estimate_historical_average(prices, dates)

        # Convert to factors
        overall_avg = np.mean(y)

        if self.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            factors = {
                m + 1: coeffs[m] / overall_avg if overall_avg > 0 else 1.0
                for m in range(12)
            }
        else:
            factors = {
                m + 1: coeffs[m] - overall_avg
                for m in range(12)
            }

        return factors

    def decompose(
        self,
        prices: Sequence[float],
        dates: Sequence[date],
        commodity: str,
    ) -> SeasonalDecomposition:
        """
        Perform seasonal decomposition.

        Args:
            prices: Historical prices
            dates: Corresponding dates
            commodity: Commodity name

        Returns:
            SeasonalDecomposition with trend, seasonal, residual
        """
        prices_arr = np.array(prices)
        n = len(prices_arr)

        # Estimate factors
        factors = self.estimate_from_prices(prices, dates, commodity)

        # Calculate trend (12-month MA)
        if n >= 12:
            trend = np.convolve(prices_arr, np.ones(12) / 12, mode='same')
            # Fix edges
            trend[:6] = trend[6]
            trend[-6:] = trend[-7]
        else:
            trend = np.full(n, np.mean(prices_arr))

        # Calculate seasonal component
        seasonal = np.array([
            factors.get_factor(d.month) if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE
            else factors.get_factor(d.month)
            for d in dates
        ])

        if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            seasonal_component = trend * (seasonal - 1)
        else:
            seasonal_component = seasonal

        # Calculate residual
        if factors.seasonality_type == SeasonalityType.MULTIPLICATIVE:
            residual = prices_arr - trend * seasonal
        else:
            residual = prices_arr - trend - seasonal_component

        return SeasonalDecomposition(
            commodity=commodity,
            reference_date=dates[0] if dates else date.today(),
            trend=list(trend),
            seasonal=list(seasonal_component),
            residual=list(residual),
            dates=list(dates),
            estimated_factors=factors,
        )


# =============================================================================
# Pre-defined Seasonal Factors
# =============================================================================

# Natural Gas (Henry Hub) - Winter premium
NATURAL_GAS_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Natural Gas",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.25,   # Peak winter demand
    feb=1.20,
    mar=1.05,
    apr=0.90,
    may=0.85,   # Shoulder season
    jun=0.88,
    jul=0.95,   # Summer AC demand
    aug=0.95,
    sep=0.88,
    oct=0.92,
    nov=1.05,
    dec=1.20,   # Winter buildup
)

# Heating Oil - Winter premium
HEATING_OIL_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Heating Oil",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.15,
    feb=1.12,
    mar=1.05,
    apr=0.95,
    may=0.92,
    jun=0.90,
    jul=0.88,
    aug=0.90,
    sep=0.95,
    oct=1.00,
    nov=1.08,
    dec=1.12,
)

# Gasoline (RBOB) - Summer driving season premium
GASOLINE_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Gasoline",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=0.92,
    feb=0.94,
    mar=0.98,
    apr=1.05,   # Spring buildup
    may=1.10,   # Memorial Day
    jun=1.12,   # Peak summer
    jul=1.10,
    aug=1.08,
    sep=1.00,   # Labor Day
    oct=0.95,
    nov=0.90,
    dec=0.88,
)

# Corn - Harvest pressure
CORN_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Corn",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.02,
    feb=1.00,
    mar=0.98,
    apr=1.00,
    may=1.05,   # Planting concerns
    jun=1.10,   # Weather premium
    jul=1.15,   # Peak weather risk
    aug=1.05,
    sep=0.95,   # Harvest starts
    oct=0.88,   # Harvest pressure
    nov=0.90,
    dec=0.95,
)

# Wheat - Similar to corn with earlier harvest
WHEAT_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Wheat",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.00,
    feb=0.98,
    mar=1.02,
    apr=1.05,
    may=1.10,   # Weather premium
    jun=1.08,
    jul=0.95,   # Harvest starts
    aug=0.90,   # Harvest pressure
    sep=0.92,
    oct=0.95,
    nov=0.98,
    dec=1.00,
)

# Soybeans
SOYBEAN_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Soybeans",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.00,
    feb=1.02,
    mar=1.00,
    apr=0.98,
    may=1.00,
    jun=1.08,   # Weather premium
    jul=1.15,   # Peak weather risk
    aug=1.10,
    sep=0.98,
    oct=0.88,   # Harvest pressure
    nov=0.90,
    dec=0.95,
)

# Power (PJM example) - Summer/Winter peaks
POWER_SEASONAL_FACTORS = SeasonalFactors(
    commodity="Power",
    seasonality_type=SeasonalityType.MULTIPLICATIVE,
    jan=1.20,   # Winter heating
    feb=1.15,
    mar=0.95,
    apr=0.85,   # Mild spring
    may=0.88,
    jun=1.05,
    jul=1.25,   # Peak summer AC
    aug=1.20,
    sep=0.95,
    oct=0.85,
    nov=0.95,
    dec=1.10,
)


def get_seasonal_factors(commodity: str) -> Optional[SeasonalFactors]:
    """
    Get pre-defined seasonal factors for a commodity.

    Args:
        commodity: Commodity name

    Returns:
        SeasonalFactors if available, None otherwise
    """
    factors_map = {
        "Natural Gas": NATURAL_GAS_SEASONAL_FACTORS,
        "NG": NATURAL_GAS_SEASONAL_FACTORS,
        "HH": NATURAL_GAS_SEASONAL_FACTORS,
        "Heating Oil": HEATING_OIL_SEASONAL_FACTORS,
        "HO": HEATING_OIL_SEASONAL_FACTORS,
        "Gasoline": GASOLINE_SEASONAL_FACTORS,
        "RBOB": GASOLINE_SEASONAL_FACTORS,
        "Corn": CORN_SEASONAL_FACTORS,
        "Wheat": WHEAT_SEASONAL_FACTORS,
        "Soybeans": SOYBEAN_SEASONAL_FACTORS,
        "Power": POWER_SEASONAL_FACTORS,
        "PJM": POWER_SEASONAL_FACTORS,
    }
    return factors_map.get(commodity)
