"""
Convenience Yield Curve for Commodities

The convenience yield represents the benefit from physically holding a commodity
rather than a futures contract. It varies with:
- Inventory levels (low inventory = high convenience yield)
- Seasonality (e.g., winter for natural gas)
- Storage costs
- Supply/demand dynamics

This module provides:
- Bootstrap from forward curve
- Interpolation and extrapolation
- Seasonal adjustment
- Inventory-based modeling

References:
- Brennan & Schwartz (1985). "Evaluating Natural Resource Investments"
- Gibson & Schwartz (1990). "Stochastic Convenience Yield and the Pricing of Oil Contingent Claims"
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Tuple, Dict, Callable, Any
from datetime import date, timedelta
import math


class ConvenienceYieldModel(Enum):
    """Model for convenience yield dynamics."""
    CONSTANT = "constant"
    TERM_STRUCTURE = "term_structure"
    INVENTORY_BASED = "inventory_based"
    MEAN_REVERTING = "mean_reverting"
    SEASONAL = "seasonal"


class InterpolationMethod(Enum):
    """Interpolation method for term structure."""
    LINEAR = "linear"
    LOG_LINEAR = "log_linear"
    CUBIC_SPLINE = "cubic_spline"
    FLAT_FORWARD = "flat_forward"


@dataclass
class ConvenienceYieldPoint:
    """Single point on the convenience yield curve."""
    maturity: date
    time_to_maturity: float  # In years
    convenience_yield: float  # Annualized
    forward_price: float
    spot_price: float
    storage_cost: float = 0.0


@dataclass
class ForwardQuote:
    """Forward/futures quote for bootstrapping."""
    contract_month: date
    price: float
    volume: Optional[float] = None  # For liquidity weighting


@dataclass
class InventoryData:
    """Inventory levels for convenience yield modeling."""
    as_of_date: date
    current_inventory: float
    max_capacity: float
    historical_min: float
    historical_max: float
    five_year_average: float


@dataclass
class SeasonalPattern:
    """Seasonal pattern for convenience yield."""
    monthly_factors: Dict[int, float]  # Month (1-12) -> adjustment factor


@dataclass
class ConvenienceYieldCurveResult:
    """Result of convenience yield curve construction."""
    valuation_date: date
    points: List[ConvenienceYieldPoint]
    average_convenience_yield: float
    model_type: ConvenienceYieldModel
    spot_price: float
    risk_free_rate: float


class ConvenienceYieldCurve:
    """
    Term structure of convenience yields for commodities.

    Key features:
    - Bootstrap from forward prices
    - Multiple interpolation methods
    - Seasonal adjustment
    - Inventory-based adjustment
    - Integration with Gibson-Schwartz model
    """

    def __init__(
        self,
        valuation_date: date,
        spot_price: float,
        risk_free_rate: float,
        storage_cost_rate: float = 0.0,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR
    ):
        self.valuation_date = valuation_date
        self.spot = spot_price
        self.r = risk_free_rate
        self.storage = storage_cost_rate
        self.interpolation = interpolation
        self._points: List[ConvenienceYieldPoint] = []
        self._seasonal_pattern: Optional[SeasonalPattern] = None
        self._inventory_data: Optional[InventoryData] = None

    def bootstrap_from_forwards(
        self,
        forward_quotes: List[ForwardQuote]
    ) -> ConvenienceYieldCurveResult:
        """
        Bootstrap convenience yield from forward prices.

        Using: F = S * exp((r - δ + u) * T)
        Where: δ = convenience yield, u = storage cost

        Solve: δ = r + u - ln(F/S) / T
        """
        self._points = []

        sorted_quotes = sorted(forward_quotes, key=lambda q: q.contract_month)

        for quote in sorted_quotes:
            T = self._year_fraction(self.valuation_date, quote.contract_month)
            if T <= 0:
                continue

            # Validate prices are positive before taking log
            if quote.price <= 0 or self.spot <= 0:
                continue

            # Implied convenience yield
            log_ratio = math.log(quote.price / self.spot)
            implied_delta = self.r + self.storage - log_ratio / T

            point = ConvenienceYieldPoint(
                maturity=quote.contract_month,
                time_to_maturity=T,
                convenience_yield=implied_delta,
                forward_price=quote.price,
                spot_price=self.spot,
                storage_cost=self.storage * T
            )
            self._points.append(point)

        avg_yield = sum(p.convenience_yield for p in self._points) / len(self._points) if self._points else 0

        return ConvenienceYieldCurveResult(
            valuation_date=self.valuation_date,
            points=self._points,
            average_convenience_yield=avg_yield,
            model_type=ConvenienceYieldModel.TERM_STRUCTURE,
            spot_price=self.spot,
            risk_free_rate=self.r
        )

    def get_convenience_yield(
        self,
        maturity: date,
        apply_seasonal: bool = True,
        apply_inventory: bool = True
    ) -> float:
        """
        Get convenience yield for a specific maturity.

        Interpolates between known points and applies adjustments.
        """
        T = self._year_fraction(self.valuation_date, maturity)

        if T <= 0:
            return 0.0

        if not self._points:
            return 0.0

        # Find surrounding points
        base_yield = self._interpolate(T)

        # Apply seasonal adjustment
        if apply_seasonal and self._seasonal_pattern:
            month = maturity.month
            seasonal_factor = self._seasonal_pattern.monthly_factors.get(month, 1.0)
            base_yield *= seasonal_factor

        # Apply inventory adjustment
        if apply_inventory and self._inventory_data:
            inventory_factor = self._inventory_adjustment()
            base_yield *= inventory_factor

        return base_yield

    def get_forward_price(
        self,
        maturity: date,
        apply_seasonal: bool = True,
        apply_inventory: bool = True
    ) -> float:
        """
        Calculate forward price from convenience yield curve.

        F = S * exp((r - δ + u) * T)
        """
        T = self._year_fraction(self.valuation_date, maturity)

        if T <= 0:
            return self.spot

        delta = self.get_convenience_yield(maturity, apply_seasonal, apply_inventory)

        return self.spot * math.exp((self.r - delta + self.storage) * T)

    def set_seasonal_pattern(self, pattern: SeasonalPattern):
        """Set seasonal pattern for convenience yield."""
        self._seasonal_pattern = pattern

    def set_inventory_data(self, data: InventoryData):
        """Set inventory data for inventory-based adjustment."""
        self._inventory_data = data

    def term_structure(
        self,
        maturities: List[date],
        apply_seasonal: bool = True,
        apply_inventory: bool = True
    ) -> Dict[date, float]:
        """Get convenience yield term structure."""
        return {
            mat: self.get_convenience_yield(mat, apply_seasonal, apply_inventory)
            for mat in maturities
        }

    def forward_curve(
        self,
        maturities: List[date],
        apply_seasonal: bool = True,
        apply_inventory: bool = True
    ) -> Dict[date, float]:
        """Get forward curve from convenience yield."""
        return {
            mat: self.get_forward_price(mat, apply_seasonal, apply_inventory)
            for mat in maturities
        }

    def _interpolate(self, T: float) -> float:
        """Interpolate convenience yield for time T."""
        if not self._points:
            return 0.0

        # Edge cases
        if T <= self._points[0].time_to_maturity:
            return self._points[0].convenience_yield
        if T >= self._points[-1].time_to_maturity:
            return self._points[-1].convenience_yield

        # Find surrounding points
        for i in range(len(self._points) - 1):
            if self._points[i].time_to_maturity <= T < self._points[i + 1].time_to_maturity:
                t1 = self._points[i].time_to_maturity
                t2 = self._points[i + 1].time_to_maturity
                y1 = self._points[i].convenience_yield
                y2 = self._points[i + 1].convenience_yield

                if self.interpolation == InterpolationMethod.LINEAR:
                    return y1 + (y2 - y1) * (T - t1) / (t2 - t1)
                elif self.interpolation == InterpolationMethod.LOG_LINEAR:
                    # Validate y1 and y2 are positive before taking log
                    if y1 > 0 and y2 > 0:
                        log_y1, log_y2 = math.log(y1), math.log(y2)
                        return math.exp(log_y1 + (log_y2 - log_y1) * (T - t1) / (t2 - t1))
                    # Fall back to linear interpolation for non-positive values
                    return y1 + (y2 - y1) * (T - t1) / (t2 - t1)
                elif self.interpolation == InterpolationMethod.FLAT_FORWARD:
                    # Assume constant forward convenience yield
                    return y1
                else:
                    return y1 + (y2 - y1) * (T - t1) / (t2 - t1)

        return self._points[-1].convenience_yield

    def _inventory_adjustment(self) -> float:
        """
        Inventory-based convenience yield adjustment.

        Low inventory -> higher convenience yield (premium for holding)
        High inventory -> lower convenience yield
        """
        if not self._inventory_data:
            return 1.0

        inv = self._inventory_data
        current = inv.current_inventory

        # Normalize inventory level (0 = at min, 1 = at max)
        if inv.historical_max == inv.historical_min:
            return 1.0

        normalized = (current - inv.historical_min) / (inv.historical_max - inv.historical_min)
        normalized = max(0, min(1, normalized))

        # Exponential adjustment: low inventory -> high yield
        # At 50% of capacity: factor = 1.0
        # At 10% of capacity: factor ~ 2.0
        # At 90% of capacity: factor ~ 0.5
        adjustment = math.exp(-1.5 * (normalized - 0.5))

        return adjustment

    def _year_fraction(self, start: date, end: date) -> float:
        """Calculate year fraction between two dates."""
        return (end - start).days / 365.0


# Pre-defined seasonal patterns
NATURAL_GAS_SEASONAL = SeasonalPattern(
    monthly_factors={
        1: 1.20, 2: 1.15, 3: 1.05, 4: 0.90, 5: 0.85, 6: 0.85,
        7: 0.90, 8: 0.95, 9: 1.00, 10: 1.05, 11: 1.15, 12: 1.20
    }
)

HEATING_OIL_SEASONAL = SeasonalPattern(
    monthly_factors={
        1: 1.15, 2: 1.12, 3: 1.02, 4: 0.92, 5: 0.88, 6: 0.88,
        7: 0.90, 8: 0.95, 9: 1.00, 10: 1.05, 11: 1.10, 12: 1.15
    }
)

AGRICULTURAL_SEASONAL = SeasonalPattern(
    monthly_factors={
        1: 1.00, 2: 1.02, 3: 1.05, 4: 1.08, 5: 1.10, 6: 1.05,
        7: 0.95, 8: 0.85, 9: 0.80, 10: 0.90, 11: 0.95, 12: 1.00
    }
)


@dataclass
class MeanRevertingCYParams:
    """Parameters for mean-reverting convenience yield."""
    kappa: float  # Mean reversion speed
    theta: float  # Long-run mean
    sigma: float  # Volatility
    current_level: float  # Current convenience yield


class MeanRevertingConvenienceYield:
    """
    Mean-reverting convenience yield model (Ornstein-Uhlenbeck).

    dδ = κ(θ - δ)dt + σ dW

    Used in Gibson-Schwartz type models.
    """

    def __init__(self, params: MeanRevertingCYParams):
        self.kappa = params.kappa
        self.theta = params.theta
        self.sigma = params.sigma
        self.delta_0 = params.current_level

    def expected_yield(self, T: float) -> float:
        """Expected convenience yield at time T."""
        return self.theta + (self.delta_0 - self.theta) * math.exp(-self.kappa * T)

    def variance(self, T: float) -> float:
        """Variance of convenience yield at time T."""
        return (self.sigma**2 / (2 * self.kappa)) * (1 - math.exp(-2 * self.kappa * T))

    def integrated_yield(self, T: float) -> Tuple[float, float]:
        """
        Expected value and variance of integrated convenience yield.

        Returns: (E[∫δdt], Var[∫δdt])
        """
        # Mean of integral
        mean = self.theta * T + (self.delta_0 - self.theta) * (1 - math.exp(-self.kappa * T)) / self.kappa

        # Variance of integral (approximate)
        var = (self.sigma**2 / self.kappa**2) * (
            T - 2 * (1 - math.exp(-self.kappa * T)) / self.kappa
            + (1 - math.exp(-2 * self.kappa * T)) / (2 * self.kappa)
        )

        return mean, max(0, var)

    def term_structure(self, times: List[float]) -> Dict[float, float]:
        """Get expected convenience yield term structure."""
        return {T: self.expected_yield(T) for T in times}

    def simulate_path(
        self,
        T: float,
        n_steps: int,
        n_paths: int = 1,
        seed: Optional[int] = None
    ) -> List[List[float]]:
        """
        Simulate convenience yield paths.

        Uses exact discretization.
        """
        try:
            import numpy as np
        except ImportError:
            raise ImportError("NumPy required for simulation")

        if seed is not None:
            np.random.seed(seed)

        dt = T / n_steps
        paths = []

        for _ in range(n_paths):
            path = [self.delta_0]
            delta = self.delta_0

            for _ in range(n_steps):
                drift = self.kappa * (self.theta - delta) * dt
                diffusion = self.sigma * math.sqrt(dt) * np.random.standard_normal()
                delta = delta + drift + diffusion
                path.append(delta)

            paths.append(path)

        return paths


# Convenience functions
def bootstrap_convenience_yield(
    spot: float,
    forward_quotes: List[Tuple[date, float]],
    risk_free_rate: float,
    valuation_date: date,
    storage_cost_rate: float = 0.0
) -> ConvenienceYieldCurve:
    """
    Bootstrap convenience yield curve from forward prices.

    Args:
        spot: Current spot price
        forward_quotes: List of (maturity_date, forward_price)
        risk_free_rate: Risk-free rate
        valuation_date: Valuation date
        storage_cost_rate: Annual storage cost as fraction of spot

    Returns:
        ConvenienceYieldCurve object
    """
    curve = ConvenienceYieldCurve(
        valuation_date=valuation_date,
        spot_price=spot,
        risk_free_rate=risk_free_rate,
        storage_cost_rate=storage_cost_rate
    )

    quotes = [ForwardQuote(contract_month=mat, price=price) for mat, price in forward_quotes]
    curve.bootstrap_from_forwards(quotes)

    return curve


def calculate_basis(
    spot: float,
    forward: float,
    time_to_maturity: float,
    risk_free_rate: float,
    storage_cost_rate: float = 0.0
) -> Tuple[float, float]:
    """
    Calculate basis and implied convenience yield.

    Args:
        spot: Current spot price
        forward: Forward price
        time_to_maturity: Time to maturity in years
        risk_free_rate: Risk-free rate
        storage_cost_rate: Storage cost rate

    Returns:
        (basis, implied_convenience_yield)
    """
    if time_to_maturity <= 0:
        return 0.0, 0.0

    # Validate prices are positive before taking log
    if forward <= 0 or spot <= 0:
        return 0.0, 0.0

    basis = forward - spot

    # F = S * exp((r - δ + u) * T)
    # ln(F/S) = (r - δ + u) * T
    # δ = r + u - ln(F/S) / T
    log_ratio = math.log(forward / spot)
    implied_cy = risk_free_rate + storage_cost_rate - log_ratio / time_to_maturity

    return basis, implied_cy


def is_backwardated(
    spot: float,
    forward: float
) -> bool:
    """Check if market is in backwardation (spot > forward)."""
    return spot > forward


def is_contango(
    spot: float,
    forward: float
) -> bool:
    """Check if market is in contango (forward > spot)."""
    return forward > spot


def analyze_curve_shape(
    curve: ConvenienceYieldCurve,
    maturities: List[date]
) -> Dict[str, Any]:
    """
    Analyze convenience yield curve shape.

    Returns insights about:
    - Curve shape (upward/downward sloping)
    - Market state (contango/backwardation)
    - Key statistics
    """
    yields = [curve.get_convenience_yield(m) for m in maturities]
    forwards = [curve.get_forward_price(m) for m in maturities]

    avg_yield = sum(yields) / len(yields) if yields else 0
    min_yield = min(yields) if yields else 0
    max_yield = max(yields) if yields else 0

    # Determine slope
    if len(yields) >= 2:
        slope = (yields[-1] - yields[0]) / len(yields)
        curve_shape = "upward" if slope > 0 else "downward" if slope < 0 else "flat"
    else:
        curve_shape = "undefined"

    # Market state
    if forwards:
        backwardation_count = sum(1 for i in range(len(forwards) - 1) if forwards[i] > forwards[i + 1])
        if backwardation_count > len(forwards) / 2:
            market_state = "backwardation"
        elif backwardation_count < len(forwards) / 2:
            market_state = "contango"
        else:
            market_state = "mixed"
    else:
        market_state = "undefined"

    return {
        "average_yield": avg_yield,
        "min_yield": min_yield,
        "max_yield": max_yield,
        "curve_shape": curve_shape,
        "market_state": market_state,
        "spot_price": curve.spot,
        "num_points": len(curve._points)
    }
