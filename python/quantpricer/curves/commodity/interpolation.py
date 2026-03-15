"""
Commodity Curve Interpolation Module.

Provides specialized interpolation methods for commodity curves:
- Seasonal-aware interpolation
- Backwardation/contango preserving
- Arbitrage-free interpolation
- Gap filling for illiquid tenors

Key features:
- Multiple interpolation methods
- Seasonality handling
- Smoothness constraints
- Extrapolation controls

Example:
    >>> from quantpricer.curves.commodity import (
    ...     CommodityCurveInterpolator,
    ...     InterpolationMethod,
    ... )
    >>>
    >>> interpolator = CommodityCurveInterpolator(
    ...     method=InterpolationMethod.SEASONAL_SPLINE,
    ... )
    >>> interpolated_curve = interpolator.interpolate(
    ...     expiries=market_expiries,
    ...     prices=market_prices,
    ...     target_expiries=full_grid,
    ... )

References:
    - Clewlow & Strickland "Energy Derivatives"
    - Hagan & West "Interpolation Methods for Curve Construction"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import (
    CubicSpline,
    PchipInterpolator,
    interp1d,
    UnivariateSpline,
)
from quantpricer.core.repr import ReprMixin


class InterpolationMethod(Enum):
    """Interpolation method for commodity curves."""
    LINEAR = "linear"                       # Linear interpolation
    CUBIC_SPLINE = "cubic_spline"          # Cubic spline
    PCHIP = "pchip"                        # Monotone preserving
    LOG_LINEAR = "log_linear"              # Linear in log prices
    SEASONAL_SPLINE = "seasonal_spline"    # Seasonal-aware spline
    VARIANCE = "variance"                  # Linear in variance
    FORWARD_RATE = "forward_rate"          # Flat forward rate


class ExtrapolationMethod(Enum):
    """Extrapolation method."""
    FLAT = "flat"                          # Flat extrapolation
    LINEAR = "linear"                      # Linear extrapolation
    EXPONENTIAL = "exponential"            # Exponential decay to mean
    NONE = "none"                          # No extrapolation


@dataclass(frozen=True, repr=False)
class InterpolationConfig(ReprMixin):
    """
    Configuration for curve interpolation.
    """
    _repr_fields_compact = ('method', 'extrapolation')

    method: InterpolationMethod = InterpolationMethod.PCHIP
    extrapolation: ExtrapolationMethod = ExtrapolationMethod.FLAT

    # Smoothing
    smoothing_factor: float = 0.0          # 0 = no smoothing

    # Seasonality
    seasonal_period: int = 12              # Months
    apply_seasonal: bool = False

    # Constraints
    preserve_monotonicity: bool = False    # Preserve monotonic structure
    non_negative: bool = True              # Ensure non-negative prices

    # Long-term behavior
    long_term_price: Optional[float] = None
    mean_reversion_rate: float = 0.0


@dataclass(repr=False)
class InterpolatedCurve(ReprMixin):
    """
    Result of curve interpolation.
    """
    _repr_fields_compact = ('commodity', 'num_points', 'interpolation_method')

    commodity: str
    reference_date: date
    interpolation_method: InterpolationMethod

    # Data
    expiries: np.ndarray = field(default_factory=lambda: np.array([]))
    prices: np.ndarray = field(default_factory=lambda: np.array([]))

    # Flags
    is_interpolated: np.ndarray = field(default_factory=lambda: np.array([]))

    # Quality metrics
    smoothness: float = 0.0
    max_slope: float = 0.0

    @property
    def num_points(self) -> int:
        return len(self.expiries)

    def get_price(self, expiry: float) -> float:
        """Get interpolated price at expiry."""
        idx = np.searchsorted(self.expiries, expiry)
        if idx == 0:
            return self.prices[0]
        if idx >= len(self.expiries):
            return self.prices[-1]

        # Linear interpolation between points
        t0, t1 = self.expiries[idx - 1], self.expiries[idx]
        p0, p1 = self.prices[idx - 1], self.prices[idx]
        alpha = (expiry - t0) / (t1 - t0)
        return p0 + alpha * (p1 - p0)


class CommodityCurveInterpolator:
    """
    Specialized interpolator for commodity forward curves.

    Handles commodity-specific features like seasonality and
    backwardation/contango structure preservation.

    Example:
        >>> interpolator = CommodityCurveInterpolator(
        ...     config=InterpolationConfig(
        ...         method=InterpolationMethod.SEASONAL_SPLINE,
        ...         apply_seasonal=True,
        ...     )
        ... )
        >>>
        >>> result = interpolator.interpolate(
        ...     expiries=[0.25, 0.5, 1.0, 2.0],
        ...     prices=[75.0, 74.5, 73.0, 72.0],
        ...     target_expiries=np.linspace(0, 2, 25),
        ... )
    """

    def __init__(
        self,
        config: Optional[InterpolationConfig] = None,
        commodity: str = "COMMODITY",
    ):
        """
        Initialize interpolator.

        Args:
            config: Interpolation configuration
            commodity: Commodity identifier
        """
        self.config = config or InterpolationConfig()
        self.commodity = commodity

    def interpolate(
        self,
        expiries: Sequence[float],
        prices: Sequence[float],
        target_expiries: Optional[Sequence[float]] = None,
        reference_date: Optional[date] = None,
        seasonal_factors: Optional[Dict[int, float]] = None,
    ) -> InterpolatedCurve:
        """
        Interpolate commodity forward curve.

        Args:
            expiries: Market expiries (years)
            prices: Market forward prices
            target_expiries: Target expiries for interpolation
            reference_date: Reference date
            seasonal_factors: Optional monthly seasonal factors

        Returns:
            InterpolatedCurve
        """
        reference_date = reference_date or date.today()
        exp_arr = np.array(expiries)
        price_arr = np.array(prices)

        # Default target expiries: fill gaps
        if target_expiries is None:
            target_expiries = self._generate_target_expiries(exp_arr)
        target_arr = np.array(target_expiries)

        # Remove seasonality if requested
        if self.config.apply_seasonal and seasonal_factors:
            price_arr = self._remove_seasonality(
                exp_arr, price_arr, seasonal_factors, reference_date
            )

        # Interpolate based on method
        if self.config.method == InterpolationMethod.LINEAR:
            interp_prices = self._linear_interpolate(exp_arr, price_arr, target_arr)
        elif self.config.method == InterpolationMethod.CUBIC_SPLINE:
            interp_prices = self._cubic_spline_interpolate(exp_arr, price_arr, target_arr)
        elif self.config.method == InterpolationMethod.PCHIP:
            interp_prices = self._pchip_interpolate(exp_arr, price_arr, target_arr)
        elif self.config.method == InterpolationMethod.LOG_LINEAR:
            interp_prices = self._log_linear_interpolate(exp_arr, price_arr, target_arr)
        elif self.config.method == InterpolationMethod.SEASONAL_SPLINE:
            interp_prices = self._seasonal_spline_interpolate(
                exp_arr, price_arr, target_arr, reference_date
            )
        elif self.config.method == InterpolationMethod.VARIANCE:
            interp_prices = self._variance_interpolate(exp_arr, price_arr, target_arr)
        else:
            interp_prices = self._linear_interpolate(exp_arr, price_arr, target_arr)

        # Apply extrapolation
        interp_prices = self._apply_extrapolation(
            exp_arr, price_arr, target_arr, interp_prices
        )

        # Re-add seasonality
        if self.config.apply_seasonal and seasonal_factors:
            interp_prices = self._add_seasonality(
                target_arr, interp_prices, seasonal_factors, reference_date
            )

        # Apply constraints
        if self.config.non_negative:
            interp_prices = np.maximum(interp_prices, 0.0)

        # Flag interpolated vs market points
        is_interpolated = ~np.isin(target_arr, exp_arr)

        # Calculate quality metrics
        if len(interp_prices) > 1:
            second_diff = np.diff(interp_prices, 2)
            smoothness = np.std(second_diff) if len(second_diff) > 0 else 0
            slopes = np.diff(interp_prices) / np.diff(target_arr)
            max_slope = np.max(np.abs(slopes))
        else:
            smoothness = 0
            max_slope = 0

        return InterpolatedCurve(
            commodity=self.commodity,
            reference_date=reference_date,
            interpolation_method=self.config.method,
            expiries=target_arr,
            prices=interp_prices,
            is_interpolated=is_interpolated,
            smoothness=smoothness,
            max_slope=max_slope,
        )

    def _generate_target_expiries(
        self,
        market_expiries: np.ndarray,
    ) -> np.ndarray:
        """Generate default target expiry grid."""
        min_exp = market_expiries[0]
        max_exp = market_expiries[-1]

        # Monthly grid up to 2 years, then quarterly
        monthly = np.arange(0, min(2.0, max_exp), 1 / 12)
        quarterly = np.arange(2.0, max_exp + 0.25, 0.25)

        grid = np.unique(np.concatenate([monthly, quarterly, market_expiries]))
        return grid[(grid >= min_exp) & (grid <= max_exp)]

    def _linear_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """Linear interpolation."""
        interp = interp1d(exp, prices, kind='linear', fill_value='extrapolate')
        return interp(target)

    def _cubic_spline_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """Cubic spline interpolation."""
        if len(exp) < 4:
            return self._linear_interpolate(exp, prices, target)

        cs = CubicSpline(exp, prices, bc_type='natural')
        return cs(target)

    def _pchip_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """PCHIP (monotone-preserving) interpolation."""
        if len(exp) < 2:
            return np.full_like(target, prices[0])

        pchip = PchipInterpolator(exp, prices)
        return pchip(target)

    def _log_linear_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """Linear interpolation in log prices."""
        # Validate prices are positive before taking log
        if np.any(prices <= 0):
            return self._linear_interpolate(exp, prices, target)
        log_prices = np.log(prices)
        interp = interp1d(exp, log_prices, kind='linear', fill_value='extrapolate')
        return np.exp(interp(target))

    def _variance_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray:
        """
        Variance-based interpolation.

        Interpolates total variance = σ²T linearly.
        """
        # Validate we have prices to work with
        if len(prices) < 1:
            return self._linear_interpolate(exp, prices, target)

        # Estimate variance from price levels (assumes log-normal)
        spot = prices[0]
        if spot <= 0:
            return self._linear_interpolate(exp, prices, target)

        # Forward rates (log)
        log_prices = np.log(prices / spot)
        total_var = log_prices ** 2 * exp  # Rough estimate

        # Interpolate variance
        interp = interp1d(exp, total_var, kind='linear', fill_value='extrapolate')
        target_var = interp(target)

        # Convert back to prices - guard against division by zero
        # Use a small tolerance to prevent division by very small numbers
        with np.errstate(divide='ignore', invalid='ignore'):
            target_log_prices = np.sqrt(np.maximum(np.where(target > 1e-10, target_var / target, 0), 0)) * np.sign(log_prices[-1])
        result = spot * np.exp(target_log_prices)
        # Replace any NaN with linear interpolation fallback
        if np.any(np.isnan(result)):
            linear_fallback = self._linear_interpolate(exp, prices, target)
            result = np.where(np.isnan(result), linear_fallback, result)
        return result

    def _seasonal_spline_interpolate(
        self,
        exp: np.ndarray,
        prices: np.ndarray,
        target: np.ndarray,
        reference_date: date,
    ) -> np.ndarray:
        """
        Seasonal-aware spline interpolation.

        Decomposes curve into trend + seasonal components.
        """
        if len(exp) < 6:
            return self._pchip_interpolate(exp, prices, target)

        # Estimate seasonal pattern
        months = np.array([
            (reference_date + timedelta(days=int(e * 365))).month
            for e in exp
        ])

        # Fit trend
        trend_coeffs = np.polyfit(exp, prices, deg=min(3, len(exp) - 1))
        trend = np.polyval(trend_coeffs, exp)

        # Seasonal residuals
        residuals = prices - trend

        # Average residual by month
        monthly_avg = {}
        for m in range(1, 13):
            mask = months == m
            if np.sum(mask) > 0:
                monthly_avg[m] = np.mean(residuals[mask])
            else:
                monthly_avg[m] = 0.0

        # Interpolate trend
        trend_target = np.polyval(trend_coeffs, target)

        # Add seasonal
        target_months = np.array([
            (reference_date + timedelta(days=int(e * 365))).month
            for e in target
        ])
        seasonal_target = np.array([monthly_avg.get(m, 0) for m in target_months])

        return trend_target + seasonal_target

    def _apply_extrapolation(
        self,
        market_exp: np.ndarray,
        market_prices: np.ndarray,
        target_exp: np.ndarray,
        interp_prices: np.ndarray,
    ) -> np.ndarray:
        """Apply extrapolation method to out-of-range points."""
        result = interp_prices.copy()

        min_exp, max_exp = market_exp[0], market_exp[-1]
        below_mask = target_exp < min_exp
        above_mask = target_exp > max_exp

        if self.config.extrapolation == ExtrapolationMethod.FLAT:
            result[below_mask] = market_prices[0]
            result[above_mask] = market_prices[-1]

        elif self.config.extrapolation == ExtrapolationMethod.LINEAR:
            # Already handled by interp1d with fill_value='extrapolate'
            pass

        elif self.config.extrapolation == ExtrapolationMethod.EXPONENTIAL:
            # Decay to long-term price
            long_term = self.config.long_term_price or market_prices[-1]
            kappa = self.config.mean_reversion_rate or 0.5

            for i, t in enumerate(target_exp):
                if t > max_exp:
                    decay = np.exp(-kappa * (t - max_exp))
                    result[i] = long_term + (market_prices[-1] - long_term) * decay

        elif self.config.extrapolation == ExtrapolationMethod.NONE:
            result[below_mask] = np.nan
            result[above_mask] = np.nan

        return result

    def _remove_seasonality(
        self,
        expiries: np.ndarray,
        prices: np.ndarray,
        seasonal_factors: Dict[int, float],
        reference_date: date,
    ) -> np.ndarray:
        """Remove seasonal factors from prices."""
        months = np.array([
            (reference_date + timedelta(days=int(e * 365))).month
            for e in expiries
        ])
        factors = np.array([seasonal_factors.get(m, 1.0) for m in months])
        return prices / factors

    def _add_seasonality(
        self,
        expiries: np.ndarray,
        prices: np.ndarray,
        seasonal_factors: Dict[int, float],
        reference_date: date,
    ) -> np.ndarray:
        """Add seasonal factors to prices."""
        months = np.array([
            (reference_date + timedelta(days=int(e * 365))).month
            for e in expiries
        ])
        factors = np.array([seasonal_factors.get(m, 1.0) for m in months])
        return prices * factors


class ArbitrageFreeInterpolator:
    """
    Arbitrage-free curve interpolation.

    Ensures interpolated curve doesn't violate no-arbitrage conditions.
    """

    def __init__(
        self,
        storage_cost: float = 0.0,
        convenience_yield: float = 0.0,
        interest_rate: float = 0.05,
    ):
        """
        Initialize with carry parameters.

        Args:
            storage_cost: Storage cost (annualized, as fraction of price)
            convenience_yield: Convenience yield (annualized)
            interest_rate: Risk-free rate
        """
        self.storage_cost = storage_cost
        self.convenience_yield = convenience_yield
        self.rate = interest_rate

    def interpolate(
        self,
        expiries: Sequence[float],
        prices: Sequence[float],
        target_expiries: Sequence[float],
    ) -> np.ndarray:
        """
        Arbitrage-free interpolation.

        Ensures F(T) ≤ F(t) × e^{(r + u - y)(T-t)} (no-arbitrage bound)

        Args:
            expiries: Market expiries
            prices: Market prices
            target_expiries: Target expiries

        Returns:
            Interpolated prices
        """
        exp_arr = np.array(expiries)
        price_arr = np.array(prices)
        target_arr = np.array(target_expiries)

        # First, do standard interpolation
        interp = PchipInterpolator(exp_arr, price_arr)
        result = interp(target_arr)

        # Check and adjust for arbitrage
        carry = self.rate + self.storage_cost - self.convenience_yield

        for i in range(len(target_arr) - 1):
            t1, t2 = target_arr[i], target_arr[i + 1]
            p1 = result[i]

            # No-arbitrage upper bound
            max_price = p1 * np.exp(carry * (t2 - t1))

            # Adjust if violated
            if result[i + 1] > max_price:
                result[i + 1] = max_price

        return result


def interpolate_forward_curve(
    expiries: Sequence[float],
    prices: Sequence[float],
    method: InterpolationMethod = InterpolationMethod.PCHIP,
    target_expiries: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to interpolate a forward curve.

    Args:
        expiries: Market expiries
        prices: Market prices
        method: Interpolation method
        target_expiries: Target expiries

    Returns:
        Tuple of (target_expiries, interpolated_prices)
    """
    config = InterpolationConfig(method=method)
    interpolator = CommodityCurveInterpolator(config=config)

    result = interpolator.interpolate(
        expiries=expiries,
        prices=prices,
        target_expiries=target_expiries,
    )

    return result.expiries, result.prices
