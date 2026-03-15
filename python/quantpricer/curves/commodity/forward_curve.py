"""
Commodity Forward Curve Construction Module.

Provides forward curve construction from futures prices:
- Bootstrapping from futures quotes
- Multiple interpolation methods
- Extrapolation handling
- Curve shape analysis

Key features:
- Linear, cubic spline, monotone interpolation
- Flat/exponential extrapolation
- Support for contango/backwardation structures
- Contract roll handling

Example:
    >>> from quantpricer.curves.commodity import (
    ...     CommodityForwardCurve,
    ...     ForwardQuote,
    ...     build_forward_curve,
    ... )
    >>>
    >>> quotes = [
    ...     ForwardQuote(expiry=date(2025, 2, 1), price=72.50),
    ...     ForwardQuote(expiry=date(2025, 3, 1), price=73.00),
    ...     ForwardQuote(expiry=date(2025, 4, 1), price=73.50),
    ... ]
    >>>
    >>> curve = build_forward_curve(
    ...     commodity="WTI",
    ...     reference_date=date(2025, 1, 15),
    ...     quotes=quotes,
    ... )
    >>> print(curve.forward_price(date(2025, 2, 15)))

References:
    - Geman "Commodities and Commodity Derivatives"
    - Clewlow & Strickland "Energy Derivatives"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np
from scipy import interpolate

from quantpricer.core.repr import ReprMixin


class InterpolationMethod(Enum):
    """Interpolation methods for forward curves."""
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"
    MONOTONE_CUBIC = "monotone_cubic"
    PCHIP = "pchip"                 # Piecewise Cubic Hermite
    LOG_LINEAR = "log_linear"       # Linear in log-price space
    FLAT_FORWARD = "flat_forward"   # Constant forward between nodes


class ExtrapolationMethod(Enum):
    """Extrapolation methods for forward curves."""
    FLAT = "flat"                   # Hold last/first value
    LINEAR = "linear"               # Linear extrapolation
    EXPONENTIAL = "exponential"     # Exponential decay/growth
    NONE = "none"                   # Raise error if out of range


@runtime_checkable
class ForwardCurveProtocol(Protocol):
    """Protocol for commodity forward curves."""

    @property
    def reference_date(self) -> date:
        """Curve reference date."""
        ...

    @property
    def commodity(self) -> str:
        """Commodity symbol."""
        ...

    def forward_price(self, delivery_date: date) -> float:
        """Get forward price for a delivery date."""
        ...

    def forward_price_t(self, t: float) -> float:
        """Get forward price for time t (years)."""
        ...


@dataclass(frozen=True, repr=False)
class ForwardQuote(ReprMixin):
    """
    Single forward/futures price quote.
    """
    _repr_fields_compact = ('expiry', 'price', 'contract_code')

    expiry: date                    # Contract expiry/delivery date
    price: float                    # Quoted price
    contract_code: str = ""         # e.g., "CLF25" for WTI Jan 2025
    volume: float = 0.0             # Trading volume (for weighting)
    open_interest: float = 0.0      # Open interest
    bid: Optional[float] = None     # Bid price
    ask: Optional[float] = None     # Ask price

    @property
    def mid_price(self) -> float:
        """Mid price if bid/ask available, else price."""
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return self.price

    @property
    def spread(self) -> Optional[float]:
        """Bid-ask spread if available."""
        if self.bid is not None and self.ask is not None:
            return self.ask - self.bid
        return None


@dataclass(repr=False)
class CurvePoint(ReprMixin):
    """Internal curve point for interpolation."""
    _repr_fields_compact = ('time', 'price')

    time: float                     # Time in years from reference
    price: float                    # Forward price
    expiry: date                    # Original expiry date
    is_interpolated: bool = False   # True if interpolated, False if quoted


@dataclass(repr=False)
class CurveShape(ReprMixin):
    """Analysis of forward curve shape."""
    _repr_fields_compact = ('structure', 'average_slope', 'max_backwardation')

    structure: str                  # "contango", "backwardation", "mixed"
    average_slope: float            # Average $/year slope
    front_back_spread: float        # Front month vs back month spread

    # Contango/backwardation measures
    max_contango: float = 0.0       # Maximum contango (positive)
    max_backwardation: float = 0.0  # Maximum backwardation (negative)

    # Inflection points
    inflection_dates: List[date] = field(default_factory=list)


@dataclass(repr=False)
class CommodityForwardCurve(ReprMixin):
    """
    Commodity forward price curve.

    Provides interpolated forward prices from quoted futures prices.
    Supports multiple interpolation methods and extrapolation handling.

    Example:
        >>> curve = CommodityForwardCurve(
        ...     commodity="WTI",
        ...     reference_date=date(2025, 1, 15),
        ...     points=points,
        ... )
        >>> price = curve.forward_price(date(2025, 3, 15))
    """
    _repr_fields_compact = ('commodity', 'reference_date', 'spot_price', 'num_points')

    commodity: str
    reference_date: date
    spot_price: float = 0.0         # Spot price (t=0)
    unit: str = "USD/bbl"           # Price unit

    # Curve points
    points: List[CurvePoint] = field(default_factory=list)

    # Interpolation settings
    interpolation_method: InterpolationMethod = InterpolationMethod.CUBIC_SPLINE
    extrapolation_method: ExtrapolationMethod = ExtrapolationMethod.FLAT

    # Cached interpolator
    _interpolator: Optional[object] = field(default=None, repr=False)

    @property
    def num_points(self) -> int:
        return len(self.points)

    @property
    def min_date(self) -> Optional[date]:
        """Earliest quoted date."""
        if not self.points:
            return None
        return min(p.expiry for p in self.points)

    @property
    def max_date(self) -> Optional[date]:
        """Latest quoted date."""
        if not self.points:
            return None
        return max(p.expiry for p in self.points)

    @property
    def min_time(self) -> float:
        """Minimum time (years)."""
        if not self.points:
            return 0.0
        return min(p.time for p in self.points)

    @property
    def max_time(self) -> float:
        """Maximum time (years)."""
        if not self.points:
            return 0.0
        return max(p.time for p in self.points)

    def forward_price(self, delivery_date: date) -> float:
        """
        Get forward price for a delivery date.

        Args:
            delivery_date: Delivery/expiry date

        Returns:
            Forward price
        """
        t = self._date_to_time(delivery_date)
        return self.forward_price_t(t)

    def forward_price_t(self, t: float) -> float:
        """
        Get forward price for time t.

        Args:
            t: Time in years from reference date

        Returns:
            Forward price
        """
        if t <= 0:
            return self.spot_price if self.spot_price > 0 else self._get_front_price()

        return self._interpolate(t)

    def forward_prices(
        self,
        dates: Sequence[date],
    ) -> Dict[date, float]:
        """
        Get forward prices for multiple dates.

        Args:
            dates: List of delivery dates

        Returns:
            Dict of date to forward price
        """
        return {d: self.forward_price(d) for d in dates}

    def forward_curve_points(
        self,
        num_points: int = 50,
    ) -> List[Tuple[date, float]]:
        """
        Generate curve points for plotting.

        Args:
            num_points: Number of points to generate

        Returns:
            List of (date, price) tuples
        """
        from datetime import timedelta

        if not self.points:
            return []

        min_d = self.min_date or self.reference_date
        max_d = self.max_date or self.reference_date

        days_range = (max_d - min_d).days
        if days_range <= 0:
            return [(min_d, self.forward_price(min_d))]

        step = max(1, days_range // num_points)
        result = []

        current = min_d
        while current <= max_d:
            result.append((current, self.forward_price(current)))
            current += timedelta(days=step)

        return result

    def analyze_shape(self) -> CurveShape:
        """
        Analyze the shape of the forward curve.

        Returns:
            CurveShape analysis
        """
        if len(self.points) < 2:
            return CurveShape(
                structure="flat",
                average_slope=0.0,
                front_back_spread=0.0,
            )

        sorted_points = sorted(self.points, key=lambda p: p.time)
        prices = [p.price for p in sorted_points]
        times = [p.time for p in sorted_points]

        # Calculate slopes between consecutive points
        slopes = []
        for i in range(1, len(sorted_points)):
            dt = times[i] - times[i - 1]
            if dt > 0:
                slope = (prices[i] - prices[i - 1]) / dt
                slopes.append(slope)

        avg_slope = np.mean(slopes) if slopes else 0.0

        # Determine structure
        if all(s >= 0 for s in slopes):
            structure = "contango"
        elif all(s <= 0 for s in slopes):
            structure = "backwardation"
        else:
            structure = "mixed"

        # Front-back spread
        front_back = prices[-1] - prices[0]

        # Max contango/backwardation
        max_contango = max(slopes) if slopes else 0.0
        max_backwardation = min(slopes) if slopes else 0.0

        # Find inflection points (where slope changes sign)
        inflection_dates = []
        for i in range(1, len(slopes)):
            if slopes[i] * slopes[i - 1] < 0:
                inflection_dates.append(sorted_points[i].expiry)

        return CurveShape(
            structure=structure,
            average_slope=avg_slope,
            front_back_spread=front_back,
            max_contango=max_contango if max_contango > 0 else 0.0,
            max_backwardation=max_backwardation if max_backwardation < 0 else 0.0,
            inflection_dates=inflection_dates,
        )

    def shift_parallel(self, shift: float) -> "CommodityForwardCurve":
        """
        Create parallel-shifted curve.

        Args:
            shift: Shift amount in price units

        Returns:
            New shifted curve
        """
        shifted_points = [
            CurvePoint(
                time=p.time,
                price=p.price + shift,
                expiry=p.expiry,
                is_interpolated=p.is_interpolated,
            )
            for p in self.points
        ]

        return CommodityForwardCurve(
            commodity=self.commodity,
            reference_date=self.reference_date,
            spot_price=self.spot_price + shift,
            unit=self.unit,
            points=shifted_points,
            interpolation_method=self.interpolation_method,
            extrapolation_method=self.extrapolation_method,
        )

    def shift_percentage(self, pct_shift: float) -> "CommodityForwardCurve":
        """
        Create percentage-shifted curve.

        Args:
            pct_shift: Percentage shift (e.g., 0.10 for +10%)

        Returns:
            New shifted curve
        """
        factor = 1.0 + pct_shift
        shifted_points = [
            CurvePoint(
                time=p.time,
                price=p.price * factor,
                expiry=p.expiry,
                is_interpolated=p.is_interpolated,
            )
            for p in self.points
        ]

        return CommodityForwardCurve(
            commodity=self.commodity,
            reference_date=self.reference_date,
            spot_price=self.spot_price * factor,
            unit=self.unit,
            points=shifted_points,
            interpolation_method=self.interpolation_method,
            extrapolation_method=self.extrapolation_method,
        )

    def _date_to_time(self, d: date) -> float:
        """Convert date to time in years."""
        return (d - self.reference_date).days / 365.0

    def _get_front_price(self) -> float:
        """Get front month price."""
        if not self.points:
            return 0.0
        sorted_points = sorted(self.points, key=lambda p: p.time)
        return sorted_points[0].price

    def _interpolate(self, t: float) -> float:
        """Interpolate price at time t."""
        if not self.points:
            return self.spot_price

        # Build interpolator if needed
        if self._interpolator is None:
            self._build_interpolator()

        # Check bounds
        if t < self.min_time:
            return self._extrapolate_short(t)
        if t > self.max_time:
            return self._extrapolate_long(t)

        # Interpolate
        try:
            if self.interpolation_method == InterpolationMethod.LOG_LINEAR:
                return np.exp(self._interpolator(t))
            return float(self._interpolator(t))
        except (ValueError, IndexError, np.linalg.LinAlgError):
            # Fallback to linear for interpolation failures
            return self._linear_interpolate(t)

    def _build_interpolator(self):
        """Build the interpolation function."""
        if not self.points:
            return

        sorted_points = sorted(self.points, key=lambda p: p.time)
        times = np.array([p.time for p in sorted_points])
        prices = np.array([p.price for p in sorted_points])

        if self.interpolation_method == InterpolationMethod.LINEAR:
            self._interpolator = interpolate.interp1d(
                times, prices, kind='linear', fill_value='extrapolate'
            )
        elif self.interpolation_method == InterpolationMethod.CUBIC_SPLINE:
            if len(times) >= 4:
                self._interpolator = interpolate.CubicSpline(times, prices)
            else:
                self._interpolator = interpolate.interp1d(
                    times, prices, kind='linear', fill_value='extrapolate'
                )
        elif self.interpolation_method == InterpolationMethod.PCHIP:
            self._interpolator = interpolate.PchipInterpolator(times, prices)
        elif self.interpolation_method == InterpolationMethod.MONOTONE_CUBIC:
            self._interpolator = interpolate.PchipInterpolator(times, prices)
        elif self.interpolation_method == InterpolationMethod.LOG_LINEAR:
            log_prices = np.log(np.maximum(prices, 1e-10))
            self._interpolator = interpolate.interp1d(
                times, log_prices, kind='linear', fill_value='extrapolate'
            )
        elif self.interpolation_method == InterpolationMethod.FLAT_FORWARD:
            self._interpolator = interpolate.interp1d(
                times, prices, kind='previous', fill_value='extrapolate'
            )
        else:
            self._interpolator = interpolate.interp1d(
                times, prices, kind='linear', fill_value='extrapolate'
            )

    def _extrapolate_short(self, t: float) -> float:
        """Extrapolate for t < min_time."""
        if self.extrapolation_method == ExtrapolationMethod.NONE:
            raise ValueError(f"Time {t} is before curve start {self.min_time}")

        if self.extrapolation_method == ExtrapolationMethod.FLAT:
            return self._get_front_price()

        # Linear extrapolation using first two points
        if len(self.points) >= 2:
            sorted_points = sorted(self.points, key=lambda p: p.time)
            t0, p0 = sorted_points[0].time, sorted_points[0].price
            t1, p1 = sorted_points[1].time, sorted_points[1].price
            slope = (p1 - p0) / (t1 - t0) if t1 != t0 else 0
            return p0 + slope * (t - t0)

        return self._get_front_price()

    def _extrapolate_long(self, t: float) -> float:
        """Extrapolate for t > max_time."""
        if self.extrapolation_method == ExtrapolationMethod.NONE:
            raise ValueError(f"Time {t} is after curve end {self.max_time}")

        sorted_points = sorted(self.points, key=lambda p: p.time)
        last_price = sorted_points[-1].price

        if self.extrapolation_method == ExtrapolationMethod.FLAT:
            return last_price

        if self.extrapolation_method == ExtrapolationMethod.LINEAR:
            if len(self.points) >= 2:
                t0, p0 = sorted_points[-2].time, sorted_points[-2].price
                t1, p1 = sorted_points[-1].time, sorted_points[-1].price
                slope = (p1 - p0) / (t1 - t0) if t1 != t0 else 0
                return p1 + slope * (t - t1)
            return last_price

        if self.extrapolation_method == ExtrapolationMethod.EXPONENTIAL:
            if len(self.points) >= 2:
                t0, p0 = sorted_points[-2].time, sorted_points[-2].price
                t1, p1 = sorted_points[-1].time, sorted_points[-1].price
                # Validate prices are positive before taking log
                if p0 > 0 and p1 > 0 and t1 != t0:
                    growth_rate = np.log(p1 / p0) / (t1 - t0)
                    return p1 * np.exp(growth_rate * (t - t1))
            return last_price

        return last_price

    def _linear_interpolate(self, t: float) -> float:
        """Simple linear interpolation fallback."""
        sorted_points = sorted(self.points, key=lambda p: p.time)

        for i in range(len(sorted_points) - 1):
            if sorted_points[i].time <= t <= sorted_points[i + 1].time:
                t0, p0 = sorted_points[i].time, sorted_points[i].price
                t1, p1 = sorted_points[i + 1].time, sorted_points[i + 1].price
                if t1 == t0:
                    return p0
                return p0 + (p1 - p0) * (t - t0) / (t1 - t0)

        return sorted_points[-1].price


class ForwardCurveBuilder:
    """
    Builder for commodity forward curves.

    Handles curve construction from futures quotes with
    various options for interpolation, extrapolation, and filtering.

    Example:
        >>> builder = ForwardCurveBuilder()
        >>> curve = builder.build(
        ...     commodity="WTI",
        ...     reference_date=date(2025, 1, 15),
        ...     quotes=quotes,
        ...     interpolation=InterpolationMethod.PCHIP,
        ... )
    """

    def __init__(
        self,
        default_interpolation: InterpolationMethod = InterpolationMethod.CUBIC_SPLINE,
        default_extrapolation: ExtrapolationMethod = ExtrapolationMethod.FLAT,
    ):
        """
        Initialize builder.

        Args:
            default_interpolation: Default interpolation method
            default_extrapolation: Default extrapolation method
        """
        self.default_interpolation = default_interpolation
        self.default_extrapolation = default_extrapolation

    def build(
        self,
        commodity: str,
        reference_date: date,
        quotes: Sequence[ForwardQuote],
        spot_price: Optional[float] = None,
        interpolation: Optional[InterpolationMethod] = None,
        extrapolation: Optional[ExtrapolationMethod] = None,
        filter_expired: bool = True,
        min_volume: float = 0.0,
    ) -> CommodityForwardCurve:
        """
        Build forward curve from quotes.

        Args:
            commodity: Commodity symbol
            reference_date: Curve reference date
            quotes: List of forward/futures quotes
            spot_price: Optional spot price
            interpolation: Interpolation method
            extrapolation: Extrapolation method
            filter_expired: Remove expired contracts
            min_volume: Minimum volume filter

        Returns:
            CommodityForwardCurve
        """
        interp = interpolation or self.default_interpolation
        extrap = extrapolation or self.default_extrapolation

        # Filter quotes
        filtered_quotes = self._filter_quotes(
            quotes, reference_date, filter_expired, min_volume
        )

        # Convert to curve points
        points = []
        for quote in filtered_quotes:
            t = (quote.expiry - reference_date).days / 365.0
            points.append(CurvePoint(
                time=t,
                price=quote.mid_price,
                expiry=quote.expiry,
                is_interpolated=False,
            ))

        # Determine spot price
        if spot_price is None and points:
            # Use nearest future as proxy
            sorted_points = sorted(points, key=lambda p: p.time)
            spot_price = sorted_points[0].price
        elif spot_price is None:
            spot_price = 0.0

        return CommodityForwardCurve(
            commodity=commodity,
            reference_date=reference_date,
            spot_price=spot_price,
            points=points,
            interpolation_method=interp,
            extrapolation_method=extrap,
        )

    def _filter_quotes(
        self,
        quotes: Sequence[ForwardQuote],
        reference_date: date,
        filter_expired: bool,
        min_volume: float,
    ) -> List[ForwardQuote]:
        """Filter quotes based on criteria."""
        filtered = []
        for quote in quotes:
            # Skip expired
            if filter_expired and quote.expiry <= reference_date:
                continue
            # Skip low volume
            if min_volume > 0 and quote.volume < min_volume:
                continue
            # Skip invalid prices
            if quote.price <= 0:
                continue
            filtered.append(quote)
        return filtered


def build_forward_curve(
    commodity: str,
    reference_date: date,
    quotes: Sequence[ForwardQuote],
    spot_price: Optional[float] = None,
    interpolation: InterpolationMethod = InterpolationMethod.CUBIC_SPLINE,
) -> CommodityForwardCurve:
    """
    Convenience function to build a forward curve.

    Args:
        commodity: Commodity symbol
        reference_date: Reference date
        quotes: Forward quotes
        spot_price: Optional spot price
        interpolation: Interpolation method

    Returns:
        CommodityForwardCurve
    """
    builder = ForwardCurveBuilder()
    return builder.build(
        commodity=commodity,
        reference_date=reference_date,
        quotes=quotes,
        spot_price=spot_price,
        interpolation=interpolation,
    )


def create_flat_curve(
    commodity: str,
    reference_date: date,
    price: float,
    max_years: float = 5.0,
) -> CommodityForwardCurve:
    """
    Create a flat forward curve.

    Args:
        commodity: Commodity symbol
        reference_date: Reference date
        price: Flat price level
        max_years: Maximum curve length

    Returns:
        CommodityForwardCurve with flat price
    """
    from datetime import timedelta

    points = [
        CurvePoint(
            time=t,
            price=price,
            expiry=reference_date + timedelta(days=int(t * 365)),
            is_interpolated=True,
        )
        for t in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        if t <= max_years
    ]

    return CommodityForwardCurve(
        commodity=commodity,
        reference_date=reference_date,
        spot_price=price,
        points=points,
        interpolation_method=InterpolationMethod.LINEAR,
        extrapolation_method=ExtrapolationMethod.FLAT,
    )


def create_contango_curve(
    commodity: str,
    reference_date: date,
    spot_price: float,
    annual_contango: float = 0.05,
    max_years: float = 5.0,
) -> CommodityForwardCurve:
    """
    Create a contango curve with constant percentage increase.

    Args:
        commodity: Commodity symbol
        reference_date: Reference date
        spot_price: Spot price
        annual_contango: Annual percentage increase (e.g., 0.05 = 5%)
        max_years: Maximum curve length

    Returns:
        CommodityForwardCurve in contango
    """
    from datetime import timedelta

    points = []
    for t in np.linspace(0.0, max_years, 13):  # Monthly for 5 years
        price = spot_price * np.exp(annual_contango * t)
        points.append(CurvePoint(
            time=t,
            price=price,
            expiry=reference_date + timedelta(days=int(t * 365)),
            is_interpolated=True,
        ))

    return CommodityForwardCurve(
        commodity=commodity,
        reference_date=reference_date,
        spot_price=spot_price,
        points=points,
        interpolation_method=InterpolationMethod.CUBIC_SPLINE,
        extrapolation_method=ExtrapolationMethod.EXPONENTIAL,
    )


def create_backwardation_curve(
    commodity: str,
    reference_date: date,
    spot_price: float,
    annual_backwardation: float = 0.05,
    max_years: float = 5.0,
) -> CommodityForwardCurve:
    """
    Create a backwardation curve with constant percentage decrease.

    Args:
        commodity: Commodity symbol
        reference_date: Reference date
        spot_price: Spot price
        annual_backwardation: Annual percentage decrease (e.g., 0.05 = 5%)
        max_years: Maximum curve length

    Returns:
        CommodityForwardCurve in backwardation
    """
    from datetime import timedelta

    points = []
    for t in np.linspace(0.0, max_years, 13):
        price = spot_price * np.exp(-annual_backwardation * t)
        points.append(CurvePoint(
            time=t,
            price=price,
            expiry=reference_date + timedelta(days=int(t * 365)),
            is_interpolated=True,
        ))

    return CommodityForwardCurve(
        commodity=commodity,
        reference_date=reference_date,
        spot_price=spot_price,
        points=points,
        interpolation_method=InterpolationMethod.CUBIC_SPLINE,
        extrapolation_method=ExtrapolationMethod.EXPONENTIAL,
    )
