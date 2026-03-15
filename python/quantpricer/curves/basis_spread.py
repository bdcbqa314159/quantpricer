"""
Basis Spread Curve.

A dedicated curve for representing the term structure of basis spreads
between two floating rate indices or tenors.

The basis spread curve is essential for multi-curve frameworks where
different tenors (3M vs 6M) or indices (SOFR vs FF) trade at different levels.

Key Features:
- First-class curve object with interpolation
- Calibration from market basis swap quotes
- Support for various interpolation methods
- Historical analysis and scenario generation

References:
    - Ametrano & Bianchetti (2013), "Everything You Always Wanted to Know About
      Multiple Interest Rate Curve Bootstrapping But Were Afraid To Ask"
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence, Optional, Callable
from enum import Enum
import math

import numpy as np
from scipy.interpolate import CubicSpline, interp1d

from quantpricer.numerics import get_optimizer
from quantpricer.core.enums import DayCountConvention
from quantpricer.core.conventions import DayCount
from quantpricer.core.logging import get_logger

logger = get_logger(__name__)


class BasisSpreadInterpolation(Enum):
    """Interpolation methods for basis spread curves."""
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"
    FLAT_FORWARD = "flat_forward"
    PCHIP = "pchip"  # Monotonic cubic


@dataclass
class BasisSpreadPoint:
    """A single point on the basis spread curve."""
    time: float  # Time in years
    spread: float  # Spread in decimal (e.g., 0.0005 = 5bp)
    tenor: str = ""  # Original tenor string (e.g., "5Y")

    @property
    def spread_bps(self) -> float:
        """Spread in basis points."""
        return self.spread * 10000


@dataclass
class BasisSpreadCurve:
    """
    Term structure of basis spreads.

    Represents the spread between two floating rate indices or tenors
    across different maturities. For example, the 3M-6M SOFR basis
    term structure.

    The curve stores spreads in decimal form (e.g., 0.0005 for 5bp)
    and provides interpolation for arbitrary maturities.
    """
    reference_date: date
    times: Sequence[float]
    spreads: Sequence[float]
    short_tenor: str = "3M"
    long_tenor: str = "6M"
    interpolation: BasisSpreadInterpolation = BasisSpreadInterpolation.CUBIC_SPLINE
    name: str = ""
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED

    # Private interpolator (set in __post_init__)
    _interpolator: Optional[Callable] = field(default=None, repr=False)

    def __post_init__(self):
        """Initialize interpolator."""
        self._times = np.array(self.times, dtype=float)
        self._spreads = np.array(self.spreads, dtype=float)

        # Validate inputs
        if len(self._spreads) == 0:
            raise ValueError("BasisSpreadCurve requires at least one spread point")
        if len(self._times) != len(self._spreads):
            raise ValueError("times and spreads must have same length")

        # Sort by time
        sort_idx = np.argsort(self._times)
        self._times = self._times[sort_idx]
        self._spreads = self._spreads[sort_idx]

        # Ensure we have t=0 point
        if len(self._times) == 0 or self._times[0] > 0:
            # Extrapolate spread at t=0 (flat from first point)
            self._times = np.concatenate([[0.0], self._times])
            self._spreads = np.concatenate([[self._spreads[0]], self._spreads])

        # Build interpolator
        self._build_interpolator()

        # Set default name
        if not self.name:
            self.name = f"BasisSpread_{self.short_tenor}_{self.long_tenor}"

    def _build_interpolator(self):
        """Build the interpolation function."""
        if len(self._times) < 2:
            # Not enough points for interpolation
            self._interpolator = lambda t: self._spreads[0] if len(self._spreads) > 0 else 0.0
            return

        if self.interpolation == BasisSpreadInterpolation.LINEAR:
            self._interpolator = interp1d(
                self._times,
                self._spreads,
                kind="linear",
                fill_value="extrapolate",
            )

        elif self.interpolation == BasisSpreadInterpolation.CUBIC_SPLINE:
            # Natural cubic spline
            self._interpolator = CubicSpline(
                self._times,
                self._spreads,
                bc_type="natural",
                extrapolate=True,
            )

        elif self.interpolation == BasisSpreadInterpolation.PCHIP:
            # Monotonic cubic (PCHIP)
            from scipy.interpolate import PchipInterpolator
            self._interpolator = PchipInterpolator(
                self._times,
                self._spreads,
                extrapolate=True,
            )

        elif self.interpolation == BasisSpreadInterpolation.FLAT_FORWARD:
            # Piecewise constant (flat forward)
            self._interpolator = interp1d(
                self._times,
                self._spreads,
                kind="previous",
                fill_value="extrapolate",
            )

        else:
            # Default to linear
            self._interpolator = interp1d(
                self._times,
                self._spreads,
                kind="linear",
                fill_value="extrapolate",
            )

    def spread(self, t: float) -> float:
        """
        Get basis spread at time t.

        Args:
            t: Time in years from reference date

        Returns:
            Basis spread in decimal
        """
        if t <= 0:
            return float(self._spreads[0])
        return float(self._interpolator(t))

    def spread_bps(self, t: float) -> float:
        """
        Get basis spread at time t in basis points.

        Args:
            t: Time in years from reference date

        Returns:
            Basis spread in basis points
        """
        return self.spread(t) * 10000

    def spread_at_date(self, target_date: date) -> float:
        """
        Get basis spread at a specific date.

        Args:
            target_date: Target date

        Returns:
            Basis spread in decimal
        """
        t = DayCount.year_fraction(self.reference_date, target_date, self.day_count)
        return self.spread(t)

    def spread_bps_at_date(self, target_date: date) -> float:
        """
        Get basis spread at a specific date in basis points.

        Args:
            target_date: Target date

        Returns:
            Basis spread in basis points
        """
        return self.spread_at_date(target_date) * 10000

    def pillar_points(self) -> list[BasisSpreadPoint]:
        """Get all pillar points."""
        return [
            BasisSpreadPoint(time=t, spread=s)
            for t, s in zip(self._times, self._spreads)
        ]

    def shift_parallel(self, shift_bps: float) -> "BasisSpreadCurve":
        """
        Create a new curve with parallel shift.

        Args:
            shift_bps: Shift in basis points

        Returns:
            New BasisSpreadCurve with shifted spreads
        """
        shift_decimal = shift_bps / 10000
        new_spreads = self._spreads + shift_decimal

        return BasisSpreadCurve(
            reference_date=self.reference_date,
            times=self._times.tolist(),
            spreads=new_spreads.tolist(),
            short_tenor=self.short_tenor,
            long_tenor=self.long_tenor,
            interpolation=self.interpolation,
            name=f"{self.name}_shifted_{shift_bps:+.0f}bp",
        )

    def shift_point(self, time: float, shift_bps: float) -> "BasisSpreadCurve":
        """
        Create a new curve with a single pillar shifted.

        Args:
            time: Pillar time to shift
            shift_bps: Shift in basis points

        Returns:
            New BasisSpreadCurve with one pillar shifted
        """
        shift_decimal = shift_bps / 10000
        new_spreads = self._spreads.copy()

        # Find closest pillar
        idx = np.argmin(np.abs(self._times - time))
        new_spreads[idx] += shift_decimal

        return BasisSpreadCurve(
            reference_date=self.reference_date,
            times=self._times.tolist(),
            spreads=new_spreads.tolist(),
            short_tenor=self.short_tenor,
            long_tenor=self.long_tenor,
            interpolation=self.interpolation,
            name=f"{self.name}_bumped_{time:.1f}Y",
        )

    def average_spread(self, t_start: float = 0.0, t_end: float = None) -> float:
        """
        Calculate average spread over a period.

        Args:
            t_start: Start time
            t_end: End time (default: max pillar time)

        Returns:
            Average spread in decimal
        """
        if t_end is None:
            t_end = self._times[-1]

        # Numerical integration
        n_points = 100
        times = np.linspace(t_start, t_end, n_points)
        spreads = [self.spread(t) for t in times]

        return np.mean(spreads)

    def average_spread_bps(self, t_start: float = 0.0, t_end: float = None) -> float:
        """Calculate average spread in basis points."""
        return self.average_spread(t_start, t_end) * 10000

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame({
            "Time (Years)": self._times,
            "Spread (bps)": self._spreads * 10000,
            "Spread (decimal)": self._spreads,
        })

    @classmethod
    def from_bps(
        cls,
        reference_date: date,
        times: Sequence[float],
        spreads_bps: Sequence[float],
        short_tenor: str = "3M",
        long_tenor: str = "6M",
        interpolation: BasisSpreadInterpolation = BasisSpreadInterpolation.CUBIC_SPLINE,
        name: str = "",
    ) -> "BasisSpreadCurve":
        """
        Create curve from spreads in basis points.

        Args:
            reference_date: Curve date
            times: Pillar times in years
            spreads_bps: Spreads in basis points
            short_tenor: Short tenor description
            long_tenor: Long tenor description
            interpolation: Interpolation method
            name: Curve name

        Returns:
            BasisSpreadCurve
        """
        spreads = [s / 10000 for s in spreads_bps]
        return cls(
            reference_date=reference_date,
            times=times,
            spreads=spreads,
            short_tenor=short_tenor,
            long_tenor=long_tenor,
            interpolation=interpolation,
            name=name,
        )

    @classmethod
    def flat(
        cls,
        reference_date: date,
        spread_bps: float,
        max_maturity: float = 30.0,
        short_tenor: str = "3M",
        long_tenor: str = "6M",
    ) -> "BasisSpreadCurve":
        """
        Create a flat basis spread curve.

        Args:
            reference_date: Curve date
            spread_bps: Flat spread in basis points
            max_maturity: Maximum maturity in years
            short_tenor: Short tenor description
            long_tenor: Long tenor description

        Returns:
            Flat BasisSpreadCurve
        """
        times = [0.0, max_maturity]
        spreads_bps = [spread_bps, spread_bps]
        return cls.from_bps(
            reference_date=reference_date,
            times=times,
            spreads_bps=spreads_bps,
            short_tenor=short_tenor,
            long_tenor=long_tenor,
            interpolation=BasisSpreadInterpolation.LINEAR,
            name=f"Flat_{spread_bps:.1f}bp",
        )

    def __repr__(self) -> str:
        avg_spread = self.average_spread_bps()
        return (
            f"BasisSpreadCurve({self.short_tenor} vs {self.long_tenor}, "
            f"avg={avg_spread:.1f}bp, pillars={len(self._times)})"
        )


def calibrate_basis_spread_curve(
    reference_date: date,
    market_quotes: dict[str, float],
    short_tenor: str = "3M",
    long_tenor: str = "6M",
    interpolation: BasisSpreadInterpolation = BasisSpreadInterpolation.CUBIC_SPLINE,
    smoothing_weight: float = 0.0,
) -> BasisSpreadCurve:
    """
    Calibrate a basis spread curve from market quotes.

    Args:
        reference_date: Curve date
        market_quotes: Dict of tenor -> spread in bps (e.g., {"1Y": 5.0, "5Y": 4.0})
        short_tenor: Short tenor description
        long_tenor: Long tenor description
        interpolation: Interpolation method
        smoothing_weight: Weight for smoothness penalty (0 = exact fit)

    Returns:
        Calibrated BasisSpreadCurve
    """
    from quantpricer.core.repr import parse_tenor

    # Parse tenors to times
    times = []
    spreads_bps = []

    for tenor, spread in sorted(market_quotes.items(), key=lambda x: parse_tenor(x[0])):
        if not np.isfinite(spread):
            raise ValueError(f"Invalid spread value for {tenor}: {spread}")
        t = parse_tenor(tenor)
        if t <= 0:
            raise ValueError(f"Invalid tenor time {t} for {tenor}")
        times.append(t)
        spreads_bps.append(spread)

    if smoothing_weight == 0.0:
        # Exact fit - just create curve from quotes
        return BasisSpreadCurve.from_bps(
            reference_date=reference_date,
            times=times,
            spreads_bps=spreads_bps,
            short_tenor=short_tenor,
            long_tenor=long_tenor,
            interpolation=interpolation,
        )

    # With smoothing - optimize for smoothness while fitting quotes
    def objective(spreads: np.ndarray) -> float:
        # Fit error
        fit_error = np.sum((spreads - np.array(spreads_bps)) ** 2)

        # Smoothness penalty (second derivative)
        if len(spreads) > 2:
            d2 = np.diff(spreads, 2)
            smoothness = np.sum(d2 ** 2)
        else:
            smoothness = 0.0

        return fit_error + smoothing_weight * smoothness

    # Optimize using protocol-based optimizer
    optimizer = get_optimizer("lbfgsb")
    result = optimizer.minimize(
        objective,
        x0=np.array(spreads_bps),
    )

    return BasisSpreadCurve.from_bps(
        reference_date=reference_date,
        times=times,
        spreads_bps=result.x.tolist(),
        short_tenor=short_tenor,
        long_tenor=long_tenor,
        interpolation=interpolation,
        name="Calibrated",
    )


def implied_basis_spread_curve(
    reference_date: date,
    short_tenor_curve,  # DiscountCurve
    long_tenor_curve,  # DiscountCurve
    discount_curve,  # DiscountCurve
    maturities: Sequence[float] = None,
    short_tenor: str = "3M",
    long_tenor: str = "6M",
) -> BasisSpreadCurve:
    """
    Calculate implied basis spread curve from two projection curves.

    For each maturity, calculates the par basis spread that would
    make a basis swap fair value.

    Args:
        reference_date: Curve date
        short_tenor_curve: Short tenor projection curve
        long_tenor_curve: Long tenor projection curve
        discount_curve: OIS discount curve
        maturities: Maturities to calculate (default: standard tenors)
        short_tenor: Short tenor description
        long_tenor: Long tenor description

    Returns:
        Implied BasisSpreadCurve
    """
    from quantpricer.engine.pricing.rates.vanilla.basis_swap_pricer import calculate_tenor_basis
    from dateutil.relativedelta import relativedelta

    if maturities is None:
        maturities = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]

    times = []
    spreads_bps = []

    # Parse tenor months
    short_months = int(short_tenor.replace("M", ""))
    long_months = int(long_tenor.replace("M", ""))

    for t in maturities:
        try:
            termination = reference_date + relativedelta(years=int(t), months=int((t % 1) * 12))
            basis_bps = calculate_tenor_basis(
                discount_curve=discount_curve,
                short_tenor_curve=short_tenor_curve,
                long_tenor_curve=long_tenor_curve,
                effective_date=reference_date,
                termination_date=termination,
                short_tenor_months=short_months,
                long_tenor_months=long_months,
            )
            times.append(t)
            spreads_bps.append(basis_bps)
        except (ValueError, ZeroDivisionError) as e:
            # Log and skip points that fail to calculate
            logger.debug(f"Skipping maturity {t}Y in basis spread calculation: {e}")

    return BasisSpreadCurve.from_bps(
        reference_date=reference_date,
        times=times,
        spreads_bps=spreads_bps,
        short_tenor=short_tenor,
        long_tenor=long_tenor,
        interpolation=BasisSpreadInterpolation.CUBIC_SPLINE,
        name="Implied",
    )


@dataclass
class BasisSpreadScenario:
    """A scenario for basis spread analysis."""
    name: str
    curve: BasisSpreadCurve
    description: str = ""


def generate_basis_scenarios(
    base_curve: BasisSpreadCurve,
    parallel_shifts: Sequence[float] = (-10, -5, 0, 5, 10),
    steepening_shifts: Sequence[float] = (-5, 0, 5),
) -> list[BasisSpreadScenario]:
    """
    Generate basis spread scenarios for stress testing.

    Args:
        base_curve: Base basis spread curve
        parallel_shifts: Parallel shift scenarios in bps
        steepening_shifts: Steepening/flattening scenarios in bps

    Returns:
        List of BasisSpreadScenario
    """
    scenarios = []

    # Base case
    scenarios.append(BasisSpreadScenario(
        name="Base",
        curve=base_curve,
        description="Current market levels",
    ))

    # Parallel shifts
    for shift in parallel_shifts:
        if shift == 0:
            continue
        direction = "wider" if shift > 0 else "tighter"
        scenarios.append(BasisSpreadScenario(
            name=f"Parallel {shift:+.0f}bp",
            curve=base_curve.shift_parallel(shift),
            description=f"Basis spreads {abs(shift):.0f}bp {direction} across all tenors",
        ))

    # Steepening/flattening
    if len(base_curve._times) == 0:
        raise ValueError("Cannot generate scenarios for empty curve")
    max_t = base_curve._times[-1]
    if max_t <= 0:
        raise ValueError("Curve has no positive time points")

    for shift in steepening_shifts:
        if shift == 0:
            continue

        # Steepen: short end tighter, long end wider
        new_spreads = []
        for t, s in zip(base_curve._times, base_curve._spreads):
            # Linear steepening: -shift at t=0, +shift at max_t
            adjustment = shift * (2 * t / max_t - 1) / 10000
            new_spreads.append(s + adjustment)

        direction = "Steepen" if shift > 0 else "Flatten"
        steep_curve = BasisSpreadCurve(
            reference_date=base_curve.reference_date,
            times=base_curve._times.tolist(),
            spreads=new_spreads,
            short_tenor=base_curve.short_tenor,
            long_tenor=base_curve.long_tenor,
            interpolation=base_curve.interpolation,
            name=f"{direction}_{abs(shift):.0f}bp",
        )

        scenarios.append(BasisSpreadScenario(
            name=f"{direction} {abs(shift):.0f}bp",
            curve=steep_curve,
            description=f"Curve {direction.lower()}s by {abs(shift):.0f}bp from short to long end",
        ))

    return scenarios


@dataclass
class HistoricalBasisAnalysis:
    """Results of historical basis spread analysis."""
    current_spread: float  # Current spread in bps
    historical_mean: float  # Historical mean in bps
    historical_std: float  # Historical std dev in bps
    percentile: float  # Current spread percentile
    z_score: float  # Z-score vs history
    min_spread: float
    max_spread: float
    tenor: str


def analyze_historical_basis(
    current_spreads: dict[str, float],
    historical_data: dict[str, Sequence[float]],
) -> dict[str, HistoricalBasisAnalysis]:
    """
    Analyze current basis spreads vs historical distribution.

    Args:
        current_spreads: Dict of tenor -> current spread in bps
        historical_data: Dict of tenor -> historical spreads (list of bps)

    Returns:
        Dict of tenor -> HistoricalBasisAnalysis
    """
    from scipy import stats

    results = {}

    for tenor, current in current_spreads.items():
        if tenor not in historical_data or len(historical_data[tenor]) < 2:
            continue

        history = np.array(historical_data[tenor])
        mean = np.mean(history)
        std = np.std(history)

        if std > 0:
            z_score = (current - mean) / std
            percentile = stats.percentileofscore(history, current)
        else:
            z_score = 0.0
            percentile = 50.0

        results[tenor] = HistoricalBasisAnalysis(
            current_spread=current,
            historical_mean=mean,
            historical_std=std,
            percentile=percentile,
            z_score=z_score,
            min_spread=np.min(history),
            max_spread=np.max(history),
            tenor=tenor,
        )

    return results
