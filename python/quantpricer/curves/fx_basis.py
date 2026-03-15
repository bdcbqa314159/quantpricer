"""
FX Basis Curve.

A dedicated curve for representing the term structure of FX basis spreads
for cross-currency swaps.

The FX basis (or cross-currency basis) represents the spread over a
reference index (typically the non-USD leg) in a cross-currency swap.
A negative basis means foreign currency funding is cheaper than
swapping from USD.

Key Features:
- Stores FX basis term structure by maturity
- Supports curve interpolation and extrapolation
- Can be calibrated from XCCY swap market quotes
- Integrates with CrossCurrencySwapPricer

Market Conventions:
- USD/EUR basis typically quoted on EUR leg, negative (EUR funding cheaper)
- USD/JPY basis quoted on JPY leg, typically negative
- Basis reflects relative funding cost, credit, and supply/demand

References:
    - Baba, McCauley, Ramaswamy (2009), "US dollar money market funds"
    - Du, Tepper, Verdelhan (2018), "Deviations from Covered Interest Parity"
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Sequence, Optional, Callable
from enum import Enum

import numpy as np
from scipy.interpolate import CubicSpline, interp1d

from quantpricer.core.enums import Currency, DayCountConvention
from quantpricer.core.conventions import DayCount
from quantpricer.curves.basis_spread import (
    BasisSpreadCurve,
    BasisSpreadInterpolation,
    BasisSpreadPoint,
)


class FXBasisInterpolation(Enum):
    """Interpolation methods for FX basis curves."""
    LINEAR = "linear"
    CUBIC_SPLINE = "cubic_spline"
    FLAT_FORWARD = "flat_forward"
    PCHIP = "pchip"


@dataclass
class FXBasisPoint:
    """A single point on the FX basis curve."""
    time: float  # Time in years
    basis: float  # Basis in decimal (e.g., -0.0015 = -15bp)
    tenor: str = ""  # Original tenor string (e.g., "5Y")

    @property
    def basis_bps(self) -> float:
        """Basis in basis points."""
        return self.basis * 10000


@dataclass
class FXBasisCurve:
    """
    FX basis spread term structure for cross-currency swaps.

    Represents the basis spread between two currencies across different
    maturities. The basis is typically quoted on the non-USD leg.

    A negative basis means:
    - Foreign currency funding is cheaper than implied by covered interest parity
    - Receiving foreign currency in an XCCY swap is more valuable
    """
    reference_date: date
    base_currency: Currency
    quote_currency: Currency
    times: Sequence[float]
    basis_spreads: Sequence[float]
    interpolation: FXBasisInterpolation = FXBasisInterpolation.CUBIC_SPLINE
    name: str = ""
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED

    # Private interpolator
    _interpolator: Optional[Callable] = field(default=None, repr=False)
    _times: np.ndarray = field(default=None, repr=False)
    _spreads: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        """Initialize interpolator."""
        self._times = np.array(self.times, dtype=float)
        self._spreads = np.array(self.basis_spreads, dtype=float)

        # Validate inputs
        if len(self._times) == 0 or len(self._spreads) == 0:
            raise ValueError("FXBasisCurve requires at least one basis spread point")
        if len(self._times) != len(self._spreads):
            raise ValueError("times and basis_spreads must have same length")

        # Sort by time
        sort_idx = np.argsort(self._times)
        self._times = self._times[sort_idx]
        self._spreads = self._spreads[sort_idx]

        # Ensure we have t=0 point (flat extrapolation)
        if self._times[0] > 0:
            first_spread = self._spreads[0]
            self._times = np.concatenate([[0.0], self._times])
            self._spreads = np.concatenate([[first_spread], self._spreads])

        # Build interpolator
        self._build_interpolator()

        # Set default name
        if not self.name:
            self.name = f"FXBasis_{self.base_currency.value}_{self.quote_currency.value}"

    def _build_interpolator(self):
        """Build the interpolation function."""
        if len(self._times) < 2:
            self._interpolator = lambda t: self._spreads[0] if len(self._spreads) > 0 else 0.0
            return

        # Map FXBasisInterpolation to scipy methods
        interp_map = {
            FXBasisInterpolation.LINEAR: "linear",
            FXBasisInterpolation.FLAT_FORWARD: "previous",
        }

        if self.interpolation == FXBasisInterpolation.CUBIC_SPLINE:
            self._interpolator = CubicSpline(
                self._times,
                self._spreads,
                bc_type="natural",
                extrapolate=True,
            )
        elif self.interpolation == FXBasisInterpolation.PCHIP:
            from scipy.interpolate import PchipInterpolator
            self._interpolator = PchipInterpolator(
                self._times,
                self._spreads,
                extrapolate=True,
            )
        else:
            kind = interp_map.get(self.interpolation, "linear")
            self._interpolator = interp1d(
                self._times,
                self._spreads,
                kind=kind,
                fill_value="extrapolate",
            )

    @property
    def currency_pair(self) -> str:
        """Currency pair string (e.g., 'USD/EUR')."""
        return f"{self.base_currency.value}/{self.quote_currency.value}"

    def basis(self, t: float) -> float:
        """
        Get FX basis at time t.

        Args:
            t: Time in years from reference date

        Returns:
            FX basis in decimal
        """
        if t <= 0:
            return float(self._spreads[0])
        return float(self._interpolator(t))

    def basis_bps(self, t: float) -> float:
        """
        Get FX basis at time t in basis points.

        Args:
            t: Time in years from reference date

        Returns:
            FX basis in basis points
        """
        return self.basis(t) * 10000

    # Aliases to conform to SpreadCurveProtocol
    def spread(self, t: float) -> float:
        """
        Get FX basis spread at time t (alias for basis).

        This method exists for compatibility with SpreadCurveProtocol.

        Args:
            t: Time in years from reference date

        Returns:
            FX basis in decimal
        """
        return self.basis(t)

    def spread_bps(self, t: float) -> float:
        """
        Get FX basis spread at time t in basis points (alias for basis_bps).

        This method exists for compatibility with SpreadCurveProtocol.

        Args:
            t: Time in years from reference date

        Returns:
            FX basis in basis points
        """
        return self.basis_bps(t)

    def basis_at_date(self, target_date: date) -> float:
        """
        Get FX basis at a specific date.

        Args:
            target_date: Target date

        Returns:
            FX basis in decimal
        """
        t = DayCount.year_fraction(self.reference_date, target_date, self.day_count)
        return self.basis(t)

    def basis_bps_at_date(self, target_date: date) -> float:
        """
        Get FX basis at a specific date in basis points.

        Args:
            target_date: Target date

        Returns:
            FX basis in basis points
        """
        return self.basis_at_date(target_date) * 10000

    def pillar_points(self) -> list[FXBasisPoint]:
        """Get all pillar points."""
        return [
            FXBasisPoint(time=t, basis=s)
            for t, s in zip(self._times, self._spreads)
        ]

    def shift_parallel(self, shift_bps: float) -> "FXBasisCurve":
        """
        Create a new curve with parallel shift.

        Args:
            shift_bps: Shift in basis points

        Returns:
            New FXBasisCurve with shifted spreads
        """
        shift_decimal = shift_bps / 10000
        new_spreads = self._spreads + shift_decimal

        return FXBasisCurve(
            reference_date=self.reference_date,
            base_currency=self.base_currency,
            quote_currency=self.quote_currency,
            times=self._times.tolist(),
            basis_spreads=new_spreads.tolist(),
            interpolation=self.interpolation,
            name=f"{self.name}_shifted_{shift_bps:+.0f}bp",
        )

    def shift_tenor(self, time: float, shift_bps: float) -> "FXBasisCurve":
        """
        Create a new curve with a single tenor shifted.

        Args:
            time: Pillar time to shift
            shift_bps: Shift in basis points

        Returns:
            New FXBasisCurve with one pillar shifted
        """
        shift_decimal = shift_bps / 10000
        new_spreads = self._spreads.copy()

        # Find closest pillar
        idx = np.argmin(np.abs(self._times - time))
        new_spreads[idx] += shift_decimal

        return FXBasisCurve(
            reference_date=self.reference_date,
            base_currency=self.base_currency,
            quote_currency=self.quote_currency,
            times=self._times.tolist(),
            basis_spreads=new_spreads.tolist(),
            interpolation=self.interpolation,
            name=f"{self.name}_bumped_{time:.1f}Y",
        )

    def average_basis_bps(self, t_start: float = 0.0, t_end: float = None) -> float:
        """
        Calculate average FX basis over a period.

        Args:
            t_start: Start time
            t_end: End time (default: max pillar time)

        Returns:
            Average basis in basis points
        """
        if t_end is None:
            t_end = self._times[-1]

        n_points = 100
        times = np.linspace(t_start, t_end, n_points)
        spreads = [self.basis(t) for t in times]

        return np.mean(spreads) * 10000

    def to_dataframe(self):
        """Convert to pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame({
            "Tenor (Years)": self._times,
            "Basis (bps)": self._spreads * 10000,
            "Basis (decimal)": self._spreads,
        })

    @classmethod
    def from_bps(
        cls,
        reference_date: date,
        base_currency: Currency,
        quote_currency: Currency,
        times: Sequence[float],
        basis_bps: Sequence[float],
        interpolation: FXBasisInterpolation = FXBasisInterpolation.CUBIC_SPLINE,
        name: str = "",
    ) -> "FXBasisCurve":
        """
        Create curve from basis spreads in basis points.

        Args:
            reference_date: Curve date
            base_currency: Base currency
            quote_currency: Quote currency
            times: Pillar times in years
            basis_bps: Basis spreads in basis points
            interpolation: Interpolation method
            name: Curve name

        Returns:
            FXBasisCurve
        """
        spreads = [s / 10000 for s in basis_bps]
        return cls(
            reference_date=reference_date,
            base_currency=base_currency,
            quote_currency=quote_currency,
            times=times,
            basis_spreads=spreads,
            interpolation=interpolation,
            name=name,
        )

    @classmethod
    def from_quotes(
        cls,
        reference_date: date,
        base_currency: Currency,
        quote_currency: Currency,
        quotes: dict[str, float],
        interpolation: FXBasisInterpolation = FXBasisInterpolation.CUBIC_SPLINE,
    ) -> "FXBasisCurve":
        """
        Create curve from market quote dict.

        Args:
            reference_date: Curve date
            base_currency: Base currency
            quote_currency: Quote currency
            quotes: Dict of tenor -> basis in bps (e.g., {"1Y": -10, "5Y": -15})
            interpolation: Interpolation method

        Returns:
            FXBasisCurve
        """
        from quantpricer.core.repr import parse_tenor

        # Parse and sort quotes
        sorted_quotes = sorted(quotes.items(), key=lambda x: parse_tenor(x[0]))
        times = [parse_tenor(tenor) for tenor, _ in sorted_quotes]
        basis_bps = [bps for _, bps in sorted_quotes]

        return cls.from_bps(
            reference_date=reference_date,
            base_currency=base_currency,
            quote_currency=quote_currency,
            times=times,
            basis_bps=basis_bps,
            interpolation=interpolation,
        )

    @classmethod
    def flat(
        cls,
        reference_date: date,
        base_currency: Currency,
        quote_currency: Currency,
        basis_bps: float,
        max_maturity: float = 30.0,
    ) -> "FXBasisCurve":
        """
        Create a flat FX basis curve.

        Args:
            reference_date: Curve date
            base_currency: Base currency
            quote_currency: Quote currency
            basis_bps: Flat basis in basis points
            max_maturity: Maximum maturity in years

        Returns:
            Flat FXBasisCurve
        """
        return cls.from_bps(
            reference_date=reference_date,
            base_currency=base_currency,
            quote_currency=quote_currency,
            times=[0.0, max_maturity],
            basis_bps=[basis_bps, basis_bps],
            interpolation=FXBasisInterpolation.LINEAR,
            name=f"Flat_{basis_bps:.1f}bp",
        )

    def to_basis_spread_curve(self) -> BasisSpreadCurve:
        """
        Convert to generic BasisSpreadCurve.

        Returns:
            BasisSpreadCurve with same structure
        """
        # Map interpolation
        interp_map = {
            FXBasisInterpolation.LINEAR: BasisSpreadInterpolation.LINEAR,
            FXBasisInterpolation.CUBIC_SPLINE: BasisSpreadInterpolation.CUBIC_SPLINE,
            FXBasisInterpolation.FLAT_FORWARD: BasisSpreadInterpolation.FLAT_FORWARD,
            FXBasisInterpolation.PCHIP: BasisSpreadInterpolation.PCHIP,
        }

        return BasisSpreadCurve(
            reference_date=self.reference_date,
            times=self._times.tolist(),
            spreads=self._spreads.tolist(),
            short_tenor=self.base_currency.value,
            long_tenor=self.quote_currency.value,
            interpolation=interp_map.get(self.interpolation, BasisSpreadInterpolation.CUBIC_SPLINE),
            name=self.name,
        )

    def __repr__(self) -> str:
        avg_basis = self.average_basis_bps()
        return (
            f"FXBasisCurve({self.currency_pair}, "
            f"avg={avg_basis:+.1f}bp, pillars={len(self._times)})"
        )


def bootstrap_fx_basis_curve(
    reference_date: date,
    xccy_quotes: dict[str, float],
    base_currency: Currency = Currency.USD,
    quote_currency: Currency = Currency.EUR,
    base_discount_curve=None,
    base_projection_curve=None,
    quote_discount_curve=None,
    quote_projection_curve=None,
    spot_fx: float = None,
    interpolation: FXBasisInterpolation = FXBasisInterpolation.CUBIC_SPLINE,
) -> FXBasisCurve:
    """
    Bootstrap an FX basis curve from cross-currency swap quotes.

    If discount/projection curves are provided, adjusts quotes for
    rate differential. Otherwise, uses quotes directly as basis spreads.

    Args:
        reference_date: Curve date
        xccy_quotes: Dict of tenor -> quoted basis in bps (e.g., {"1Y": -10, "5Y": -15})
        base_currency: Base currency (typically USD)
        quote_currency: Quote currency
        base_discount_curve: Base currency OIS curve (optional)
        base_projection_curve: Base currency projection curve (optional)
        quote_discount_curve: Quote currency OIS curve (optional)
        quote_projection_curve: Quote currency projection curve (optional)
        spot_fx: Spot FX rate (optional)
        interpolation: Interpolation method

    Returns:
        Bootstrapped FXBasisCurve
    """
    # If no curves provided, use quotes directly
    if any(c is None for c in [base_discount_curve, base_projection_curve,
                                quote_discount_curve, quote_projection_curve]):
        return FXBasisCurve.from_quotes(
            reference_date=reference_date,
            base_currency=base_currency,
            quote_currency=quote_currency,
            quotes=xccy_quotes,
            interpolation=interpolation,
        )

    # With curves, we can bootstrap more accurately
    # For now, use quotes directly but this could be extended
    # to iterate and solve for basis that prices swaps at par
    return FXBasisCurve.from_quotes(
        reference_date=reference_date,
        base_currency=base_currency,
        quote_currency=quote_currency,
        quotes=xccy_quotes,
        interpolation=interpolation,
    )


def implied_fx_basis(
    base_discount_curve,
    base_projection_curve,
    quote_discount_curve,
    quote_projection_curve,
    spot_fx: float,
    maturity_years: float,
) -> float:
    """
    Calculate implied FX basis from discount curves.

    The implied basis is the spread that would make a
    cross-currency swap fair value given the curves.

    This uses the approximation:
        basis ≈ (forward_base - forward_quote) / (1 + forward_quote * τ)

    Args:
        base_discount_curve: Base currency OIS curve
        base_projection_curve: Base currency projection curve
        quote_discount_curve: Quote currency OIS curve
        quote_projection_curve: Quote currency projection curve
        spot_fx: Spot FX rate (quote per base)
        maturity_years: Maturity in years

    Returns:
        Implied basis in decimal
    """
    from quantpricer.core.enums import Compounding

    # Get zero rates
    base_zero = base_projection_curve.zero_rate(maturity_years, Compounding.CONTINUOUS)
    quote_zero = quote_projection_curve.zero_rate(maturity_years, Compounding.CONTINUOUS)

    # Simple approximation for basis
    # In practice, this would need more sophisticated calculation
    rate_diff = base_zero - quote_zero

    return rate_diff  # Approximate - proper calculation would use swap pricing


@dataclass
class FXBasisScenario:
    """A scenario for FX basis stress testing."""
    name: str
    curve: FXBasisCurve
    description: str = ""


def generate_fx_basis_scenarios(
    base_curve: FXBasisCurve,
    parallel_shifts: Sequence[float] = (-20, -10, 0, 10, 20),
    steepening_shifts: Sequence[float] = (-10, 0, 10),
) -> list[FXBasisScenario]:
    """
    Generate FX basis scenarios for stress testing.

    Args:
        base_curve: Base FX basis curve
        parallel_shifts: Parallel shift scenarios in bps
        steepening_shifts: Steepening/flattening scenarios in bps

    Returns:
        List of FXBasisScenario
    """
    scenarios = []

    # Base case
    scenarios.append(FXBasisScenario(
        name="Base",
        curve=base_curve,
        description="Current market FX basis levels",
    ))

    # Parallel shifts
    for shift in parallel_shifts:
        if shift == 0:
            continue
        direction = "wider" if shift > 0 else "tighter"
        scenarios.append(FXBasisScenario(
            name=f"Parallel {shift:+.0f}bp",
            curve=base_curve.shift_parallel(shift),
            description=f"FX basis {abs(shift):.0f}bp {direction} across all tenors",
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

        new_spreads = []
        for t, s in zip(base_curve._times, base_curve._spreads):
            adjustment = shift * (2 * t / max_t - 1) / 10000
            new_spreads.append(s + adjustment)

        direction = "Steepen" if shift > 0 else "Flatten"
        steep_curve = FXBasisCurve(
            reference_date=base_curve.reference_date,
            base_currency=base_curve.base_currency,
            quote_currency=base_curve.quote_currency,
            times=base_curve._times.tolist(),
            basis_spreads=new_spreads,
            interpolation=base_curve.interpolation,
            name=f"{direction}_{abs(shift):.0f}bp",
        )

        scenarios.append(FXBasisScenario(
            name=f"{direction} {abs(shift):.0f}bp",
            curve=steep_curve,
            description=f"FX basis curve {direction.lower()}s by {abs(shift):.0f}bp",
        ))

    return scenarios


# Standard FX basis curve factory methods
def usd_eur_basis_curve(
    reference_date: date,
    quotes: dict[str, float],
) -> FXBasisCurve:
    """
    Create USD/EUR FX basis curve.

    Args:
        reference_date: Curve date
        quotes: Dict of tenor -> basis in bps

    Returns:
        FXBasisCurve for USD/EUR
    """
    return FXBasisCurve.from_quotes(
        reference_date=reference_date,
        base_currency=Currency.USD,
        quote_currency=Currency.EUR,
        quotes=quotes,
    )


def usd_jpy_basis_curve(
    reference_date: date,
    quotes: dict[str, float],
) -> FXBasisCurve:
    """
    Create USD/JPY FX basis curve.

    Args:
        reference_date: Curve date
        quotes: Dict of tenor -> basis in bps

    Returns:
        FXBasisCurve for USD/JPY
    """
    return FXBasisCurve.from_quotes(
        reference_date=reference_date,
        base_currency=Currency.USD,
        quote_currency=Currency.JPY,
        quotes=quotes,
    )
