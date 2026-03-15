"""
Basis Curve Module.

Provides basis curve construction for commodities:
- Location basis (hub differentials)
- Quality basis (grade differentials)
- Timing basis (delivery period)
- Product basis (crack spreads, etc.)

Key features:
- Basis curve bootstrapping
- Seasonal basis adjustments
- Basis forward modeling
- Integration with benchmark curves

Example:
    >>> from quantpricer.curves.commodity import (
    ...     BasisCurve,
    ...     BasisCurveBuilder,
    ... )
    >>>
    >>> builder = BasisCurveBuilder(
    ...     benchmark_commodity="WTI",
    ...     basis_commodity="Midland",
    ... )
    >>> curve = builder.build(basis_quotes=quotes)
    >>> basis = curve.get_basis(expiry=0.5)

References:
    - Geman "Commodities and Commodity Derivatives"
    - Clewlow & Strickland "Energy Derivatives"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import interp1d

from quantpricer.core.repr import ReprMixin


class BasisType(Enum):
    """Type of basis differential."""
    LOCATION = "location"               # Geographic differential
    QUALITY = "quality"                 # Grade/quality differential
    TIMING = "timing"                   # Delivery timing differential
    PRODUCT = "product"                 # Product differential (e.g., crack)


class BasisQuoteType(Enum):
    """Type of basis quote."""
    ABSOLUTE = "absolute"               # Absolute basis ($/unit)
    PERCENTAGE = "percentage"           # Percentage of benchmark


@dataclass(frozen=True, repr=False)
class BasisQuote(ReprMixin):
    """
    A market quote for basis.
    """
    _repr_fields_compact = ('expiry', 'basis', 'basis_type')

    expiry: float                       # Time to expiry in years
    basis: float                        # Basis value
    quote_type: BasisQuoteType = BasisQuoteType.ABSOLUTE
    basis_type: BasisType = BasisType.LOCATION

    # Optional
    expiry_date: Optional[date] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    volume: float = 0.0


@dataclass(repr=False)
class BasisCurvePoint(ReprMixin):
    """
    A point on the basis curve.
    """
    _repr_fields_compact = ('expiry', 'basis', 'forward_basis')

    expiry: float
    basis: float                        # Absolute basis
    forward_basis: float = 0.0          # Forward basis (accounting for carry)
    benchmark_forward: float = 0.0      # Benchmark forward price
    basis_forward: float = 0.0          # Basis commodity forward

    # Uncertainty
    basis_std: float = 0.0

    # Flags
    is_interpolated: bool = False
    is_extrapolated: bool = False


@dataclass(repr=False)
class BasisCurve(ReprMixin):
    """
    A basis curve representing the differential between two commodities.
    """
    _repr_fields_compact = ('basis_name', 'benchmark', 'reference_date', 'num_points')

    basis_name: str
    benchmark: str                      # Benchmark commodity (e.g., "WTI")
    basis_commodity: str                # Basis commodity (e.g., "Midland")
    basis_type: BasisType
    reference_date: date

    # Curve points
    points: List[BasisCurvePoint] = field(default_factory=list)

    # Interpolator
    _interp: Optional[interp1d] = field(default=None, repr=False)

    @property
    def num_points(self) -> int:
        return len(self.points)

    @property
    def expiries(self) -> List[float]:
        return [p.expiry for p in self.points]

    @property
    def basis_values(self) -> List[float]:
        return [p.basis for p in self.points]

    def build_interpolator(self) -> None:
        """Build interpolator from points."""
        if len(self.points) >= 2:
            expiries = [p.expiry for p in self.points]
            bases = [p.basis for p in self.points]
            self._interp = interp1d(
                expiries, bases,
                kind='linear',
                fill_value='extrapolate',
            )

    def get_basis(self, expiry: float) -> float:
        """
        Get basis at a given expiry.

        Args:
            expiry: Time to expiry in years

        Returns:
            Basis value
        """
        if self._interp is None:
            self.build_interpolator()

        if self._interp is not None:
            return float(self._interp(expiry))

        # Fallback: nearest
        if not self.points:
            return 0.0
        nearest = min(self.points, key=lambda p: abs(p.expiry - expiry))
        return nearest.basis

    def get_forward(
        self,
        expiry: float,
        benchmark_forward: float,
    ) -> float:
        """
        Get forward price for basis commodity.

        Forward = Benchmark_Forward + Basis

        Args:
            expiry: Time to expiry
            benchmark_forward: Benchmark forward price

        Returns:
            Basis commodity forward price
        """
        basis = self.get_basis(expiry)
        return benchmark_forward + basis

    def to_absolute(
        self,
        benchmark_forwards: Dict[float, float],
    ) -> "BasisCurve":
        """
        Convert percentage basis to absolute basis.

        Args:
            benchmark_forwards: Dict of expiry -> benchmark forward

        Returns:
            BasisCurve with absolute basis
        """
        new_points = []
        for p in self.points:
            benchmark = benchmark_forwards.get(p.expiry, 0)
            if isinstance(p.basis, float) and benchmark > 0:
                absolute_basis = p.basis * benchmark / 100
            else:
                absolute_basis = p.basis

            new_points.append(BasisCurvePoint(
                expiry=p.expiry,
                basis=absolute_basis,
                benchmark_forward=benchmark,
                basis_forward=benchmark + absolute_basis,
            ))

        curve = BasisCurve(
            basis_name=self.basis_name,
            benchmark=self.benchmark,
            basis_commodity=self.basis_commodity,
            basis_type=self.basis_type,
            reference_date=self.reference_date,
            points=new_points,
        )
        curve.build_interpolator()
        return curve


@dataclass(repr=False)
class SeasonalBasisAdjustment(ReprMixin):
    """
    Seasonal adjustment for basis curves.
    """
    _repr_fields_compact = ('basis_name', 'dominant_period')

    basis_name: str

    # Monthly adjustments (1-12)
    monthly_adjustments: Dict[int, float] = field(default_factory=dict)

    # Seasonal parameters
    dominant_period: int = 12           # Months
    seasonal_amplitude: float = 0.0

    def get_adjustment(self, month: int) -> float:
        """Get seasonal adjustment for month."""
        return self.monthly_adjustments.get(month, 0.0)

    def apply_to_curve(self, curve: BasisCurve) -> BasisCurve:
        """Apply seasonal adjustments to basis curve."""
        new_points = []

        for p in curve.points:
            # Calculate month from expiry
            expiry_date = curve.reference_date + timedelta(days=int(p.expiry * 365))
            month = expiry_date.month

            adjustment = self.get_adjustment(month)
            adjusted_basis = p.basis + adjustment

            new_points.append(BasisCurvePoint(
                expiry=p.expiry,
                basis=adjusted_basis,
                benchmark_forward=p.benchmark_forward,
                basis_forward=p.benchmark_forward + adjusted_basis,
            ))

        adjusted_curve = BasisCurve(
            basis_name=curve.basis_name,
            benchmark=curve.benchmark,
            basis_commodity=curve.basis_commodity,
            basis_type=curve.basis_type,
            reference_date=curve.reference_date,
            points=new_points,
        )
        adjusted_curve.build_interpolator()
        return adjusted_curve


class BasisCurveBuilder:
    """
    Builder for basis curves.

    Constructs basis curves from market quotes with interpolation
    and optional seasonal adjustments.

    Example:
        >>> builder = BasisCurveBuilder(
        ...     benchmark_commodity="WTI",
        ...     basis_commodity="Midland",
        ...     basis_type=BasisType.LOCATION,
        ... )
        >>>
        >>> quotes = [
        ...     BasisQuote(expiry=0.25, basis=-2.50),
        ...     BasisQuote(expiry=0.5, basis=-2.00),
        ...     BasisQuote(expiry=1.0, basis=-1.50),
        ... ]
        >>>
        >>> curve = builder.build(quotes)
    """

    def __init__(
        self,
        benchmark_commodity: str,
        basis_commodity: str,
        basis_type: BasisType = BasisType.LOCATION,
        basis_name: Optional[str] = None,
    ):
        """
        Initialize builder.

        Args:
            benchmark_commodity: Benchmark commodity (e.g., "WTI")
            basis_commodity: Basis commodity (e.g., "Midland")
            basis_type: Type of basis
            basis_name: Optional name for basis
        """
        self.benchmark = benchmark_commodity
        self.basis_commodity = basis_commodity
        self.basis_type = basis_type
        self.basis_name = basis_name or f"{basis_commodity}-{benchmark_commodity}"

    def build(
        self,
        basis_quotes: Sequence[BasisQuote],
        reference_date: Optional[date] = None,
        benchmark_forwards: Optional[Dict[float, float]] = None,
        interpolation_points: int = 0,
    ) -> BasisCurve:
        """
        Build basis curve from quotes.

        Args:
            basis_quotes: Market basis quotes
            reference_date: Reference date
            benchmark_forwards: Benchmark forward prices (for percentage basis)
            interpolation_points: Additional interpolation points to add

        Returns:
            BasisCurve
        """
        reference_date = reference_date or date.today()

        # Sort quotes by expiry
        sorted_quotes = sorted(basis_quotes, key=lambda q: q.expiry)

        # Build points
        points = []
        for quote in sorted_quotes:
            # Convert percentage to absolute if needed
            if quote.quote_type == BasisQuoteType.PERCENTAGE and benchmark_forwards:
                benchmark = benchmark_forwards.get(quote.expiry, 0)
                absolute_basis = quote.basis * benchmark / 100
            else:
                absolute_basis = quote.basis

            benchmark_fwd = (
                benchmark_forwards.get(quote.expiry, 0)
                if benchmark_forwards else 0
            )

            points.append(BasisCurvePoint(
                expiry=quote.expiry,
                basis=absolute_basis,
                benchmark_forward=benchmark_fwd,
                basis_forward=benchmark_fwd + absolute_basis,
            ))

        # Add interpolation points
        if interpolation_points > 0 and len(points) >= 2:
            min_exp = points[0].expiry
            max_exp = points[-1].expiry

            # Create interpolator from existing points
            expiries = [p.expiry for p in points]
            bases = [p.basis for p in points]
            interp = interp1d(expiries, bases, kind='linear')

            # Add intermediate points
            new_expiries = np.linspace(min_exp, max_exp, interpolation_points)
            for exp in new_expiries:
                if exp not in expiries:
                    basis = float(interp(exp))
                    points.append(BasisCurvePoint(
                        expiry=exp,
                        basis=basis,
                        is_interpolated=True,
                    ))

            points.sort(key=lambda p: p.expiry)

        curve = BasisCurve(
            basis_name=self.basis_name,
            benchmark=self.benchmark,
            basis_commodity=self.basis_commodity,
            basis_type=self.basis_type,
            reference_date=reference_date,
            points=points,
        )
        curve.build_interpolator()

        return curve

    def build_from_prices(
        self,
        benchmark_forwards: Dict[float, float],
        basis_forwards: Dict[float, float],
        reference_date: Optional[date] = None,
    ) -> BasisCurve:
        """
        Build basis curve from forward prices.

        Basis = Basis_Forward - Benchmark_Forward

        Args:
            benchmark_forwards: Benchmark forward prices by expiry
            basis_forwards: Basis commodity forwards by expiry
            reference_date: Reference date

        Returns:
            BasisCurve
        """
        reference_date = reference_date or date.today()

        # Find common expiries
        common_expiries = set(benchmark_forwards.keys()) & set(basis_forwards.keys())

        points = []
        for exp in sorted(common_expiries):
            benchmark_fwd = benchmark_forwards[exp]
            basis_fwd = basis_forwards[exp]
            basis = basis_fwd - benchmark_fwd

            points.append(BasisCurvePoint(
                expiry=exp,
                basis=basis,
                benchmark_forward=benchmark_fwd,
                basis_forward=basis_fwd,
            ))

        curve = BasisCurve(
            basis_name=self.basis_name,
            benchmark=self.benchmark,
            basis_commodity=self.basis_commodity,
            basis_type=self.basis_type,
            reference_date=reference_date,
            points=points,
        )
        curve.build_interpolator()

        return curve


class BasisForwardModel:
    """
    Model for basis forward dynamics.

    Models how basis evolves over time and with benchmark price.
    """

    def __init__(
        self,
        mean_reversion: float = 0.5,
        long_term_basis: float = 0.0,
        volatility: float = 0.3,
        correlation_with_benchmark: float = 0.0,
    ):
        """
        Initialize model.

        Args:
            mean_reversion: Mean reversion speed (kappa)
            long_term_basis: Long-term basis level
            volatility: Basis volatility
            correlation_with_benchmark: Correlation with benchmark moves
        """
        self.kappa = mean_reversion
        self.theta = long_term_basis
        self.sigma = volatility
        self.rho = correlation_with_benchmark

    def forward_basis(
        self,
        current_basis: float,
        time_to_expiry: float,
    ) -> float:
        """
        Calculate expected forward basis.

        E[Basis(T)] = θ + (Basis(0) - θ) × e^(-κT)
        """
        return (
            self.theta +
            (current_basis - self.theta) * np.exp(-self.kappa * time_to_expiry)
        )

    def basis_volatility(
        self,
        time_to_expiry: float,
    ) -> float:
        """
        Calculate basis volatility for given maturity.

        σ_basis(T) = σ × √((1 - e^(-2κT)) / (2κ))
        """
        if self.kappa > 0:
            factor = (1 - np.exp(-2 * self.kappa * time_to_expiry)) / (2 * self.kappa)
            return self.sigma * np.sqrt(factor)
        return self.sigma * np.sqrt(time_to_expiry)

    def simulate_basis_path(
        self,
        current_basis: float,
        dt: float,
        n_steps: int,
        n_paths: int = 1000,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Simulate basis paths using Ornstein-Uhlenbeck.

        Args:
            current_basis: Current basis
            dt: Time step
            n_steps: Number of steps
            n_paths: Number of paths
            seed: Random seed

        Returns:
            Array of shape (n_paths, n_steps + 1)
        """
        rng = np.random.default_rng(seed)

        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = current_basis

        sqrt_dt = np.sqrt(dt)

        for t in range(n_steps):
            dW = rng.standard_normal(n_paths)
            paths[:, t + 1] = (
                paths[:, t] +
                self.kappa * (self.theta - paths[:, t]) * dt +
                self.sigma * sqrt_dt * dW
            )

        return paths


def build_location_basis(
    benchmark: str,
    location: str,
    quotes: Sequence[BasisQuote],
    reference_date: Optional[date] = None,
) -> BasisCurve:
    """
    Convenience function to build location basis curve.

    Args:
        benchmark: Benchmark commodity
        location: Location for basis
        quotes: Basis quotes
        reference_date: Reference date

    Returns:
        BasisCurve
    """
    builder = BasisCurveBuilder(
        benchmark_commodity=benchmark,
        basis_commodity=location,
        basis_type=BasisType.LOCATION,
    )
    return builder.build(quotes, reference_date)


def calculate_basis_from_forwards(
    benchmark_forward: float,
    basis_forward: float,
) -> float:
    """
    Calculate basis from forward prices.

    Args:
        benchmark_forward: Benchmark forward price
        basis_forward: Basis commodity forward price

    Returns:
        Basis (absolute)
    """
    return basis_forward - benchmark_forward
