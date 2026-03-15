"""
Greeks data structures for derivatives pricing.

Provides standardized data classes to represent Greek sensitivities
across different instrument types and pricing models.

This module contains:
- Greeks: Standard Greeks container for vanilla derivatives
- FXGreeks: Extended Greeks for FX options
- RatesGreeks: Greeks for interest rate derivatives
- Helper functions for portfolio aggregation and hedging

For computing Greeks, use quantpricer.engine.risk.greeks:
    >>> from quantpricer.core_engine.engine.risk.greeks import compute_vanilla_greeks, compute_credit_greeks

Usage:
    >>> from quantpricer.core.greeks import Greeks
    >>>
    >>> # Create Greeks from computed values
    >>> greeks = Greeks(delta=0.55, gamma=0.02, vega=15.3, theta=-0.05, rho=0.12)
    >>>
    >>> # Portfolio aggregation
    >>> from quantpricer.core.greeks import aggregate_greeks
    >>> portfolio_greeks = aggregate_greeks([greeks1, greeks2], weights=[1.0, 0.5])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple, runtime_checkable

from quantpricer.core.repr import ReprMixin


# =============================================================================
# Cross-Gamma Support
# =============================================================================

@dataclass
class CrossGamma:
    """
    Cross-gamma (correlation gamma) between two assets.

    Cross-gamma measures how the delta with respect to one asset
    changes as the price of another asset changes.

    For a portfolio with exposures to multiple correlated assets,
    cross-gammas are essential for accurate P&L attribution.

    Attributes:
        asset1: Identifier for the first asset
        asset2: Identifier for the second asset
        value: The cross-gamma value (d²V / dS1 dS2)

    Example:
        >>> # Cross-gamma between EUR/USD and GBP/USD spots
        >>> cg = CrossGamma("EUR/USD", "GBP/USD", 0.0015)
    """
    asset1: str
    asset2: str
    value: float

    def __post_init__(self):
        # Ensure canonical ordering (asset1 < asset2 lexicographically)
        if self.asset1 > self.asset2:
            self.asset1, self.asset2 = self.asset2, self.asset1

    @property
    def key(self) -> Tuple[str, str]:
        """Return the asset pair as a tuple key."""
        return (self.asset1, self.asset2)

    def __repr__(self) -> str:
        return f"CrossGamma({self.asset1}/{self.asset2}={self.value:.6f})"


@dataclass
class CrossGammaMatrix:
    """
    Matrix of cross-gammas for a portfolio with multiple asset exposures.

    Stores cross-gammas efficiently and provides methods for
    aggregation and hedging calculations.

    Example:
        >>> matrix = CrossGammaMatrix()
        >>> matrix.set("EUR/USD", "GBP/USD", 0.0015)
        >>> matrix.set("EUR/USD", "USD/JPY", -0.0008)
        >>> matrix.get("EUR/USD", "GBP/USD")
        0.0015
    """
    _gammas: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def set(self, asset1: str, asset2: str, value: float) -> None:
        """Set cross-gamma between two assets."""
        # Canonical ordering
        if asset1 > asset2:
            asset1, asset2 = asset2, asset1
        self._gammas[(asset1, asset2)] = value

    def get(self, asset1: str, asset2: str) -> float:
        """Get cross-gamma between two assets (0.0 if not set)."""
        if asset1 > asset2:
            asset1, asset2 = asset2, asset1
        return self._gammas.get((asset1, asset2), 0.0)

    def assets(self) -> List[str]:
        """Get list of all assets in the matrix."""
        assets = set()
        for a1, a2 in self._gammas.keys():
            assets.add(a1)
            assets.add(a2)
        return sorted(assets)

    def items(self) -> List[CrossGamma]:
        """Get all cross-gammas as CrossGamma objects."""
        return [
            CrossGamma(a1, a2, v)
            for (a1, a2), v in self._gammas.items()
        ]

    def __add__(self, other: "CrossGammaMatrix") -> "CrossGammaMatrix":
        """Add two cross-gamma matrices."""
        result = CrossGammaMatrix()
        result._gammas = dict(self._gammas)
        for key, value in other._gammas.items():
            if key in result._gammas:
                result._gammas[key] += value
            else:
                result._gammas[key] = value
        return result

    def __mul__(self, scalar: float) -> "CrossGammaMatrix":
        """Scale all cross-gammas by a scalar."""
        result = CrossGammaMatrix()
        result._gammas = {k: v * scalar for k, v in self._gammas.items()}
        return result

    def __rmul__(self, scalar: float) -> "CrossGammaMatrix":
        return self.__mul__(scalar)

    def __len__(self) -> int:
        return len(self._gammas)

    def as_dict(self) -> Dict[Tuple[str, str], float]:
        """Return a copy of the internal gammas dictionary."""
        return dict(self._gammas)

    def __repr__(self) -> str:
        if not self._gammas:
            return "CrossGammaMatrix(empty)"
        items = [f"{a1}/{a2}={v:.6f}" for (a1, a2), v in self._gammas.items()]
        return f"CrossGammaMatrix({', '.join(items)})"


@dataclass(repr=False)
class Greeks(ReprMixin):
    """
    Standard Greeks container for vanilla derivatives.

    This is the canonical representation of first and second order
    sensitivities. All option pricing results should be convertible
    to this format for consistent risk aggregation.

    Supports cross-gammas for multi-asset portfolios where the delta
    with respect to one asset depends on the level of another asset.

    Example:
        >>> greeks = Greeks(delta=0.55, gamma=0.02, vega=15.3)
        >>> print(f"Delta: {greeks.delta:.2f}, Gamma: {greeks.gamma:.4f}")

        >>> # With cross-gamma
        >>> cg_matrix = CrossGammaMatrix()
        >>> cg_matrix.set("EUR/USD", "GBP/USD", 0.0015)
        >>> greeks = Greeks(delta=0.55, gamma=0.02, cross_gammas=cg_matrix)
    """
    # Repr configuration
    _repr_fields_compact = ('delta', 'gamma', 'vega', 'theta', 'rho')

    # First-order Greeks
    delta: float = 0.0
    gamma: float = 0.0
    vega: float = 0.0
    theta: float = 0.0
    rho: float = 0.0

    # Second-order Greeks (optional)
    vanna: float | None = None
    volga: float | None = None  # also known as vomma
    charm: float | None = None
    speed: float | None = None

    # Cross-gammas for multi-asset exposure (optional)
    cross_gammas: CrossGammaMatrix | None = None

    @property
    def has_second_order(self) -> bool:
        """Check if second-order Greeks are available."""
        return self.vanna is not None or self.volga is not None

    @property
    def has_cross_gammas(self) -> bool:
        """Check if cross-gammas are available."""
        return self.cross_gammas is not None and len(self.cross_gammas) > 0

    def as_dict(self) -> dict:
        """Convert to dictionary, excluding None values."""
        result = {
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho,
        }
        if self.vanna is not None:
            result["vanna"] = self.vanna
        if self.volga is not None:
            result["volga"] = self.volga
        if self.charm is not None:
            result["charm"] = self.charm
        if self.speed is not None:
            result["speed"] = self.speed
        if self.cross_gammas is not None:
            result["cross_gammas"] = {
                f"{a1}/{a2}": v for (a1, a2), v in self.cross_gammas.as_dict().items()
            }
        return result

    def __add__(self, other: "Greeks") -> "Greeks":
        """Add two Greeks together (for portfolio aggregation)."""
        # Handle cross-gamma addition
        if self.cross_gammas is None and other.cross_gammas is None:
            cross_gammas = None
        elif self.cross_gammas is None:
            cross_gammas = other.cross_gammas
        elif other.cross_gammas is None:
            cross_gammas = self.cross_gammas
        else:
            cross_gammas = self.cross_gammas + other.cross_gammas

        return Greeks(
            delta=self.delta + other.delta,
            gamma=self.gamma + other.gamma,
            vega=self.vega + other.vega,
            theta=self.theta + other.theta,
            rho=self.rho + other.rho,
            vanna=_add_optional(self.vanna, other.vanna),
            volga=_add_optional(self.volga, other.volga),
            charm=_add_optional(self.charm, other.charm),
            speed=_add_optional(self.speed, other.speed),
            cross_gammas=cross_gammas,
        )

    def __mul__(self, scalar: float) -> "Greeks":
        """Scale Greeks by a scalar (for position sizing)."""
        return Greeks(
            delta=self.delta * scalar,
            gamma=self.gamma * scalar,
            vega=self.vega * scalar,
            theta=self.theta * scalar,
            rho=self.rho * scalar,
            vanna=self.vanna * scalar if self.vanna is not None else None,
            volga=self.volga * scalar if self.volga is not None else None,
            charm=self.charm * scalar if self.charm is not None else None,
            speed=self.speed * scalar if self.speed is not None else None,
            cross_gammas=self.cross_gammas * scalar if self.cross_gammas is not None else None,
        )

    def __rmul__(self, scalar: float) -> "Greeks":
        """Right multiplication by scalar."""
        return self.__mul__(scalar)

    def scale_by_notional(self, notional: float) -> "Greeks":
        """Scale Greeks to a notional amount."""
        return self * notional

    @classmethod
    def zero(cls) -> "Greeks":
        """Return zero Greeks (identity for addition)."""
        return cls()


@dataclass(repr=False)
class FXGreeks(Greeks):
    """
    Extended Greeks for FX options.

    FX options have additional delta conventions and multiple
    rate sensitivities.
    """
    # Override repr fields to include FX-specific
    _repr_fields_compact = ('delta', 'delta_forward', 'gamma', 'vega', 'rho', 'rho_foreign')

    delta_forward: float = 0.0
    delta_premium_adjusted: float = 0.0
    rho_foreign: float = 0.0

    @property
    def delta_spot(self) -> float:
        """Alias for delta (spot delta convention)."""
        return self.delta

    @property
    def rho_domestic(self) -> float:
        """Alias for rho (domestic rate sensitivity)."""
        return self.rho


@dataclass(repr=False)
class RatesGreeks(ReprMixin):
    """
    Greeks for interest rate derivatives.

    Uses rate-appropriate sensitivities rather than equity-style Greeks.
    """
    # Repr configuration
    _repr_fields_compact = ('dv01', 'duration', 'convexity')

    dv01: float = 0.0
    pv01: float = 0.0
    duration: float = 0.0
    convexity: float = 0.0
    gamma_rate: float = 0.0
    key_rate_dv01s: dict = field(default_factory=dict)

    @property
    def delta(self) -> float:
        """Map to DV01 for protocol compatibility."""
        return self.dv01

    @property
    def gamma(self) -> float:
        """Map to convexity-based gamma for protocol compatibility."""
        return self.gamma_rate


@dataclass(repr=False)
class BucketedGreeks(ReprMixin):
    """
    Bucketed risk sensitivities by tenor.

    Stores risk values (e.g., key rate DV01, bucketed vega) at specific
    tenor points, enabling granular risk analysis.

    Attributes:
        buckets: Tenor points in years
        values: Mapping of risk_name -> values per bucket
        risk_type: Description (e.g. "key_rate_dv01", "bucketed_vega")
    """
    _repr_fields_compact = ('buckets', 'risk_type')

    buckets: list[float]
    values: dict[str, list[float]]
    risk_type: str = ""

    def __post_init__(self):
        for name, vals in self.values.items():
            if len(vals) != len(self.buckets):
                raise ValueError(
                    f"Values for '{name}' has {len(vals)} entries, "
                    f"expected {len(self.buckets)} (one per bucket)"
                )

    def aggregate(self, risk_name: str | None = None) -> float | dict[str, float]:
        """Sum values across buckets. If risk_name given, sum that one."""
        if risk_name is not None:
            if risk_name not in self.values:
                raise KeyError(f"Risk name '{risk_name}' not found")
            return sum(self.values[risk_name])
        return {name: sum(vals) for name, vals in self.values.items()}

    def get(self, risk_name: str, tenor: float) -> float:
        """Get value at exact bucket tenor. Raises KeyError if not found."""
        if risk_name not in self.values:
            raise KeyError(f"Risk name '{risk_name}' not found")
        try:
            idx = self.buckets.index(tenor)
        except ValueError:
            raise KeyError(f"Tenor {tenor} not found in buckets {self.buckets}")
        return self.values[risk_name][idx]

    def __add__(self, other: "BucketedGreeks") -> "BucketedGreeks":
        """Add two BucketedGreeks with matching buckets."""
        if self.buckets != other.buckets:
            raise ValueError(
                f"Cannot add BucketedGreeks with different buckets: "
                f"{self.buckets} vs {other.buckets}"
            )
        combined: dict[str, list[float]] = {}
        all_names = set(self.values.keys()) | set(other.values.keys())
        for name in all_names:
            self_vals = self.values.get(name, [0.0] * len(self.buckets))
            other_vals = other.values.get(name, [0.0] * len(self.buckets))
            combined[name] = [a + b for a, b in zip(self_vals, other_vals)]
        return BucketedGreeks(
            buckets=list(self.buckets),
            values=combined,
            risk_type=self.risk_type or other.risk_type,
        )

    def __mul__(self, scalar: float) -> "BucketedGreeks":
        """Scale by scalar."""
        return BucketedGreeks(
            buckets=list(self.buckets),
            values={
                name: [v * scalar for v in vals]
                for name, vals in self.values.items()
            },
            risk_type=self.risk_type,
        )

    def __rmul__(self, scalar: float) -> "BucketedGreeks":
        return self.__mul__(scalar)


def _add_optional(a: float | None, b: float | None) -> float | None:
    """Add two optional floats."""
    if a is None and b is None:
        return None
    return (a or 0.0) + (b or 0.0)


@runtime_checkable
class GreeksCalculator(Protocol):
    """
    Protocol for calculating Greeks.

    Implementations can use:
    - Analytical formulas (Black-Scholes Greeks)
    - Numerical differentiation (bump and reprice)
    - Automatic differentiation (AAD/JAX)

    Example:
        >>> calculator = AnalyticalGreeksCalculator()
        >>> greeks = calculator.calculate(option, spot, vol, rate, time)
    """

    def calculate(self, *args, **kwargs) -> Greeks:
        """
        Calculate Greeks for an instrument.

        Implementation-specific parameters.

        Returns:
            Greeks object with calculated sensitivities
        """
        ...  # pragma: no cover


def aggregate_greeks(
    greeks_list: list[Greeks],
    weights: list[float] | None = None,
) -> Greeks:
    """
    Aggregate multiple Greeks objects (e.g., for a portfolio).

    Args:
        greeks_list: List of Greeks objects
        weights: Optional weights for each position (default: all 1.0)

    Returns:
        Aggregated Greeks
    """
    if not greeks_list:
        return Greeks.zero()

    if weights is None:
        weights = [1.0] * len(greeks_list)
    elif len(weights) != len(greeks_list):
        raise ValueError(f"weights length ({len(weights)}) != greeks_list length ({len(greeks_list)})")

    result = Greeks.zero()
    for greeks, weight in zip(greeks_list, weights):
        result = result + (greeks * weight)

    return result


def delta_hedge_ratio(
    delta: float,
    gamma: float,
    spot: float,
    target_delta: float = 0.0,
) -> float:
    """
    Calculate hedge ratio to achieve target delta.

    Args:
        delta: Current delta
        gamma: Current gamma
        spot: Current spot price
        target_delta: Target delta (default 0 = delta neutral)

    Returns:
        Number of units of underlying to trade (negative = sell)
    """
    return target_delta - delta


def gamma_hedged_position(
    delta: float,
    gamma: float,
    hedge_delta: float,
    hedge_gamma: float,
) -> tuple[float, float]:
    """
    Calculate position in hedging instrument for delta-gamma neutral.

    Args:
        delta: Portfolio delta
        gamma: Portfolio gamma
        hedge_delta: Delta of hedging instrument (per unit)
        hedge_gamma: Gamma of hedging instrument (per unit)

    Returns:
        Tuple of (hedge_units, underlying_units) for delta-gamma neutrality
    """
    if abs(hedge_gamma) < 1e-10:
        raise ValueError("Hedging instrument has zero gamma")

    # First, gamma-neutralize
    gamma_hedge_units = -gamma / hedge_gamma

    # Then, delta-neutralize the combined position
    residual_delta = delta + gamma_hedge_units * hedge_delta
    underlying_units = -residual_delta

    return gamma_hedge_units, underlying_units


def cross_gamma_pnl(
    cross_gammas: CrossGammaMatrix,
    price_changes: Dict[str, float],
) -> float:
    """
    Calculate P&L contribution from cross-gamma effects.

    The cross-gamma P&L for a pair of assets is:
        PnL = 0.5 * cross_gamma * dS1 * dS2

    Args:
        cross_gammas: Matrix of cross-gammas
        price_changes: Dict mapping asset to price change (dS)

    Returns:
        Total P&L contribution from cross-gamma effects

    Example:
        >>> cg = CrossGammaMatrix()
        >>> cg.set("EUR/USD", "GBP/USD", 0.0015)
        >>> changes = {"EUR/USD": 0.01, "GBP/USD": -0.005}
        >>> pnl = cross_gamma_pnl(cg, changes)
    """
    total_pnl = 0.0
    for (asset1, asset2), gamma_value in cross_gammas.as_dict().items():
        ds1 = price_changes.get(asset1, 0.0)
        ds2 = price_changes.get(asset2, 0.0)
        # Cross-gamma contributes: cross_gamma * dS1 * dS2
        # Note: factor of 0.5 is sometimes included depending on convention
        total_pnl += gamma_value * ds1 * ds2
    return total_pnl


def compute_correlation_greeks(
    deltas: Dict[str, float],
    correlation_matrix: Dict[Tuple[str, str], float],
    volatilities: Dict[str, float],
    time_horizon: float = 1/252,
) -> CrossGammaMatrix:
    """
    Estimate cross-gammas from correlation structure.

    This provides a rough approximation of cross-gammas based on
    the correlation between assets and their individual volatilities.

    For accurate cross-gammas, use numerical differentiation or
    analytical formulas specific to the derivative type.

    Args:
        deltas: Dict mapping asset to delta exposure
        correlation_matrix: Dict mapping (asset1, asset2) to correlation
        volatilities: Dict mapping asset to annualized volatility
        time_horizon: Time horizon in years (default: 1 day)

    Returns:
        Estimated cross-gamma matrix
    """
    result = CrossGammaMatrix()
    assets = list(deltas.keys())

    for i, asset1 in enumerate(assets):
        for asset2 in assets[i+1:]:
            # Get correlation (try both orderings)
            corr = correlation_matrix.get((asset1, asset2))
            if corr is None:
                corr = correlation_matrix.get((asset2, asset1), 0.0)

            vol1 = volatilities.get(asset1, 0.0)
            vol2 = volatilities.get(asset2, 0.0)
            delta1 = deltas.get(asset1, 0.0)
            delta2 = deltas.get(asset2, 0.0)

            # Rough estimate: cross-gamma ~ delta1 * delta2 * corr * vol1 * vol2 * sqrt(T)
            # This is a simplification; actual values depend on the specific derivatives
            if abs(vol1) > 0 and abs(vol2) > 0:
                cross_gamma = delta1 * delta2 * corr * vol1 * vol2 * (time_horizon ** 0.5)
                if abs(cross_gamma) > 1e-12:
                    result.set(asset1, asset2, cross_gamma)

    return result


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Main Greeks classes
    "Greeks",
    "FXGreeks",
    "RatesGreeks",
    # Bucketed Greeks
    "BucketedGreeks",
    # Cross-gamma support
    "CrossGamma",
    "CrossGammaMatrix",
    # Protocol
    "GreeksCalculator",
    # Utility functions
    "aggregate_greeks",
    "delta_hedge_ratio",
    "gamma_hedged_position",
    "cross_gamma_pnl",
    "compute_correlation_greeks",
]
