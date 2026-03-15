"""
Cost of Carry Protocol.

Asset-class agnostic abstraction for the drift term in option pricing models.

The cost of carry (b) represents the net cost of holding the underlying asset:
- Equity: b = r - q (risk-free rate minus dividend yield)
- FX: b = r_d - r_f (domestic rate minus foreign rate)
- Commodity: b = r - c + y (rate minus convenience yield plus storage cost)
- Rates: b = 0 (for forward rate options)

This protocol enables unified option pricers that work across asset classes
by abstracting away the asset-specific drift calculation.

Example:
    >>> from quantpricer.core.cost_of_carry import EquityCostOfCarry, FXCostOfCarry
    >>>
    >>> # Equity with 2% dividend yield
    >>> equity_coc = EquityCostOfCarry(dividend_yield=0.02)
    >>> b = equity_coc.drift(r=0.05)  # b = 0.03
    >>>
    >>> # FX with 3% foreign rate
    >>> fx_coc = FXCostOfCarry(foreign_rate=0.03)
    >>> b = fx_coc.drift(r=0.05)  # b = 0.02 (domestic - foreign)

References:
    - Hull, "Options, Futures, and Other Derivatives", Chapter 17
    - Haug, "The Complete Guide to Option Pricing Formulas"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class CostOfCarry(Protocol):
    """
    Protocol for cost of carry calculation.

    The cost of carry determines the drift in risk-neutral pricing:
    - For Black-Scholes: dS = (r - q)S dt + σS dW  →  b = r - q
    - For Garman-Kohlhagen: dS = (r_d - r_f)S dt + σS dW  →  b = r_d - r_f
    - For Black-76 on futures: F is already risk-neutral  →  b = 0

    Implementations should be immutable dataclasses.
    """

    def drift(self, risk_free_rate: float) -> float:
        """
        Calculate the cost of carry (drift rate).

        Args:
            risk_free_rate: The domestic risk-free rate (annualized, continuous).

        Returns:
            The cost of carry b, where dS/S = b*dt + σ*dW under risk-neutral measure.
        """
        ...  # pragma: no cover

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """
        Calculate the forward price factor: F = S * exp(b * T).

        Args:
            risk_free_rate: The domestic risk-free rate.
            time: Time to expiry in years.

        Returns:
            The factor exp(b * T) to convert spot to forward.
        """
        ...  # pragma: no cover


@dataclass(frozen=True)
class EquityCostOfCarry:
    """
    Cost of carry for equity options.

    For equities: b = r - q
    where:
    - r = risk-free rate
    - q = continuous dividend yield

    For discrete dividends, convert to equivalent continuous yield or
    adjust the spot price directly.
    """

    dividend_yield: float = 0.0

    def drift(self, risk_free_rate: float) -> float:
        """Return b = r - q."""
        return risk_free_rate - self.dividend_yield

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return exp((r - q) * T)."""
        import math
        return math.exp(self.drift(risk_free_rate) * time)

    def __repr__(self) -> str:
        return f"EquityCostOfCarry(q={self.dividend_yield:.4f})"


@dataclass(frozen=True)
class FXCostOfCarry:
    """
    Cost of carry for FX options (Garman-Kohlhagen).

    For FX: b = r_d - r_f
    where:
    - r_d = domestic risk-free rate (rate of quote currency)
    - r_f = foreign risk-free rate (rate of base currency)

    Convention: Spot S is quoted as domestic/foreign (e.g., USD per EUR).
    The foreign rate acts like a dividend yield on the foreign currency.
    """

    foreign_rate: float

    def drift(self, risk_free_rate: float) -> float:
        """Return b = r_d - r_f (domestic minus foreign rate)."""
        return risk_free_rate - self.foreign_rate

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return exp((r_d - r_f) * T)."""
        import math
        return math.exp(self.drift(risk_free_rate) * time)

    @property
    def domestic_rate(self) -> float | None:
        """Domestic rate is passed to drift(), not stored."""
        return None

    def __repr__(self) -> str:
        return f"FXCostOfCarry(r_f={self.foreign_rate:.4f})"


@dataclass(frozen=True)
class CommodityCostOfCarry:
    """
    Cost of carry for commodity options.

    For commodities: b = r - c + y
    where:
    - r = risk-free rate
    - c = convenience yield (benefit of holding physical commodity)
    - y = storage cost (cost of holding physical commodity)

    For futures/forwards, use FuturesCostOfCarry instead (b = 0).

    Note: convenience_yield reduces the forward price (holder benefits),
    while storage_cost increases it (holder pays).
    """

    convenience_yield: float = 0.0
    storage_cost: float = 0.0

    def drift(self, risk_free_rate: float) -> float:
        """Return b = r - c + y."""
        return risk_free_rate - self.convenience_yield + self.storage_cost

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return exp((r - c + y) * T)."""
        import math
        return math.exp(self.drift(risk_free_rate) * time)

    def __repr__(self) -> str:
        return f"CommodityCostOfCarry(c={self.convenience_yield:.4f}, y={self.storage_cost:.4f})"


@dataclass(frozen=True)
class FuturesCostOfCarry:
    """
    Cost of carry for options on futures (Black-76 model).

    For futures: b = 0
    The futures price F is already the risk-neutral expected spot,
    so no additional drift adjustment is needed.

    This is the appropriate cost of carry for:
    - Options on commodity futures
    - Options on bond futures
    - Options on index futures
    """

    def drift(self, risk_free_rate: float) -> float:
        """Return b = 0 (futures are already forward prices)."""
        return 0.0

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return 1.0 (F is already the forward)."""
        return 1.0

    def __repr__(self) -> str:
        return "FuturesCostOfCarry()"


@dataclass(frozen=True)
class RatesCostOfCarry:
    """
    Cost of carry for interest rate options.

    For forward rate options: b = 0
    Forward rates are already expressed in the appropriate measure.

    For options on rates (caps, floors, swaptions), the "underlying"
    is a forward rate which doesn't have a cost of carry in the
    traditional sense.
    """

    def drift(self, risk_free_rate: float) -> float:
        """Return b = 0."""
        return 0.0

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return 1.0."""
        return 1.0

    def __repr__(self) -> str:
        return "RatesCostOfCarry()"


@dataclass(frozen=True)
class ForwardCurveCostOfCarry:
    """
    Cost of carry derived from a forward curve.

    For commodities and other assets where the forward curve is directly
    observable (from futures prices), this class extracts pricing parameters
    from the curve rather than assuming a constant cost of carry.

    This is essential for accurate Asian option pricing in commodity markets
    where forward curves exhibit contango (upward sloping) or backwardation
    (downward sloping) that cannot be captured by a single drift rate.

    Example:
        >>> # Forward curve from futures prices
        >>> forward_curve = {0.25: 75.0, 0.5: 76.0, 1.0: 78.0}
        >>> coc = ForwardCurveCostOfCarry(forward_curve, spot=74.0, risk_free_rate=0.05)
        >>> pricer = UnifiedAsianPricer(option, coc)
    """

    forward_curve: dict[float, float]  # time (years) -> forward price
    spot: float  # Current spot price
    risk_free_rate: float = 0.05  # For computing average drift

    def _interpolate(self, t: float) -> float:
        """Interpolate forward price at time t."""
        if t in self.forward_curve:
            return self.forward_curve[t]

        times = sorted(self.forward_curve.keys())

        if not times:
            return self.spot

        if t <= 0:
            return self.spot

        if t <= times[0]:
            # Extrapolate from spot to first point
            t1 = times[0]
            f1 = self.forward_curve[t1]
            return self.spot + (f1 - self.spot) * t / t1

        if t >= times[-1]:
            # Flat extrapolation beyond curve
            return self.forward_curve[times[-1]]

        # Linear interpolation
        for i in range(len(times) - 1):
            if times[i] <= t <= times[i + 1]:
                t1, t2 = times[i], times[i + 1]
                f1, f2 = self.forward_curve[t1], self.forward_curve[t2]
                return f1 + (f2 - f1) * (t - t1) / (t2 - t1)

        return self.forward_curve[times[-1]]  # pragma: no cover

    def get_forward(self, time: float) -> float:
        """Get interpolated forward price at time t."""
        return self._interpolate(time)

    def get_forwards(self, times: list[float]) -> list[float]:
        """Get forward prices at multiple times."""
        return [self._interpolate(t) for t in times]

    def drift(self, risk_free_rate: float) -> float:
        """
        Return an average cost of carry for compatibility.

        Computes b such that F(T_avg) ≈ S * exp(b * T_avg) where T_avg
        is the average time in the forward curve.

        Note: risk_free_rate is accepted for protocol compatibility but
        not used — drift is derived entirely from the forward curve.
        """
        import math

        times = sorted(self.forward_curve.keys())
        if not times:
            return 0.0

        # Use the average time point
        T_avg = sum(times) / len(times)
        F_avg = sum(self.forward_curve[t] for t in times) / len(times)

        if T_avg > 0 and self.spot > 0 and F_avg > 0:
            return math.log(F_avg / self.spot) / T_avg
        return 0.0

    def forward_factor(self, risk_free_rate: float, time: float) -> float:
        """Return F(t)/S."""
        if self.spot > 0:
            return self._interpolate(time) / self.spot
        return 1.0

    def __repr__(self) -> str:
        n_points = len(self.forward_curve)
        return f"ForwardCurveCostOfCarry(spot={self.spot:.2f}, n_points={n_points})"


# Factory functions for convenience

def equity_cost_of_carry(dividend_yield: float = 0.0) -> EquityCostOfCarry:
    """Create equity cost of carry with dividend yield."""
    return EquityCostOfCarry(dividend_yield=dividend_yield)


def fx_cost_of_carry(foreign_rate: float) -> FXCostOfCarry:
    """Create FX cost of carry with foreign interest rate."""
    return FXCostOfCarry(foreign_rate=foreign_rate)


def commodity_cost_of_carry(
    convenience_yield: float = 0.0,
    storage_cost: float = 0.0,
) -> CommodityCostOfCarry:
    """Create commodity cost of carry with convenience yield and storage cost."""
    return CommodityCostOfCarry(
        convenience_yield=convenience_yield,
        storage_cost=storage_cost,
    )


def futures_cost_of_carry() -> FuturesCostOfCarry:
    """Create futures cost of carry (b = 0)."""
    return FuturesCostOfCarry()


def rates_cost_of_carry() -> RatesCostOfCarry:
    """Create rates cost of carry (b = 0)."""
    return RatesCostOfCarry()


def forward_curve_cost_of_carry(
    forward_curve: dict[float, float],
    spot: float,
    risk_free_rate: float = 0.05,
) -> ForwardCurveCostOfCarry:
    """
    Create cost of carry from a forward curve.

    Args:
        forward_curve: Dict mapping time (years) to forward price
        spot: Current spot price
        risk_free_rate: Risk-free rate for drift computation
    """
    return ForwardCurveCostOfCarry(
        forward_curve=forward_curve,
        spot=spot,
        risk_free_rate=risk_free_rate,
    )


# Type alias for any cost of carry implementation
CostOfCarryType = (
    EquityCostOfCarry
    | FXCostOfCarry
    | CommodityCostOfCarry
    | FuturesCostOfCarry
    | RatesCostOfCarry
    | ForwardCurveCostOfCarry
)


__all__ = [
    # Protocol
    "CostOfCarry",
    # Implementations
    "EquityCostOfCarry",
    "FXCostOfCarry",
    "CommodityCostOfCarry",
    "FuturesCostOfCarry",
    "RatesCostOfCarry",
    "ForwardCurveCostOfCarry",
    # Factory functions
    "equity_cost_of_carry",
    "fx_cost_of_carry",
    "commodity_cost_of_carry",
    "futures_cost_of_carry",
    "rates_cost_of_carry",
    "forward_curve_cost_of_carry",
    # Type alias
    "CostOfCarryType",
]
