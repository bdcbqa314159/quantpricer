"""
Tree Methods Protocol Definitions
=================================

Protocol-based abstractions for tree-based option pricing methods.

This module defines the core protocols and types for:
- Lattice construction (binomial, trinomial)
- Tree-based option pricing
- Interest rate tree models

The protocol design enables:
- Swappable tree implementations (CRR, JR, LR, Tian, etc.)
- Injectable solvers following dependency inversion
- Consistent interface across binomial/trinomial/rate trees

Example:
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>> solver = get_tree_solver("crr")
    >>> result = solver.price(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05, is_call=True, is_american=True,
    ... )
    >>> print(f"American call: {result.price:.4f}")
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from quantpricer.curves import DiscountCurve


# =============================================================================
# Type Aliases
# =============================================================================

# Payoff function: takes array of spot prices, returns array of payoffs
PayoffFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]

# Exercise decision function: (spot_prices, option_values, time) -> exercise mask
ExerciseFunc = Callable[[NDArray[np.float64], NDArray[np.float64], float], NDArray[np.bool_]]

# Barrier condition: (spot_prices, time) -> knocked_out mask
BarrierFunc = Callable[[NDArray[np.float64], float], NDArray[np.bool_]]


# =============================================================================
# Enums
# =============================================================================


class BinomialType(Enum):
    """Type of binomial tree construction."""

    CRR = "crr"      # Cox-Ross-Rubinstein: u = exp(σ√Δt), d = 1/u
    JR = "jr"        # Jarrow-Rudd: equal risk-neutral probabilities (p=0.5)
    LR = "lr"        # Leisen-Reimer: Peizer-Pratt inversion for better ATM convergence
    TIAN = "tian"    # Tian: third-moment matching


class TrinomialType(Enum):
    """Type of trinomial tree construction."""

    STANDARD = "standard"  # Standard symmetric trinomial
    BOYLE = "boyle"        # Boyle's modified probabilities
    KR = "kr"              # Kamrad-Ritchken with stretch parameter


class ExerciseStyle(Enum):
    """Option exercise style."""

    EUROPEAN = "european"    # Exercise only at maturity
    AMERICAN = "american"    # Exercise any time
    BERMUDAN = "bermudan"    # Exercise at specific dates


class OptionKind(Enum):
    """Option type (call/put)."""

    CALL = "call"
    PUT = "put"


class BarrierType(Enum):
    """Barrier option type."""

    UP_AND_OUT = "up_and_out"
    UP_AND_IN = "up_and_in"
    DOWN_AND_OUT = "down_and_out"
    DOWN_AND_IN = "down_and_in"


# =============================================================================
# Result Dataclasses
# =============================================================================


@dataclass
class TreeResult:
    """
    Result from tree-based option pricing.

    Attributes:
        price: Option price at current spot
        delta: First derivative w.r.t. spot (∂V/∂S)
        gamma: Second derivative w.r.t. spot (∂²V/∂S²)
        theta: Time decay (∂V/∂t), typically negative
        early_exercise_boundary: Array of critical spot prices by time step
        european_price: European option price (for early exercise premium)
        n_steps: Number of tree steps used
        tree_type: Type of tree used (e.g., 'crr', 'trinomial-kr')
        convergence_info: Convergence diagnostics (extrapolation, error estimates)
    """

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    early_exercise_boundary: Optional[NDArray[np.float64]] = None
    european_price: Optional[float] = None
    n_steps: int = 0
    tree_type: str = ""
    convergence_info: Dict[str, float] = field(default_factory=dict)

    @property
    def early_exercise_premium(self) -> Optional[float]:
        """Early exercise premium (American - European price)."""
        if self.european_price is not None:
            return self.price - self.european_price
        return None


@dataclass
class LatticeData:
    """
    Data structure for a price lattice.

    Attributes:
        spot_tree: Array of spot prices at each node [n_steps+1, n_nodes]
        up_prob: Probability of up move (binomial) or array for trinomial
        down_prob: Probability of down move (trinomial only)
        mid_prob: Probability of middle move (trinomial only)
        dt: Time step size
        u: Up factor
        d: Down factor
        m: Middle factor (trinomial only, typically 1.0)
        discount: Discount factor per step: exp(-r * dt)
    """

    spot_tree: NDArray[np.float64]
    up_prob: Union[float, NDArray[np.float64]]
    down_prob: Optional[Union[float, NDArray[np.float64]]] = None
    mid_prob: Optional[Union[float, NDArray[np.float64]]] = None
    dt: float = 0.0
    u: float = 1.0
    d: float = 1.0
    m: float = 1.0
    discount: float = 1.0

    @property
    def n_steps(self) -> int:
        """Number of time steps in the lattice."""
        return self.spot_tree.shape[0] - 1 if self.spot_tree.ndim > 1 else len(self.spot_tree) - 1

    @property
    def is_trinomial(self) -> bool:
        """Check if this is a trinomial lattice."""
        return self.mid_prob is not None


@dataclass
class RateTreeResult:
    """
    Result from interest rate tree pricing.

    Attributes:
        price: Clean price of the instrument
        dirty_price: Price including accrued interest
        yield_to_maturity: YTM of the priced instrument
        oas: Option-adjusted spread (if applicable)
        duration: Effective duration
        convexity: Effective convexity
        delta: Rate sensitivity
        exercise_probabilities: Probability of exercise at each date
    """

    price: float
    dirty_price: Optional[float] = None
    yield_to_maturity: Optional[float] = None
    oas: Optional[float] = None
    duration: Optional[float] = None
    convexity: Optional[float] = None
    delta: Optional[float] = None
    exercise_probabilities: Optional[NDArray[np.float64]] = None


# =============================================================================
# Protocols
# =============================================================================


@runtime_checkable
class LatticeBuilder(Protocol):
    """
    Protocol for constructing price lattices.

    Implementations build the spot price tree given market parameters.
    Different tree types (CRR, JR, etc.) implement different node calculations.

    Example:
        >>> builder = CRRLatticeBuilder()
        >>> lattice = builder.build(
        ...     spot=100, volatility=0.2, rate=0.05,
        ...     dividend=0.0, maturity=1.0, n_steps=100,
        ... )
        >>> print(f"Up factor: {lattice.u:.4f}")
    """

    @property
    def name(self) -> str:
        """Builder name (e.g., 'CRR', 'JR', 'Trinomial-Standard')."""
        ...

    @property
    def tree_type(self) -> Union[BinomialType, TrinomialType]:
        """Type of tree this builder constructs."""
        ...

    def build(
        self,
        spot: float,
        volatility: float,
        rate: float,
        dividend: float,
        maturity: float,
        n_steps: int,
    ) -> LatticeData:
        """
        Build price lattice.

        Args:
            spot: Current spot price
            volatility: Annualized volatility
            rate: Risk-free rate (continuous compounding)
            dividend: Dividend yield (continuous)
            maturity: Time to maturity in years
            n_steps: Number of time steps

        Returns:
            LatticeData with spot tree and transition probabilities
        """
        ...


@runtime_checkable
class TreeSolver(Protocol):
    """
    Protocol for tree-based option pricing.

    Implementations provide backward induction on a lattice to price
    options with various exercise styles and payoff structures.

    Example:
        >>> solver = get_tree_solver("crr")
        >>> result = solver.price(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05,
        ...     is_call=True, is_american=True, n_steps=500,
        ... )
        >>> print(f"Price: {result.price:.4f}, Delta: {result.delta:.4f}")
    """

    @property
    def name(self) -> str:
        """Solver name (e.g., 'CRR Binomial', 'Trinomial-KR')."""
        ...

    def price(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
        is_american: bool = False,
        n_steps: int = 100,
        compute_greeks: bool = True,
    ) -> TreeResult:
        """
        Price vanilla option using tree.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity in years
            volatility: Annualized volatility
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put
            is_american: True for American, False for European
            n_steps: Number of tree steps
            compute_greeks: Whether to compute delta, gamma, theta

        Returns:
            TreeResult with price and Greeks
        """
        ...

    def price_with_payoff(
        self,
        spot: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float,
        payoff: PayoffFunc,
        exercise: Optional[ExerciseFunc] = None,
        n_steps: int = 100,
        compute_greeks: bool = True,
    ) -> TreeResult:
        """
        Price option with custom payoff function.

        Args:
            spot: Current spot price
            maturity: Time to maturity in years
            volatility: Annualized volatility
            rate: Risk-free rate
            dividend: Dividend yield
            payoff: Function mapping spot prices to payoffs
            exercise: Optional early exercise decision function
            n_steps: Number of tree steps
            compute_greeks: Whether to compute Greeks

        Returns:
            TreeResult with price and Greeks
        """
        ...

    def price_barrier(
        self,
        spot: float,
        strike: float,
        barrier: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
        barrier_type: BarrierType = BarrierType.DOWN_AND_OUT,
        is_american: bool = False,
        n_steps: int = 100,
        barrier_adjustment: str = "interpolation",
    ) -> TreeResult:
        """
        Price barrier option using tree.

        Args:
            spot: Current spot price
            strike: Strike price
            barrier: Barrier level
            maturity: Time to maturity
            volatility: Volatility
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put
            barrier_type: Type of barrier (up/down, in/out)
            is_american: American exercise
            n_steps: Number of steps
            barrier_adjustment: 'none', 'interpolation', or 'adjusted'

        Returns:
            TreeResult with price
        """
        ...


@runtime_checkable
class RateTreeSolver(Protocol):
    """
    Protocol for interest rate tree models.

    Implementations provide calibrated rate trees for pricing
    interest rate derivatives with early exercise features.

    Example:
        >>> solver = get_rate_tree_solver("hull_white")
        >>> solver.calibrate(discount_curve, swaption_vols, vol_times)
        >>> result = solver.price_callable_bond(
        ...     maturity=10.0, coupon=0.05, call_schedule=[(2.0, 100), (5.0, 100)],
        ... )
    """

    @property
    def name(self) -> str:
        """Model name (e.g., 'Hull-White', 'BDT', 'Black-Karasinski')."""
        ...

    @property
    def is_calibrated(self) -> bool:
        """Whether the tree has been calibrated to market data."""
        ...

    def calibrate(
        self,
        discount_curve: "DiscountCurve",
        volatilities: NDArray[np.float64],
        vol_times: NDArray[np.float64],
    ) -> None:
        """
        Calibrate tree to market data.

        Args:
            discount_curve: Market discount curve
            volatilities: Short rate volatilities at vol_times
            vol_times: Times for volatility quotes
        """
        ...

    def price_bond(
        self,
        maturity: float,
        coupon: float,
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price straight bond.

        Args:
            maturity: Time to maturity in years
            coupon: Annual coupon rate
            frequency: Coupon payments per year
            face_value: Face value of bond

        Returns:
            RateTreeResult with price
        """
        ...

    def price_callable_bond(
        self,
        maturity: float,
        coupon: float,
        call_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price callable bond.

        Args:
            maturity: Time to maturity
            coupon: Annual coupon rate
            call_schedule: List of (call_time, call_price) tuples
            frequency: Coupon frequency
            face_value: Face value

        Returns:
            RateTreeResult with price and OAS
        """
        ...

    def price_putable_bond(
        self,
        maturity: float,
        coupon: float,
        put_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price putable bond.

        Args:
            maturity: Time to maturity
            coupon: Annual coupon rate
            put_schedule: List of (put_time, put_price) tuples
            frequency: Coupon frequency
            face_value: Face value

        Returns:
            RateTreeResult with price
        """
        ...

    def price_bermudan_swaption(
        self,
        swap_maturity: float,
        option_expiries: List[float],
        fixed_rate: float,
        notional: float = 1_000_000.0,
        is_payer: bool = True,
    ) -> RateTreeResult:
        """
        Price Bermudan swaption.

        Args:
            swap_maturity: Maturity of underlying swap
            option_expiries: Exercise dates
            fixed_rate: Fixed rate of underlying swap
            notional: Notional amount
            is_payer: True for payer swaption

        Returns:
            RateTreeResult with price and exercise probabilities
        """
        ...


# =============================================================================
# Payoff Helpers
# =============================================================================


def call_payoff(strike: float) -> PayoffFunc:
    """Create call payoff function: max(S - K, 0)."""
    def payoff(spots: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(spots - strike, 0.0)
    return payoff


def put_payoff(strike: float) -> PayoffFunc:
    """Create put payoff function: max(K - S, 0)."""
    def payoff(spots: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(strike - spots, 0.0)
    return payoff


def straddle_payoff(strike: float) -> PayoffFunc:
    """Create straddle payoff: ``|S - K|``."""
    def payoff(spots: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.abs(spots - strike)
    return payoff


def american_exercise(payoff: PayoffFunc) -> ExerciseFunc:
    """
    Create American exercise function.

    Exercises when intrinsic value exceeds continuation value.
    """
    def exercise(
        spots: NDArray[np.float64],
        values: NDArray[np.float64],
        t: float,
    ) -> NDArray[np.bool_]:
        intrinsic = payoff(spots)
        return intrinsic > values
    return exercise


def bermudan_exercise(
    payoff: PayoffFunc,
    exercise_times: List[float],
    tolerance: float = 1e-10,
) -> ExerciseFunc:
    """
    Create Bermudan exercise function.

    Only exercises at specified times when intrinsic > continuation.
    """
    def exercise(
        spots: NDArray[np.float64],
        values: NDArray[np.float64],
        t: float,
    ) -> NDArray[np.bool_]:
        # Check if current time is an exercise date
        is_exercise_date = any(abs(t - et) < tolerance for et in exercise_times)
        if not is_exercise_date:
            return np.zeros(len(spots), dtype=bool)
        intrinsic = payoff(spots)
        return intrinsic > values
    return exercise


def barrier_knockout(
    barrier: float,
    is_up: bool = False,
) -> BarrierFunc:
    """
    Create knock-out barrier function.

    Args:
        barrier: Barrier level
        is_up: True for up barrier, False for down barrier

    Returns:
        Function that returns True for knocked-out paths
    """
    def knocked_out(spots: NDArray[np.float64], t: float) -> NDArray[np.bool_]:
        if is_up:
            return spots >= barrier
        return spots <= barrier
    return knocked_out
