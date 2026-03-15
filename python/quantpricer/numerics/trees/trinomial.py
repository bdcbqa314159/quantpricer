"""
Trinomial Tree Solver
=====================

TreeSolver implementation using trinomial lattices.

Trinomial trees generally converge faster than binomial trees because
they allow three possible price movements (up, middle, down) per step.

Supported tree types:
- Standard: Symmetric with default stretch parameter λ = √3
- Boyle: Modified probabilities for better numerical stability
- Kamrad-Ritchken (KR): Flexible stretch parameter for improved convergence

Example:
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>> solver = get_tree_solver("trinomial")
    >>> result = solver.price(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05,
    ...     is_call=True, is_american=True, n_steps=200,
    ... )
    >>> print(f"American call: {result.price:.4f}")

References:
    Boyle (1986). "Option Valuation Using a Three-Jump Process"
    Kamrad, Ritchken (1991). "Multinomial Approximating Models"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import (
    BarrierType,
    TrinomialType,
    ExerciseFunc,
    PayoffFunc,
    TreeResult,
    TreeSolver,
    call_payoff,
    put_payoff,
)
from quantpricer.numerics.trees.lattice import TrinomialLatticeBuilder
from quantpricer.numerics.trees.backward_induction import backward_induction


@dataclass
class TrinomialTreeSolver:
    """
    Trinomial tree solver implementing TreeSolver protocol.

    This solver combines trinomial lattice construction and backward
    induction to price vanilla and exotic options.

    Attributes:
        tree_type: Type of trinomial tree (STANDARD, BOYLE, KR)
        stretch: Stretch parameter λ for node spacing (default √3)

    Example:
        >>> solver = TrinomialTreeSolver(TrinomialType.KR, stretch=2.0)
        >>> result = solver.price(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_american=True,
        ... )
        >>> print(f"American option: {result.price:.4f}")
    """

    tree_type: TrinomialType = TrinomialType.STANDARD
    stretch: float = np.sqrt(3.0)

    @property
    def name(self) -> str:
        """Solver name."""
        return f"Trinomial-{self.tree_type.value.upper()}"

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
        Price vanilla option using trinomial tree.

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
        builder = TrinomialLatticeBuilder(
            tree_type=self.tree_type,
            stretch=self.stretch,
        )
        lattice = builder.build(
            spot=spot,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            maturity=maturity,
            n_steps=n_steps,
        )

        payoff = call_payoff(strike) if is_call else put_payoff(strike)

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            is_american=is_american,
            compute_greeks=compute_greeks,
        )

        return TreeResult(
            price=result.price,
            delta=result.delta,
            gamma=result.gamma,
            theta=result.theta,
            early_exercise_boundary=result.early_exercise_boundary,
            european_price=result.european_price,
            n_steps=n_steps,
            tree_type=self.name,
            convergence_info=result.convergence_info,
        )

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
        builder = TrinomialLatticeBuilder(
            tree_type=self.tree_type,
            stretch=self.stretch,
        )
        lattice = builder.build(
            spot=spot,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            maturity=maturity,
            n_steps=n_steps,
        )

        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            is_american=exercise is not None,
            exercise_func=exercise,
            compute_greeks=compute_greeks,
        )

        return TreeResult(
            price=result.price,
            delta=result.delta,
            gamma=result.gamma,
            theta=result.theta,
            early_exercise_boundary=result.early_exercise_boundary,
            european_price=result.european_price,
            n_steps=n_steps,
            tree_type=self.name,
            convergence_info=result.convergence_info,
        )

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
        Price barrier option using trinomial tree.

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
        builder = TrinomialLatticeBuilder(
            tree_type=self.tree_type,
            stretch=self.stretch,
        )
        lattice = builder.build(
            spot=spot,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            maturity=maturity,
            n_steps=n_steps,
        )

        base_payoff = call_payoff(strike) if is_call else put_payoff(strike)

        if barrier_type in (BarrierType.DOWN_AND_OUT, BarrierType.UP_AND_OUT):
            # Use custom barrier backward induction
            price = _barrier_backward_induction_trinomial(
                lattice=lattice,
                base_payoff=base_payoff,
                barrier=barrier,
                is_up_barrier=(barrier_type == BarrierType.UP_AND_OUT),
                is_american=is_american,
            )
            return TreeResult(
                price=price,
                n_steps=n_steps,
                tree_type=self.name,
            )
        else:
            # Knock-in via parity
            knockout_type = (
                BarrierType.DOWN_AND_OUT
                if barrier_type == BarrierType.DOWN_AND_IN
                else BarrierType.UP_AND_OUT
            )
            vanilla_result = self.price(
                spot, strike, maturity, volatility, rate, dividend,
                is_call, is_american, n_steps, compute_greeks=False,
            )
            knockout_result = self.price_barrier(
                spot, strike, barrier, maturity, volatility, rate, dividend,
                is_call, knockout_type, is_american, n_steps, barrier_adjustment,
            )
            knockin_price = vanilla_result.price - knockout_result.price
            return TreeResult(
                price=knockin_price,
                n_steps=n_steps,
                tree_type=self.name,
            )


def _barrier_backward_induction_trinomial(
    lattice,
    base_payoff: PayoffFunc,
    barrier: float,
    is_up_barrier: bool,
    is_american: bool,
) -> float:
    """
    Trinomial backward induction with barrier checking at each node.
    """
    n_steps = lattice.n_steps
    discount = lattice.discount
    pu = lattice.up_prob
    pm = lattice.mid_prob
    pd = lattice.down_prob
    spot_tree = lattice.spot_tree
    n_nodes_max = 2 * n_steps + 1

    # Initialize at maturity
    terminal_spots = spot_tree[n_steps, :]
    valid_mask = terminal_spots > 0
    values = np.zeros(n_nodes_max)
    values[valid_mask] = base_payoff(terminal_spots[valid_mask])

    # Zero out where barrier breached
    if is_up_barrier:
        knocked_out = terminal_spots >= barrier
    else:
        knocked_out = (terminal_spots <= barrier) & (terminal_spots > 0)
    values = np.where(knocked_out, 0.0, values)

    # Work backwards
    for i in range(n_steps - 1, -1, -1):
        new_values = np.zeros(n_nodes_max)

        for j in range(-i, i + 1):
            idx = j + n_steps
            v_up = values[idx + 1]
            v_mid = values[idx]
            v_down = values[idx - 1]

            continuation = discount * (pu * v_up + pm * v_mid + pd * v_down)
            spot = spot_tree[i, idx]

            if is_american and spot > 0:
                intrinsic = base_payoff(np.array([spot]))[0]
                new_values[idx] = max(intrinsic, continuation)
            else:
                new_values[idx] = continuation

            # Zero out if barrier breached
            if spot > 0:
                if is_up_barrier:
                    if spot >= barrier:
                        new_values[idx] = 0.0
                else:
                    if spot <= barrier:
                        new_values[idx] = 0.0

        values = new_values

    return values[n_steps]


def _create_knockout_payoff(
    base_payoff: PayoffFunc,
    barrier: float,
    barrier_type: BarrierType,
) -> PayoffFunc:
    """Create a knock-out adjusted payoff function."""
    is_up = barrier_type in (BarrierType.UP_AND_OUT, BarrierType.UP_AND_IN)

    def knockout_payoff(spots: NDArray[np.float64]) -> NDArray[np.float64]:
        values = base_payoff(spots)
        if is_up:
            knocked_out = spots >= barrier
        else:
            knocked_out = spots <= barrier
        return np.where(knocked_out, 0.0, values)

    return knockout_payoff
