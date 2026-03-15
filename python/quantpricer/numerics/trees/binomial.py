"""
Binomial Tree Solver
====================

TreeSolver implementation using binomial lattices.

This module provides the BinomialTreeSolver class that implements the
TreeSolver protocol for pricing options using binomial trees.

Supported tree types:
- CRR (Cox-Ross-Rubinstein): Default, symmetric u = exp(σ√Δt), d = 1/u
- JR (Jarrow-Rudd): Equal risk-neutral probabilities (p=0.5)
- LR (Leisen-Reimer): Better ATM convergence via Peizer-Pratt inversion
- Tian: Third-moment matching for improved accuracy

Example:
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>> solver = get_tree_solver("crr")
    >>> result = solver.price(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05,
    ...     is_call=True, is_american=False, n_steps=500,
    ... )
    >>> print(f"European call: {result.price:.4f}")

References:
    Cox, Ross, Rubinstein (1979). "Option Pricing: A Simplified Approach"
    Leisen, Reimer (1996). "Binomial Models for Option Valuation"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import (
    BarrierType,
    BinomialType,
    ExerciseFunc,
    PayoffFunc,
    TreeResult,
    TreeSolver,
    call_payoff,
    put_payoff,
)
from quantpricer.numerics.trees.lattice import BinomialLatticeBuilder
from quantpricer.numerics.trees.backward_induction import backward_induction


@dataclass
class BinomialTreeSolver:
    """
    Binomial tree solver implementing TreeSolver protocol.

    This solver combines lattice construction and backward induction
    to price vanilla and exotic options.

    Attributes:
        tree_type: Type of binomial tree (CRR, JR, LR, TIAN)

    Example:
        >>> solver = BinomialTreeSolver(BinomialType.CRR)
        >>> result = solver.price(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_american=True,
        ... )
        >>> print(f"American option: {result.price:.4f}")
    """

    tree_type: BinomialType = BinomialType.CRR

    @property
    def name(self) -> str:
        """Solver name."""
        return f"Binomial-{self.tree_type.value.upper()}"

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
        Price vanilla option using binomial tree.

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
        # Build lattice
        builder = BinomialLatticeBuilder(tree_type=self.tree_type)
        lattice = builder.build(
            spot=spot,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            maturity=maturity,
            n_steps=n_steps,
        )

        # Create payoff function
        payoff = call_payoff(strike) if is_call else put_payoff(strike)

        # Run backward induction
        result = backward_induction(
            lattice=lattice,
            payoff=payoff,
            is_american=is_american,
            compute_greeks=compute_greeks,
        )

        # Update tree type in result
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
        builder = BinomialLatticeBuilder(tree_type=self.tree_type)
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
        Price barrier option using binomial tree.

        The barrier condition is checked at each node. For knock-out options,
        nodes beyond the barrier have zero value. For knock-in options,
        a separate tree prices the knock-in portion.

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
        builder = BinomialLatticeBuilder(tree_type=self.tree_type)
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
            price = _barrier_backward_induction(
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
            # Knock-in: price as vanilla - knock-out (parity)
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


def _barrier_backward_induction(
    lattice,
    base_payoff: PayoffFunc,
    barrier: float,
    is_up_barrier: bool,
    is_american: bool,
) -> float:
    """
    Backward induction with barrier checking at each node.

    For knock-out options, any node that breaches the barrier
    has value set to zero.
    """
    n_steps = lattice.n_steps

    # Validate lattice has at least one step
    if n_steps < 1:
        raise ValueError(f"lattice must have at least 1 step, got {n_steps}")

    discount = lattice.discount
    p = lattice.up_prob
    q = 1.0 - p
    spot_tree = lattice.spot_tree

    # Initialize values at maturity
    terminal_spots = spot_tree[n_steps, : n_steps + 1]
    values = base_payoff(terminal_spots)

    # Zero out values where barrier is breached at maturity
    if is_up_barrier:
        knocked_out = terminal_spots >= barrier
    else:
        knocked_out = terminal_spots <= barrier
    values = np.where(knocked_out, 0.0, values)

    # Work backwards
    for i in range(n_steps - 1, -1, -1):
        spots = spot_tree[i, : i + 1]

        # Discounted expected values
        continuation = discount * (p * values[1 : i + 2] + q * values[: i + 1])

        if is_american:
            intrinsic = base_payoff(spots)
            values = np.maximum(intrinsic, continuation)
        else:
            values = continuation

        # Zero out values where barrier is breached at this time step
        if is_up_barrier:
            knocked_out = spots >= barrier
        else:
            knocked_out = spots <= barrier
        values = np.where(knocked_out, 0.0, values)

    return values[0]


def _create_knockout_payoff(
    base_payoff: PayoffFunc,
    barrier: float,
    barrier_type: BarrierType,
    adjustment: str,
) -> PayoffFunc:
    """Create a knock-out adjusted payoff function."""
    is_up = barrier_type in (BarrierType.UP_AND_OUT, BarrierType.UP_AND_IN)

    def knockout_payoff(spots: NDArray[np.float64]) -> NDArray[np.float64]:
        values = base_payoff(spots)
        if is_up:
            # Up barrier: knock out if spot >= barrier
            knocked_out = spots >= barrier
        else:
            # Down barrier: knock out if spot <= barrier
            knocked_out = spots <= barrier
        return np.where(knocked_out, 0.0, values)

    return knockout_payoff
