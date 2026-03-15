"""
Backward Induction Engine for Tree Methods
===========================================

Generic backward induction algorithm for pricing options on lattices.

This module provides:
- backward_induction(): Core algorithm for European/American/Bermudan options
- compute_greeks_from_tree(): Calculate delta, gamma, theta from tree values
- extract_early_exercise_boundary(): Find critical spot prices for early exercise

The backward induction algorithm works by:
1. Setting terminal values at maturity from the payoff function
2. Working backwards through the tree, discounting expected values
3. For American/Bermudan, comparing continuation vs exercise at each node

Example:
    >>> from quantpricer.numerics.trees import create_lattice, call_payoff
    >>> from quantpricer.numerics.trees.backward_induction import backward_induction
    >>>
    >>> lattice = create_lattice(spot=100, volatility=0.2, rate=0.05,
    ...                          dividend=0.0, maturity=1.0, n_steps=100)
    >>> payoff = call_payoff(strike=100)
    >>> result = backward_induction(lattice, payoff, is_american=False)
    >>> print(f"European call: {result.price:.4f}")

References:
    Cox, Ross, Rubinstein (1979). "Option Pricing: A Simplified Approach"
    Hull (2021). "Options, Futures, and Other Derivatives", Ch. 13
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import (
    ExerciseFunc,
    ExerciseStyle,
    LatticeData,
    PayoffFunc,
    TreeResult,
)


# =============================================================================
# Core Backward Induction
# =============================================================================


def backward_induction(
    lattice: LatticeData,
    payoff: PayoffFunc,
    is_american: bool = False,
    exercise_func: Optional[ExerciseFunc] = None,
    exercise_times: Optional[List[float]] = None,
    compute_greeks: bool = True,
    store_values: bool = False,
) -> TreeResult:
    """
    Perform backward induction on a lattice to price an option.

    This is the core pricing algorithm for tree methods. It works by:
    1. Computing terminal payoffs at maturity
    2. Working backwards, computing discounted expected values
    3. For American options, taking max of continuation and exercise

    Args:
        lattice: LatticeData from a lattice builder
        payoff: Payoff function mapping spot prices to payoffs
        is_american: If True, allow early exercise at any node
        exercise_func: Custom exercise decision function (overrides is_american)
        exercise_times: For Bermudan options, list of exercise times
        compute_greeks: Whether to compute delta, gamma, theta
        store_values: Whether to store full value tree (memory intensive)

    Returns:
        TreeResult with price, Greeks, and optionally early exercise boundary

    Example:
        >>> lattice = create_lattice(spot=100, volatility=0.2, rate=0.05,
        ...                          dividend=0.0, maturity=1.0, n_steps=100)
        >>> payoff = put_payoff(strike=100)
        >>> result = backward_induction(lattice, payoff, is_american=True)
        >>> print(f"American put: {result.price:.4f}, Delta: {result.delta:.4f}")
    """
    n_steps = lattice.n_steps
    dt = lattice.dt
    discount = lattice.discount

    # Determine exercise style
    if exercise_func is not None:
        exercise_style = ExerciseStyle.BERMUDAN  # Custom exercise logic
    elif exercise_times is not None:
        exercise_style = ExerciseStyle.BERMUDAN
    elif is_american:
        exercise_style = ExerciseStyle.AMERICAN
    else:
        exercise_style = ExerciseStyle.EUROPEAN

    if lattice.is_trinomial:
        return _backward_induction_trinomial(
            lattice=lattice,
            payoff=payoff,
            exercise_style=exercise_style,
            exercise_func=exercise_func,
            exercise_times=exercise_times,
            compute_greeks=compute_greeks,
            store_values=store_values,
        )
    else:
        return _backward_induction_binomial(
            lattice=lattice,
            payoff=payoff,
            exercise_style=exercise_style,
            exercise_func=exercise_func,
            exercise_times=exercise_times,
            compute_greeks=compute_greeks,
            store_values=store_values,
        )


def _backward_induction_binomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    exercise_style: ExerciseStyle,
    exercise_func: Optional[ExerciseFunc],
    exercise_times: Optional[List[float]],
    compute_greeks: bool,
    store_values: bool,
) -> TreeResult:
    """Backward induction for binomial trees."""
    n_steps = lattice.n_steps
    dt = lattice.dt
    discount = lattice.discount
    p = lattice.up_prob
    q = 1.0 - p  # Down probability

    spot_tree = lattice.spot_tree

    # Initialize value tree at maturity
    # values[j] = option value at node j (j up moves)
    values = payoff(spot_tree[n_steps, : n_steps + 1])

    # For European price comparison
    european_values = values.copy() if exercise_style != ExerciseStyle.EUROPEAN else None

    # Track early exercise boundary
    early_exercise_boundary: List[float] = []

    # Store value tree if requested
    value_tree = None
    if store_values:
        value_tree = np.zeros((n_steps + 1, n_steps + 1))
        value_tree[n_steps, : n_steps + 1] = values

    # Work backwards through the tree
    for i in range(n_steps - 1, -1, -1):
        t = i * dt  # Current time

        # Get spot prices at this time step
        spots = spot_tree[i, : i + 1]

        # Discounted expected values (continuation values)
        continuation = discount * (p * values[1 : i + 2] + q * values[: i + 1])

        # Check for early exercise
        if exercise_style == ExerciseStyle.AMERICAN:
            intrinsic = payoff(spots)
            exercise_mask = intrinsic > continuation
            values = np.where(exercise_mask, intrinsic, continuation)

            # Record exercise boundary (highest/lowest spot where exercise optimal)
            if np.any(exercise_mask):
                exercise_spots = spots[exercise_mask]
                # For puts, boundary is highest spot; for calls, lowest spot
                # We'll record both min and max
                early_exercise_boundary.append(
                    (exercise_spots.min(), exercise_spots.max())
                )
            else:
                early_exercise_boundary.append(None)

        elif exercise_style == ExerciseStyle.BERMUDAN:
            if exercise_func is not None:
                # Custom exercise function
                intrinsic = payoff(spots)
                exercise_mask = exercise_func(spots, continuation, t)
                values = np.where(exercise_mask, intrinsic, continuation)
            elif exercise_times is not None:
                # Check if current time is an exercise date
                is_exercise_date = any(
                    abs(t - et) < dt / 2 for et in exercise_times
                )
                if is_exercise_date:
                    intrinsic = payoff(spots)
                    values = np.maximum(intrinsic, continuation)
                else:
                    values = continuation
            else:
                values = continuation
        else:
            # European - just continue
            values = continuation

        # Store values if requested
        if store_values:
            value_tree[i, : i + 1] = values

        # Also track European values for comparison
        if european_values is not None:
            european_values = discount * (
                p * european_values[1 : i + 2] + q * european_values[: i + 1]
            )

    # Extract price at root
    price = values[0]
    european_price = european_values[0] if european_values is not None else None

    # Compute Greeks if requested
    delta, gamma, theta = None, None, None
    if compute_greeks and n_steps >= 2:
        delta, gamma, theta = _compute_greeks_binomial(
            lattice, payoff, price, exercise_style, exercise_func, exercise_times
        )

    # Process early exercise boundary
    boundary_array = None
    if early_exercise_boundary:
        # Reverse since we collected backwards
        early_exercise_boundary.reverse()
        # Extract just the critical prices (ignoring None entries)
        boundary_values = [
            b[0] if b is not None else np.nan for b in early_exercise_boundary
        ]
        boundary_array = np.array(boundary_values)

    return TreeResult(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta,
        early_exercise_boundary=boundary_array,
        european_price=european_price,
        n_steps=n_steps,
        tree_type="binomial",
        convergence_info={},
    )


def _backward_induction_trinomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    exercise_style: ExerciseStyle,
    exercise_func: Optional[ExerciseFunc],
    exercise_times: Optional[List[float]],
    compute_greeks: bool,
    store_values: bool,
) -> TreeResult:
    """Backward induction for trinomial trees."""
    n_steps = lattice.n_steps
    dt = lattice.dt
    discount = lattice.discount
    pu = lattice.up_prob
    pm = lattice.mid_prob
    pd = lattice.down_prob

    spot_tree = lattice.spot_tree
    n_nodes_max = 2 * n_steps + 1

    # Initialize value tree at maturity
    # At step n, we have nodes from index (n_steps - n_steps) to (n_steps + n_steps)
    # i.e., indices 0 to 2*n_steps in the centered representation
    terminal_spots = spot_tree[n_steps, :]
    # Filter out zeros (unused nodes)
    valid_mask = terminal_spots > 0
    values = np.zeros(n_nodes_max)
    values[valid_mask] = payoff(terminal_spots[valid_mask])

    # For European price comparison
    european_values = values.copy() if exercise_style != ExerciseStyle.EUROPEAN else None

    # Track early exercise boundary
    early_exercise_boundary: List[Optional[Tuple[float, float]]] = []

    # Work backwards through the tree
    for i in range(n_steps - 1, -1, -1):
        t = i * dt

        # At step i, valid nodes are from (n_steps - i) to (n_steps + i)
        # These correspond to j = -i to +i (centered at n_steps)
        new_values = np.zeros(n_nodes_max)

        for j in range(-i, i + 1):
            idx = j + n_steps  # Convert to array index

            # Expected value: pu * V(up) + pm * V(mid) + pd * V(down)
            # up: j+1, mid: j, down: j-1
            v_up = values[idx + 1]
            v_mid = values[idx]
            v_down = values[idx - 1]

            continuation = discount * (pu * v_up + pm * v_mid + pd * v_down)
            spot = spot_tree[i, idx]

            if exercise_style == ExerciseStyle.AMERICAN:
                intrinsic = payoff(np.array([spot]))[0]
                new_values[idx] = max(intrinsic, continuation)
            elif exercise_style == ExerciseStyle.BERMUDAN:
                if exercise_times is not None:
                    is_exercise_date = any(
                        abs(t - et) < dt / 2 for et in exercise_times
                    )
                    if is_exercise_date:
                        intrinsic = payoff(np.array([spot]))[0]
                        new_values[idx] = max(intrinsic, continuation)
                    else:
                        new_values[idx] = continuation
                else:
                    new_values[idx] = continuation
            else:
                new_values[idx] = continuation

        values = new_values

        # Update European values
        if european_values is not None:
            new_euro = np.zeros(n_nodes_max)
            for j in range(-i, i + 1):
                idx = j + n_steps
                v_up = european_values[idx + 1]
                v_mid = european_values[idx]
                v_down = european_values[idx - 1]
                new_euro[idx] = discount * (pu * v_up + pm * v_mid + pd * v_down)
            european_values = new_euro

    # Price at root (j=0, idx=n_steps)
    price = values[n_steps]
    european_price = european_values[n_steps] if european_values is not None else None

    # Compute Greeks
    delta, gamma, theta = None, None, None
    if compute_greeks and n_steps >= 2:
        delta, gamma, theta = _compute_greeks_trinomial(lattice, values, n_steps)

    return TreeResult(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta,
        early_exercise_boundary=None,  # TODO: implement for trinomial
        european_price=european_price,
        n_steps=n_steps,
        tree_type="trinomial",
        convergence_info={},
    )


# =============================================================================
# Greeks Computation
# =============================================================================


def _compute_greeks_binomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    price: float,
    exercise_style: ExerciseStyle,
    exercise_func: Optional[ExerciseFunc],
    exercise_times: Optional[List[float]],
) -> Tuple[float, float, float]:
    """
    Compute Greeks from a binomial tree.

    Uses the values at nodes (1,1), (1,0) for delta and
    (2,2), (2,1), (2,0) for gamma.
    """
    n_steps = lattice.n_steps
    dt = lattice.dt
    discount = lattice.discount
    p = lattice.up_prob
    q = 1.0 - p
    spot_tree = lattice.spot_tree

    # We need to recompute values at first few time steps
    # This is inefficient but accurate. For production, we'd cache the tree.

    # Terminal values
    terminal_values = payoff(spot_tree[n_steps, : n_steps + 1])
    values = terminal_values.copy()

    # Backward to step 2
    for i in range(n_steps - 1, 1, -1):
        t = i * dt
        spots = spot_tree[i, : i + 1]
        continuation = discount * (p * values[1 : i + 2] + q * values[: i + 1])

        if exercise_style == ExerciseStyle.AMERICAN:
            intrinsic = payoff(spots)
            values = np.maximum(intrinsic, continuation)
        elif exercise_style == ExerciseStyle.BERMUDAN and exercise_times:
            is_ex = any(abs(t - et) < dt / 2 for et in exercise_times)
            if is_ex:
                intrinsic = payoff(spots)
                values = np.maximum(intrinsic, continuation)
            else:
                values = continuation
        else:
            values = continuation

    # Values at step 2: values[0], values[1], values[2]
    V_2_0 = values[0]  # 0 up moves (2 down)
    V_2_1 = values[1]  # 1 up, 1 down
    V_2_2 = values[2]  # 2 up moves

    # Now step back to step 1
    t = dt
    spots_1 = spot_tree[1, :2]
    cont_1 = discount * (p * values[1:3] + q * values[:2])

    if exercise_style == ExerciseStyle.AMERICAN:
        intrinsic_1 = payoff(spots_1)
        values_1 = np.maximum(intrinsic_1, cont_1)
    elif exercise_style == ExerciseStyle.BERMUDAN and exercise_times:
        is_ex = any(abs(t - et) < dt / 2 for et in exercise_times)
        if is_ex:
            intrinsic_1 = payoff(spots_1)
            values_1 = np.maximum(intrinsic_1, cont_1)
        else:
            values_1 = cont_1
    else:
        values_1 = cont_1

    V_1_0 = values_1[0]  # Down
    V_1_1 = values_1[1]  # Up

    # Spot prices
    S_0 = spot_tree[0, 0]
    S_1_u = spot_tree[1, 1]  # Up
    S_1_d = spot_tree[1, 0]  # Down
    S_2_uu = spot_tree[2, 2]
    S_2_ud = spot_tree[2, 1]
    S_2_dd = spot_tree[2, 0]

    # Delta: (V_up - V_down) / (S_up - S_down)
    # Guard against division by zero (can happen if sigma=0 or dt is very small)
    dS_1 = S_1_u - S_1_d
    if abs(dS_1) < 1e-14:
        delta = 0.0
    else:
        delta = (V_1_1 - V_1_0) / dS_1

    # Gamma: Change in delta over spot range
    # Delta at upper node: (V_2_2 - V_2_1) / (S_2_uu - S_2_ud)
    # Delta at lower node: (V_2_1 - V_2_0) / (S_2_ud - S_2_dd)
    dS_2_up = S_2_uu - S_2_ud
    dS_2_down = S_2_ud - S_2_dd
    h = 0.5 * (S_2_uu - S_2_dd)

    if abs(dS_2_up) < 1e-14 or abs(dS_2_down) < 1e-14 or abs(h) < 1e-14:
        gamma = 0.0
    else:
        delta_up = (V_2_2 - V_2_1) / dS_2_up
        delta_down = (V_2_1 - V_2_0) / dS_2_down
        gamma = (delta_up - delta_down) / h

    # Theta: (V_2_1 - V_0) / (2 * dt)
    # V_2_1 is the middle node at step 2, which is approximately same spot as S_0
    theta = (V_2_1 - price) / (2 * dt)

    return delta, gamma, theta


def _compute_greeks_trinomial(
    lattice: LatticeData,
    values: NDArray[np.float64],
    n_steps: int,
) -> Tuple[float, float, float]:
    """
    Compute Greeks from a trinomial tree.

    Uses values at nodes around the root.
    """
    spot_tree = lattice.spot_tree
    dt = lattice.dt

    # Root is at index n_steps
    # At step 1, we have nodes at n_steps-1, n_steps, n_steps+1
    S_0 = spot_tree[0, n_steps]

    # For trinomial, we need values at step 1 to compute Greeks
    # These should be in the values array after backward induction
    # But values was overwritten. We need to re-compute or cache.

    # For now, use finite difference approximation
    # This is a simplified version - full implementation would cache the tree

    S_u = spot_tree[1, n_steps + 1]  # One up
    S_m = spot_tree[1, n_steps]      # Middle
    S_d = spot_tree[1, n_steps - 1]  # One down

    # We don't have V_u, V_m, V_d directly here
    # Return None for now - full implementation would store the tree
    delta = None
    gamma = None
    theta = None

    return delta, gamma, theta


# =============================================================================
# Greeks from Full Tree
# =============================================================================


def compute_greeks_from_tree(
    spot_tree: NDArray[np.float64],
    value_tree: NDArray[np.float64],
    dt: float,
    is_trinomial: bool = False,
) -> Tuple[float, float, float]:
    """
    Compute delta, gamma, theta from stored tree values.

    This function requires the full value tree to be stored during
    backward induction (store_values=True).

    Args:
        spot_tree: Array of spot prices at each node
        value_tree: Array of option values at each node
        dt: Time step size
        is_trinomial: Whether this is a trinomial tree

    Returns:
        (delta, gamma, theta) tuple

    Example:
        >>> result = backward_induction(lattice, payoff, store_values=True)
        >>> delta, gamma, theta = compute_greeks_from_tree(
        ...     lattice.spot_tree, result.value_tree, lattice.dt
        ... )
    """
    if is_trinomial:
        return _greeks_from_trinomial_tree(spot_tree, value_tree, dt)
    else:
        return _greeks_from_binomial_tree(spot_tree, value_tree, dt)


def _greeks_from_binomial_tree(
    spot_tree: NDArray[np.float64],
    value_tree: NDArray[np.float64],
    dt: float,
) -> Tuple[float, float, float]:
    """Compute Greeks from binomial tree values."""
    # Values at step 0, 1, 2
    V_0 = value_tree[0, 0]
    V_1_u = value_tree[1, 1]
    V_1_d = value_tree[1, 0]
    V_2_uu = value_tree[2, 2]
    V_2_ud = value_tree[2, 1]
    V_2_dd = value_tree[2, 0]

    # Spots
    S_0 = spot_tree[0, 0]
    S_1_u = spot_tree[1, 1]
    S_1_d = spot_tree[1, 0]
    S_2_uu = spot_tree[2, 2]
    S_2_ud = spot_tree[2, 1]
    S_2_dd = spot_tree[2, 0]

    # Delta
    # Guard against division by zero (can happen if sigma=0 or dt is very small)
    dS_1 = S_1_u - S_1_d
    if abs(dS_1) < 1e-14:
        delta = 0.0
    else:
        delta = (V_1_u - V_1_d) / dS_1

    # Gamma
    dS_2_up = S_2_uu - S_2_ud
    dS_2_down = S_2_ud - S_2_dd
    h = 0.5 * (S_2_uu - S_2_dd)

    if abs(dS_2_up) < 1e-14 or abs(dS_2_down) < 1e-14 or abs(h) < 1e-14:
        gamma = 0.0
    else:
        delta_up = (V_2_uu - V_2_ud) / dS_2_up
        delta_down = (V_2_ud - V_2_dd) / dS_2_down
        gamma = (delta_up - delta_down) / h

    # Theta
    theta = (V_2_ud - V_0) / (2 * dt)

    return delta, gamma, theta


def _greeks_from_trinomial_tree(
    spot_tree: NDArray[np.float64],
    value_tree: NDArray[np.float64],
    dt: float,
) -> Tuple[float, float, float]:
    """Compute Greeks from trinomial tree values."""
    n_steps = spot_tree.shape[0] - 1
    center = n_steps  # Index of center node

    # Values at step 0, 1
    V_0 = value_tree[0, center]
    V_1_u = value_tree[1, center + 1]
    V_1_m = value_tree[1, center]
    V_1_d = value_tree[1, center - 1]

    # Spots at step 1
    S_1_u = spot_tree[1, center + 1]
    S_1_m = spot_tree[1, center]
    S_1_d = spot_tree[1, center - 1]

    # Delta: central difference
    # Guard against division by zero (can happen if sigma=0 or dt is very small)
    dS = S_1_u - S_1_d
    if abs(dS) < 1e-14:
        delta = 0.0
    else:
        delta = (V_1_u - V_1_d) / dS

    # Gamma: second derivative
    h = S_1_u - S_1_m
    if abs(h) < 1e-14:
        gamma = 0.0
    else:
        gamma = (V_1_u - 2 * V_1_m + V_1_d) / (h * h)

    # Theta: time decay
    theta = (V_1_m - V_0) / dt

    return delta, gamma, theta


# =============================================================================
# Early Exercise Boundary
# =============================================================================


def extract_early_exercise_boundary(
    lattice: LatticeData,
    payoff: PayoffFunc,
    is_call: bool = True,
) -> NDArray[np.float64]:
    """
    Extract the early exercise boundary for an American option.

    The early exercise boundary is the critical spot price at each time
    where the holder should exercise immediately.

    Args:
        lattice: LatticeData with spot tree
        payoff: Payoff function
        is_call: True for call, False for put

    Returns:
        Array of critical spot prices at each time step

    Note:
        This requires running backward induction with American exercise
        and tracking where exercise is optimal.
    """
    # Run backward induction with exercise tracking
    result = backward_induction(
        lattice=lattice,
        payoff=payoff,
        is_american=True,
        compute_greeks=False,
    )

    return result.early_exercise_boundary


# =============================================================================
# Convenience Functions
# =============================================================================


def price_european_binomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    compute_greeks: bool = True,
) -> TreeResult:
    """
    Price a European option using backward induction.

    Convenience wrapper for backward_induction with European exercise.

    Args:
        lattice: LatticeData from a lattice builder
        payoff: Payoff function
        compute_greeks: Whether to compute delta, gamma, theta

    Returns:
        TreeResult with price and Greeks
    """
    return backward_induction(
        lattice=lattice,
        payoff=payoff,
        is_american=False,
        compute_greeks=compute_greeks,
    )


def price_american_binomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    compute_greeks: bool = True,
) -> TreeResult:
    """
    Price an American option using backward induction.

    Convenience wrapper for backward_induction with American exercise.

    Args:
        lattice: LatticeData from a lattice builder
        payoff: Payoff function
        compute_greeks: Whether to compute delta, gamma, theta

    Returns:
        TreeResult with price, Greeks, and early exercise boundary
    """
    return backward_induction(
        lattice=lattice,
        payoff=payoff,
        is_american=True,
        compute_greeks=compute_greeks,
    )


def price_bermudan_binomial(
    lattice: LatticeData,
    payoff: PayoffFunc,
    exercise_times: List[float],
    compute_greeks: bool = True,
) -> TreeResult:
    """
    Price a Bermudan option using backward induction.

    Convenience wrapper for backward_induction with Bermudan exercise.

    Args:
        lattice: LatticeData from a lattice builder
        payoff: Payoff function
        exercise_times: List of times when exercise is allowed
        compute_greeks: Whether to compute delta, gamma, theta

    Returns:
        TreeResult with price and Greeks
    """
    return backward_induction(
        lattice=lattice,
        payoff=payoff,
        is_american=False,
        exercise_times=exercise_times,
        compute_greeks=compute_greeks,
    )
