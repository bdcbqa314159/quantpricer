"""
Convergence Acceleration for Tree Methods
==========================================

Methods to improve convergence and reduce error in tree-based pricing.

This module provides:
- richardson_extrapolate(): Richardson extrapolation for O(1/n) error reduction
- control_variate_price(): Control variate variance reduction
- adaptive_tree_price(): Adaptive step selection for target accuracy
- estimate_error(): Error estimation from tree sequence

Richardson Extrapolation:
    For trees with O(1/n) convergence error, the extrapolated price is:
        V_extrap = 2 * V(2n) - V(n)

    This eliminates the leading error term, achieving O(1/n²) convergence.

Control Variate:
    Using the European price as a control, the adjusted American price is:
        V_american = V_tree_american + (V_analytical_european - V_tree_european)

    This reduces variance when the European price has a closed-form solution.

Example:
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>> from quantpricer.numerics.trees.convergence import richardson_extrapolate
    >>>
    >>> solver = get_tree_solver("crr")
    >>> result = richardson_extrapolate(
    ...     solver,
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05,
    ...     base_steps=100,
    ... )
    >>> print(f"Extrapolated price: {result.price:.6f}")

References:
    Richardson (1911). "The Approximate Arithmetical Solution by Finite
                        Differences of Physical Problems"
    Broadie, Detemple (1996). "American Option Valuation: New Bounds,
                               Approximations, and a Comparison of Existing Methods"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Union

import numpy as np

from quantpricer.numerics.trees.protocols import TreeResult, TreeSolver


# =============================================================================
# Richardson Extrapolation
# =============================================================================


def richardson_extrapolate(
    solver: TreeSolver,
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend: float = 0.0,
    is_call: bool = True,
    is_american: bool = False,
    base_steps: int = 100,
    extrapolation_order: int = 1,
) -> TreeResult:
    """
    Apply Richardson extrapolation to improve tree convergence.

    Richardson extrapolation uses prices at different step sizes to
    eliminate leading error terms. For a tree with O(1/n) error::

        V_extrap = 2 * V(2n) - V(n)

    For O(1/n²) error (after first extrapolation)::

        V_extrap = (4 * V(2n) - V(n)) / 3

    Args:
        solver: TreeSolver instance
        spot: Current spot price
        strike: Strike price
        maturity: Time to maturity
        volatility: Volatility
        rate: Risk-free rate
        dividend: Dividend yield
        is_call: True for call, False for put
        is_american: True for American exercise
        base_steps: Base number of steps (will also compute at 2*base_steps)
        extrapolation_order: Number of extrapolation levels (1 or 2)

    Returns:
        TreeResult with extrapolated price and convergence info

    Example:
        >>> solver = get_tree_solver("crr")
        >>> result = richardson_extrapolate(
        ...     solver, spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, base_steps=200,
        ... )
    """
    common_params = dict(
        spot=spot,
        strike=strike,
        maturity=maturity,
        volatility=volatility,
        rate=rate,
        dividend=dividend,
        is_call=is_call,
        is_american=is_american,
        compute_greeks=False,
    )

    # Price at n steps
    result_n = solver.price(n_steps=base_steps, **common_params)
    V_n = result_n.price

    # Price at 2n steps
    result_2n = solver.price(n_steps=2 * base_steps, **common_params)
    V_2n = result_2n.price

    # First-order Richardson extrapolation: O(1/n) -> O(1/n²)
    V_extrap_1 = 2 * V_2n - V_n

    if extrapolation_order == 1:
        # Estimate error from the extrapolation
        error_estimate = abs(V_2n - V_n)

        return TreeResult(
            price=V_extrap_1,
            n_steps=2 * base_steps,
            tree_type=f"{solver.name}-Richardson1",
            convergence_info={
                "base_price": V_n,
                "double_price": V_2n,
                "error_estimate": error_estimate,
                "extrapolation_order": 1,
            },
        )

    # Second-order extrapolation: need 4n steps
    result_4n = solver.price(n_steps=4 * base_steps, **common_params)
    V_4n = result_4n.price

    # Second extrapolation
    V_extrap_2n_4n = 2 * V_4n - V_2n

    # Second-order Richardson: O(1/n²) -> O(1/n⁴)
    V_extrap_2 = (4 * V_extrap_2n_4n - V_extrap_1) / 3

    error_estimate = abs(V_extrap_2n_4n - V_extrap_1)

    return TreeResult(
        price=V_extrap_2,
        n_steps=4 * base_steps,
        tree_type=f"{solver.name}-Richardson2",
        convergence_info={
            "base_price": V_n,
            "double_price": V_2n,
            "quad_price": V_4n,
            "extrap_1": V_extrap_1,
            "error_estimate": error_estimate,
            "extrapolation_order": 2,
        },
    )


# =============================================================================
# Control Variate
# =============================================================================


def control_variate_price(
    solver: TreeSolver,
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend: float = 0.0,
    is_call: bool = True,
    n_steps: int = 100,
    analytical_european: Optional[float] = None,
) -> TreeResult:
    """
    Price American option using European price as control variate.

    The control variate technique reduces tree bias by using the
    analytical European price::

        V_american = V_tree_american + (V_analytical_european - V_tree_european)

    Args:
        solver: TreeSolver instance
        spot: Current spot price
        strike: Strike price
        maturity: Time to maturity
        volatility: Volatility
        rate: Risk-free rate
        dividend: Dividend yield
        is_call: True for call, False for put
        n_steps: Number of tree steps
        analytical_european: Analytical European price (if None, uses Black-Scholes)

    Returns:
        TreeResult with control-variate-adjusted price

    Example:
        >>> solver = get_tree_solver("crr")
        >>> result = control_variate_price(
        ...     solver, spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_call=False,
        ...     n_steps=200,
        ... )
    """
    common_params = dict(
        spot=spot,
        strike=strike,
        maturity=maturity,
        volatility=volatility,
        rate=rate,
        dividend=dividend,
        is_call=is_call,
        n_steps=n_steps,
        compute_greeks=False,
    )

    # Price American on tree
    american_result = solver.price(is_american=True, **common_params)
    V_tree_american = american_result.price

    # Price European on tree
    european_result = solver.price(is_american=False, **common_params)
    V_tree_european = european_result.price

    # Get analytical European price
    if analytical_european is None:
        analytical_european = _black_scholes(
            spot, strike, maturity, volatility, rate, dividend, is_call
        )

    # Control variate adjustment
    V_adjusted = V_tree_american + (analytical_european - V_tree_european)

    return TreeResult(
        price=V_adjusted,
        european_price=analytical_european,
        n_steps=n_steps,
        tree_type=f"{solver.name}-CV",
        convergence_info={
            "tree_american": V_tree_american,
            "tree_european": V_tree_european,
            "analytical_european": analytical_european,
            "adjustment": analytical_european - V_tree_european,
        },
    )


# =============================================================================
# Adaptive Pricing
# =============================================================================


def adaptive_tree_price(
    solver: TreeSolver,
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend: float = 0.0,
    is_call: bool = True,
    is_american: bool = False,
    target_accuracy: float = 1e-4,
    min_steps: int = 50,
    max_steps: int = 5000,
    compute_greeks: bool = True,
) -> TreeResult:
    """
    Adaptively select number of steps to achieve target accuracy.

    Uses Richardson extrapolation to estimate convergence error and
    doubles steps until the estimated error is below target.

    Args:
        solver: TreeSolver instance
        spot: Current spot price
        strike: Strike price
        maturity: Time to maturity
        volatility: Volatility
        rate: Risk-free rate
        dividend: Dividend yield
        is_call: True for call, False for put
        is_american: True for American exercise
        target_accuracy: Target absolute error
        min_steps: Minimum number of steps
        max_steps: Maximum number of steps
        compute_greeks: Whether to compute Greeks in final result

    Returns:
        TreeResult with price achieving target accuracy

    Example:
        >>> solver = get_tree_solver("crr")
        >>> result = adaptive_tree_price(
        ...     solver, spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05,
        ...     target_accuracy=0.001,
        ... )
        >>> print(f"Steps used: {result.n_steps}")
    """
    common_params = dict(
        spot=spot,
        strike=strike,
        maturity=maturity,
        volatility=volatility,
        rate=rate,
        dividend=dividend,
        is_call=is_call,
        is_american=is_american,
        compute_greeks=False,
    )

    n_steps = min_steps
    prev_price = None
    iterations = 0
    max_iterations = int(np.log2(max_steps / min_steps)) + 1

    while n_steps <= max_steps and iterations < max_iterations:
        result = solver.price(n_steps=n_steps, **common_params)
        current_price = result.price

        if prev_price is not None:
            # Estimate error from Richardson extrapolation idea
            # Error ≈ |V(2n) - V(n)| for O(1/n) convergence
            estimated_error = abs(current_price - prev_price)

            if estimated_error < target_accuracy:
                # Achieved target - apply Richardson extrapolation
                extrap_price = 2 * current_price - prev_price

                # Optionally compute Greeks at final step count
                if compute_greeks:
                    final_result = solver.price(n_steps=n_steps, compute_greeks=True, **{
                        k: v for k, v in common_params.items() if k != 'compute_greeks'
                    })
                    return TreeResult(
                        price=extrap_price,
                        delta=final_result.delta,
                        gamma=final_result.gamma,
                        theta=final_result.theta,
                        n_steps=n_steps,
                        tree_type=f"{solver.name}-Adaptive",
                        convergence_info={
                            "iterations": iterations + 1,
                            "final_error_estimate": estimated_error,
                            "extrapolated": True,
                        },
                    )

                return TreeResult(
                    price=extrap_price,
                    n_steps=n_steps,
                    tree_type=f"{solver.name}-Adaptive",
                    convergence_info={
                        "iterations": iterations + 1,
                        "final_error_estimate": estimated_error,
                        "extrapolated": True,
                    },
                )

        prev_price = current_price
        n_steps *= 2
        iterations += 1

    # Max steps reached - return best estimate with warning
    if compute_greeks:
        final_result = solver.price(
            n_steps=min(n_steps // 2, max_steps),
            compute_greeks=True,
            **{k: v for k, v in common_params.items() if k != 'compute_greeks'},
        )
        return TreeResult(
            price=current_price,
            delta=final_result.delta,
            gamma=final_result.gamma,
            theta=final_result.theta,
            n_steps=min(n_steps // 2, max_steps),
            tree_type=f"{solver.name}-Adaptive",
            convergence_info={
                "iterations": iterations,
                "target_not_achieved": True,
                "final_error_estimate": abs(current_price - prev_price) if prev_price else None,
            },
        )

    return TreeResult(
        price=current_price,
        n_steps=min(n_steps // 2, max_steps),
        tree_type=f"{solver.name}-Adaptive",
        convergence_info={
            "iterations": iterations,
            "target_not_achieved": True,
        },
    )


# =============================================================================
# Error Estimation
# =============================================================================


def estimate_convergence_order(
    solver: TreeSolver,
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend: float = 0.0,
    is_call: bool = True,
    is_american: bool = False,
    step_sequence: Optional[List[int]] = None,
) -> Tuple[float, List[float], List[float]]:
    """
    Estimate the convergence order of a tree method.

    Computes prices at multiple step counts and estimates the
    convergence order p where error ≈ C / n^p.

    Args:
        solver: TreeSolver instance
        spot: Current spot price
        strike: Strike price
        maturity: Time to maturity
        volatility: Volatility
        rate: Risk-free rate
        dividend: Dividend yield
        is_call: True for call, False for put
        is_american: True for American exercise
        step_sequence: List of step counts (default: [50, 100, 200, 400])

    Returns:
        (estimated_order, prices, errors) tuple

    Example:
        >>> solver = get_tree_solver("crr")
        >>> order, prices, errors = estimate_convergence_order(
        ...     solver, spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05,
        ... )
        >>> print(f"Estimated convergence order: {order:.2f}")
    """
    if step_sequence is None:
        step_sequence = [50, 100, 200, 400, 800]

    prices = []
    for n in step_sequence:
        result = solver.price(
            spot=spot,
            strike=strike,
            maturity=maturity,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            is_american=is_american,
            n_steps=n,
            compute_greeks=False,
        )
        prices.append(result.price)

    # Use Richardson extrapolation to estimate "true" value
    # from the two finest grids
    V_fine = 2 * prices[-1] - prices[-2]

    # Compute errors
    errors = [abs(p - V_fine) for p in prices]

    # Estimate order using log-log regression
    # log(error) = log(C) - p * log(n)
    log_n = np.log(step_sequence[:-1])  # Exclude finest grid
    log_err = np.log([e for e in errors[:-1] if e > 1e-15])

    if len(log_err) >= 2:
        # Linear regression
        A = np.vstack([log_n[: len(log_err)], np.ones(len(log_err))]).T
        slope, _ = np.linalg.lstsq(A, log_err, rcond=None)[0]
        estimated_order = -slope
    else:
        estimated_order = 1.0  # Default if can't estimate

    return estimated_order, prices, errors


# =============================================================================
# Helper Functions
# =============================================================================


def _black_scholes(
    spot: float,
    strike: float,
    maturity: float,
    volatility: float,
    rate: float,
    dividend: float,
    is_call: bool,
) -> float:
    """Compute Black-Scholes price for European option."""
    from scipy.stats import norm

    if maturity <= 0:
        if is_call:
            return max(spot - strike, 0)
        return max(strike - spot, 0)

    S = spot
    K = strike
    T = maturity
    r = rate
    q = dividend
    sigma = volatility

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if is_call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
