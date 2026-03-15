"""
Multi-Asset Tree Methods
========================

Implements correlated lattice methods for multi-asset option pricing.

This module provides:
- Two-asset binomial trees with correlation
- Spread option pricing
- Basket option pricing
- General multi-asset support

The correlation between assets is handled using a rotated/skewed lattice
construction that matches the covariance structure.

Example:
    >>> from quantpricer.numerics.trees import MultiAssetTreeSolver
    >>>
    >>> solver = MultiAssetTreeSolver()
    >>> result = solver.price_spread_option(
    ...     spots=[100.0, 95.0],
    ...     strike=5.0,
    ...     maturity=1.0,
    ...     volatilities=[0.2, 0.25],
    ...     rate=0.05,
    ...     correlation=0.5,
    ...     is_call=True,
    ... )

References:
    Rubinstein (1994). "Return to Oz: A Framework for Multi-Asset Options"
    Boyle, Evnine, Gibbs (1989). "Numerical Evaluation of Multivariate Contingent Claims"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import TreeResult


# Type alias for multi-asset payoff
MultiAssetPayoff = Callable[[NDArray[np.float64]], np.ndarray]


@dataclass
class MultiAssetLattice:
    """
    Data structure for a two-asset lattice.

    Attributes:
        spot1_grid: 2D array of asset 1 prices at each node
        spot2_grid: 2D array of asset 2 prices at each node
        probabilities: Tuple of (p_uu, p_ud, p_du, p_dd) transition probabilities
        dt: Time step
        n_steps: Number of time steps
    """

    spot1_grid: NDArray[np.float64]
    spot2_grid: NDArray[np.float64]
    probabilities: Tuple[float, float, float, float]
    dt: float
    n_steps: int


@dataclass
class MultiAssetTreeSolver:
    """
    Multi-asset tree solver for correlated assets.

    Implements a two-asset binomial tree following the Rubinstein (1994)
    construction that properly handles correlation.

    Attributes:
        n_steps: Default number of time steps (default: 50)

    Example:
        >>> solver = MultiAssetTreeSolver(n_steps=100)
        >>> result = solver.price_spread_option(
        ...     spots=[100, 100],
        ...     strike=0,
        ...     maturity=1.0,
        ...     volatilities=[0.2, 0.2],
        ...     rate=0.05,
        ...     correlation=0.3,
        ... )
    """

    n_steps: int = 50

    @property
    def name(self) -> str:
        """Solver name."""
        return "MultiAsset-Binomial"

    def build_lattice(
        self,
        spots: List[float],
        volatilities: List[float],
        rate: float,
        dividends: List[float],
        correlation: float,
        maturity: float,
        n_steps: Optional[int] = None,
    ) -> MultiAssetLattice:
        """
        Build a two-asset binomial lattice.

        Uses the Rubinstein (1994) construction with four branches at each
        node: (up, up), (up, down), (down, up), (down, down).

        Args:
            spots: List of [S1, S2] spot prices
            volatilities: List of [sigma1, sigma2] volatilities
            rate: Risk-free rate
            dividends: List of [q1, q2] dividend yields
            correlation: Correlation between assets (-1 to 1)
            maturity: Time to maturity
            n_steps: Number of time steps (uses self.n_steps if None)

        Returns:
            MultiAssetLattice with grid and probabilities
        """
        if len(spots) != 2:
            raise ValueError("Multi-asset solver currently supports 2 assets only")
        if abs(correlation) > 1:
            raise ValueError("Correlation must be between -1 and 1")

        steps = n_steps if n_steps is not None else self.n_steps
        dt = maturity / steps

        S1, S2 = spots
        sigma1, sigma2 = volatilities
        q1, q2 = dividends

        # Up and down factors (CRR-style)
        u1 = np.exp(sigma1 * np.sqrt(dt))
        d1 = 1.0 / u1
        u2 = np.exp(sigma2 * np.sqrt(dt))
        d2 = 1.0 / u2

        # Risk-neutral drift
        drift1 = np.exp((rate - q1) * dt)
        drift2 = np.exp((rate - q2) * dt)

        # Individual asset risk-neutral probabilities
        p1 = (drift1 - d1) / (u1 - d1)
        p2 = (drift2 - d2) / (u2 - d2)

        # Joint probabilities that match correlation
        # From: E[Z1*Z2] = rho where Z = (S/S0 - E[S/S0]) / std(S/S0)
        # This uses the correlation matching approach
        p_uu, p_ud, p_du, p_dd = self._compute_joint_probabilities(
            p1, p2, correlation, u1, d1, u2, d2, sigma1, sigma2, dt
        )

        # Build the lattice grids
        # At step i, there are (i+1)^2 possible states
        # Store as 2D grids where [j, k] represents j ups for asset 1, k ups for asset 2
        spot1_grid = np.zeros((steps + 1, steps + 1))
        spot2_grid = np.zeros((steps + 1, steps + 1))

        for j in range(steps + 1):
            for k in range(steps + 1):
                # Asset 1: j ups, (steps-j) downs
                spot1_grid[j, k] = S1 * (u1 ** j) * (d1 ** (steps - j))
                # Asset 2: k ups, (steps-k) downs
                spot2_grid[j, k] = S2 * (u2 ** k) * (d2 ** (steps - k))

        return MultiAssetLattice(
            spot1_grid=spot1_grid,
            spot2_grid=spot2_grid,
            probabilities=(p_uu, p_ud, p_du, p_dd),
            dt=dt,
            n_steps=steps,
        )

    def _compute_joint_probabilities(
        self,
        p1: float,
        p2: float,
        rho: float,
        u1: float,
        d1: float,
        u2: float,
        d2: float,
        sigma1: float,
        sigma2: float,
        dt: float,
    ) -> Tuple[float, float, float, float]:
        """
        Compute joint transition probabilities matching correlation.

        The four probabilities must satisfy:
        1. p_uu + p_ud + p_du + p_dd = 1
        2. p_uu + p_ud = p1 (marginal for asset 1 going up)
        3. p_uu + p_du = p2 (marginal for asset 2 going up)
        4. Match correlation: E[(X1-mu1)(X2-mu2)] = rho * sigma1 * sigma2 * dt

        These four constraints uniquely determine the four probabilities.
        """
        # The fourth constraint determines p_uu
        # E[X1*X2] where Xi = log(Si'/Si) ≈ ±sigma_i*sqrt(dt)
        # After some algebra, we get:
        # p_uu - p1*p2 = rho * sqrt(p1*(1-p1)*p2*(1-p2))
        # This is from matching the covariance

        adjustment = rho * np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))

        p_uu = p1 * p2 + adjustment
        p_ud = p1 * (1 - p2) - adjustment
        p_du = (1 - p1) * p2 - adjustment
        p_dd = (1 - p1) * (1 - p2) + adjustment

        # Ensure probabilities are valid (can be violated for extreme correlations)
        eps = 1e-10
        p_uu = max(eps, min(1 - eps, p_uu))
        p_ud = max(eps, min(1 - eps, p_ud))
        p_du = max(eps, min(1 - eps, p_du))
        p_dd = max(eps, min(1 - eps, p_dd))

        # Renormalize
        total = p_uu + p_ud + p_du + p_dd
        return (p_uu / total, p_ud / total, p_du / total, p_dd / total)

    def price_spread_option(
        self,
        spots: List[float],
        strike: float,
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        dividends: Optional[List[float]] = None,
        is_call: bool = True,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price a spread option: max(S1 - S2 - K, 0) for call.

        Args:
            spots: [S1, S2] spot prices
            strike: Strike price K
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_call: True for call, False for put
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        divs = dividends if dividends is not None else [0.0, 0.0]

        def payoff(spot1: float, spot2: float) -> float:
            spread = spot1 - spot2 - strike
            return max(spread, 0.0) if is_call else max(-spread, 0.0)

        return self._price_two_asset_option(
            spots=spots,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=divs,
            payoff_func=payoff,
            is_american=is_american,
            n_steps=n_steps,
        )

    def price_basket_option(
        self,
        spots: List[float],
        strike: float,
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        weights: Optional[List[float]] = None,
        dividends: Optional[List[float]] = None,
        is_call: bool = True,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price a basket option: max(w1*S1 + w2*S2 - K, 0) for call.

        Args:
            spots: [S1, S2] spot prices
            strike: Strike price K
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            weights: [w1, w2] basket weights (default [0.5, 0.5])
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_call: True for call, False for put
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        w = weights if weights is not None else [0.5, 0.5]
        divs = dividends if dividends is not None else [0.0, 0.0]

        def payoff(spot1: float, spot2: float) -> float:
            basket = w[0] * spot1 + w[1] * spot2 - strike
            return max(basket, 0.0) if is_call else max(-basket, 0.0)

        return self._price_two_asset_option(
            spots=spots,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=divs,
            payoff_func=payoff,
            is_american=is_american,
            n_steps=n_steps,
        )

    def price_best_of_option(
        self,
        spots: List[float],
        strike: float,
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        dividends: Optional[List[float]] = None,
        is_call: bool = True,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price a best-of option: max(max(S1, S2) - K, 0) for call.

        Args:
            spots: [S1, S2] spot prices
            strike: Strike price K
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_call: True for call, False for put
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        divs = dividends if dividends is not None else [0.0, 0.0]

        def payoff(spot1: float, spot2: float) -> float:
            best = max(spot1, spot2) - strike
            return max(best, 0.0) if is_call else max(-best, 0.0)

        return self._price_two_asset_option(
            spots=spots,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=divs,
            payoff_func=payoff,
            is_american=is_american,
            n_steps=n_steps,
        )

    def price_worst_of_option(
        self,
        spots: List[float],
        strike: float,
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        dividends: Optional[List[float]] = None,
        is_call: bool = True,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price a worst-of option: max(min(S1, S2) - K, 0) for call.

        Args:
            spots: [S1, S2] spot prices
            strike: Strike price K
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_call: True for call, False for put
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        divs = dividends if dividends is not None else [0.0, 0.0]

        def payoff(spot1: float, spot2: float) -> float:
            worst = min(spot1, spot2) - strike
            return max(worst, 0.0) if is_call else max(-worst, 0.0)

        return self._price_two_asset_option(
            spots=spots,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=divs,
            payoff_func=payoff,
            is_american=is_american,
            n_steps=n_steps,
        )

    def price_exchange_option(
        self,
        spots: List[float],
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        dividends: Optional[List[float]] = None,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price an exchange option: max(S1 - S2, 0).

        Also known as a Margrabe option. This is a spread option with K=0.

        Args:
            spots: [S1, S2] spot prices
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        return self.price_spread_option(
            spots=spots,
            strike=0.0,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=dividends,
            is_call=True,
            is_american=is_american,
            n_steps=n_steps,
        )

    def price_with_payoff(
        self,
        spots: List[float],
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        payoff_func: Callable[[float, float], float],
        dividends: Optional[List[float]] = None,
        is_american: bool = False,
        n_steps: Optional[int] = None,
    ) -> TreeResult:
        """
        Price a two-asset option with custom payoff function.

        Args:
            spots: [S1, S2] spot prices
            maturity: Time to maturity
            volatilities: [sigma1, sigma2] volatilities
            rate: Risk-free rate
            correlation: Correlation between assets
            payoff_func: Function (S1, S2) -> payoff
            dividends: [q1, q2] dividend yields (default [0, 0])
            is_american: True for American exercise
            n_steps: Number of steps (uses default if None)

        Returns:
            TreeResult with price
        """
        divs = dividends if dividends is not None else [0.0, 0.0]

        return self._price_two_asset_option(
            spots=spots,
            maturity=maturity,
            volatilities=volatilities,
            rate=rate,
            correlation=correlation,
            dividends=divs,
            payoff_func=payoff_func,
            is_american=is_american,
            n_steps=n_steps,
        )

    def _price_two_asset_option(
        self,
        spots: List[float],
        maturity: float,
        volatilities: List[float],
        rate: float,
        correlation: float,
        dividends: List[float],
        payoff_func: Callable[[float, float], float],
        is_american: bool,
        n_steps: Optional[int],
    ) -> TreeResult:
        """Core pricing logic for two-asset options."""
        lattice = self.build_lattice(
            spots=spots,
            volatilities=volatilities,
            rate=rate,
            dividends=dividends,
            correlation=correlation,
            maturity=maturity,
            n_steps=n_steps,
        )

        n = lattice.n_steps
        p_uu, p_ud, p_du, p_dd = lattice.probabilities
        discount = np.exp(-rate * lattice.dt)

        # Initialize option values at maturity
        values = np.zeros((n + 1, n + 1))
        for j in range(n + 1):
            for k in range(n + 1):
                S1 = lattice.spot1_grid[j, k]
                S2 = lattice.spot2_grid[j, k]
                values[j, k] = payoff_func(S1, S2)

        # Backward induction
        for i in range(n - 1, -1, -1):
            new_values = np.zeros((i + 1, i + 1))
            for j in range(i + 1):
                for k in range(i + 1):
                    # Expected value from four possible transitions
                    cont = (
                        p_uu * values[j + 1, k + 1]
                        + p_ud * values[j + 1, k]
                        + p_du * values[j, k + 1]
                        + p_dd * values[j, k]
                    ) * discount

                    if is_american:
                        # Get spot prices at this node
                        # We need to recalculate spots for step i
                        S1, S2 = spots
                        sigma1, sigma2 = volatilities
                        u1 = np.exp(sigma1 * np.sqrt(lattice.dt))
                        d1 = 1.0 / u1
                        u2 = np.exp(sigma2 * np.sqrt(lattice.dt))
                        d2 = 1.0 / u2

                        S1_node = S1 * (u1 ** j) * (d1 ** (i - j))
                        S2_node = S2 * (u2 ** k) * (d2 ** (i - k))

                        exercise = payoff_func(S1_node, S2_node)
                        new_values[j, k] = max(cont, exercise)
                    else:
                        new_values[j, k] = cont

            values = new_values

        return TreeResult(
            price=values[0, 0],
            delta=None,
            gamma=None,
            theta=None,
        )


def get_multi_asset_solver(n_steps: int = 50) -> MultiAssetTreeSolver:
    """
    Factory function to get a multi-asset tree solver.

    Args:
        n_steps: Default number of time steps

    Returns:
        MultiAssetTreeSolver instance

    Example:
        >>> solver = get_multi_asset_solver(n_steps=100)
        >>> result = solver.price_spread_option(...)
    """
    return MultiAssetTreeSolver(n_steps=n_steps)
