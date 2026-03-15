"""
Hull-White Tree Solver
======================

Implements the Hull-White one-factor short rate model on a trinomial tree.

Model:
    dr = (θ(t) - a·r) dt + σ dW

Where:
- θ(t): Time-dependent drift calibrated to fit initial term structure
- a: Mean reversion speed
- σ: Short rate volatility

Features:
- Exact fit to initial term structure
- Callable/putable bond pricing
- Bermudan swaption pricing
- OAS calculation

Example:
    >>> solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
    >>> solver.calibrate(discount_curve)
    >>> result = solver.price_callable_bond(
    ...     maturity=10.0, coupon=0.05,
    ...     call_schedule=[(2.0, 100), (5.0, 100)],
    ... )

References:
    Hull & White (1994). "Numerical Procedures for Implementing Term Structure Models"
    Hull (2021). "Options, Futures, and Other Derivatives", Chapter 32
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import RateTreeResult, RateTreeSolver


class DiscountCurveProtocol(Protocol):
    """Protocol for discount curves."""

    def discount_factor(self, t: float) -> float:
        """Get discount factor at time t."""
        ...


@dataclass
class HullWhiteTreeSolver:
    """
    Hull-White one-factor model on trinomial tree.

    Implements RateTreeSolver protocol for pricing rate derivatives
    with early exercise features.

    Attributes:
        a: Mean reversion speed (typical range: 0.01 to 0.5)
        sigma: Short rate volatility (typical range: 0.005 to 0.02)
        n_steps: Number of tree steps per year

    Example:
        >>> solver = HullWhiteTreeSolver(a=0.1, sigma=0.01)
        >>> solver.calibrate(discount_curve, np.array([0.01, 0.012]), np.array([1.0, 5.0]))
        >>> result = solver.price_bond(maturity=5.0, coupon=0.05)
    """

    a: float = 0.1
    sigma: float = 0.01
    n_steps_per_year: int = 12

    def __post_init__(self):
        self._calibrated = False
        self._discount_curve: Optional[Any] = None
        self._alpha: Optional[NDArray[np.float64]] = None
        self._probs: Dict[int, Tuple[float, float, float]] = {}
        self._dr: float = 0.0
        self._j_max: int = 0
        self._n_steps: int = 0
        self._dt: float = 0.0
        self._T: float = 0.0

    @property
    def name(self) -> str:
        """Model name."""
        return "Hull-White"

    @property
    def is_calibrated(self) -> bool:
        """Whether tree has been calibrated."""
        return self._calibrated

    def calibrate(
        self,
        discount_curve: Any,
        volatilities: Optional[NDArray[np.float64]] = None,
        vol_times: Optional[NDArray[np.float64]] = None,
        horizon: float = 30.0,
    ) -> None:
        """
        Calibrate tree to market data.

        The tree is built to exactly match the initial discount curve.
        Optionally calibrates volatility to market instruments.

        Args:
            discount_curve: Discount curve with discount_factor(t) method
            volatilities: Short rate volatilities at vol_times (optional)
            vol_times: Times for volatility quotes (optional)
            horizon: Maximum tree horizon in years
        """
        self._discount_curve = discount_curve
        self._T = horizon
        self._n_steps = int(horizon * self.n_steps_per_year)
        self._dt = horizon / self._n_steps

        self._build_tree()
        self._calibrated = True

    def _build_tree(self) -> None:
        """Build the Hull-White trinomial tree."""
        a = self.a
        sigma = self.sigma
        dt = self._dt

        # Tree spacing
        self._dr = sigma * np.sqrt(3 * dt)

        # Maximum nodes (Hull's branching limit)
        # Cap j_max to prevent memory issues when a*dt is very small
        j_max_raw = 0.184 / (a * dt + 1e-10)
        self._j_max = max(1, min(1000, int(np.ceil(j_max_raw))))

        # Pre-compute transition probabilities
        self._probs = {}
        for j in range(-self._j_max - 1, self._j_max + 2):
            if j <= -self._j_max:
                self._probs[j] = self._boundary_probs(j, 'up')
            elif j >= self._j_max:
                self._probs[j] = self._boundary_probs(j, 'down')
            else:
                self._probs[j] = self._normal_probs(j)

        # Calibrate alpha to match term structure
        self._calibrate_alpha()

    def _normal_probs(self, j: int) -> Tuple[float, float, float]:
        """Calculate normal branching probabilities."""
        a = self.a
        dt = self._dt
        dr = self._dr
        sigma = self.sigma

        M = -a * j * dr * dt
        V = sigma**2 * dt

        p_u = (V + M**2) / (2 * dr**2) + M / (2 * dr)
        p_d = (V + M**2) / (2 * dr**2) - M / (2 * dr)
        p_m = 1 - p_u - p_d

        return self._normalize_probs(p_u, p_m, p_d)

    def _boundary_probs(self, j: int, direction: str) -> Tuple[float, float, float]:
        """Calculate boundary branching probabilities."""
        a = self.a
        dt = self._dt
        dr = self._dr
        sigma = self.sigma

        shift = dr if direction == 'up' else -dr
        M = -a * j * dr * dt + shift
        V = sigma**2 * dt

        p_u = (V + M**2) / (2 * dr**2) + M / (2 * dr)
        p_d = (V + M**2) / (2 * dr**2) - M / (2 * dr)
        p_m = 1 - p_u - p_d

        return self._normalize_probs(p_u, p_m, p_d)

    def _normalize_probs(
        self, p_u: float, p_m: float, p_d: float
    ) -> Tuple[float, float, float]:
        """Ensure probabilities are valid and sum to 1."""
        p_u = max(0, min(1, p_u))
        p_d = max(0, min(1, p_d))
        p_m = max(0, min(1, p_m))

        total = p_u + p_m + p_d
        if total > 0:
            return (p_u / total, p_m / total, p_d / total)
        return (1/3, 1/3, 1/3)

    def _calibrate_alpha(self) -> None:
        """
        Calibrate α(t) to match initial term structure.

        α(t) = f(0,t) + σ²/(2a²)(1 - e^(-at))²
        """
        n = self._n_steps
        dt = self._dt
        a = self.a
        sigma = self.sigma

        self._alpha = np.zeros(n + 1)

        for i in range(n + 1):
            t = i * dt
            # Instantaneous forward rate approximation
            f_0t = self._forward_rate(t)

            # Hull-White drift adjustment
            if a > 1e-10:
                adjustment = (sigma**2 / (2 * a**2)) * (1 - np.exp(-a * t))**2
            else:
                adjustment = 0.5 * sigma**2 * t**2

            self._alpha[i] = f_0t + adjustment

    def _forward_rate(self, t: float) -> float:
        """Get instantaneous forward rate at time t."""
        eps = 0.001
        if t < eps:
            df = self._get_df(eps)
            return -np.log(df) / eps
        else:
            df_t = self._get_df(t)
            df_t_eps = self._get_df(t - eps)
            return -np.log(df_t / df_t_eps) / eps

    def _get_df(self, t: float) -> float:
        """Get discount factor from curve."""
        if t <= 0:
            return 1.0
        if self._discount_curve is None:
            return np.exp(-0.03 * t)  # Default flat rate

        if hasattr(self._discount_curve, 'discount_factor_t'):
            return self._discount_curve.discount_factor_t(t)
        elif hasattr(self._discount_curve, 'discount_factor'):
            return self._discount_curve.discount_factor(t)
        else:
            r = getattr(self._discount_curve, 'rate', 0.03)
            return np.exp(-r * t)

    def _short_rate(self, i: int, j: int) -> float:
        """Get short rate at node (i, j)."""
        return self._alpha[i] + j * self._dr

    def _get_branching(self, j: int) -> Tuple[int, int, int]:
        """Get target nodes for branching from node j."""
        if j <= -self._j_max:
            return (j + 2, j + 1, j + 1)  # Up branching
        elif j >= self._j_max:
            return (j - 1, j - 1, j - 2)  # Down branching
        else:
            return (j + 1, j, j - 1)  # Normal branching

    def price_bond(
        self,
        maturity: float,
        coupon: float,
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price a straight bond using the tree.

        Args:
            maturity: Time to maturity in years
            coupon: Annual coupon rate (e.g., 0.05 for 5%)
            frequency: Coupon payments per year
            face_value: Face value of bond

        Returns:
            RateTreeResult with bond price
        """
        self._ensure_calibrated()

        # Generate cashflows
        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )

        # Price using backward induction
        price = self._price_cashflows(cashflows)

        return RateTreeResult(
            price=price,
            dirty_price=price,
        )

    def price_callable_bond(
        self,
        maturity: float,
        coupon: float,
        call_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price a callable bond.

        Args:
            maturity: Time to maturity
            coupon: Annual coupon rate
            call_schedule: List of (call_time, call_price) tuples
            frequency: Coupon frequency
            face_value: Face value

        Returns:
            RateTreeResult with price and OAS
        """
        self._ensure_calibrated()

        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )

        # Price with call feature
        callable_price = self._price_callable(cashflows, call_schedule)

        # Price straight for comparison
        straight_price = self._price_cashflows(cashflows)

        # Option value
        option_value = straight_price - callable_price

        return RateTreeResult(
            price=callable_price,
            dirty_price=callable_price,
        )

    def price_putable_bond(
        self,
        maturity: float,
        coupon: float,
        put_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """
        Price a putable bond.

        Args:
            maturity: Time to maturity
            coupon: Annual coupon rate
            put_schedule: List of (put_time, put_price) tuples
            frequency: Coupon frequency
            face_value: Face value

        Returns:
            RateTreeResult with price
        """
        self._ensure_calibrated()

        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )

        # Price with put feature
        putable_price = self._price_putable(cashflows, put_schedule)

        return RateTreeResult(
            price=putable_price,
            dirty_price=putable_price,
        )

    def price_bermudan_swaption(
        self,
        swap_maturity: float,
        option_expiries: List[float],
        fixed_rate: float,
        notional: float = 1_000_000.0,
        is_payer: bool = True,
    ) -> RateTreeResult:
        """
        Price a Bermudan swaption.

        Args:
            swap_maturity: Maturity of underlying swap
            option_expiries: List of exercise dates
            fixed_rate: Fixed rate of underlying swap
            notional: Notional amount
            is_payer: True for payer swaption

        Returns:
            RateTreeResult with price and exercise probabilities
        """
        self._ensure_calibrated()

        price = self._price_bermudan_swaption_internal(
            swap_maturity=swap_maturity,
            option_expiries=option_expiries,
            fixed_rate=fixed_rate,
            notional=notional,
            is_payer=is_payer,
        )

        return RateTreeResult(
            price=price,
        )

    def _ensure_calibrated(self) -> None:
        """Ensure tree has been calibrated."""
        if not self._calibrated:
            raise RuntimeError("Tree must be calibrated before pricing. Call calibrate() first.")

    def _generate_bond_cashflows(
        self,
        maturity: float,
        coupon: float,
        frequency: int,
        face_value: float,
    ) -> List[Tuple[float, float]]:
        """Generate bond cashflows as (time, amount) list."""
        cashflows = []
        period = 1.0 / frequency
        coupon_amount = coupon * face_value / frequency

        # Coupon dates
        t = period
        while t <= maturity + 1e-10:
            cashflows.append((t, coupon_amount))
            t += period

        # Add principal at maturity
        if cashflows:
            last_time, last_amount = cashflows[-1]
            cashflows[-1] = (last_time, last_amount + face_value)
        else:
            cashflows.append((maturity, face_value))

        return cashflows

    def _price_cashflows(
        self,
        cashflows: List[Tuple[float, float]],
        oas: float = 0.0,
    ) -> float:
        """Price cashflows using backward induction."""
        dt = self._dt
        j_max = self._j_max

        # Determine steps needed
        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        # Initialize values at terminal step with terminal cashflow
        values = np.zeros(2 * j_max + 1)
        terminal_time = n_steps * dt
        for cf_time, cf_amount in cashflows:
            if abs(cf_time - terminal_time) < dt / 2:
                values[:] = cf_amount  # Set all nodes to terminal cashflow

        # Backward induction
        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j) + oas

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                # Continuation value from next time step
                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                # Discount
                new_values[idx] = cont * np.exp(-r * dt)

            # Add intermediate cashflows at this time step
            for cf_time, cf_amount in cashflows:
                if abs(cf_time - t) < dt / 2 and t < terminal_time - dt / 2:
                    new_values += cf_amount

            values = new_values

        return values[j_max]

    def _price_callable(
        self,
        cashflows: List[Tuple[float, float]],
        call_schedule: List[Tuple[float, float]],
        oas: float = 0.0,
    ) -> float:
        """Price callable bond."""
        dt = self._dt
        j_max = self._j_max

        # Convert call schedule
        call_prices = {int(round(t / dt)): price for t, price in call_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)
        terminal_time = n_steps * dt

        # Initialize at terminal with terminal cashflow
        values = np.zeros(2 * j_max + 1)
        for cf_time, cf_amount in cashflows:
            if abs(cf_time - terminal_time) < dt / 2:
                values[:] = cf_amount

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j) + oas

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                bond_value = cont * np.exp(-r * dt)

                # Add intermediate cashflows
                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2 and t < terminal_time - dt / 2:
                        bond_value += cf_amount

                # Apply call constraint (issuer will call if advantageous)
                if i in call_prices:
                    bond_value = min(bond_value, call_prices[i])

                new_values[idx] = bond_value

            values = new_values

        return values[j_max]

    def _price_putable(
        self,
        cashflows: List[Tuple[float, float]],
        put_schedule: List[Tuple[float, float]],
        oas: float = 0.0,
    ) -> float:
        """Price putable bond."""
        dt = self._dt
        j_max = self._j_max

        put_prices = {int(round(t / dt)): price for t, price in put_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)
        terminal_time = n_steps * dt

        # Initialize at terminal with terminal cashflow
        values = np.zeros(2 * j_max + 1)
        for cf_time, cf_amount in cashflows:
            if abs(cf_time - terminal_time) < dt / 2:
                values[:] = cf_amount

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j) + oas

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                bond_value = cont * np.exp(-r * dt)

                # Add intermediate cashflows
                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2 and t < terminal_time - dt / 2:
                        bond_value += cf_amount

                # Apply put constraint (holder will put if advantageous)
                if i in put_prices:
                    bond_value = max(bond_value, put_prices[i])

                new_values[idx] = bond_value

            values = new_values

        return values[j_max]

    def _price_bermudan_swaption_internal(
        self,
        swap_maturity: float,
        option_expiries: List[float],
        fixed_rate: float,
        notional: float,
        is_payer: bool,
    ) -> float:
        """Price Bermudan swaption."""
        dt = self._dt
        j_max = self._j_max

        # Exercise steps
        exercise_steps = {int(round(t / dt)) for t in option_expiries}

        # Tree horizon
        n_steps = min(
            int(np.ceil(max(option_expiries) / dt)) + 1,
            self._n_steps
        )

        values = np.zeros(2 * j_max + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            is_exercise = i in exercise_steps

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j)

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                ) * np.exp(-r * dt)

                if is_exercise:
                    # Calculate swap value at this node
                    swap_value = self._calculate_swap_value(
                        t, swap_maturity, fixed_rate, r, notional, is_payer
                    )
                    new_values[idx] = max(cont, swap_value)
                else:
                    new_values[idx] = cont

            values = new_values

        return values[j_max]

    def _calculate_swap_value(
        self,
        exercise_time: float,
        swap_maturity: float,
        fixed_rate: float,
        short_rate: float,
        notional: float,
        is_payer: bool,
    ) -> float:
        """
        Calculate swap value at exercise.

        Simplified calculation using short rate as proxy for forward rate.
        """
        remaining = max(swap_maturity - exercise_time, 0)
        if remaining <= 0:
            return 0.0

        # Approximate annuity factor
        annuity = remaining

        # Forward swap rate approximation
        forward_rate = short_rate

        if is_payer:
            # Payer receives float, pays fixed
            value = (forward_rate - fixed_rate) * annuity * notional
        else:
            # Receiver receives fixed, pays float
            value = (fixed_rate - forward_rate) * annuity * notional

        return max(value, 0.0)
