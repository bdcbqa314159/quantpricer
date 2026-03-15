"""
Black-Karasinski Tree Solver
============================

Implements the Black-Karasinski short rate model on a trinomial tree.

Model:
    d ln(r) = [θ(t) - a ln(r)] dt + σ dW

Where:
- θ(t): Time-dependent drift calibrated to term structure
- a: Mean reversion speed (applied to log rate)
- σ: Volatility of log rate

Key Properties:
- Lognormal short rates (always positive)
- Mean reversion in log space
- More tractable calibration than BDT

Example:
    >>> solver = BKTreeSolver(a=0.1, sigma=0.20)
    >>> solver.calibrate(discount_curve)
    >>> result = solver.price_callable_bond(
    ...     maturity=10.0, coupon=0.05,
    ...     call_schedule=[(2.0, 100), (5.0, 100)],
    ... )

References:
    Black, Karasinski (1991). "Bond and Option Pricing when Short Rates
                               are Lognormal"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import RateTreeResult


@dataclass
class BKTreeSolver:
    """
    Black-Karasinski model on trinomial tree.

    Implements RateTreeSolver protocol with lognormal short rates
    and mean reversion in log space.

    Attributes:
        a: Mean reversion speed for log(r)
        sigma: Volatility of log(r)
        n_steps_per_year: Number of tree steps per year

    Example:
        >>> solver = BKTreeSolver(a=0.1, sigma=0.20)
        >>> solver.calibrate(discount_curve)
        >>> result = solver.price_bond(maturity=5.0, coupon=0.05)
    """

    a: float = 0.1
    sigma: float = 0.20
    n_steps_per_year: int = 12

    def __post_init__(self):
        self._calibrated = False
        self._discount_curve: Optional[Any] = None
        self._theta: Optional[NDArray[np.float64]] = None
        self._probs: Dict[int, Tuple[float, float, float]] = {}
        self._dx: float = 0.0
        self._j_max: int = 0
        self._n_steps: int = 0
        self._dt: float = 0.0
        self._T: float = 0.0

    @property
    def name(self) -> str:
        """Model name."""
        return "Black-Karasinski"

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

        Args:
            discount_curve: Discount curve with discount_factor(t) method
            volatilities: Short rate volatilities (optional, uses sigma if None)
            vol_times: Times for volatility quotes
            horizon: Maximum tree horizon in years
        """
        self._discount_curve = discount_curve
        self._T = horizon
        self._n_steps = int(horizon * self.n_steps_per_year)
        self._dt = horizon / self._n_steps

        self._build_tree()
        self._calibrated = True

    def _build_tree(self) -> None:
        """Build the Black-Karasinski trinomial tree."""
        a = self.a
        sigma = self.sigma
        dt = self._dt

        # Log rate spacing
        self._dx = sigma * np.sqrt(3 * dt)

        # Maximum nodes
        self._j_max = max(1, int(np.ceil(0.184 / (a * dt + 1e-10))))

        # Pre-compute probabilities for log rate dynamics
        self._probs = {}
        for j in range(-self._j_max - 1, self._j_max + 2):
            if j <= -self._j_max:
                self._probs[j] = self._boundary_probs(j, 'up')
            elif j >= self._j_max:
                self._probs[j] = self._boundary_probs(j, 'down')
            else:
                self._probs[j] = self._normal_probs(j)

        # Calibrate theta to match term structure
        self._calibrate_theta()

    def _normal_probs(self, j: int) -> Tuple[float, float, float]:
        """Calculate normal branching probabilities."""
        a = self.a
        dt = self._dt
        dx = self._dx
        sigma = self.sigma

        # Mean reversion in log space
        M = -a * j * dx * dt
        V = sigma**2 * dt

        p_u = (V + M**2) / (2 * dx**2) + M / (2 * dx)
        p_d = (V + M**2) / (2 * dx**2) - M / (2 * dx)
        p_m = 1 - p_u - p_d

        return self._normalize_probs(p_u, p_m, p_d)

    def _boundary_probs(self, j: int, direction: str) -> Tuple[float, float, float]:
        """Calculate boundary branching probabilities."""
        a = self.a
        dt = self._dt
        dx = self._dx
        sigma = self.sigma

        shift = dx if direction == 'up' else -dx
        M = -a * j * dx * dt + shift
        V = sigma**2 * dt

        p_u = (V + M**2) / (2 * dx**2) + M / (2 * dx)
        p_d = (V + M**2) / (2 * dx**2) - M / (2 * dx)
        p_m = 1 - p_u - p_d

        return self._normalize_probs(p_u, p_m, p_d)

    def _normalize_probs(
        self, p_u: float, p_m: float, p_d: float
    ) -> Tuple[float, float, float]:
        """Ensure probabilities are valid."""
        p_u = max(0, min(1, p_u))
        p_d = max(0, min(1, p_d))
        p_m = max(0, min(1, p_m))

        total = p_u + p_m + p_d
        if total > 0:
            return (p_u / total, p_m / total, p_d / total)
        return (1/3, 1/3, 1/3)

    def _calibrate_theta(self) -> None:
        """
        Calibrate θ(t) to match initial term structure.

        Uses iterative approach at each time step.
        """
        n = self._n_steps
        dt = self._dt

        self._theta = np.zeros(n + 1)

        # Initial theta from initial forward rate
        f0 = -np.log(self._get_df(dt)) / dt
        self._theta[0] = np.log(max(f0, 1e-6))

        # Forward induction to calibrate each theta
        for i in range(1, n + 1):
            t = i * dt
            target_df = self._get_df(t)

            # Binary search for theta
            theta_low, theta_high = -5.0, 5.0

            for _ in range(50):
                theta_mid = (theta_low + theta_high) / 2
                self._theta[i] = theta_mid
                model_df = self._compute_df_to_step(i)

                if model_df < target_df:
                    theta_high = theta_mid
                else:
                    theta_low = theta_mid

                if abs(model_df - target_df) < 1e-10:
                    break

    def _compute_df_to_step(self, target_step: int) -> float:
        """Compute discount factor from step 0 to target_step."""
        dt = self._dt
        j_max = self._j_max

        # State prices
        state_prices = np.zeros(2 * j_max + 1)
        state_prices[j_max] = 1.0  # Start at center

        for i in range(target_step):
            new_prices = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                if state_prices[idx] == 0:
                    continue

                r = self._short_rate(i, j)
                discount = np.exp(-r * dt)

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                new_prices[j_u + j_max] += state_prices[idx] * p_u * discount
                new_prices[j_m + j_max] += state_prices[idx] * p_m * discount
                new_prices[j_d + j_max] += state_prices[idx] * p_d * discount

            state_prices = new_prices

        return np.sum(state_prices)

    def _get_df(self, t: float) -> float:
        """Get discount factor from curve."""
        if t <= 0:
            return 1.0
        if self._discount_curve is None:
            return np.exp(-0.03 * t)

        if hasattr(self._discount_curve, 'discount_factor_t'):
            return self._discount_curve.discount_factor_t(t)
        elif hasattr(self._discount_curve, 'discount_factor'):
            return self._discount_curve.discount_factor(t)
        else:
            r = getattr(self._discount_curve, 'rate', 0.03)
            return np.exp(-r * t)

    def _short_rate(self, i: int, j: int) -> float:
        """
        Get short rate at node (i, j).

        r(i,j) = exp(θ(i) + j * dx)
        """
        if self._theta is None:
            return 0.03

        theta_i = self._theta[min(i, len(self._theta) - 1)]
        log_r = theta_i + j * self._dx
        return np.exp(log_r)

    def _get_branching(self, j: int) -> Tuple[int, int, int]:
        """Get target nodes for branching."""
        if j <= -self._j_max:
            return (j + 2, j + 1, j + 1)
        elif j >= self._j_max:
            return (j - 1, j - 1, j - 2)
        else:
            return (j + 1, j, j - 1)

    def price_bond(
        self,
        maturity: float,
        coupon: float,
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """Price a straight bond."""
        self._ensure_calibrated()

        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )
        price = self._price_cashflows(cashflows)

        return RateTreeResult(price=price, dirty_price=price)

    def price_callable_bond(
        self,
        maturity: float,
        coupon: float,
        call_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """Price a callable bond."""
        self._ensure_calibrated()

        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )
        price = self._price_callable(cashflows, call_schedule)

        return RateTreeResult(price=price, dirty_price=price)

    def price_putable_bond(
        self,
        maturity: float,
        coupon: float,
        put_schedule: List[Tuple[float, float]],
        frequency: int = 2,
        face_value: float = 100.0,
    ) -> RateTreeResult:
        """Price a putable bond."""
        self._ensure_calibrated()

        cashflows = self._generate_bond_cashflows(
            maturity, coupon, frequency, face_value
        )
        price = self._price_putable(cashflows, put_schedule)

        return RateTreeResult(price=price, dirty_price=price)

    def price_bermudan_swaption(
        self,
        swap_maturity: float,
        option_expiries: List[float],
        fixed_rate: float,
        notional: float = 1_000_000.0,
        is_payer: bool = True,
    ) -> RateTreeResult:
        """Price a Bermudan swaption."""
        self._ensure_calibrated()

        price = self._price_bermudan_swaption_internal(
            swap_maturity, option_expiries, fixed_rate, notional, is_payer
        )

        return RateTreeResult(price=price)

    def _ensure_calibrated(self) -> None:
        """Ensure tree has been calibrated."""
        if not self._calibrated:
            raise RuntimeError("Tree must be calibrated. Call calibrate() first.")

    def _generate_bond_cashflows(
        self,
        maturity: float,
        coupon: float,
        frequency: int,
        face_value: float,
    ) -> List[Tuple[float, float]]:
        """Generate bond cashflows."""
        cashflows = []
        period = 1.0 / frequency
        coupon_amount = coupon * face_value / frequency

        t = period
        while t <= maturity + 1e-10:
            cashflows.append((t, coupon_amount))
            t += period

        if cashflows:
            last_time, last_amount = cashflows[-1]
            cashflows[-1] = (last_time, last_amount + face_value)
        else:
            cashflows.append((maturity, face_value))

        return cashflows

    def _price_cashflows(
        self,
        cashflows: List[Tuple[float, float]],
    ) -> float:
        """Price cashflows using backward induction."""
        dt = self._dt
        j_max = self._j_max

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        values = np.zeros(2 * j_max + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j)

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                new_values[idx] = cont * np.exp(-r * dt)

            for cf_time, cf_amount in cashflows:
                if abs(cf_time - t) < dt / 2:
                    new_values += cf_amount

            values = new_values

        return values[j_max]

    def _price_callable(
        self,
        cashflows: List[Tuple[float, float]],
        call_schedule: List[Tuple[float, float]],
    ) -> float:
        """Price callable bond."""
        dt = self._dt
        j_max = self._j_max
        call_prices = {int(round(t / dt)): price for t, price in call_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        values = np.zeros(2 * j_max + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j)

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                bond_value = cont * np.exp(-r * dt)

                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2:
                        bond_value += cf_amount

                if i in call_prices:
                    bond_value = min(bond_value, call_prices[i])

                new_values[idx] = bond_value

            values = new_values

        return values[j_max]

    def _price_putable(
        self,
        cashflows: List[Tuple[float, float]],
        put_schedule: List[Tuple[float, float]],
    ) -> float:
        """Price putable bond."""
        dt = self._dt
        j_max = self._j_max
        put_prices = {int(round(t / dt)): price for t, price in put_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        values = np.zeros(2 * j_max + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(2 * j_max + 1)

            for j in range(-j_max, j_max + 1):
                idx = j + j_max
                r = self._short_rate(i, j)

                p_u, p_m, p_d = self._probs.get(j, (1/3, 1/3, 1/3))
                j_u, j_m, j_d = self._get_branching(j)

                cont = (
                    p_u * values[j_u + j_max] +
                    p_m * values[j_m + j_max] +
                    p_d * values[j_d + j_max]
                )

                bond_value = cont * np.exp(-r * dt)

                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2:
                        bond_value += cf_amount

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
        exercise_steps = {int(round(t / dt)) for t in option_expiries}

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
                    remaining = max(swap_maturity - t, 0)
                    annuity = remaining

                    if is_payer:
                        exercise_value = max((r - fixed_rate) * annuity * notional, 0)
                    else:
                        exercise_value = max((fixed_rate - r) * annuity * notional, 0)

                    new_values[idx] = max(cont, exercise_value)
                else:
                    new_values[idx] = cont

            values = new_values

        return values[j_max]
