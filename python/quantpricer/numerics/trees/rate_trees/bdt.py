"""
Black-Derman-Toy Tree Solver
============================

Implements the Black-Derman-Toy (BDT) short rate model on a binomial tree.

Model:
    d ln(r) = [θ(t) - σ'(t)/σ(t) ln(r)] dt + σ(t) dW

Where:
- θ(t): Calibrated to fit term structure
- σ(t): Time-dependent volatility

Key Properties:
- Lognormal short rates (always positive)
- Recombining binomial tree
- Calibrates to both term structure and volatility structure

Example:
    >>> solver = BDTTreeSolver()
    >>> solver.calibrate(discount_curve, cap_vols, vol_times)
    >>> result = solver.price_callable_bond(
    ...     maturity=10.0, coupon=0.05,
    ...     call_schedule=[(2.0, 100), (5.0, 100)],
    ... )

References:
    Black, Derman, Toy (1990). "A One-Factor Model of Interest Rates
                                and Its Application to Treasury Bond Options"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.trees.protocols import RateTreeResult


@dataclass
class BDTTreeSolver:
    """
    Black-Derman-Toy model on binomial tree.

    Implements RateTreeSolver protocol with lognormal short rates.

    Attributes:
        n_steps_per_year: Number of tree steps per year

    Example:
        >>> solver = BDTTreeSolver()
        >>> solver.calibrate(discount_curve)
        >>> result = solver.price_bond(maturity=5.0, coupon=0.05)
    """

    n_steps_per_year: int = 12

    def __post_init__(self):
        self._calibrated = False
        self._discount_curve: Optional[Any] = None
        self._median_rates: Optional[NDArray[np.float64]] = None
        self._sigmas: Optional[NDArray[np.float64]] = None
        self._n_steps: int = 0
        self._dt: float = 0.0
        self._T: float = 0.0

    @property
    def name(self) -> str:
        """Model name."""
        return "Black-Derman-Toy"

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
            volatilities: Short rate volatilities (if None, uses constant 0.10)
            vol_times: Times for volatility quotes
            horizon: Maximum tree horizon in years
        """
        self._discount_curve = discount_curve
        self._T = horizon
        self._n_steps = int(horizon * self.n_steps_per_year)
        self._dt = horizon / self._n_steps

        # Set up volatility structure
        if volatilities is None:
            self._sigmas = np.full(self._n_steps + 1, 0.10)
        else:
            # Interpolate to tree time grid
            times = np.arange(self._n_steps + 1) * self._dt
            self._sigmas = np.interp(times, vol_times, volatilities)

        # Calibrate median rates to match term structure
        self._calibrate_rates()
        self._calibrated = True

    def _calibrate_rates(self) -> None:
        """
        Calibrate median short rates to match term structure.

        Uses forward induction to find rates that match discount factors.
        """
        n = self._n_steps
        dt = self._dt

        self._median_rates = np.zeros(n + 1)

        # Initial rate from curve
        df_dt = self._get_df(dt)
        if df_dt <= 0:
            raise ValueError(f"Discount factor at t={dt} must be positive, got {df_dt}")
        r0 = -np.log(df_dt) / dt
        self._median_rates[0] = r0

        # Forward induction to match discount factors
        for i in range(1, n + 1):
            t = i * dt
            target_df = self._get_df(t)

            # Binary search for median rate at step i
            r_low, r_high = 0.0001, 0.50

            for _ in range(50):  # Max iterations
                r_mid = (r_low + r_high) / 2
                model_df = self._compute_df_to_step(i, r_mid)

                if model_df < target_df:
                    r_high = r_mid
                else:
                    r_low = r_mid

                if abs(model_df - target_df) < 1e-10:
                    break

            self._median_rates[i] = r_mid

    def _compute_df_to_step(self, target_step: int, median_rate: float) -> float:
        """
        Compute discount factor from step 0 to target_step.

        Uses backward induction with tentative median_rate at target_step.
        """
        dt = self._dt

        # State prices at target step
        n_nodes = target_step + 1
        state_prices = np.zeros(n_nodes)

        # At step target_step, set unit values
        for j in range(n_nodes):
            state_prices[j] = 1.0

        # Work backwards to step 0
        for i in range(target_step - 1, -1, -1):
            new_prices = np.zeros(i + 1)

            for j in range(i + 1):
                # Short rate at node (i, j)
                r = self._short_rate(i, j)

                # Discount from next step
                discount = np.exp(-r * dt)

                # Equal probabilities in BDT
                if j < len(state_prices) - 1:
                    new_prices[j] = 0.5 * discount * (
                        state_prices[j] + state_prices[j + 1]
                    )
                else:
                    new_prices[j] = discount * state_prices[j]

            state_prices = new_prices

        return state_prices[0]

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

        In BDT, rates are lognormal:
            r(i,j) = r_median(i) * exp(σ(i) * (2j - i) * √dt)
        """
        if self._median_rates is None or self._sigmas is None:
            return 0.03

        r_median = self._median_rates[min(i, len(self._median_rates) - 1)]
        sigma = self._sigmas[min(i, len(self._sigmas) - 1)]

        # j ranges from 0 to i, with j=i/2 being median
        z = (2 * j - i)  # Standard deviation units
        return r_median * np.exp(sigma * z * np.sqrt(self._dt))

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
        if frequency <= 0:
            raise ValueError(f"frequency must be positive, got {frequency}")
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

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        # Initialize at terminal step
        values = np.zeros(n_steps + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(i + 1)

            for j in range(i + 1):
                r = self._short_rate(i, j)
                discount = np.exp(-r * dt)

                # Continuation (equal probabilities)
                if i < n_steps - 1:
                    cont = 0.5 * (values[j] + values[j + 1])
                else:
                    cont = values[j] if j < len(values) else 0

                new_values[j] = cont * discount

            # Add cashflows
            for cf_time, cf_amount in cashflows:
                if abs(cf_time - t) < dt / 2:
                    new_values += cf_amount

            values = new_values

        return values[0]

    def _price_callable(
        self,
        cashflows: List[Tuple[float, float]],
        call_schedule: List[Tuple[float, float]],
    ) -> float:
        """Price callable bond."""
        dt = self._dt
        call_prices = {int(round(t / dt)): price for t, price in call_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        values = np.zeros(n_steps + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(i + 1)

            for j in range(i + 1):
                r = self._short_rate(i, j)
                discount = np.exp(-r * dt)

                if i < n_steps - 1:
                    cont = 0.5 * (values[j] + values[j + 1])
                else:
                    cont = values[j] if j < len(values) else 0

                bond_value = cont * discount

                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2:
                        bond_value += cf_amount

                if i in call_prices:
                    bond_value = min(bond_value, call_prices[i])

                new_values[j] = bond_value

            values = new_values

        return values[0]

    def _price_putable(
        self,
        cashflows: List[Tuple[float, float]],
        put_schedule: List[Tuple[float, float]],
    ) -> float:
        """Price putable bond."""
        dt = self._dt
        put_prices = {int(round(t / dt)): price for t, price in put_schedule}

        max_cf_time = max(t for t, _ in cashflows)
        n_steps = min(int(np.ceil(max_cf_time / dt)), self._n_steps)

        values = np.zeros(n_steps + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(i + 1)

            for j in range(i + 1):
                r = self._short_rate(i, j)
                discount = np.exp(-r * dt)

                if i < n_steps - 1:
                    cont = 0.5 * (values[j] + values[j + 1])
                else:
                    cont = values[j] if j < len(values) else 0

                bond_value = cont * discount

                for cf_time, cf_amount in cashflows:
                    if abs(cf_time - t) < dt / 2:
                        bond_value += cf_amount

                if i in put_prices:
                    bond_value = max(bond_value, put_prices[i])

                new_values[j] = bond_value

            values = new_values

        return values[0]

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
        exercise_steps = {int(round(t / dt)) for t in option_expiries}

        n_steps = min(
            int(np.ceil(max(option_expiries) / dt)) + 1,
            self._n_steps
        )

        values = np.zeros(n_steps + 1)

        for i in range(n_steps - 1, -1, -1):
            t = i * dt
            new_values = np.zeros(i + 1)
            is_exercise = i in exercise_steps

            for j in range(i + 1):
                r = self._short_rate(i, j)
                discount = np.exp(-r * dt)

                if i < n_steps - 1:
                    cont = 0.5 * (values[j] + values[j + 1]) * discount
                else:
                    cont = 0

                if is_exercise:
                    remaining = max(swap_maturity - t, 0)
                    annuity = remaining

                    if is_payer:
                        exercise_value = max((r - fixed_rate) * annuity * notional, 0)
                    else:
                        exercise_value = max((fixed_rate - r) * annuity * notional, 0)

                    new_values[j] = max(cont, exercise_value)
                else:
                    new_values[j] = cont

            values = new_values

        return values[0]
