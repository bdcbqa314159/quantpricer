"""
Semantic curve wrappers for interpolators.

These wrappers add financial semantics on top of raw interpolators:
- DiscountCurveInterpolator: Wraps DF interpolator, adds zero_rate, forward_rate
- ZeroCurveInterpolator: Wraps zero rate interpolator, adds discount_factor
- ForwardCurveInterpolator: Wraps forward curve, adds integrated rates
- HazardRateInterpolator: Wraps hazard rate interpolator, adds survival probabilities

All wrappers work with any InterpolatorProtocol implementation, allowing
easy swapping of interpolation methods while maintaining consistent financial APIs.

Example:
    >>> from quantpricer.curves.interpolation import (
    ...     create_interpolator,
    ...     DiscountCurveInterpolator,
    ... )
    >>>
    >>> # Create raw interpolator on discount factors
    >>> interp = create_interpolator("log_linear", times, dfs)
    >>>
    >>> # Wrap with financial semantics
    >>> curve = DiscountCurveInterpolator(interp)
    >>>
    >>> # Use financial methods
    >>> df = curve.discount_factor(1.5)
    >>> zero = curve.zero_rate(1.5)
    >>> fwd = curve.forward_rate(1.0, 2.0)
"""

from typing import Optional

import numpy as np

from quantpricer.curves.interpolation.base import InterpolatorProtocol
from quantpricer.core.enums import Compounding


class DiscountCurveInterpolator:
    """
    Interpolator wrapper that provides discount curve semantics.

    Wraps any interpolator that interpolates discount factors and adds
    methods for zero rates, forward rates, and other financial quantities.

    The underlying interpolator should interpolate discount factors P(0, t)
    as a function of time t.

    Example:
        >>> # Log-linear on DFs (natural for discount factors)
        >>> interp = LogLinearInterpolator(times, dfs)
        >>> curve = DiscountCurveInterpolator(interp)
        >>>
        >>> df = curve.discount_factor(2.5)      # 0.92
        >>> zero = curve.zero_rate(2.5)          # 0.033
        >>> fwd = curve.forward_rate(2.0, 3.0)   # 0.038
    """

    def __init__(self, interpolator: InterpolatorProtocol):
        """
        Initialize discount curve interpolator.

        Args:
            interpolator: Underlying interpolator on discount factors
        """
        self._interp = interpolator

    @property
    def interpolator(self) -> InterpolatorProtocol:
        """Underlying interpolator."""
        return self._interp

    @property
    def t_min(self) -> float:
        """Minimum time in curve domain."""
        return self._interp.x_min

    @property
    def t_max(self) -> float:
        """Maximum time in curve domain."""
        return self._interp.x_max

    def discount_factor(self, t: float) -> float:
        """
        Get discount factor at time t.

        Args:
            t: Time in years

        Returns:
            Discount factor P(0, t)
        """
        if t <= 0:
            return 1.0
        return self._interp(t)

    def zero_rate(
        self,
        t: float,
        compounding: Compounding = Compounding.CONTINUOUS,
    ) -> float:
        """
        Get zero rate at time t.

        Args:
            t: Time in years
            compounding: Compounding convention

        Returns:
            Zero rate
        """
        if t <= 0:
            return 0.0

        df = self.discount_factor(t)
        if df <= 0:
            return 0.0

        if compounding == Compounding.CONTINUOUS:
            return -np.log(df) / t
        elif compounding == Compounding.SIMPLE:
            return (1.0 / df - 1.0) / t
        elif compounding == Compounding.ANNUAL:
            return df ** (-1.0 / t) - 1.0
        elif compounding == Compounding.SEMI_ANNUAL:
            return 2.0 * (df ** (-1.0 / (2.0 * t)) - 1.0)
        elif compounding == Compounding.QUARTERLY:
            return 4.0 * (df ** (-1.0 / (4.0 * t)) - 1.0)
        elif compounding == Compounding.MONTHLY:
            return 12.0 * (df ** (-1.0 / (12.0 * t)) - 1.0)
        else:
            raise ValueError(f"Unsupported compounding: {compounding}")

    def forward_rate(
        self,
        t1: float,
        t2: float,
        compounding: Compounding = Compounding.SIMPLE,
    ) -> float:
        """
        Get forward rate from t1 to t2.

        Args:
            t1: Start time
            t2: End time
            compounding: Compounding convention

        Returns:
            Forward rate F(0; t1, t2)
        """
        if t2 <= t1:
            return 0.0

        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)

        if df2 <= 0:
            return 0.0

        tau = t2 - t1

        # Guard against division by zero
        if tau <= 0:
            return 0.0

        if compounding == Compounding.CONTINUOUS:
            return np.log(df1 / df2) / tau
        elif compounding == Compounding.SIMPLE:
            return (df1 / df2 - 1.0) / tau
        else:
            # For other compounding, convert via continuous
            cont_fwd = np.log(df1 / df2) / tau
            if compounding == Compounding.ANNUAL:
                return np.exp(cont_fwd) - 1.0
            elif compounding == Compounding.SEMI_ANNUAL:
                return 2.0 * (np.exp(cont_fwd / 2.0) - 1.0)
            elif compounding == Compounding.QUARTERLY:
                return 4.0 * (np.exp(cont_fwd / 4.0) - 1.0)
            elif compounding == Compounding.MONTHLY:
                return 12.0 * (np.exp(cont_fwd / 12.0) - 1.0)
            else:
                raise ValueError(f"Unsupported compounding: {compounding}")

    def instantaneous_forward(self, t: float) -> float:
        """
        Get instantaneous forward rate at time t.

        f(t) = -d/dt ln(P(0,t))

        Args:
            t: Time in years

        Returns:
            Instantaneous forward rate
        """
        if t <= 0:
            return 0.0

        df = self.discount_factor(t)
        if df <= 0:
            return 0.0

        # f(t) = -d/dt ln(P) = -P'(t)/P(t)
        df_deriv = self._interp.derivative(t)
        return -df_deriv / df


class ZeroCurveInterpolator:
    """
    Interpolator wrapper that provides zero curve semantics.

    Wraps any interpolator that interpolates zero rates and adds
    methods for discount factors, forward rates, etc.

    The underlying interpolator should interpolate continuously compounded
    zero rates r(t) as a function of time t.

    Example:
        >>> # Linear on zero rates
        >>> interp = LinearInterpolator(times, zero_rates)
        >>> curve = ZeroCurveInterpolator(interp)
        >>>
        >>> zero = curve.zero_rate(2.5)          # 0.033
        >>> df = curve.discount_factor(2.5)      # exp(-0.033 * 2.5)
        >>> fwd = curve.forward_rate(2.0, 3.0)   # 0.038
    """

    def __init__(
        self,
        interpolator: InterpolatorProtocol,
        input_compounding: Compounding = Compounding.CONTINUOUS,
    ):
        """
        Initialize zero curve interpolator.

        Args:
            interpolator: Underlying interpolator on zero rates
            input_compounding: Compounding of interpolated rates
        """
        self._interp = interpolator
        self._input_compounding = input_compounding

    @property
    def interpolator(self) -> InterpolatorProtocol:
        """Underlying interpolator."""
        return self._interp

    @property
    def t_min(self) -> float:
        """Minimum time in curve domain."""
        return self._interp.x_min

    @property
    def t_max(self) -> float:
        """Maximum time in curve domain."""
        return self._interp.x_max

    def zero_rate(
        self,
        t: float,
        compounding: Compounding = Compounding.CONTINUOUS,
    ) -> float:
        """
        Get zero rate at time t.

        Args:
            t: Time in years
            compounding: Desired output compounding

        Returns:
            Zero rate
        """
        if t <= 0:
            return 0.0

        rate = self._interp(t)

        # Convert if needed
        if compounding == self._input_compounding:
            return rate

        # Convert via discount factor
        df = self.discount_factor(t)
        if df <= 0 or not np.isfinite(df):
            return 0.0

        if compounding == Compounding.CONTINUOUS:
            if df <= 0:
                return 0.0
            return -np.log(df) / t
        elif compounding == Compounding.SIMPLE:
            return (1.0 / df - 1.0) / t
        elif compounding == Compounding.ANNUAL:
            return df ** (-1.0 / t) - 1.0
        elif compounding == Compounding.SEMI_ANNUAL:
            return 2.0 * (df ** (-1.0 / (2.0 * t)) - 1.0)
        elif compounding == Compounding.QUARTERLY:
            return 4.0 * (df ** (-1.0 / (4.0 * t)) - 1.0)
        elif compounding == Compounding.MONTHLY:
            return 12.0 * (df ** (-1.0 / (12.0 * t)) - 1.0)
        else:
            raise ValueError(f"Unsupported compounding: {compounding}")

    def discount_factor(self, t: float) -> float:
        """
        Get discount factor at time t.

        Args:
            t: Time in years

        Returns:
            Discount factor P(0, t)
        """
        if t <= 0:
            return 1.0

        rate = self._interp(t)

        if self._input_compounding == Compounding.CONTINUOUS:
            return np.exp(-rate * t)
        elif self._input_compounding == Compounding.SIMPLE:
            return 1.0 / (1.0 + rate * t)
        elif self._input_compounding == Compounding.ANNUAL:
            return (1.0 + rate) ** (-t)
        elif self._input_compounding == Compounding.SEMI_ANNUAL:
            return (1.0 + rate / 2.0) ** (-2.0 * t)
        elif self._input_compounding == Compounding.QUARTERLY:
            return (1.0 + rate / 4.0) ** (-4.0 * t)
        elif self._input_compounding == Compounding.MONTHLY:
            return (1.0 + rate / 12.0) ** (-12.0 * t)
        else:
            raise ValueError(f"Unsupported compounding: {self._input_compounding}")

    def forward_rate(
        self,
        t1: float,
        t2: float,
        compounding: Compounding = Compounding.SIMPLE,
    ) -> float:
        """
        Get forward rate from t1 to t2.

        Args:
            t1: Start time
            t2: End time
            compounding: Compounding convention

        Returns:
            Forward rate F(0; t1, t2)
        """
        if t2 <= t1:
            return 0.0

        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)

        if df2 <= 0:
            return 0.0

        tau = t2 - t1

        # Guard against division by zero
        if tau <= 0:
            return 0.0

        if compounding == Compounding.CONTINUOUS:
            return np.log(df1 / df2) / tau
        elif compounding == Compounding.SIMPLE:
            return (df1 / df2 - 1.0) / tau
        else:
            cont_fwd = np.log(df1 / df2) / tau
            if compounding == Compounding.ANNUAL:
                return np.exp(cont_fwd) - 1.0
            else:
                raise ValueError(f"Unsupported compounding: {compounding}")


class ForwardCurveInterpolator:
    """
    Interpolator wrapper that provides forward curve semantics.

    Wraps any interpolator that interpolates instantaneous forward rates
    and adds methods for discount factors, zero rates, etc.

    The underlying interpolator should interpolate instantaneous forward
    rates f(t) as a function of time t.

    Note: The discount factor is computed as P(0,t) = exp(-∫₀ᵗ f(s)ds)

    Example:
        >>> # Flat forward interpolation
        >>> interp = FlatForwardInterpolator(times, forwards)
        >>> curve = ForwardCurveInterpolator(interp)
        >>>
        >>> fwd = curve.forward_rate(1.5)    # Instantaneous forward
        >>> df = curve.discount_factor(2.0)  # exp(-integral)
    """

    def __init__(self, interpolator: InterpolatorProtocol):
        """
        Initialize forward curve interpolator.

        Args:
            interpolator: Underlying interpolator on forward rates
        """
        self._interp = interpolator

    @property
    def interpolator(self) -> InterpolatorProtocol:
        """Underlying interpolator."""
        return self._interp

    @property
    def t_min(self) -> float:
        """Minimum time in curve domain."""
        return self._interp.x_min

    @property
    def t_max(self) -> float:
        """Maximum time in curve domain."""
        return self._interp.x_max

    def forward_rate(self, t: float) -> float:
        """
        Get instantaneous forward rate at time t.

        Args:
            t: Time in years

        Returns:
            Instantaneous forward rate f(t)
        """
        return self._interp(t)

    def discount_factor(self, t: float, n_steps: int = 100) -> float:
        """
        Get discount factor at time t.

        Computed as P(0,t) = exp(-∫₀ᵗ f(s)ds) using numerical integration.

        Args:
            t: Time in years
            n_steps: Number of integration steps

        Returns:
            Discount factor P(0, t)
        """
        if t <= 0:
            return 1.0

        # Numerical integration using trapezoidal rule
        times = np.linspace(0, t, n_steps + 1)
        forwards = np.array([self._interp(s) for s in times])
        integral = np.trapezoid(forwards, times)

        return np.exp(-integral)

    def zero_rate(self, t: float, n_steps: int = 100) -> float:
        """
        Get continuously compounded zero rate at time t.

        Args:
            t: Time in years
            n_steps: Number of integration steps

        Returns:
            Zero rate r(t) = (1/t) ∫₀ᵗ f(s)ds
        """
        if t <= 0:
            return 0.0

        df = self.discount_factor(t, n_steps)
        if df <= 0:
            return 0.0

        return -np.log(df) / t


class HazardRateInterpolator:
    """
    Interpolator wrapper that provides hazard rate curve semantics.

    Wraps any interpolator that interpolates hazard rates and adds
    methods for survival probabilities, default probabilities, etc.

    The underlying interpolator should interpolate instantaneous hazard
    rates h(t) as a function of time t.

    Note: Survival probability Q(t) = exp(-∫₀ᵗ h(s)ds)

    Example:
        >>> # Piecewise constant hazard rates
        >>> interp = FlatForwardInterpolator(times, hazard_rates)
        >>> curve = HazardRateInterpolator(interp)
        >>>
        >>> h = curve.hazard_rate(2.5)           # 0.01
        >>> Q = curve.survival_probability(5.0)  # exp(-integral)
        >>> PD = curve.default_probability(5.0)  # 1 - Q
    """

    def __init__(self, interpolator: InterpolatorProtocol):
        """
        Initialize hazard rate interpolator.

        Args:
            interpolator: Underlying interpolator on hazard rates
        """
        self._interp = interpolator

    @property
    def interpolator(self) -> InterpolatorProtocol:
        """Underlying interpolator."""
        return self._interp

    @property
    def t_min(self) -> float:
        """Minimum time in curve domain."""
        return self._interp.x_min

    @property
    def t_max(self) -> float:
        """Maximum time in curve domain."""
        return self._interp.x_max

    def hazard_rate(self, t: float) -> float:
        """
        Get instantaneous hazard rate at time t.

        Args:
            t: Time in years

        Returns:
            Hazard rate h(t)
        """
        return self._interp(t)

    def survival_probability(self, t: float, n_steps: int = 100) -> float:
        """
        Get survival probability to time t.

        Computed as Q(t) = exp(-∫₀ᵗ h(s)ds)

        Args:
            t: Time in years
            n_steps: Number of integration steps

        Returns:
            Survival probability Q(t)
        """
        if t <= 0:
            return 1.0

        # Numerical integration
        times = np.linspace(0, t, n_steps + 1)
        hazards = np.array([self._interp(s) for s in times])
        integral = np.trapezoid(hazards, times)

        return np.exp(-integral)

    def default_probability(self, t: float, n_steps: int = 100) -> float:
        """
        Get cumulative default probability to time t.

        Args:
            t: Time in years
            n_steps: Number of integration steps

        Returns:
            Default probability 1 - Q(t)
        """
        return 1.0 - self.survival_probability(t, n_steps)

    def conditional_default_probability(
        self,
        t1: float,
        t2: float,
        n_steps: int = 100,
    ) -> float:
        """
        Get conditional default probability from t1 to t2.

        P(default in [t1, t2] | survival to t1)

        Args:
            t1: Start time
            t2: End time
            n_steps: Number of integration steps

        Returns:
            Conditional default probability
        """
        if t2 <= t1:
            return 0.0

        Q1 = self.survival_probability(t1, n_steps)
        Q2 = self.survival_probability(t2, n_steps)

        if Q1 <= 0:
            return 1.0

        return 1.0 - Q2 / Q1

    def average_hazard_rate(self, t: float) -> float:
        """
        Get average hazard rate from 0 to t.

        h_avg = (1/t) ∫₀ᵗ h(s)ds = -ln(Q(t))/t

        Args:
            t: Time in years

        Returns:
            Average hazard rate
        """
        if t <= 0:
            return 0.0

        Q = self.survival_probability(t)
        if Q <= 0:
            return float("inf")

        return -np.log(Q) / t
