"""
Linear interpolation methods.

Provides:
- LinearInterpolator: Simple linear interpolation
- LogLinearInterpolator: Linear on log values (good for discount factors)
- LinearZeroInterpolator: Linear on zero rates
"""

import math
from typing import Sequence

import numpy as np

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.logging import get_logger
from quantpricer.curves.interpolation.base import (
    Interpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
    DEFAULT_LONG_END_EXTRAPOLATION,
)

logger = get_logger(__name__)


class LinearInterpolator(Interpolator):
    """
    Linear interpolation.

    Simplest method, but can produce unstable forward rates.
    Supports configurable extrapolation at both ends.
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
    ):
        """
        Initialize linear interpolator.

        Args:
            x: Node points (must be sorted)
            y: Values at nodes
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
        """
        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points for interpolation")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)

        # Check for duplicate x values that would cause division by zero
        x_diffs = np.diff(self._x)
        if np.any(x_diffs <= 0):
            dup_indices = np.where(x_diffs <= 0)[0]
            logger.warning(
                f"LinearInterpolator: Non-increasing x values at indices {dup_indices.tolist()}. "
                "This may cause numerical issues."
            )

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core linear interpolation."""
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        y0, y1 = self._y[idx], self._y[idx + 1]

        dx = x1 - x0
        if abs(dx) < 1e-15:
            logger.warning(f"LinearInterpolator: Near-zero interval at x={x}, returning y0")
            return y0

        t = (x - x0) / dx
        return y0 + t * (y1 - y0)

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            x0, x1 = self._x[0], self._x[1]
            y0, y1 = self._y[0], self._y[1]
            slope = (y1 - y0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            return y0 + slope * (x - x0)
        else:
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            x0, x1 = self._x[-2], self._x[-1]
            y0, y1 = self._y[-2], self._y[-1]
            slope = (y1 - y0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            return y1 + slope * (x - x1)
        else:
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """Linear interpolation derivative."""
        if x <= self._x[0] or x >= self._x[-1]:
            return 0.0

        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        y0, y1 = self._y[idx], self._y[idx + 1]

        dt = x1 - x0
        if abs(dt) < 1e-15:
            return 0.0
        return (y1 - y0) / dt


class LogLinearInterpolator(Interpolator):
    """
    Log-linear interpolation on discount factors.

    Linear interpolation on ln(DF), which produces continuous forward rates.
    This is equivalent to piecewise constant zero rates.

    Recommended for discount factor interpolation.
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = ExtrapolationMethod.LINEAR,
    ):
        """
        Initialize log-linear interpolator.

        Args:
            x: Node points (must be sorted)
            y: Values at nodes (must be positive - typically discount factors)
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
        """
        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points for interpolation")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)

        if np.any(self._y <= 0):
            raise ValueError("All y values must be positive for log-linear interpolation")
        self._log_y = np.log(self._y)

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core log-linear interpolation."""
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        log_y0, log_y1 = self._log_y[idx], self._log_y[idx + 1]

        dx = x1 - x0
        if abs(dx) < 1e-15:
            logger.warning(f"LogLinearInterpolator: Near-zero interval at x={x}, returning y0")
            return self._y[idx]

        t = (x - x0) / dx
        log_y = log_y0 + t * (log_y1 - log_y0)

        return math.exp(log_y)

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            x0, x1 = self._x[0], self._x[1]
            log_y0, log_y1 = self._log_y[0], self._log_y[1]
            slope = (log_y1 - log_y0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            return math.exp(log_y0 + slope * (x - x0))
        else:
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation in (
            ExtrapolationMethod.LINEAR,
            ExtrapolationMethod.FLAT_FORWARD,
        ):
            x0, x1 = self._x[-2], self._x[-1]
            log_y0, log_y1 = self._log_y[-2], self._log_y[-1]
            slope = (log_y1 - log_y0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            return math.exp(log_y1 + slope * (x - x1))
        else:
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """Derivative of log-linear interpolation."""
        if x <= self._x[0]:
            return 0.0

        if x >= self._x[-1]:
            idx = len(self._x) - 2
        else:
            idx = np.searchsorted(self._x, x) - 1
            idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        log_y0, log_y1 = self._log_y[idx], self._log_y[idx + 1]

        dt = x1 - x0
        if abs(dt) < 1e-15:
            return 0.0
        t = (x - x0) / dt
        log_y = log_y0 + t * (log_y1 - log_y0)
        d_log_y = (log_y1 - log_y0) / dt

        return math.exp(log_y) * d_log_y


class LinearZeroInterpolator(Interpolator):
    """
    Linear interpolation on zero rates.

    Interpolates linearly on continuously compounded zero rates rather
    than on discount factors directly. This produces:
    - Smooth zero rate curve
    - Slightly better behaved forward rates than linear on DFs
    - Natural for swap curve construction

    Zero rate r(t) is interpolated linearly, then:
        DF(t) = exp(-r(t) * t)
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
    ):
        """
        Initialize linear-zero interpolator.

        Args:
            x: Node times (must be sorted)
            y: Discount factors at nodes (must be positive)
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
        """
        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points for interpolation")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)

        # Validate discount factors are positive
        if np.any(self._y <= 0):
            raise ValueError("All discount factors must be positive (> 0)")

        # Convert discount factors to zero rates
        self._zero_rates = np.zeros_like(self._y)
        for i, (t, df) in enumerate(zip(self._x, self._y)):
            if t > 0:
                self._zero_rates[i] = -math.log(df) / t
            elif t == 0:
                self._zero_rates[i] = 0.0
            else:
                raise ValueError(f"Time must be non-negative at index {i}, got t={t}")

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core linear-zero interpolation to get discount factor."""
        if x <= 0:
            return 1.0

        zero_rate = self._interpolate_zero_rate(x)
        return math.exp(-zero_rate * x)

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if x <= 0:
            return 1.0
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return math.exp(-self._zero_rates[0] * x)
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            x0, x1 = self._x[0], self._x[1]
            r0, r1 = self._zero_rates[0], self._zero_rates[1]
            slope = (r1 - r0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            rate = r0 + slope * (x - x0)
            return math.exp(-rate * x)
        else:
            return math.exp(-self._zero_rates[0] * x)

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return math.exp(-self._zero_rates[-1] * x)
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            x0, x1 = self._x[-2], self._x[-1]
            r0, r1 = self._zero_rates[-2], self._zero_rates[-1]
            slope = (r1 - r0) / (x1 - x0) if (x1 - x0) > 1e-15 else 0.0
            rate = r1 + slope * (x - x1)
            return math.exp(-rate * x)
        else:
            return math.exp(-self._zero_rates[-1] * x)

    def _interpolate_zero_rate(self, x: float) -> float:
        """Linearly interpolate zero rate at time x (internal)."""
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        r0, r1 = self._zero_rates[idx], self._zero_rates[idx + 1]

        dt = x1 - x0
        if abs(dt) < 1e-15:
            return r0
        t = (x - x0) / dt
        return r0 + t * (r1 - r0)

    def zero_rate(self, x: float) -> float:
        """Get the interpolated zero rate at time x."""
        if x < self.x_min:
            return self._zero_rates[0]
        if x > self.x_max:
            return self._zero_rates[-1]
        return self._interpolate_zero_rate(x)

    def derivative(self, x: float) -> float:
        """
        Derivative of discount factor with respect to time.

        d/dx DF(x) = d/dx exp(-r(x) * x)
                   = -exp(-r(x) * x) * (r(x) + x * dr/dx)
        """
        if x <= 0:
            return 0.0

        rate = self.zero_rate(x)

        if x <= self._x[0] or x >= self._x[-1]:
            dr_dx = 0.0
        else:
            idx = np.searchsorted(self._x, x) - 1
            idx = max(0, min(idx, len(self._x) - 2))

            x0, x1 = self._x[idx], self._x[idx + 1]
            r0, r1 = self._zero_rates[idx], self._zero_rates[idx + 1]
            dt = x1 - x0
            dr_dx = (r1 - r0) / dt if abs(dt) > 1e-15 else 0.0

        df = math.exp(-rate * x)
        return -df * (rate + x * dr_dx)
