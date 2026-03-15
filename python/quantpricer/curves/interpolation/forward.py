"""
Forward-based interpolation methods.

Provides:
- FlatForwardInterpolator: Piecewise constant forward rates
"""

import math
from typing import Sequence

import numpy as np

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.curves.interpolation.base import (
    Interpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
)


class FlatForwardInterpolator(Interpolator):
    """
    Flat forward interpolation (piecewise constant forwards).

    The forward rate is constant between nodes. This produces
    a continuous discount factor curve but discontinuous forward rates.

    Often used for its simplicity and local behavior (changing one
    node only affects its segment).

    Supports configurable extrapolation at both ends. Default is
    FLAT_FORWARD at long end (constant forward rate extension).
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = ExtrapolationMethod.FLAT_FORWARD,
    ):
        """
        Initialize flat forward interpolator.

        Args:
            x: Node times (must be sorted)
            y: Discount factors at nodes
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
                                    (defaults to FLAT_FORWARD for this interpolator)
        """
        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points for interpolation")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)

        # Compute forward rates for each segment
        self._forwards = []
        for i in range(len(self._x) - 1):
            dt = self._x[i + 1] - self._x[i]
            if dt > 0 and self._y[i] > 0 and self._y[i + 1] > 0:
                # f = -ln(DF2/DF1) / dt
                fwd = -math.log(self._y[i + 1] / self._y[i]) / dt
            else:
                fwd = 0.0
            self._forwards.append(fwd)

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core flat forward interpolation."""
        # Find segment
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        # DF(t) = DF(t_i) * exp(-f_i * (t - t_i))
        dt = x - self._x[idx]
        return self._y[idx] * math.exp(-self._forwards[idx] * dt)

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.FLAT_FORWARD:
            # Extend with first forward rate backwards
            dt = x - self._x[0]
            return self._y[0] * math.exp(-self._forwards[0] * dt)
        else:
            # LINEAR - same as FLAT for short end
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation in (
            ExtrapolationMethod.FLAT_FORWARD,
            ExtrapolationMethod.LINEAR,
        ):
            # Extend with last forward rate
            dt = x - self._x[-1]
            return self._y[-1] * math.exp(-self._forwards[-1] * dt)
        else:
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """Derivative of flat forward interpolation."""
        if x <= self._x[0]:
            return 0.0

        if x >= self._x[-1]:
            idx = len(self._forwards) - 1
        else:
            idx = np.searchsorted(self._x, x) - 1
            idx = max(0, min(idx, len(self._forwards) - 1))

        # d/dt DF(t) = -f * DF(t)
        df = self(x)
        return -self._forwards[idx] * df

    def forward_rate(self, x: float) -> float:
        """Get the forward rate at time x."""
        if x <= self._x[0]:
            return self._forwards[0] if self._forwards else 0.0

        if x >= self._x[-1]:
            return self._forwards[-1]

        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._forwards) - 1))

        return self._forwards[idx]
