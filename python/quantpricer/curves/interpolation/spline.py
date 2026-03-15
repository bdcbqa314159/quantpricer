"""
Spline interpolation methods.

Provides:
- CubicSplineInterpolator: Natural cubic spline interpolation
- MonotoneCubicInterpolator: Monotone-preserving cubic (Hyman filter)
- BSplineInterpolator: B-spline interpolation
- TensionSplineInterpolator: Tension spline interpolation
"""

import math
from typing import Sequence, Optional, TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.logging import get_logger
from quantpricer.curves.interpolation.base import (
    Interpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
    DEFAULT_LONG_END_EXTRAPOLATION,
)

logger = get_logger(__name__)


class CubicSplineInterpolator(Interpolator):
    """
    Natural cubic spline interpolation.

    Produces smooth curves with continuous second derivatives.
    Uses scipy's CubicSpline with natural boundary conditions.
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
        Initialize cubic spline interpolator.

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

        # Build cubic spline - always extrapolate for internal use
        # (our extrapolation methods will handle boundary behavior)
        self._spline = CubicSpline(
            self._x,
            self._y,
            bc_type="natural",
            extrapolate=True,
        )

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core cubic spline interpolation."""
        return float(self._spline(x))

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Use spline extrapolation (which is polynomial)
            return float(self._spline(x))
        else:
            # FLAT_FORWARD
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Use spline extrapolation (which is polynomial)
            return float(self._spline(x))
        else:
            # FLAT_FORWARD
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """Cubic spline derivative."""
        return float(self._spline(x, 1))


class MonotoneCubicInterpolator(Interpolator):
    """
    Monotone-preserving cubic interpolation (Hyman filter).

    Ensures the interpolated curve doesn't overshoot between nodes,
    which can cause negative forward rates. Based on Hyman (1983).
    Supports configurable extrapolation at both ends.

    References:
        - Hyman (1983), "Accurate Monotonicity Preserving Cubic Interpolation"
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
    ):
        """
        Initialize monotone cubic interpolator.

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

        if not np.all(np.diff(self._x) > 0):
            raise ValueError("x values must be strictly increasing")

        # Compute secants and apply Hyman filter
        self._slopes = self._compute_monotone_slopes()

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _compute_monotone_slopes(self) -> np.ndarray:
        """Compute monotone-preserving slopes using Hyman filter."""
        n = len(self._x)
        slopes = np.zeros(n)

        # Compute secants
        secants = np.zeros(n - 1)
        for i in range(n - 1):
            dx = self._x[i + 1] - self._x[i]
            if dx > 0:
                secants[i] = (self._y[i + 1] - self._y[i]) / dx
            else:
                secants[i] = 0.0

        # Interior slopes: average of secants with Hyman filter
        for i in range(1, n - 1):
            if secants[i - 1] * secants[i] > 0:
                # Same sign: take harmonic mean
                slopes[i] = 2.0 / (1.0 / secants[i - 1] + 1.0 / secants[i])
            else:
                # Different sign or zero: set to zero (local extremum)
                slopes[i] = 0.0

        # Boundary slopes
        slopes[0] = secants[0]
        slopes[-1] = secants[-1]

        # Apply Hyman filter to ensure monotonicity
        for i in range(n - 1):
            if secants[i] == 0:
                slopes[i] = 0.0
                slopes[i + 1] = 0.0
            else:
                alpha = slopes[i] / secants[i]
                beta = slopes[i + 1] / secants[i]

                # Check monotonicity constraint
                if alpha < 0:
                    slopes[i] = 0.0
                if beta < 0:
                    slopes[i + 1] = 0.0

                # Limit slopes to ensure monotonicity
                if alpha ** 2 + beta ** 2 > 9:
                    tau = 3.0 / math.sqrt(alpha ** 2 + beta ** 2)
                    slopes[i] = tau * alpha * secants[i]
                    slopes[i + 1] = tau * beta * secants[i]

        return slopes

    def _interpolate(self, x: float) -> float:
        """Core monotone cubic interpolation."""
        # Find bracketing interval
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        y0, y1 = self._y[idx], self._y[idx + 1]
        m0, m1 = self._slopes[idx], self._slopes[idx + 1]

        h = x1 - x0
        t = (x - x0) / h

        # Hermite basis functions
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2

        return h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Linear extension using first slope
            return self._y[0] + self._slopes[0] * (x - self._x[0])
        else:
            # FLAT_FORWARD
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Linear extension using last slope
            return self._y[-1] + self._slopes[-1] * (x - self._x[-1])
        else:
            # FLAT_FORWARD
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """Derivative of monotone cubic interpolation."""
        if x <= self._x[0] or x >= self._x[-1]:
            return 0.0

        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        y0, y1 = self._y[idx], self._y[idx + 1]
        m0, m1 = self._slopes[idx], self._slopes[idx + 1]

        h = x1 - x0
        t = (x - x0) / h

        # Derivatives of Hermite basis functions
        dh00 = 6 * t ** 2 - 6 * t
        dh10 = 3 * t ** 2 - 4 * t + 1
        dh01 = -6 * t ** 2 + 6 * t
        dh11 = 3 * t ** 2 - 2 * t

        return (dh00 * y0 + dh10 * h * m0 + dh01 * y1 + dh11 * h * m1) / h


class BSplineInterpolator(Interpolator):
    """
    B-spline interpolation.

    Uses scipy's B-spline implementation for smooth curve fitting.
    B-splines provide local control, smoothness, and are widely used
    by central banks (ECB, Fed) for publishing yield curves.

    Key properties:
    - C^(k-1) continuity for degree k splines
    - Local support (changing one control point affects limited region)
    - Smooth curves without overshooting (for appropriate degree)

    Default is cubic B-spline (degree 3) which provides C^2 continuity.

    References:
        - De Boor, "A Practical Guide to Splines"
        - ECB yield curve methodology (uses Nelson-Siegel with B-spline smoothing)
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        degree: int = 3,
        smoothing: Optional[float] = None,
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
    ):
        """
        Initialize B-spline interpolator.

        Args:
            x: Node points (must be sorted)
            y: Values at nodes
            degree: Spline degree (1=linear, 2=quadratic, 3=cubic)
            smoothing: Smoothing factor (None = interpolating spline,
                      0 = interpolating, >0 = smoothing spline)
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
        """
        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < degree + 1:
            raise ValueError(f"Need at least {degree + 1} points for degree {degree} spline")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)
        self._degree = degree

        from scipy.interpolate import make_interp_spline, splrep, BSpline

        if smoothing is None or smoothing == 0:
            # Interpolating spline (passes through all points)
            self._spline = make_interp_spline(self._x, self._y, k=degree)
        else:
            # Smoothing spline (minimizes sum of squared residuals + smoothing penalty)
            tck = splrep(self._x, self._y, k=degree, s=smoothing)
            self._spline = BSpline(*tck)

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core B-spline interpolation."""
        return float(self._spline(x))

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Use B-spline extrapolation
            return float(self._spline(x))
        else:
            # FLAT_FORWARD
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            # Use B-spline extrapolation
            return float(self._spline(x))
        else:
            # FLAT_FORWARD
            return self._y[-1]

    def derivative(self, x: float, order: int = 1) -> float:
        """
        Get derivative at point x.

        Args:
            x: Point for derivative
            order: Derivative order (1, 2, ...)

        Returns:
            Derivative value
        """
        return float(self._spline(x, nu=order))

    def integral(self, a: float, b: float) -> float:
        """
        Compute definite integral from a to b.

        Args:
            a: Lower bound
            b: Upper bound

        Returns:
            Integral value
        """
        return float(self._spline.integrate(a, b))


class TensionSplineInterpolator(Interpolator):
    """
    Tension spline interpolation.

    A generalization of cubic splines that includes a tension parameter
    to control the tightness of the fit. Higher tension produces curves
    closer to linear interpolation, while zero tension gives cubic splines.

    Useful when you want smoother curves that don't oscillate as much
    as natural cubic splines.

    The tension spline minimizes:
        integral [sigma^2(f')^2 + (f'')^2] dx

    where sigma is the tension parameter.

    References:
        - Schweikert, "An Interpolation Curve Using a Spline in Tension" (1966)
    """

    def __init__(
        self,
        x: Sequence[float],
        y: Sequence[float],
        tension: float = 1.0,
        short_end_extrapolation: ExtrapolationMethod = DEFAULT_SHORT_END_EXTRAPOLATION,
        long_end_extrapolation: ExtrapolationMethod = DEFAULT_LONG_END_EXTRAPOLATION,
        linalg: Optional["LinearAlgebraSolver"] = None,
    ):
        """
        Initialize tension spline interpolator.

        Args:
            x: Node points (must be sorted)
            y: Values at nodes
            tension: Tension parameter (0 = cubic spline, higher = tighter)
            short_end_extrapolation: Method for extrapolating below min node
            long_end_extrapolation: Method for extrapolating above max node
            linalg: Linear algebra backend (default: scipy)
        """
        from quantpricer.numerics.linalg import get_default_linalg_backend

        super().__init__(short_end_extrapolation, long_end_extrapolation)

        if len(x) != len(y):
            raise ValueError("x and y must have same length")
        if len(x) < 2:
            raise ValueError("Need at least 2 points for interpolation")
        if tension < 0:
            raise ValueError("Tension must be non-negative")

        self._x = np.array(x, dtype=float)
        self._y = np.array(y, dtype=float)
        self._tension = tension
        self._linalg = linalg or get_default_linalg_backend()

        # For zero tension, use cubic spline
        if tension == 0:
            self._spline = CubicSpline(self._x, self._y, bc_type="natural")
            self._use_cubic = True
        else:
            self._use_cubic = False
            # Compute spline coefficients with tension
            self._compute_tension_coefficients()

    def _compute_tension_coefficients(self):
        """Compute tension spline coefficients using Thomas algorithm."""
        n = len(self._x)
        sigma = self._tension

        # Build tridiagonal system for second derivatives
        # Using hyperbolic functions for tension splines
        h = np.diff(self._x)
        d = np.diff(self._y) / h

        # Sinh and cosh values
        sinh_h = np.sinh(sigma * h)
        cosh_h = np.cosh(sigma * h)

        # Coefficient matrix (tridiagonal)
        # Natural boundary conditions: z[0] = z[n-1] = 0
        self._z = np.zeros(n)  # Second derivatives

        if n <= 2:
            return

        # Set up tridiagonal system for interior points
        main_diag = np.zeros(n - 2)
        upper_diag = np.zeros(n - 3)
        lower_diag = np.zeros(n - 3)
        rhs = np.zeros(n - 2)

        for i in range(1, n - 1):
            hi = h[i - 1]
            hi1 = h[i]
            shi = sinh_h[i - 1]
            shi1 = sinh_h[i]
            chi = cosh_h[i - 1]
            chi1 = cosh_h[i]

            denom_i = sigma * sigma * shi / hi if shi != 0 else 1.0 / hi
            denom_i1 = sigma * sigma * shi1 / hi1 if shi1 != 0 else 1.0 / hi1

            main_diag[i - 1] = (chi / shi - 1 / (sigma * hi)) / sigma + \
                               (chi1 / shi1 - 1 / (sigma * hi1)) / sigma

            if i > 1:
                lower_diag[i - 2] = (1 / (sigma * hi) - 1 / shi) / sigma

            if i < n - 2:
                upper_diag[i - 1] = (1 / (sigma * hi1) - 1 / shi1) / sigma

            rhs[i - 1] = (d[i] - d[i - 1]) / sigma**2

        # Solve tridiagonal system using Thomas algorithm
        try:
            from scipy.linalg import solve_banded
            ab = np.zeros((3, n - 2))
            ab[0, 1:] = upper_diag
            ab[1, :] = main_diag
            ab[2, :-1] = lower_diag
            self._z[1:-1] = solve_banded((1, 1), ab, rhs)
        except (np.linalg.LinAlgError, ValueError, AttributeError) as e:
            # Fallback to simple iterative solution for singular or ill-conditioned systems
            logger.warning(f"Tridiagonal solve failed ({type(e).__name__}), using fallback")
            # Avoid division by zero in fallback
            safe_diag = np.where(np.abs(main_diag) > 1e-10, main_diag, 1.0)
            self._z[1:-1] = rhs / safe_diag

    @property
    def x_min(self) -> float:
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        return float(self._x[-1])

    def _interpolate(self, x: float) -> float:
        """Core tension spline interpolation."""
        if self._use_cubic:
            return float(self._spline(x))

        # Find interval
        idx = np.searchsorted(self._x, x) - 1
        idx = max(0, min(idx, len(self._x) - 2))

        x0, x1 = self._x[idx], self._x[idx + 1]
        y0, y1 = self._y[idx], self._y[idx + 1]
        z0, z1 = self._z[idx], self._z[idx + 1]

        h = x1 - x0
        sigma = self._tension

        if h == 0:
            return y0

        t = (x - x0) / h
        s = 1 - t

        if sigma == 0:
            # Linear case
            return s * y0 + t * y1

        # Tension spline formula using sinh
        sinh_h = math.sinh(sigma * h)
        if sinh_h == 0:
            return s * y0 + t * y1

        sinh_st = math.sinh(sigma * h * s)
        sinh_tt = math.sinh(sigma * h * t)

        # Spline value
        val = (z0 * sinh_st + z1 * sinh_tt) / (sigma * sigma * sinh_h)
        val += s * (y0 - z0 / (sigma * sigma)) + t * (y1 - z1 / (sigma * sigma))

        return val

    def _extrapolate_short(self, x: float) -> float:
        """Extrapolate at short end."""
        if self._short_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[0]
        elif self._short_end_extrapolation == ExtrapolationMethod.LINEAR:
            dx = self._x[1] - self._x[0]
            if abs(dx) < 1e-12:
                return self._y[0]
            slope = (self._y[1] - self._y[0]) / dx
            return self._y[0] + slope * (x - self._x[0])
        else:
            return self._y[0]

    def _extrapolate_long(self, x: float) -> float:
        """Extrapolate at long end."""
        if self._long_end_extrapolation == ExtrapolationMethod.FLAT:
            return self._y[-1]
        elif self._long_end_extrapolation == ExtrapolationMethod.LINEAR:
            dx = self._x[-1] - self._x[-2]
            if abs(dx) < 1e-12:
                return self._y[-1]
            slope = (self._y[-1] - self._y[-2]) / dx
            return self._y[-1] + slope * (x - self._x[-1])
        else:
            return self._y[-1]

    def derivative(self, x: float) -> float:
        """First derivative at point x."""
        if self._use_cubic:
            return float(self._spline(x, 1))

        # Numerical derivative
        eps = 1e-6
        return (self(x + eps) - self(x - eps)) / (2 * eps)
