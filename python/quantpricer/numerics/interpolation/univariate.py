"""
Univariate interpolation methods.

Provides shape-preserving and smooth interpolation methods for 1D data.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Union, Sequence
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator as ScipyPCHIP
from scipy.interpolate import Akima1DInterpolator as ScipyAkima
from scipy.interpolate import CubicHermiteSpline


@dataclass
class InterpolatorResult:
    """Result containing interpolated values and optional derivatives."""
    values: NDArray[np.float64]
    derivatives: Optional[NDArray[np.float64]] = None


class PCHIPInterpolator:
    """
    Piecewise Cubic Hermite Interpolating Polynomial.

    PCHIP interpolation preserves the shape of the data:
    - Monotonicity is preserved (if data is monotonic between points)
    - No overshoots or undershoots
    - C1 continuous (continuous first derivative)

    This is the recommended method when the data represents a physical
    quantity that should not exhibit spurious oscillations.

    Example:
        >>> x = np.array([0, 1, 2, 3])
        >>> y = np.array([0, 1, 1, 2])  # Flat region between x=1 and x=2
        >>> interp = PCHIPInterpolator(x, y)
        >>> interp(1.5)  # Returns ~1.0, respecting the flat region
    """

    def __init__(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        extrapolate: bool = False,
    ):
        """
        Initialize PCHIP interpolator.

        Args:
            x: Sample points (must be strictly increasing)
            y: Values at sample points
            extrapolate: If True, extrapolate outside data range
        """
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)

        if len(self._x) != len(self._y):
            raise ValueError("x and y must have same length")
        if len(self._x) < 2:
            raise ValueError("Need at least 2 points")
        if not np.all(np.diff(self._x) > 0):
            raise ValueError("x must be strictly increasing")

        self._extrapolate = extrapolate
        self._interp = ScipyPCHIP(self._x, self._y, extrapolate=extrapolate)

    def __call__(
        self,
        x: Union[float, NDArray[np.float64]],
        nu: int = 0,
    ) -> Union[float, NDArray[np.float64]]:
        """
        Evaluate interpolant or its derivative.

        Args:
            x: Points to evaluate at
            nu: Derivative order (0 = value, 1 = first derivative, etc.)

        Returns:
            Interpolated values (or derivatives if nu > 0)
        """
        return self._interp(x, nu=nu)

    def derivative(self, x: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]:
        """Evaluate first derivative."""
        return self._interp(x, nu=1)

    def antiderivative(self, x: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]:
        """Evaluate antiderivative (integral from x[0])."""
        return self._interp.antiderivative()(x)

    @property
    def x(self) -> NDArray[np.float64]:
        """Sample points."""
        return self._x

    @property
    def y(self) -> NDArray[np.float64]:
        """Values at sample points."""
        return self._y


class AkimaInterpolator:
    """
    Akima spline interpolation.

    Akima interpolation is a piecewise cubic method that produces
    visually smooth curves while avoiding overshoots. It uses a
    weighted average of slopes to determine the derivative at each
    point, making it less sensitive to outliers than cubic splines.

    Advantages over cubic splines:
    - More local: changes to one point don't affect distant regions
    - Avoids undulations in regions where data is nearly linear
    - Better behavior with outliers

    Example:
        >>> x = np.array([0, 1, 2, 3, 4, 5])
        >>> y = np.array([0, 1, 2, 2.5, 2.5, 3])
        >>> interp = AkimaInterpolator(x, y)
        >>> interp(2.5)  # Smooth interpolation without oscillation
    """

    def __init__(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        extrapolate: bool = False,
    ):
        """
        Initialize Akima interpolator.

        Args:
            x: Sample points (must be strictly increasing)
            y: Values at sample points
            extrapolate: If True, extrapolate outside data range
        """
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)

        if len(self._x) != len(self._y):
            raise ValueError("x and y must have same length")
        if len(self._x) < 2:
            raise ValueError("Need at least 2 points")
        if not np.all(np.diff(self._x) > 0):
            raise ValueError("x must be strictly increasing")

        self._extrapolate = extrapolate

        # Akima requires at least 5 points in scipy, pad if needed
        if len(self._x) < 5:
            # Fall back to PCHIP for small datasets
            self._interp = ScipyPCHIP(self._x, self._y, extrapolate=extrapolate)
            self._is_pchip_fallback = True
        else:
            self._interp = ScipyAkima(self._x, self._y)
            self._is_pchip_fallback = False

    def __call__(
        self,
        x: Union[float, NDArray[np.float64]],
        nu: int = 0,
    ) -> Union[float, NDArray[np.float64]]:
        """
        Evaluate interpolant or its derivative.

        Args:
            x: Points to evaluate at
            nu: Derivative order (0 = value, 1 = first derivative, etc.)

        Returns:
            Interpolated values
        """
        x_arr = np.asarray(x)

        if not self._extrapolate:
            # Check bounds
            if np.any(x_arr < self._x[0]) or np.any(x_arr > self._x[-1]):
                raise ValueError("x values outside interpolation range")

        if self._is_pchip_fallback:
            return self._interp(x, nu=nu)

        if nu == 0:
            return self._interp(x)
        else:
            return self._interp(x, nu=nu)

    def derivative(self, x: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]:
        """Evaluate first derivative."""
        return self(x, nu=1)

    @property
    def x(self) -> NDArray[np.float64]:
        """Sample points."""
        return self._x

    @property
    def y(self) -> NDArray[np.float64]:
        """Values at sample points."""
        return self._y


class CubicHermiteInterpolator:
    """
    Cubic Hermite interpolation with specified derivatives.

    Unlike PCHIP or Akima which compute derivatives automatically,
    cubic Hermite interpolation requires the user to specify the
    derivative at each data point. This is useful when:

    - Derivatives are known from the problem (e.g., from a PDE)
    - Specific boundary conditions are required
    - Controlling the shape at specific points

    The resulting interpolant is C1 continuous and matches both
    values and derivatives at the data points.

    Example:
        >>> x = np.array([0, 1, 2])
        >>> y = np.array([0, 1, 0])
        >>> dydx = np.array([1, 0, -1])  # Known derivatives
        >>> interp = CubicHermiteInterpolator(x, y, dydx)
        >>> interp(0.5)
    """

    def __init__(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        dydx: NDArray[np.float64],
        extrapolate: bool = False,
    ):
        """
        Initialize cubic Hermite interpolator.

        Args:
            x: Sample points (must be strictly increasing)
            y: Values at sample points
            dydx: Derivatives at sample points
            extrapolate: If True, extrapolate outside data range
        """
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self._dydx = np.asarray(dydx, dtype=np.float64)

        if len(self._x) != len(self._y) or len(self._x) != len(self._dydx):
            raise ValueError("x, y, and dydx must have same length")
        if len(self._x) < 2:
            raise ValueError("Need at least 2 points")
        if not np.all(np.diff(self._x) > 0):
            raise ValueError("x must be strictly increasing")

        self._extrapolate = extrapolate
        self._interp = CubicHermiteSpline(
            self._x, self._y, self._dydx,
            extrapolate=extrapolate
        )

    def __call__(
        self,
        x: Union[float, NDArray[np.float64]],
        nu: int = 0,
    ) -> Union[float, NDArray[np.float64]]:
        """
        Evaluate interpolant or its derivative.

        Args:
            x: Points to evaluate at
            nu: Derivative order

        Returns:
            Interpolated values
        """
        return self._interp(x, nu=nu)

    def derivative(self, x: Union[float, NDArray[np.float64]]) -> Union[float, NDArray[np.float64]]:
        """Evaluate first derivative."""
        return self._interp(x, nu=1)

    @property
    def x(self) -> NDArray[np.float64]:
        """Sample points."""
        return self._x

    @property
    def y(self) -> NDArray[np.float64]:
        """Values at sample points."""
        return self._y

    @property
    def dydx(self) -> NDArray[np.float64]:
        """Derivatives at sample points."""
        return self._dydx


# =============================================================================
# Convenience functions
# =============================================================================


def pchip_interpolate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    x_new: Union[float, NDArray[np.float64]],
    extrapolate: bool = False,
) -> Union[float, NDArray[np.float64]]:
    """
    One-shot PCHIP interpolation.

    Args:
        x: Sample points
        y: Values at sample points
        x_new: Points to interpolate at
        extrapolate: Allow extrapolation outside data range

    Returns:
        Interpolated values at x_new
    """
    interp = PCHIPInterpolator(x, y, extrapolate=extrapolate)
    return interp(x_new)


def pchip_interpolator(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    extrapolate: bool = False,
) -> PCHIPInterpolator:
    """
    Create a PCHIP interpolator.

    Args:
        x: Sample points
        y: Values at sample points
        extrapolate: Allow extrapolation

    Returns:
        PCHIPInterpolator instance
    """
    return PCHIPInterpolator(x, y, extrapolate=extrapolate)


def akima_interpolate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    x_new: Union[float, NDArray[np.float64]],
    extrapolate: bool = False,
) -> Union[float, NDArray[np.float64]]:
    """
    One-shot Akima interpolation.

    Args:
        x: Sample points
        y: Values at sample points
        x_new: Points to interpolate at
        extrapolate: Allow extrapolation

    Returns:
        Interpolated values at x_new
    """
    interp = AkimaInterpolator(x, y, extrapolate=extrapolate)
    return interp(x_new)


def akima_interpolator(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    extrapolate: bool = False,
) -> AkimaInterpolator:
    """
    Create an Akima interpolator.

    Args:
        x: Sample points
        y: Values at sample points
        extrapolate: Allow extrapolation

    Returns:
        AkimaInterpolator instance
    """
    return AkimaInterpolator(x, y, extrapolate=extrapolate)


def cubic_hermite_interpolate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    dydx: NDArray[np.float64],
    x_new: Union[float, NDArray[np.float64]],
    extrapolate: bool = False,
) -> Union[float, NDArray[np.float64]]:
    """
    One-shot cubic Hermite interpolation.

    Args:
        x: Sample points
        y: Values at sample points
        dydx: Derivatives at sample points
        x_new: Points to interpolate at
        extrapolate: Allow extrapolation

    Returns:
        Interpolated values at x_new
    """
    interp = CubicHermiteInterpolator(x, y, dydx, extrapolate=extrapolate)
    return interp(x_new)


def cubic_hermite_interpolator(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    dydx: NDArray[np.float64],
    extrapolate: bool = False,
) -> CubicHermiteInterpolator:
    """
    Create a cubic Hermite interpolator.

    Args:
        x: Sample points
        y: Values at sample points
        dydx: Derivatives at sample points
        extrapolate: Allow extrapolation

    Returns:
        CubicHermiteInterpolator instance
    """
    return CubicHermiteInterpolator(x, y, dydx, extrapolate=extrapolate)
