"""
2D surface interpolation protocol and base class.

Provides the interface for 2D interpolators used in volatility surfaces,
correlation matrices, and other two-dimensional financial data.
"""

from abc import ABC, abstractmethod
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from quantpricer.core.enums import ExtrapolationMethod
from quantpricer.core.exceptions import CurveError


# Default extrapolation methods for 2D surfaces
DEFAULT_X_EXTRAPOLATION = ExtrapolationMethod.FLAT
DEFAULT_Y_EXTRAPOLATION = ExtrapolationMethod.FLAT


@runtime_checkable
class Interpolator2DProtocol(Protocol):
    """
    Protocol for 2D surface interpolation.

    Any class implementing this protocol can interpolate values
    on a 2D surface. This enables swapping implementations
    based on smoothness requirements or performance.

    Example:
        >>> interp: Interpolator2DProtocol = BilinearInterpolator(x, y, z)
        >>> value = interp(0.5, 1.0)
        >>> dx = interp.partial_x(0.5, 1.0)
        >>> dy = interp.partial_y(0.5, 1.0)
    """

    @property
    def x_min(self) -> float:
        """Minimum x value in the interpolation domain."""
        ...

    @property
    def x_max(self) -> float:
        """Maximum x value in the interpolation domain."""
        ...

    @property
    def y_min(self) -> float:
        """Minimum y value in the interpolation domain."""
        ...

    @property
    def y_max(self) -> float:
        """Maximum y value in the interpolation domain."""
        ...

    def __call__(self, x: float, y: float) -> float:
        """Interpolate at point (x, y)."""
        ...

    def partial_x(self, x: float, y: float) -> float:
        """Partial derivative with respect to x at point (x, y)."""
        ...

    def partial_y(self, x: float, y: float) -> float:
        """Partial derivative with respect to y at point (x, y)."""
        ...


class Interpolator2D(ABC):
    """
    Abstract base class for 2D surface interpolators.

    All 2D interpolation methods implement this interface and support
    configurable extrapolation in both dimensions.

    Attributes:
        x_extrapolation: Extrapolation method for x outside bounds
        y_extrapolation: Extrapolation method for y outside bounds
    """

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        z: ArrayLike,
        x_extrapolation: ExtrapolationMethod = DEFAULT_X_EXTRAPOLATION,
        y_extrapolation: ExtrapolationMethod = DEFAULT_Y_EXTRAPOLATION,
    ):
        """
        Initialize 2D interpolator.

        Args:
            x: X axis coordinates (must be sorted ascending)
            y: Y axis coordinates (must be sorted ascending)
            z: Values on 2D grid, shape (len(x), len(y))
            x_extrapolation: Method for extrapolating outside x bounds
            y_extrapolation: Method for extrapolating outside y bounds
        """
        self._x = np.asarray(x, dtype=float)
        self._y = np.asarray(y, dtype=float)
        self._z = np.asarray(z, dtype=float)
        self._x_extrapolation = x_extrapolation
        self._y_extrapolation = y_extrapolation

        self._validate_inputs()

    def _validate_inputs(self) -> None:
        """Validate input arrays."""
        if len(self._x) < 2:
            raise ValueError("Need at least 2 x points for interpolation")
        if len(self._y) < 2:
            raise ValueError("Need at least 2 y points for interpolation")

        if not np.all(np.diff(self._x) > 0):
            raise ValueError("x must be strictly increasing")
        if not np.all(np.diff(self._y) > 0):
            raise ValueError("y must be strictly increasing")

        expected_shape = (len(self._x), len(self._y))
        if self._z.shape != expected_shape:
            raise ValueError(
                f"z must have shape {expected_shape}, got {self._z.shape}"
            )

    @property
    def x_extrapolation(self) -> ExtrapolationMethod:
        """Extrapolation method in x direction."""
        return self._x_extrapolation

    @property
    def y_extrapolation(self) -> ExtrapolationMethod:
        """Extrapolation method in y direction."""
        return self._y_extrapolation

    @property
    def x_min(self) -> float:
        """Minimum x value in the interpolation domain."""
        return float(self._x[0])

    @property
    def x_max(self) -> float:
        """Maximum x value in the interpolation domain."""
        return float(self._x[-1])

    @property
    def y_min(self) -> float:
        """Minimum y value in the interpolation domain."""
        return float(self._y[0])

    @property
    def y_max(self) -> float:
        """Maximum y value in the interpolation domain."""
        return float(self._y[-1])

    def _clamp_x(self, x: float) -> float:
        """Clamp x to bounds if extrapolation is FLAT."""
        if x < self.x_min:
            if self._x_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point x={x} is below domain [{self.x_min}, {self.x_max}]"
                )
            return self.x_min
        elif x > self.x_max:
            if self._x_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point x={x} is above domain [{self.x_min}, {self.x_max}]"
                )
            return self.x_max
        return x

    def _clamp_y(self, y: float) -> float:
        """Clamp y to bounds if extrapolation is FLAT."""
        if y < self.y_min:
            if self._y_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point y={y} is below domain [{self.y_min}, {self.y_max}]"
                )
            return self.y_min
        elif y > self.y_max:
            if self._y_extrapolation == ExtrapolationMethod.NONE:
                raise CurveError(
                    f"Query point y={y} is above domain [{self.y_min}, {self.y_max}]"
                )
            return self.y_max
        return y

    @abstractmethod
    def _interpolate(self, x: float, y: float) -> float:
        """
        Core interpolation logic for points within bounds.

        Args:
            x: X coordinate (guaranteed within bounds)
            y: Y coordinate (guaranteed within bounds)

        Returns:
            Interpolated value
        """
        ...

    def __call__(self, x: float, y: float) -> float:
        """
        Interpolate at point (x, y).

        Handles extrapolation according to configured methods.

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            Interpolated value

        Raises:
            CurveError: If extrapolation method is NONE and point is out of bounds
        """
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)
        return self._interpolate(x_clamped, y_clamped)

    @abstractmethod
    def partial_x(self, x: float, y: float) -> float:
        """
        Partial derivative with respect to x at point (x, y).

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            Partial derivative value
        """
        ...

    @abstractmethod
    def partial_y(self, x: float, y: float) -> float:
        """
        Partial derivative with respect to y at point (x, y).

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            Partial derivative value
        """
        ...

    def gradient(self, x: float, y: float) -> tuple[float, float]:
        """
        Get gradient (partial_x, partial_y) at point (x, y).

        Args:
            x: X coordinate
            y: Y coordinate

        Returns:
            Tuple of (partial_x, partial_y)
        """
        return (self.partial_x(x, y), self.partial_y(x, y))


class BilinearInterpolator(Interpolator2D):
    """
    Bilinear interpolation on a 2D grid.

    Fast and simple, produces piecewise linear surfaces.
    Good for general-purpose interpolation where smoothness
    is not critical.

    Example:
        >>> x = [0.0, 1.0, 2.0]
        >>> y = [0.0, 0.5, 1.0]
        >>> z = [[1.0, 2.0, 3.0],
        ...      [2.0, 3.0, 4.0],
        ...      [3.0, 4.0, 5.0]]
        >>> interp = BilinearInterpolator(x, y, z)
        >>> interp(0.5, 0.25)
    """

    def _find_bracket(self, arr: np.ndarray, val: float) -> tuple[int, int]:
        """Find indices bracketing the value."""
        idx = np.searchsorted(arr, val) - 1
        idx = max(0, min(idx, len(arr) - 2))
        return idx, idx + 1

    def _interpolate(self, x: float, y: float) -> float:
        """Bilinear interpolation within bounds."""
        # Find bracketing indices
        i0, i1 = self._find_bracket(self._x, x)
        j0, j1 = self._find_bracket(self._y, y)

        # Get corner values
        x0, x1 = self._x[i0], self._x[i1]
        y0, y1 = self._y[j0], self._y[j1]

        z00 = self._z[i0, j0]
        z01 = self._z[i0, j1]
        z10 = self._z[i1, j0]
        z11 = self._z[i1, j1]

        # Compute interpolation weights
        if x1 == x0:
            tx = 0.0
        else:
            tx = (x - x0) / (x1 - x0)

        if y1 == y0:
            ty = 0.0
        else:
            ty = (y - y0) / (y1 - y0)

        # Bilinear interpolation
        z0 = z00 * (1 - ty) + z01 * ty
        z1 = z10 * (1 - ty) + z11 * ty
        return z0 * (1 - tx) + z1 * tx

    def partial_x(self, x: float, y: float) -> float:
        """Partial derivative with respect to x."""
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)

        # Find bracketing indices
        i0, i1 = self._find_bracket(self._x, x_clamped)
        j0, j1 = self._find_bracket(self._y, y_clamped)

        # Get values and coordinates
        x0, x1 = self._x[i0], self._x[i1]
        y0, y1 = self._y[j0], self._y[j1]

        z00 = self._z[i0, j0]
        z01 = self._z[i0, j1]
        z10 = self._z[i1, j0]
        z11 = self._z[i1, j1]

        if x1 == x0:
            return 0.0

        # Interpolate in y first
        if y1 == y0:
            ty = 0.0
        else:
            ty = (y_clamped - y0) / (y1 - y0)

        z0 = z00 * (1 - ty) + z01 * ty
        z1 = z10 * (1 - ty) + z11 * ty

        # Derivative in x direction
        return (z1 - z0) / (x1 - x0)

    def partial_y(self, x: float, y: float) -> float:
        """Partial derivative with respect to y."""
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)

        # Find bracketing indices
        i0, i1 = self._find_bracket(self._x, x_clamped)
        j0, j1 = self._find_bracket(self._y, y_clamped)

        # Get values and coordinates
        x0, x1 = self._x[i0], self._x[i1]
        y0, y1 = self._y[j0], self._y[j1]

        z00 = self._z[i0, j0]
        z01 = self._z[i0, j1]
        z10 = self._z[i1, j0]
        z11 = self._z[i1, j1]

        if y1 == y0:
            return 0.0

        # Interpolate in x first
        if x1 == x0:
            tx = 0.0
        else:
            tx = (x_clamped - x0) / (x1 - x0)

        z_y0 = z00 * (1 - tx) + z10 * tx
        z_y1 = z01 * (1 - tx) + z11 * tx

        # Derivative in y direction
        return (z_y1 - z_y0) / (y1 - y0)


class BicubicInterpolator(Interpolator2D):
    """
    Bicubic spline interpolation on a 2D grid.

    Produces smooth surfaces with continuous first derivatives.
    Better for volatility surfaces and other applications where
    smoothness is important.

    Uses scipy's RectBivariateSpline internally.

    Example:
        >>> x = np.linspace(0, 1, 10)
        >>> y = np.linspace(0, 1, 10)
        >>> z = np.outer(x, y)  # Simple product surface
        >>> interp = BicubicInterpolator(x, y, z)
        >>> interp(0.5, 0.5)
    """

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        z: ArrayLike,
        x_extrapolation: ExtrapolationMethod = DEFAULT_X_EXTRAPOLATION,
        y_extrapolation: ExtrapolationMethod = DEFAULT_Y_EXTRAPOLATION,
        kx: int = 3,
        ky: int = 3,
    ):
        """
        Initialize bicubic interpolator.

        Args:
            x: X axis coordinates (must be sorted ascending)
            y: Y axis coordinates (must be sorted ascending)
            z: Values on 2D grid, shape (len(x), len(y))
            x_extrapolation: Method for extrapolating outside x bounds
            y_extrapolation: Method for extrapolating outside y bounds
            kx: Degree of spline in x direction (1-5, default 3)
            ky: Degree of spline in y direction (1-5, default 3)
        """
        super().__init__(x, y, z, x_extrapolation, y_extrapolation)
        self._kx = kx
        self._ky = ky
        self._build_spline()

    def _build_spline(self) -> None:
        """Build the scipy spline."""
        from scipy.interpolate import RectBivariateSpline

        # Ensure degree doesn't exceed available points
        kx = min(self._kx, len(self._x) - 1)
        ky = min(self._ky, len(self._y) - 1)

        self._spline = RectBivariateSpline(
            self._x, self._y, self._z,
            kx=kx, ky=ky,
        )

    def _interpolate(self, x: float, y: float) -> float:
        """Bicubic interpolation within bounds."""
        return float(self._spline(x, y, grid=False))

    def partial_x(self, x: float, y: float) -> float:
        """Partial derivative with respect to x."""
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)
        return float(self._spline(x_clamped, y_clamped, dx=1, grid=False))

    def partial_y(self, x: float, y: float) -> float:
        """Partial derivative with respect to y."""
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)
        return float(self._spline(x_clamped, y_clamped, dy=1, grid=False))

    def partial_xy(self, x: float, y: float) -> float:
        """Mixed partial derivative (cross derivative)."""
        x_clamped = self._clamp_x(x)
        y_clamped = self._clamp_y(y)
        return float(self._spline(x_clamped, y_clamped, dx=1, dy=1, grid=False))


def create_interpolator_2d(
    method: str,
    x: ArrayLike,
    y: ArrayLike,
    z: ArrayLike,
    **kwargs,
) -> Interpolator2D:
    """
    Create a 2D interpolator by name.

    Args:
        method: Interpolation method name
        x: X axis coordinates
        y: Y axis coordinates
        z: Values on 2D grid
        **kwargs: Additional arguments passed to interpolator

    Returns:
        Interpolator2D instance
    """
    methods = {
        "bilinear": BilinearInterpolator,
        "bicubic": BicubicInterpolator,
    }

    method_lower = method.lower().replace("-", "_")
    if method_lower not in methods:
        raise ValueError(
            f"Unknown 2D interpolation method: {method}. "
            f"Available: {list(methods.keys())}"
        )

    return methods[method_lower](x, y, z, **kwargs)
