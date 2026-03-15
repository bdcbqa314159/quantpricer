"""
Multivariate interpolation methods.

Provides interpolation on regular grids in multiple dimensions.
"""

from typing import Callable, Optional, Sequence, Tuple, Union
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RegularGridInterpolator as ScipyRGI
from scipy.interpolate import RectBivariateSpline


class RegularGridInterpolator:
    """
    Interpolation on a regular N-dimensional grid.

    This class interpolates values on a rectilinear grid (i.e., a grid
    where points along each dimension are regularly spaced, but spacing
    can differ between dimensions).

    Supports multiple interpolation methods:
    - 'linear': Multilinear interpolation (default, fast)
    - 'nearest': Nearest-neighbor (discontinuous but fast)
    - 'cubic': Cubic spline (smoother but slower)
    - 'quintic': Quintic spline (very smooth)

    Example:
        >>> # 2D example: interpolate a function f(x, y) = x^2 + y^2
        >>> x = np.linspace(0, 1, 5)
        >>> y = np.linspace(0, 2, 7)
        >>> X, Y = np.meshgrid(x, y, indexing='ij')
        >>> values = X**2 + Y**2
        >>>
        >>> interp = RegularGridInterpolator((x, y), values)
        >>> interp([0.5, 1.0])  # Interpolate at (0.5, 1.0)
    """

    def __init__(
        self,
        points: Tuple[NDArray[np.float64], ...],
        values: NDArray[np.float64],
        method: str = "linear",
        bounds_error: bool = True,
        fill_value: Optional[float] = np.nan,
    ):
        """
        Initialize regular grid interpolator.

        Args:
            points: Tuple of 1D arrays specifying grid points along each dimension.
                    The i-th array has shape (n_i,) and specifies coordinates
                    along the i-th axis. Points must be strictly ascending.
            values: N-dimensional array of shape (n_1, n_2, ..., n_N) containing
                    values at each grid point.
            method: Interpolation method ('linear', 'nearest', 'cubic', 'quintic')
            bounds_error: If True, raise error when interpolating outside grid
            fill_value: Value to return for points outside grid (if bounds_error=False)
        """
        self._points = tuple(np.asarray(p, dtype=np.float64) for p in points)
        self._values = np.asarray(values, dtype=np.float64)
        self._method = method
        self._bounds_error = bounds_error
        self._fill_value = fill_value

        # Validate
        ndim = len(self._points)
        if self._values.ndim != ndim:
            raise ValueError(
                f"values has {self._values.ndim} dimensions but {ndim} point arrays given"
            )

        for i, (pts, n) in enumerate(zip(self._points, self._values.shape)):
            if len(pts) != n:
                raise ValueError(
                    f"Dimension {i}: {len(pts)} points but values has size {n}"
                )
            if not np.all(np.diff(pts) > 0):
                raise ValueError(f"Points along dimension {i} must be strictly increasing")

        self._interp = ScipyRGI(
            self._points,
            self._values,
            method=method,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )

    def __call__(
        self,
        xi: NDArray[np.float64],
        method: Optional[str] = None,
    ) -> Union[float, NDArray[np.float64]]:
        """
        Interpolate at given points.

        Args:
            xi: Points to interpolate at. Shape should be (..., ndim) where
                ndim is the number of dimensions.
            method: Override interpolation method for this call

        Returns:
            Interpolated values. Shape matches xi[..., 0].
        """
        xi = np.asarray(xi)

        if method is not None:
            # Use different method for this call
            interp = ScipyRGI(
                self._points,
                self._values,
                method=method,
                bounds_error=self._bounds_error,
                fill_value=self._fill_value,
            )
            return interp(xi)

        return self._interp(xi)

    @property
    def grid(self) -> Tuple[NDArray[np.float64], ...]:
        """Grid point arrays along each dimension."""
        return self._points

    @property
    def values(self) -> NDArray[np.float64]:
        """Values on the grid."""
        return self._values

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self._points)


def regular_grid_interpolate(
    points: Tuple[NDArray[np.float64], ...],
    values: NDArray[np.float64],
    xi: NDArray[np.float64],
    method: str = "linear",
    bounds_error: bool = True,
    fill_value: Optional[float] = np.nan,
) -> Union[float, NDArray[np.float64]]:
    """
    One-shot regular grid interpolation.

    Args:
        points: Tuple of 1D arrays specifying grid points
        values: N-dimensional array of values
        xi: Points to interpolate at
        method: Interpolation method
        bounds_error: Raise error for out-of-bounds points
        fill_value: Fill value for out-of-bounds points

    Returns:
        Interpolated values
    """
    interp = RegularGridInterpolator(
        points, values, method=method,
        bounds_error=bounds_error, fill_value=fill_value
    )
    return interp(xi)


def bilinear_interpolate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    values: NDArray[np.float64],
    xi: NDArray[np.float64],
    yi: NDArray[np.float64],
    bounds_error: bool = True,
    fill_value: Optional[float] = np.nan,
) -> NDArray[np.float64]:
    """
    Bilinear interpolation on a 2D regular grid.

    This is a convenience wrapper for 2D regular grid interpolation
    with linear method.

    Args:
        x: 1D array of x coordinates (must be strictly increasing)
        y: 1D array of y coordinates (must be strictly increasing)
        values: 2D array of shape (len(x), len(y)) with values
        xi: x coordinates of points to interpolate
        yi: y coordinates of points to interpolate
        bounds_error: Raise error for out-of-bounds points
        fill_value: Fill value for out-of-bounds points

    Returns:
        Interpolated values at (xi, yi)
    """
    xi = np.asarray(xi)
    yi = np.asarray(yi)

    # Stack coordinates
    pts = np.column_stack([xi.ravel(), yi.ravel()])

    interp = RegularGridInterpolator(
        (x, y), values,
        method="linear",
        bounds_error=bounds_error,
        fill_value=fill_value,
    )

    result = interp(pts)
    return result.reshape(xi.shape)


def bicubic_interpolate(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    values: NDArray[np.float64],
    xi: NDArray[np.float64],
    yi: NDArray[np.float64],
    kx: int = 3,
    ky: int = 3,
) -> NDArray[np.float64]:
    """
    Bicubic spline interpolation on a 2D regular grid.

    Uses scipy's RectBivariateSpline for smooth 2D interpolation.
    This provides C2 continuity (continuous second derivatives).

    Args:
        x: 1D array of x coordinates (must be strictly increasing)
        y: 1D array of y coordinates (must be strictly increasing)
        values: 2D array of shape (len(x), len(y)) with values
        xi: x coordinates of points to interpolate
        yi: y coordinates of points to interpolate
        kx: Degree of spline in x direction (1-5, default 3 for cubic)
        ky: Degree of spline in y direction (1-5, default 3 for cubic)

    Returns:
        Interpolated values at (xi, yi)

    Example:
        >>> x = np.linspace(0, 1, 10)
        >>> y = np.linspace(0, 1, 10)
        >>> X, Y = np.meshgrid(x, y, indexing='ij')
        >>> values = np.sin(np.pi * X) * np.sin(np.pi * Y)
        >>>
        >>> xi = np.array([0.25, 0.5, 0.75])
        >>> yi = np.array([0.25, 0.5, 0.75])
        >>> result = bicubic_interpolate(x, y, values, xi, yi)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    xi = np.asarray(xi, dtype=np.float64)
    yi = np.asarray(yi, dtype=np.float64)

    # Create spline interpolator
    spline = RectBivariateSpline(x, y, values, kx=kx, ky=ky)

    # Evaluate at points
    # RectBivariateSpline.ev evaluates at pairs of points
    return spline.ev(xi.ravel(), yi.ravel()).reshape(xi.shape)


class BicubicInterpolator:
    """
    Bicubic spline interpolator for 2D data.

    Wraps scipy's RectBivariateSpline with a simpler interface
    and additional functionality.

    Example:
        >>> x = np.linspace(0, 1, 10)
        >>> y = np.linspace(0, 1, 10)
        >>> X, Y = np.meshgrid(x, y, indexing='ij')
        >>> values = X**2 + Y**2
        >>>
        >>> interp = BicubicInterpolator(x, y, values)
        >>> interp(0.5, 0.5)  # Returns ~0.5
    """

    def __init__(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        values: NDArray[np.float64],
        kx: int = 3,
        ky: int = 3,
    ):
        """
        Initialize bicubic interpolator.

        Args:
            x: 1D array of x coordinates
            y: 1D array of y coordinates
            values: 2D array of shape (len(x), len(y))
            kx: Spline degree in x (1-5)
            ky: Spline degree in y (1-5)
        """
        self._x = np.asarray(x, dtype=np.float64)
        self._y = np.asarray(y, dtype=np.float64)
        self._values = np.asarray(values, dtype=np.float64)

        if self._values.shape != (len(self._x), len(self._y)):
            raise ValueError(
                f"values shape {self._values.shape} doesn't match "
                f"({len(self._x)}, {len(self._y)})"
            )

        self._spline = RectBivariateSpline(
            self._x, self._y, self._values, kx=kx, ky=ky
        )

    def __call__(
        self,
        xi: Union[float, NDArray[np.float64]],
        yi: Union[float, NDArray[np.float64]],
        grid: bool = False,
    ) -> Union[float, NDArray[np.float64]]:
        """
        Evaluate interpolant.

        Args:
            xi: x coordinate(s)
            yi: y coordinate(s)
            grid: If True, evaluate on grid of xi x yi

        Returns:
            Interpolated values
        """
        if grid:
            return self._spline(xi, yi)
        else:
            xi = np.asarray(xi)
            yi = np.asarray(yi)
            return self._spline.ev(xi.ravel(), yi.ravel()).reshape(xi.shape)

    def partial_x(
        self,
        xi: Union[float, NDArray[np.float64]],
        yi: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Partial derivative with respect to x."""
        xi = np.asarray(xi)
        yi = np.asarray(yi)
        return self._spline.ev(xi.ravel(), yi.ravel(), dx=1).reshape(xi.shape)

    def partial_y(
        self,
        xi: Union[float, NDArray[np.float64]],
        yi: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Partial derivative with respect to y."""
        xi = np.asarray(xi)
        yi = np.asarray(yi)
        return self._spline.ev(xi.ravel(), yi.ravel(), dy=1).reshape(xi.shape)

    def partial_xy(
        self,
        xi: Union[float, NDArray[np.float64]],
        yi: Union[float, NDArray[np.float64]],
    ) -> Union[float, NDArray[np.float64]]:
        """Mixed partial derivative."""
        xi = np.asarray(xi)
        yi = np.asarray(yi)
        return self._spline.ev(xi.ravel(), yi.ravel(), dx=1, dy=1).reshape(xi.shape)

    @property
    def x(self) -> NDArray[np.float64]:
        """X grid points."""
        return self._x

    @property
    def y(self) -> NDArray[np.float64]:
        """Y grid points."""
        return self._y

    @property
    def values(self) -> NDArray[np.float64]:
        """Values on grid."""
        return self._values
