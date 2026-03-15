"""
General-purpose interpolation methods.

This module provides numerical interpolation utilities that are independent
of the financial curve context. For yield curve and volatility surface
interpolation, see quantpricer.curves.interpolation.

Provides:
- PCHIP: Piecewise Cubic Hermite Interpolating Polynomial (shape-preserving)
- Akima: Akima spline (locally smooth, avoids overshoots)
- CubicHermite: Cubic Hermite with specified derivatives
- RegularGridInterpolator: Multi-dimensional interpolation on regular grids

Use Cases:
- Interpolating tabulated functions
- Smooth approximation of discrete data
- Multi-dimensional parameter interpolation

Example:
    >>> from quantpricer.numerics.interpolation import pchip_interpolate, akima_interpolate
    >>> import numpy as np
    >>>
    >>> x = np.array([0, 1, 2, 3, 4])
    >>> y = np.array([0, 1, 4, 9, 16])  # y = x^2
    >>>
    >>> # PCHIP preserves monotonicity
    >>> y_new = pchip_interpolate(x, y, [0.5, 1.5, 2.5])
"""

from quantpricer.numerics.interpolation.univariate import (
    pchip_interpolate,
    pchip_interpolator,
    akima_interpolate,
    akima_interpolator,
    cubic_hermite_interpolate,
    cubic_hermite_interpolator,
    PCHIPInterpolator,
    AkimaInterpolator,
    CubicHermiteInterpolator,
)

from quantpricer.numerics.interpolation.multivariate import (
    RegularGridInterpolator,
    regular_grid_interpolate,
    bilinear_interpolate,
    bicubic_interpolate,
)

__all__ = [
    # Univariate functions
    "pchip_interpolate",
    "pchip_interpolator",
    "akima_interpolate",
    "akima_interpolator",
    "cubic_hermite_interpolate",
    "cubic_hermite_interpolator",
    # Univariate classes
    "PCHIPInterpolator",
    "AkimaInterpolator",
    "CubicHermiteInterpolator",
    # Multivariate
    "RegularGridInterpolator",
    "regular_grid_interpolate",
    "bilinear_interpolate",
    "bicubic_interpolate",
]
