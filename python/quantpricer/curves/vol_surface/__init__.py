"""
Volatility surface interpolation module.

Provides protocol-based volatility surface interpolation with multiple
implementations optimized for different use cases:

- SVI: Stochastic Volatility Inspired - arbitrage-free equity smiles
- SABR: Stochastic Alpha Beta Rho - IR/FX smile dynamics
- Variance: Variance interpolation - no calendar arbitrage

All interpolators implement VolSurfaceInterpolatorProtocol for easy swapping.

Example:
    >>> from quantpricer.curves.vol_surface import (
    ...     SVIInterpolator,
    ...     SABRSmileInterpolator,
    ...     VarianceInterpolator,
    ...     create_vol_interpolator,
    ... )
    >>>
    >>> # SVI for equity
    >>> svi_interp = SVIInterpolator(svi_slices)
    >>> vol = svi_interp(strike=100, expiry=1.0)
    >>>
    >>> # SABR for rates
    >>> sabr_interp = SABRSmileInterpolator(sabr_slices)
    >>> vol = sabr_interp(strike=0.03, expiry=5.0)
    >>>
    >>> # Variance for any asset
    >>> var_interp = VarianceInterpolator(expiries, strikes, vols)
    >>> vol = var_interp(strike=100, expiry=0.5)

References:
    - Gatheral (2004) "A Parsimonious Arbitrage-Free Implied Volatility" (SVI)
    - Hagan et al. (2002) "Managing Smile Risk" (SABR)
    - Andreasen & Huge (2011) "Volatility Interpolation"
"""

from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

# Protocol and base class
from quantpricer.curves.vol_surface.protocol import (
    VolSurfaceInterpolatorProtocol,
    LocalVolSurfaceProtocol,
    VolSurfaceInterpolator,
)

# SVI interpolator
from quantpricer.curves.vol_surface.svi import (
    SVISliceParams,
    SVIInterpolator,
    calibrate_svi_slice,
)

# SABR smile interpolator
from quantpricer.curves.vol_surface.sabr_smile import (
    SABRSliceParams,
    SABRSmileInterpolator,
)

# Variance interpolator
from quantpricer.curves.vol_surface.variance import (
    VarianceInterpolator,
    LocalVolFromVariance,
    create_variance_surface,
)


def create_vol_interpolator(
    method: str,
    expiries: Optional[np.ndarray] = None,
    strikes: Optional[np.ndarray] = None,
    vols: Optional[np.ndarray] = None,
    slices: Optional[List[Any]] = None,
    forward_curve: Optional[Callable[[float], float]] = None,
    **kwargs,
) -> VolSurfaceInterpolator:
    """
    Create a volatility surface interpolator by name.

    Args:
        method: Interpolation method ("svi", "sabr", "variance")
        expiries: Array of expiry times (for variance method)
        strikes: Array of strikes (for variance method)
        vols: 2D array of vols (for variance method)
        slices: List of slice params (for svi/sabr methods)
        forward_curve: Optional forward curve
        **kwargs: Additional method-specific arguments

    Returns:
        VolSurfaceInterpolator instance

    Example:
        >>> # Variance method
        >>> interp = create_vol_interpolator(
        ...     "variance", expiries, strikes, vols
        ... )
        >>>
        >>> # SVI method
        >>> interp = create_vol_interpolator("svi", slices=svi_slices)
    """
    method_lower = method.lower().replace("-", "_")

    if method_lower == "svi":
        if slices is None:
            raise ValueError("SVI method requires 'slices' parameter")
        return SVIInterpolator(slices, forward_curve=forward_curve, **kwargs)

    elif method_lower == "sabr":
        if slices is None:
            raise ValueError("SABR method requires 'slices' parameter")
        return SABRSmileInterpolator(slices, **kwargs)

    elif method_lower in ("variance", "var"):
        if expiries is None or strikes is None or vols is None:
            raise ValueError("Variance method requires expiries, strikes, and vols")
        return VarianceInterpolator(
            expiries, strikes, vols,
            forward_curve=forward_curve,
            **kwargs,
        )

    elif method_lower in ("local_vol", "localvol", "dupire"):
        if expiries is None or strikes is None or vols is None:
            raise ValueError("Local vol method requires expiries, strikes, and vols")
        return LocalVolFromVariance(
            expiries, strikes, vols,
            forward_curve=forward_curve,
            **kwargs,
        )

    else:
        raise ValueError(
            f"Unknown vol interpolation method: {method}. "
            f"Available: svi, sabr, variance, local_vol"
        )


__all__ = [
    # Protocol and base
    "VolSurfaceInterpolatorProtocol",
    "LocalVolSurfaceProtocol",
    "VolSurfaceInterpolator",
    # SVI
    "SVISliceParams",
    "SVIInterpolator",
    "calibrate_svi_slice",
    # SABR
    "SABRSliceParams",
    "SABRSmileInterpolator",
    # Variance
    "VarianceInterpolator",
    "LocalVolFromVariance",
    "create_variance_surface",
    # Factory
    "create_vol_interpolator",
]
