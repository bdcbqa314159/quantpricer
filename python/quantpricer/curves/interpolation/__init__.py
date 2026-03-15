"""
Interpolation methods for yield curves.

Provides various interpolation schemes used in curve construction:
- Linear: Simple linear interpolation
- Log-linear: Linear on log of discount factors
- Cubic spline: Smooth cubic spline interpolation
- Flat forward: Piecewise constant forward rates
- Monotone cubic: Monotone-preserving interpolation (Hyman filter)
- B-spline: B-spline interpolation for smooth fitting
- Tension spline: Tension-controlled spline interpolation

All interpolators support a unified extrapolation strategy via the
ExtrapolationMethod enum:
- NONE: Raise error outside bounds
- FLAT: Return boundary value (default for most cases)
- FLAT_FORWARD: Extend with last forward rate
- LINEAR: Linear extension using last segment slope

References:
    - Hagan & West (2006), "Interpolation Methods for Curve Construction"
    - Ametrano & Bianchetti (2013), "Everything You Always Wanted to Know About
      Multiple Interest Rate Curve Bootstrapping"
"""

from typing import Sequence

# Base classes and protocols
from quantpricer.curves.interpolation.base import (
    InterpolatorProtocol,
    DifferentiableInterpolatorProtocol,
    Interpolator,
    DEFAULT_SHORT_END_EXTRAPOLATION,
    DEFAULT_LONG_END_EXTRAPOLATION,
)

# Linear interpolators
from quantpricer.curves.interpolation.linear import (
    LinearInterpolator,
    LogLinearInterpolator,
    LinearZeroInterpolator,
)

# Spline interpolators
from quantpricer.curves.interpolation.spline import (
    CubicSplineInterpolator,
    MonotoneCubicInterpolator,
    BSplineInterpolator,
    TensionSplineInterpolator,
)

# Forward-based interpolators
from quantpricer.curves.interpolation.forward import FlatForwardInterpolator

# 2D surface interpolators
from quantpricer.curves.interpolation.surface import (
    Interpolator2DProtocol,
    Interpolator2D,
    BilinearInterpolator,
    BicubicInterpolator,
    create_interpolator_2d,
    DEFAULT_X_EXTRAPOLATION,
    DEFAULT_Y_EXTRAPOLATION,
)

# Semantic curve wrappers
from quantpricer.curves.interpolation.semantic import (
    DiscountCurveInterpolator,
    ZeroCurveInterpolator,
    ForwardCurveInterpolator,
    HazardRateInterpolator,
)


def create_interpolator(
    method: str,
    x: Sequence[float],
    y: Sequence[float],
) -> Interpolator:
    """
    Create an interpolator by name.

    Args:
        method: Interpolation method name
        x: Node points
        y: Values at nodes

    Returns:
        Interpolator instance
    """
    methods = {
        "linear": LinearInterpolator,
        "log_linear": LogLinearInterpolator,
        "loglinear": LogLinearInterpolator,
        "linear_zero": LinearZeroInterpolator,
        "linearzero": LinearZeroInterpolator,
        "cubic": CubicSplineInterpolator,
        "cubic_spline": CubicSplineInterpolator,
        "flat_forward": FlatForwardInterpolator,
        "flatforward": FlatForwardInterpolator,
        "monotone": MonotoneCubicInterpolator,
        "monotone_cubic": MonotoneCubicInterpolator,
        "bspline": BSplineInterpolator,
        "b_spline": BSplineInterpolator,
        "tension": TensionSplineInterpolator,
        "tension_spline": TensionSplineInterpolator,
    }

    method_lower = method.lower().replace("-", "_")
    if method_lower not in methods:
        raise ValueError(f"Unknown interpolation method: {method}. "
                        f"Available: {list(methods.keys())}")

    return methods[method_lower](x, y)


__all__ = [
    # 1D Protocols
    "InterpolatorProtocol",
    "DifferentiableInterpolatorProtocol",
    # 1D Base class
    "Interpolator",
    # 1D Constants
    "DEFAULT_SHORT_END_EXTRAPOLATION",
    "DEFAULT_LONG_END_EXTRAPOLATION",
    # Linear interpolators
    "LinearInterpolator",
    "LogLinearInterpolator",
    "LinearZeroInterpolator",
    # Spline interpolators
    "CubicSplineInterpolator",
    "MonotoneCubicInterpolator",
    "BSplineInterpolator",
    "TensionSplineInterpolator",
    # Forward interpolators
    "FlatForwardInterpolator",
    # 1D Factory
    "create_interpolator",
    # 2D Protocol and base
    "Interpolator2DProtocol",
    "Interpolator2D",
    # 2D Constants
    "DEFAULT_X_EXTRAPOLATION",
    "DEFAULT_Y_EXTRAPOLATION",
    # 2D Interpolators
    "BilinearInterpolator",
    "BicubicInterpolator",
    # 2D Factory
    "create_interpolator_2d",
    # Semantic wrappers
    "DiscountCurveInterpolator",
    "ZeroCurveInterpolator",
    "ForwardCurveInterpolator",
    "HazardRateInterpolator",
]
