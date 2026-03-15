"""
Volatility-related numerical algorithms.

Pure numerical implementations for volatility calculations:
- SABR model (Hagan's approximation)
- SVI model (Stochastic Volatility Inspired)
- Variance interpolation utilities
- Volatility conversion utilities

These are low-level numerical routines used by both curves and models modules.
"""

from quantpricer.numerics.volatility.sabr import (
    # Parameter dataclass
    SABRParams,
    ShiftedSABRParams,
    # Core SABR functions
    sabr_implied_vol,
    sabr_atm_vol,
    sabr_smile,
    sabr_normal_vol,
    # Shifted SABR functions
    shifted_sabr_implied_vol,
    shifted_sabr_atm_vol,
    shifted_sabr_smile,
    compute_minimum_shift,
    # Conversion utilities
    shifted_to_normal_vol,
    normal_to_shifted_vol,
    # Calibration
    calibrate_sabr,
)

from quantpricer.numerics.volatility.svi import (
    # SVI Parameters
    SVIParams,
    # SVI Functions
    svi_total_variance,
    svi_implied_vol,
    svi_atm_vol,
    calibrate_svi,
    # Variance Interpolation
    interpolate_variance,
    forward_variance,
    forward_volatility,
)

__all__ = [
    # SABR Parameters
    "SABRParams",
    "ShiftedSABRParams",
    # Core SABR
    "sabr_implied_vol",
    "sabr_atm_vol",
    "sabr_smile",
    "sabr_normal_vol",
    # Shifted SABR
    "shifted_sabr_implied_vol",
    "shifted_sabr_atm_vol",
    "shifted_sabr_smile",
    "compute_minimum_shift",
    # Conversion
    "shifted_to_normal_vol",
    "normal_to_shifted_vol",
    # SABR Calibration
    "calibrate_sabr",
    # SVI Parameters
    "SVIParams",
    # SVI Functions
    "svi_total_variance",
    "svi_implied_vol",
    "svi_atm_vol",
    "calibrate_svi",
    # Variance Interpolation
    "interpolate_variance",
    "forward_variance",
    "forward_volatility",
]
