"""
Spectral Methods for Option Pricing
===================================

Fourier-based methods for fast European option pricing.

This module provides:

**Characteristic Functions**:
- BlackScholesCharFunc: GBM characteristic function
- HestonCharFunc: Heston stochastic volatility
- VarianceGammaCharFunc: Variance Gamma model

**COS Method**:
- COSPricer: Fourier-cosine series expansion pricing
- COSResult: Pricing result with diagnostics

The COS method achieves exponential convergence and O(N) complexity,
making it ideal for calibration where many options must be priced quickly.

Example:
    >>> from quantpricer.numerics.pde.spectral import COSPricer
    >>> pricer = COSPricer(n_terms=64)
    >>>
    >>> # Black-Scholes
    >>> price = pricer.price_call(
    ...     spot=100, strike=100, maturity=1.0,
    ...     rate=0.05, volatility=0.2,
    ... )
    >>>
    >>> # Heston
    >>> price = pricer.price_call_heston(
    ...     spot=100, strike=100, maturity=1.0,
    ...     v0=0.04, kappa=2.0, theta=0.04,
    ...     sigma=0.3, rho=-0.7, rate=0.05,
    ... )

References:
    Fang, F. and Oosterlee, C.W. (2008)
    "A Novel Pricing Method for European Options Based on
    Fourier-Cosine Series Expansions"
    SIAM Journal on Scientific Computing, 31(2), 826-848.
"""

# Characteristic functions
from quantpricer.numerics.pde.spectral.characteristic_functions import (
    CharacteristicFunction,
    BlackScholesCharFunc,
    HestonCharFunc,
    VarianceGammaCharFunc,
    create_characteristic_function,
)

# COS method
from quantpricer.numerics.pde.spectral.cos_method import (
    COSPricer,
    COSResult,
    get_default_cos_pricer,
)

# Chebyshev pseudo-spectral method
from quantpricer.numerics.pde.spectral.chebyshev import (
    ChebyshevSolver,
    ChebyshevResult,
    chebyshev_points,
    chebyshev_diff_matrix,
    get_default_chebyshev_solver,
)

__all__ = [
    # Characteristic functions
    "CharacteristicFunction",
    "BlackScholesCharFunc",
    "HestonCharFunc",
    "VarianceGammaCharFunc",
    "create_characteristic_function",
    # COS method
    "COSPricer",
    "COSResult",
    "get_default_cos_pricer",
    # Chebyshev method
    "ChebyshevSolver",
    "ChebyshevResult",
    "chebyshev_points",
    "chebyshev_diff_matrix",
    "get_default_chebyshev_solver",
]
