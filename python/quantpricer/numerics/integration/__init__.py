"""
Numerical Integration Interface.

Provides a unified protocol-based interface for numerical integration,
allowing flexible swapping of different methods (quadrature, Monte Carlo,
adaptive, etc.).

Design Philosophy:
- Protocol-based for duck typing and flexibility
- Implementations are stateless where possible
- Configuration passed at construction time
- Consistent return types across implementations

Supported Methods:
- Gauss-Legendre: Optimal for smooth functions on finite intervals
- Gauss-Laguerre: Semi-infinite intervals with exponential decay
- Gauss-Hermite: Gaussian-weighted integrals
- Simpson's Rule: Simple composite rule
- Trapezoidal: Robust for periodic functions
- Monte Carlo: High-dimensional integrals
- Adaptive: Automatic refinement to achieve tolerance

Usage:
    >>> # Swap implementations easily
    >>> integrator = GaussLegendreIntegrator(n_points=64)
    >>> result = integrator.integrate(lambda x: x**2, 0, 1)
    >>>
    >>> # Or use adaptive for unknown integrands
    >>> integrator = AdaptiveIntegrator(tol=1e-10)
    >>> result = integrator.integrate(func, a, b)
    >>>
    >>> # Get integrator by name
    >>> integrator = get_integrator('gauss_legendre', n_points=32)

References:
    - Numerical Recipes, Press et al.
    - QUADPACK (basis for scipy.integrate.quad)
    - Davis & Rabinowitz, "Methods of Numerical Integration"
"""

# Types and protocols
from quantpricer.numerics.integration.types import (
    IntegrationResult,
    IntegrationMethod,
    IntegratorConfig,
    Integrator,
    SemiInfiniteIntegrator,
    MultiDimensionalIntegrator,
    BaseIntegrator,
)

# Registered integrator implementations
from quantpricer.numerics.integration.implementations import (
    GaussLegendreIntegrator,
    GaussLaguerreIntegrator,
    GaussHermiteIntegrator,
    SimpsonIntegrator,
    TrapezoidalIntegrator,
    MonteCarloIntegrator,
    AdaptiveIntegrator,
    RombergIntegrator,
    GaussKronrodIntegrator,
    CompositeIntegrator,
)

# Public API
from quantpricer.numerics.integration.api import (
    integrate,
    integrate_semi_infinite,
    get_integrator,
    numerical_integral,
)

# Advanced quadrature methods
from quantpricer.numerics.integration.quadrature_advanced import (
    clenshaw_curtis,
    adaptive_clenshaw_curtis,
    tanh_sinh,
    gauss_kronrod,
    integrate_oscillatory,
    QuadratureResult,
)

# Sparse grid (high-dimensional) integration
from quantpricer.numerics.integration.sparse_grid import (
    sparse_grid_integrate,
    sparse_grid_points,
    sparse_grid_point_count,
    SparseGridResult,
)

__all__ = [
    # Types and protocols
    "IntegrationResult",
    "IntegrationMethod",
    "IntegratorConfig",
    "Integrator",
    "SemiInfiniteIntegrator",
    "MultiDimensionalIntegrator",
    "BaseIntegrator",
    # Protocol-compliant integrator implementations
    "GaussLegendreIntegrator",
    "GaussLaguerreIntegrator",
    "GaussHermiteIntegrator",
    "SimpsonIntegrator",
    "TrapezoidalIntegrator",
    "MonteCarloIntegrator",
    "AdaptiveIntegrator",
    "RombergIntegrator",
    "GaussKronrodIntegrator",
    "CompositeIntegrator",
    # Public API
    "integrate",
    "integrate_semi_infinite",
    "get_integrator",
    "numerical_integral",
    # Advanced quadrature
    "clenshaw_curtis",
    "adaptive_clenshaw_curtis",
    "tanh_sinh",
    "gauss_kronrod",
    "integrate_oscillatory",
    "QuadratureResult",
    # Sparse grid
    "sparse_grid_integrate",
    "sparse_grid_points",
    "sparse_grid_point_count",
    "SparseGridResult",
]
