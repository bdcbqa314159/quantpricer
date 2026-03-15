"""
ADI (Alternating Direction Implicit) Methods
=============================================

Multi-dimensional PDE solvers using ADI splitting.

This module provides:

**Grids**:
- UniformGrid2D: General 2D uniform grid
- HestonGrid: Specialized grid for Heston (x, v)
- TwoAssetGrid: Grid for two-asset options

**ADI Schemes**:
- DouglasScheme: Classic Douglas-Rachford ADI
- CraigSneydScheme: Handles mixed derivatives
- ModifiedCraigSneydScheme: Better stability for 3D
- HundsdorferVerwer: Higher-order accurate

**Operators**:
- HestonOperators: FD operators for Heston PDE

**Solvers**:
- HestonPDESolver: ADI solver for Heston model

Example:
    >>> from quantpricer.numerics.pde.adi import HestonPDESolver
    >>> solver = HestonPDESolver(nx=100, nv=50, n_time=100)
    >>> result = solver.price_european(
    ...     spot=100, strike=100, maturity=1.0,
    ...     v0=0.04, kappa=2.0, theta=0.04,
    ...     sigma=0.3, rho=-0.7,
    ...     rate=0.05, is_call=True,
    ... )
    >>> print(f"Heston Price: {result.price:.4f}")
"""

# 2D Grids
from quantpricer.numerics.pde.adi.grids_2d import (
    UniformGrid2D,
    HestonGrid,
    TwoAssetGrid,
    Grid2D,
)

# ADI Schemes
from quantpricer.numerics.pde.adi.schemes import (
    ADIScheme,
    ADISchemeType,
    DouglasScheme,
    CraigSneydScheme,
    ModifiedCraigSneydScheme,
    HundsdorferVerwer,
    create_adi_scheme,
    DOUGLAS,
    CRAIG_SNEYD,
    MCS,
    HV,
)

# Operators
from quantpricer.numerics.pde.adi.operators import (
    HestonOperators,
    build_heston_operators,
)

# Solvers
from quantpricer.numerics.pde.adi.heston import (
    HestonPDESolver,
    HestonPDEResult,
    get_default_heston_solver,
)

__all__ = [
    # Grids
    "UniformGrid2D",
    "HestonGrid",
    "TwoAssetGrid",
    "Grid2D",
    # Schemes
    "ADIScheme",
    "ADISchemeType",
    "DouglasScheme",
    "CraigSneydScheme",
    "ModifiedCraigSneydScheme",
    "HundsdorferVerwer",
    "create_adi_scheme",
    "DOUGLAS",
    "CRAIG_SNEYD",
    "MCS",
    "HV",
    # Operators
    "HestonOperators",
    "build_heston_operators",
    # Solvers
    "HestonPDESolver",
    "HestonPDEResult",
    "get_default_heston_solver",
]
