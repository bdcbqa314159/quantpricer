"""
Finite Element Methods for Option Pricing
=========================================

Galerkin finite element methods for solving the Black-Scholes PDE.

This module provides:

**Meshes**:
- Mesh1D: 1D finite element mesh with refinement support
- create_option_mesh: Factory for option pricing meshes

**Basis Functions**:
- LinearBasis (P1): Piecewise linear hat functions
- QuadraticBasis (P2): Piecewise quadratic functions

**Assembly**:
- assemble_mass_matrix: Mass matrix M_ij = integral(phi_i * phi_j)
- assemble_stiffness_matrix: Stiffness matrix K_ij = integral(phi_i' * phi_j')
- assemble_convection_matrix: Convection matrix C_ij = integral(phi_i * phi_j')

**Solvers**:
- FEMSolver1D: 1D Black-Scholes FEM solver
- FEMResult: Result container with price, Greeks, and diagnostics

The FEM approach has advantages over FDM for:
- Adaptive mesh refinement near strike/barriers
- Complex boundary conditions
- Higher-order accuracy with P2 elements

Example:
    >>> from quantpricer.numerics.pde.fem import FEMSolver1D
    >>> solver = FEMSolver1D(n_elements=100, basis_order=1)
    >>> result = solver.price_european(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05, dividend=0.0,
    ...     is_call=True,
    ... )
    >>> print(f"Price: {result.price:.4f}, Delta: {result.delta:.4f}")

References:
    Achdou, Y. and Pironneau, O. (2005)
    "Computational Methods for Option Pricing"
    SIAM Frontiers in Applied Mathematics.
"""

# Mesh
from quantpricer.numerics.pde.fem.mesh import (
    Mesh1D,
    create_uniform_mesh,
    create_refined_mesh,
    create_option_mesh,
)

# Basis functions
from quantpricer.numerics.pde.fem.basis_functions import (
    BasisFunction,
    LinearBasis,
    QuadraticBasis,
    get_basis,
)

# Assembly
from quantpricer.numerics.pde.fem.assembly import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    assemble_convection_matrix,
    assemble_system_matrices,
)

# Solver
from quantpricer.numerics.pde.fem.fem_solver import (
    FEMSolver1D,
    FEMResult,
    get_default_fem_solver,
)

# Convertible bonds
from quantpricer.numerics.pde.fem.convertible_bond import (
    ConvertibleBondSpec,
    ConvertibleBondResult,
    ConvertibleBondPricer,
    get_default_convertible_pricer,
)

__all__ = [
    # Mesh
    "Mesh1D",
    "create_uniform_mesh",
    "create_refined_mesh",
    "create_option_mesh",
    # Basis functions
    "BasisFunction",
    "LinearBasis",
    "QuadraticBasis",
    "get_basis",
    # Assembly
    "assemble_mass_matrix",
    "assemble_stiffness_matrix",
    "assemble_convection_matrix",
    "assemble_system_matrices",
    # Solver
    "FEMSolver1D",
    "FEMResult",
    "get_default_fem_solver",
    # Convertible bonds
    "ConvertibleBondSpec",
    "ConvertibleBondResult",
    "ConvertibleBondPricer",
    "get_default_convertible_pricer",
]
