"""
Meshless Methods for Option Pricing
===================================

Radial Basis Function (RBF) based methods for solving PDEs without a mesh.

This module provides:

**Radial Basis Functions**:
- GaussianRBF: φ(r) = exp(-ε²r²)
- MultiquadricRBF: φ(r) = √(1 + ε²r²)
- InverseMultiquadricRBF: φ(r) = 1/√(1 + ε²r²)
- PolyharmonicRBF: φ(r) = r^k or r^k log(r)

**RBF-FD Method**:
- RBFFDWeights: Compute finite difference weights using local RBF interpolation
- RBFFDSolver1D: 1D RBF-FD solver for Black-Scholes PDE
- RBFFDSolverND: Multi-dimensional RBF-FD solver

Key advantages over FDM/FEM:
- Meshless: Works with scattered nodes, no grid generation
- Dimensional flexibility: Extends naturally to high dimensions
- Adaptive: Nodes can be concentrated where needed
- Handles irregular domains without mesh complications

The RBF-FD approach:
1. For each node, select k nearest neighbors (stencil)
2. Fit local RBF interpolant through stencil points
3. Derive differentiation weights from the interpolant
4. Results in sparse differentiation matrices

Example:
    >>> from quantpricer.numerics.pde.meshless import RBFFDSolver1D
    >>> solver = RBFFDSolver1D(n_nodes=100, stencil_size=5)
    >>> result = solver.price_european(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05, is_call=True,
    ... )
    >>> print(f"Price: {result.price:.4f}")

References:
    Fornberg, B. and Flyer, N. (2015)
    "A Primer on Radial Basis Functions with Applications to the Geosciences"
    SIAM.

    Milovanovic, S. and von Sydow, L. (2018)
    "Radial Basis Function generated Finite Differences for Option Pricing"
    Journal of Computational and Applied Mathematics.
"""

# Radial Basis Functions
from quantpricer.numerics.pde.meshless.rbf import (
    RadialBasisFunction,
    GaussianRBF,
    MultiquadricRBF,
    InverseMultiquadricRBF,
    PolyharmonicRBF,
    get_rbf,
    estimate_shape_parameter,
)

# Stencil and weights
from quantpricer.numerics.pde.meshless.stencil import (
    find_stencil,
    compute_rbf_fd_weights,
    compute_differentiation_matrix,
    RBFFDWeights,
)

# Solvers
from quantpricer.numerics.pde.meshless.rbf_fd_solver import (
    RBFFDSolver1D,
    RBFFDResult,
    get_default_rbffd_solver,
)

# Basket options (high-dimensional)
from quantpricer.numerics.pde.meshless.basket_option import (
    BasketOptionPricer,
    BasketOptionResult,
    get_default_basket_pricer,
)

__all__ = [
    # RBF kernels
    "RadialBasisFunction",
    "GaussianRBF",
    "MultiquadricRBF",
    "InverseMultiquadricRBF",
    "PolyharmonicRBF",
    "get_rbf",
    "estimate_shape_parameter",
    # Stencil and weights
    "find_stencil",
    "compute_rbf_fd_weights",
    "compute_differentiation_matrix",
    "RBFFDWeights",
    # Solvers
    "RBFFDSolver1D",
    "RBFFDResult",
    "get_default_rbffd_solver",
    # Basket options
    "BasketOptionPricer",
    "BasketOptionResult",
    "get_default_basket_pricer",
]
