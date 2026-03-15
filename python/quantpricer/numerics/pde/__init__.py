"""
PDE Numerical Methods
=====================

Finite difference and related PDE solvers for derivatives pricing.

This module provides:

**Protocols**:
- PDESolver: Main solver interface
- PDEGrid: Spatial discretization
- TimeStepper: Time-stepping schemes
- TridiagonalSolver: Efficient tridiagonal system solver

**Results**:
- PDESolution: General PDE solution
- OptionPDEResult: Option pricing result with Greeks

**Grids**:
- UniformGrid1D: Equal spacing
- SinhGrid1D: Concentrated near strike
- TanhGrid1D: Alternative concentration

**Time-stepping**:
- ThetaScheme: Explicit, implicit, Crank-Nicolson
- RannacherScheme: Smoothing for non-smooth payoffs

**Solvers**:
- FiniteDifferenceSolver1D: 1D Black-Scholes solver
- ThomasAlgorithm: O(n) tridiagonal solver

**Boundary Conditions**:
- CallBoundaryConditions: Call option BCs
- PutBoundaryConditions: Put option BCs

Example:
    >>> from quantpricer.numerics.pde import FiniteDifferenceSolver1D
    >>> solver = FiniteDifferenceSolver1D(n_spatial=200, n_time=100)
    >>> result = solver.price_european(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05, dividend=0.0,
    ...     is_call=True,
    ... )
    >>> print(f"Price: {result.price:.4f}, Delta: {result.delta:.4f}")
"""

# Protocols
from quantpricer.numerics.pde.protocols import (
    PDESolver,
    PDEGrid,
    TimeStepper,
    TridiagonalSolver,
    BoundaryCondition,
    BoundaryType,
    GridType,
    PayoffFunc,
    call_payoff,
    put_payoff,
)

# Results
from quantpricer.numerics.pde.results import (
    PDESolution,
    OptionPDEResult,
    ConvergenceResult,
)

# Grids
from quantpricer.numerics.pde.grids import (
    UniformGrid1D,
    SinhGrid1D,
    TanhGrid1D,
    Grid1D,
    create_grid_for_option,
)

# Time-stepping
from quantpricer.numerics.pde.time_stepping import (
    ThetaScheme,
    RannacherScheme,
    TimeStepperType,
    create_time_stepper,
    EXPLICIT_EULER,
    IMPLICIT_EULER,
    CRANK_NICOLSON,
    RANNACHER,
)

# Tridiagonal solvers
from quantpricer.numerics.pde.tridiagonal import (
    ThomasAlgorithm,
    CyclicTridiagonalSolver,
    get_default_tridiagonal_solver,
)

# Boundary conditions
from quantpricer.numerics.pde.boundary_conditions import (
    DirichletBC,
    NeumannBC,
    LinearityBC,
    CallBoundaryConditions,
    PutBoundaryConditions,
    OptionBoundaryConditions,
    create_option_boundary_conditions,
)

# 1D Finite Difference Solver
from quantpricer.numerics.pde.fd_1d import (
    FiniteDifferenceSolver1D,
    get_default_fd_solver,
)

# ADI Methods (2D)
from quantpricer.numerics.pde.adi import (
    # Grids
    UniformGrid2D,
    HestonGrid,
    TwoAssetGrid,
    Grid2D,
    # Schemes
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
    # Operators
    HestonOperators,
    build_heston_operators,
    # Solvers
    HestonPDESolver,
    HestonPDEResult,
    get_default_heston_solver,
)

# Spectral Methods (COS, Chebyshev)
from quantpricer.numerics.pde.spectral import (
    # Characteristic functions
    CharacteristicFunction,
    BlackScholesCharFunc,
    HestonCharFunc,
    VarianceGammaCharFunc,
    create_characteristic_function,
    # COS method
    COSPricer,
    COSResult,
    get_default_cos_pricer,
    # Chebyshev method
    ChebyshevSolver,
    ChebyshevResult,
    chebyshev_points,
    chebyshev_diff_matrix,
    get_default_chebyshev_solver,
)

# Finite Element Methods
from quantpricer.numerics.pde.fem import (
    # Mesh
    Mesh1D,
    create_uniform_mesh,
    create_refined_mesh,
    create_option_mesh,
    # Basis functions
    BasisFunction,
    LinearBasis,
    QuadraticBasis,
    get_basis,
    # Assembly
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    assemble_convection_matrix,
    assemble_system_matrices,
    # Solver
    FEMSolver1D,
    FEMResult,
    get_default_fem_solver,
    # Convertible bonds
    ConvertibleBondSpec,
    ConvertibleBondResult,
    ConvertibleBondPricer,
    get_default_convertible_pricer,
)

# Meshless / RBF-FD Methods
from quantpricer.numerics.pde.meshless import (
    # RBF kernels
    RadialBasisFunction,
    GaussianRBF,
    MultiquadricRBF,
    InverseMultiquadricRBF,
    PolyharmonicRBF,
    get_rbf,
    estimate_shape_parameter,
    # Stencil and weights
    find_stencil,
    compute_rbf_fd_weights,
    compute_differentiation_matrix,
    RBFFDWeights,
    # Solver
    RBFFDSolver1D,
    RBFFDResult,
    get_default_rbffd_solver,
    # Basket options
    BasketOptionPricer,
    BasketOptionResult,
    get_default_basket_pricer,
)

# Multigrid Solvers
from quantpricer.numerics.pde.multigrid import (
    SmootherType,
    CycleType,
    MultigridResult,
    Smoother,
    TransferOperators,
    MultigridSolver,
    FullMultigrid,
    compute_residual,
    create_poisson_rhs,
)

# Higher-Order Finite Difference Schemes
from quantpricer.numerics.pde.fd_schemes import (
    StencilOrder,
    FiniteDifferenceCoeffs,
    FD_COEFFICIENTS,
    get_fd_coeffs,
    apply_fd_stencil,
    CompactFiniteDifference,
    NonUniformFD,
    ConvectionDiffusionOperator,
    laplacian_2d_fourth_order,
)

# Adaptive Mesh Refinement
from quantpricer.numerics.pde.amr import (
    RefinementCriterion,
    RefinementStrategy,
    RefinementCell,
    AMRGrid,
    ErrorEstimator,
    AdaptiveMeshRefinement,
    create_refined_grid,
)

# Sparse Direct Solvers
from quantpricer.numerics.pde.sparse_solvers import (
    SparseFactorization,
    TridiagonalSolver as TridiagonalDirectSolver,
    PentadiagonalSolver,
    BlockTridiagonalSolver,
    CyclicReduction,
    SparseCholeskyFactory,
    solve_tridiagonal_periodic,
)

# Physics-Informed Neural Networks (PINN) - requires JAX
from quantpricer.numerics.pde.pinn import JAX_AVAILABLE as PINN_AVAILABLE

if PINN_AVAILABLE:
    from quantpricer.numerics.pde.pinn import (
        # Network
        MLP,
        create_network,
        init_network_params,
        # Loss functions
        black_scholes_residual,
        boundary_loss,
        terminal_loss,
        total_pinn_loss,
        # Training
        PINNTrainer,
        train_pinn,
        # Solver
        PINNSolver,
        PINNResult,
        get_default_pinn_solver,
    )

__all__ = [
    # Protocols
    "PDESolver",
    "PDEGrid",
    "TimeStepper",
    "TridiagonalSolver",
    "BoundaryCondition",
    "BoundaryType",
    "GridType",
    "PayoffFunc",
    "call_payoff",
    "put_payoff",
    # Results
    "PDESolution",
    "OptionPDEResult",
    "ConvergenceResult",
    # Grids
    "UniformGrid1D",
    "SinhGrid1D",
    "TanhGrid1D",
    "Grid1D",
    "create_grid_for_option",
    # Time-stepping
    "ThetaScheme",
    "RannacherScheme",
    "TimeStepperType",
    "create_time_stepper",
    "EXPLICIT_EULER",
    "IMPLICIT_EULER",
    "CRANK_NICOLSON",
    "RANNACHER",
    # Tridiagonal
    "ThomasAlgorithm",
    "CyclicTridiagonalSolver",
    "get_default_tridiagonal_solver",
    # Boundary conditions
    "DirichletBC",
    "NeumannBC",
    "LinearityBC",
    "CallBoundaryConditions",
    "PutBoundaryConditions",
    "OptionBoundaryConditions",
    "create_option_boundary_conditions",
    # Solvers
    "FiniteDifferenceSolver1D",
    "get_default_fd_solver",
    # ADI - Grids
    "UniformGrid2D",
    "HestonGrid",
    "TwoAssetGrid",
    "Grid2D",
    # ADI - Schemes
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
    # ADI - Operators
    "HestonOperators",
    "build_heston_operators",
    # ADI - Solvers
    "HestonPDESolver",
    "HestonPDEResult",
    "get_default_heston_solver",
    # Spectral - Characteristic Functions
    "CharacteristicFunction",
    "BlackScholesCharFunc",
    "HestonCharFunc",
    "VarianceGammaCharFunc",
    "create_characteristic_function",
    # Spectral - COS Method
    "COSPricer",
    "COSResult",
    "get_default_cos_pricer",
    # Spectral - Chebyshev Method
    "ChebyshevSolver",
    "ChebyshevResult",
    "chebyshev_points",
    "chebyshev_diff_matrix",
    "get_default_chebyshev_solver",
    # FEM - Mesh
    "Mesh1D",
    "create_uniform_mesh",
    "create_refined_mesh",
    "create_option_mesh",
    # FEM - Basis Functions
    "BasisFunction",
    "LinearBasis",
    "QuadraticBasis",
    "get_basis",
    # FEM - Assembly
    "assemble_mass_matrix",
    "assemble_stiffness_matrix",
    "assemble_convection_matrix",
    "assemble_system_matrices",
    # FEM - Solver
    "FEMSolver1D",
    "FEMResult",
    "get_default_fem_solver",
    # FEM - Convertible Bonds
    "ConvertibleBondSpec",
    "ConvertibleBondResult",
    "ConvertibleBondPricer",
    "get_default_convertible_pricer",
    # Meshless - RBF Kernels
    "RadialBasisFunction",
    "GaussianRBF",
    "MultiquadricRBF",
    "InverseMultiquadricRBF",
    "PolyharmonicRBF",
    "get_rbf",
    "estimate_shape_parameter",
    # Meshless - Stencil
    "find_stencil",
    "compute_rbf_fd_weights",
    "compute_differentiation_matrix",
    "RBFFDWeights",
    # Meshless - Solver
    "RBFFDSolver1D",
    "RBFFDResult",
    "get_default_rbffd_solver",
    # Meshless - Basket Options
    "BasketOptionPricer",
    "BasketOptionResult",
    "get_default_basket_pricer",
    # PINN - availability flag
    "PINN_AVAILABLE",
    # Multigrid
    "SmootherType",
    "CycleType",
    "MultigridResult",
    "Smoother",
    "TransferOperators",
    "MultigridSolver",
    "FullMultigrid",
    "compute_residual",
    "create_poisson_rhs",
    # Higher-Order FD Schemes
    "StencilOrder",
    "FiniteDifferenceCoeffs",
    "FD_COEFFICIENTS",
    "get_fd_coeffs",
    "apply_fd_stencil",
    "CompactFiniteDifference",
    "NonUniformFD",
    "ConvectionDiffusionOperator",
    "laplacian_2d_fourth_order",
    # Adaptive Mesh Refinement
    "RefinementCriterion",
    "RefinementStrategy",
    "RefinementCell",
    "AMRGrid",
    "ErrorEstimator",
    "AdaptiveMeshRefinement",
    "create_refined_grid",
    # Sparse Direct Solvers
    "SparseFactorization",
    "TridiagonalDirectSolver",
    "PentadiagonalSolver",
    "BlockTridiagonalSolver",
    "CyclicReduction",
    "SparseCholeskyFactory",
    "solve_tridiagonal_periodic",
]

# Conditionally add PINN exports if JAX is available
if PINN_AVAILABLE:
    __all__.extend([
        # PINN - Network
        "MLP",
        "create_network",
        "init_network_params",
        # PINN - Loss Functions
        "black_scholes_residual",
        "boundary_loss",
        "terminal_loss",
        "total_pinn_loss",
        # PINN - Training
        "PINNTrainer",
        "train_pinn",
        # PINN - Solver
        "PINNSolver",
        "PINNResult",
        "get_default_pinn_solver",
    ])
