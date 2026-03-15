"""
Linear Algebra Protocol Framework.

Provides protocol-based abstraction for linear algebra operations,
enabling swappable backends (scipy, numpy, JAX/GPU) and robust handling
of numerical edge cases like near-singular matrices.

Protocol-Based Design:
    >>> from quantpricer.numerics.linalg import get_linalg_backend
    >>>
    >>> # Default scipy backend
    >>> linalg = get_linalg_backend("scipy")
    >>> L = linalg.cholesky(correlation_matrix)
    >>>
    >>> # Robust backend with fallbacks for production
    >>> linalg = get_linalg_backend("robust", regularization=1e-8)
    >>> L = linalg.cholesky(near_singular_matrix)  # Won't fail
    >>>
    >>> # Global default management
    >>> set_default_linalg_backend("robust")

Available Backends:
    - scipy (default): Full scipy.linalg functionality
    - numpy: Lighter weight, numpy.linalg only
    - robust: Automatic fallbacks and regularization for production

Convenience Functions:
    >>> from quantpricer.numerics.linalg import cholesky, solve, eigh
    >>> L = cholesky(correlation_matrix)
    >>> x = solve(A, b)
    >>> eigenvalues, eigenvectors = eigh(covariance_matrix)
"""

from quantpricer.numerics.linalg.backends import (
    # Protocol
    LinearAlgebraSolver,
    # Base class
    BaseLinearAlgebra,
    # Result classes
    DecompositionResult,
    SolveResult,
    LinAlgConfig,
    # Implementations
    ScipyLinearAlgebra,
    NumpyLinearAlgebra,
    RobustLinearAlgebra,
    # Factory and configuration
    get_linalg_backend,
    get_default_linalg_backend,
    set_default_linalg_backend,
    linalg_backend,
    # Discovery
    get_available_linalg_backends,
    get_linalg_backend_info,
    # Registration decorator
    register_linalg_backend,
    # Convenience functions
    cholesky,
    solve,
    eigh,
    eigvalsh,
    matrix_exp,
)

# Cholesky utilities
from quantpricer.numerics.linalg.cholesky_utils import (
    cholesky_rank1_update,
    cholesky_rank1_downdate,
    cholesky_insert_row,
    cholesky_delete_row,
    is_positive_definite,
    make_positive_definite,
)

# Correlation matrix utilities
from quantpricer.numerics.linalg.correlation import (
    nearest_correlation_matrix,
    nearest_correlation_spectral,
    is_valid_correlation_matrix,
    correlation_matrix_rank,
    reduce_correlation_rank,
    random_correlation_matrix,
    NearestCorrelationResult,
)

__all__ = [
    # Protocol
    "LinearAlgebraSolver",
    # Base class
    "BaseLinearAlgebra",
    # Result classes
    "DecompositionResult",
    "SolveResult",
    "LinAlgConfig",
    # Implementations
    "ScipyLinearAlgebra",
    "NumpyLinearAlgebra",
    "RobustLinearAlgebra",
    # Factory and configuration
    "get_linalg_backend",
    "get_default_linalg_backend",
    "set_default_linalg_backend",
    "linalg_backend",
    # Discovery
    "get_available_linalg_backends",
    "get_linalg_backend_info",
    # Registration decorator
    "register_linalg_backend",
    # Convenience functions
    "cholesky",
    "solve",
    "eigh",
    "eigvalsh",
    "matrix_exp",
    # Cholesky utilities
    "cholesky_rank1_update",
    "cholesky_rank1_downdate",
    "cholesky_insert_row",
    "cholesky_delete_row",
    "is_positive_definite",
    "make_positive_definite",
    # Correlation matrix utilities
    "nearest_correlation_matrix",
    "nearest_correlation_spectral",
    "is_valid_correlation_matrix",
    "correlation_matrix_rank",
    "reduce_correlation_rank",
    "random_correlation_matrix",
    "NearestCorrelationResult",
]
