"""
Linear algebra protocol and backend implementations.

Provides protocol-based abstraction for linear algebra operations,
enabling swappable backends (scipy, numpy, JAX/GPU) and robust handling.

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
    >>> # Inject into functions
    >>> def generate_correlated_paths(corr, n_paths, linalg=None):
    ...     linalg = linalg or get_default_linalg_backend()
    ...     L = linalg.cholesky(corr)
    ...     return rng.standard_normal((n_paths, corr.shape[0])) @ L.T
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Type, Union, runtime_checkable

import numpy as np

# Lazy imports for scipy to allow numpy-only mode
_scipy_linalg = None
_scipy_available = None


def _get_scipy_linalg():
    """Lazy import scipy.linalg."""
    global _scipy_linalg, _scipy_available
    if _scipy_available is None:
        try:
            import scipy.linalg as sla
            _scipy_linalg = sla
            _scipy_available = True
        except ImportError:
            _scipy_available = False
    if not _scipy_available:
        raise ImportError("scipy is required for this operation")
    return _scipy_linalg


# =============================================================================
# Result Classes
# =============================================================================


@dataclass
class DecompositionResult:
    """
    Result of matrix decomposition with metadata.

    Attributes:
        factors: Tuple of decomposition factors (e.g., (L,) for Cholesky, (U, s, Vh) for SVD)
        condition_number: Condition number of the input matrix
        rank: Numerical rank of the matrix
        info: Additional backend-specific information
    """
    factors: Tuple[np.ndarray, ...]
    condition_number: float = 0.0
    rank: int = 0
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SolveResult:
    """
    Result of linear system solve with diagnostics.

    Attributes:
        solution: Solution vector/matrix x
        residual_norm: Norm of Ax - b
        condition_number: Condition number of coefficient matrix
        converged: Whether solution is numerically stable
        info: Additional backend-specific information
    """
    solution: np.ndarray
    residual_norm: float = 0.0
    condition_number: float = 0.0
    converged: bool = True
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LinAlgConfig:
    """
    Configuration for linear algebra backends.

    Attributes:
        regularization: Small value added to diagonal for ill-conditioned matrices
        warn_condition: Condition number threshold for warnings
        rcond: Cutoff ratio for small singular values in lstsq
    """
    regularization: float = 1e-10
    warn_condition: float = 1e12
    rcond: Optional[float] = None


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class LinearAlgebraSolver(Protocol):
    """
    Protocol for linear algebra operations.

    All backends must implement these methods to enable swappable
    linear algebra in quantpricer's numerical routines.

    Example:
        >>> def calibrate(data, linalg: LinearAlgebraSolver):
        ...     # Works with any backend
        ...     L = linalg.cholesky(cov_matrix)
        ...     x = linalg.solve(A, b)
        ...     return result
    """

    @property
    def name(self) -> str:
        """Backend name (e.g., 'scipy', 'numpy', 'robust')."""
        ...

    # === Decompositions ===

    def cholesky(
        self,
        A: np.ndarray,
        lower: bool = True,
    ) -> np.ndarray:
        """
        Cholesky decomposition: A = LL^T (lower=True) or A = U^TU (lower=False).

        Args:
            A: Symmetric positive-definite matrix (n x n)
            lower: If True, return lower triangular L; else upper triangular U

        Returns:
            L or U such that A = LL^T or A = U^TU

        Raises:
            LinAlgError: If A is not positive definite
        """
        ...

    def eigh(
        self,
        A: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Eigendecomposition of symmetric/Hermitian matrix.

        Args:
            A: Symmetric matrix (n x n)

        Returns:
            (eigenvalues, eigenvectors) where A = V @ diag(w) @ V.T
            Eigenvalues sorted in ascending order.
        """
        ...

    def eigvalsh(
        self,
        A: np.ndarray,
    ) -> np.ndarray:
        """
        Compute eigenvalues of symmetric/Hermitian matrix.

        More efficient than eigh when only eigenvalues are needed.

        Args:
            A: Symmetric matrix (n x n)

        Returns:
            Eigenvalues sorted in ascending order.
        """
        ...

    def svd(
        self,
        A: np.ndarray,
        full_matrices: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Singular Value Decomposition: A = U @ diag(s) @ Vh.

        Args:
            A: Matrix (m x n)
            full_matrices: If True, U is (m x m) and Vh is (n x n)

        Returns:
            (U, s, Vh) where A = U @ diag(s) @ Vh
        """
        ...

    def qr(
        self,
        A: np.ndarray,
        mode: str = "reduced",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        QR decomposition: A = QR.

        Args:
            A: Matrix (m x n)
            mode: 'reduced' (default), 'complete', or 'r'

        Returns:
            (Q, R) where A = QR
        """
        ...

    def lu(
        self,
        A: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        LU decomposition with pivoting: PA = LU.

        Args:
            A: Square matrix (n x n)

        Returns:
            (P, L, U) where PA = LU
        """
        ...

    # === Linear System Solving ===

    def solve(
        self,
        A: np.ndarray,
        b: np.ndarray,
    ) -> np.ndarray:
        """
        Solve linear system Ax = b.

        Args:
            A: Coefficient matrix (n x n)
            b: Right-hand side (n,) or (n x m)

        Returns:
            Solution x
        """
        ...

    def lstsq(
        self,
        A: np.ndarray,
        b: np.ndarray,
        rcond: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """
        Least squares solution to Ax = b.

        Args:
            A: Design matrix (m x n)
            b: Observations (m,) or (m x k)
            rcond: Cutoff ratio for small singular values

        Returns:
            (solution, residuals, rank, singular_values)
        """
        ...

    def solve_triangular(
        self,
        A: np.ndarray,
        b: np.ndarray,
        lower: bool = True,
    ) -> np.ndarray:
        """
        Solve triangular system Ax = b.

        Args:
            A: Triangular matrix (n x n)
            b: Right-hand side (n,) or (n x m)
            lower: True if A is lower triangular

        Returns:
            Solution x
        """
        ...

    # === Matrix Functions ===

    def matrix_exp(
        self,
        A: np.ndarray,
    ) -> np.ndarray:
        """
        Matrix exponential exp(A).

        Args:
            A: Square matrix (n x n)

        Returns:
            exp(A)
        """
        ...

    def matrix_log(
        self,
        A: np.ndarray,
    ) -> np.ndarray:
        """
        Matrix logarithm log(A).

        Args:
            A: Square matrix (n x n), must have no eigenvalues on negative real axis

        Returns:
            log(A) such that exp(log(A)) = A
        """
        ...

    def matrix_sqrt(
        self,
        A: np.ndarray,
    ) -> np.ndarray:
        """
        Matrix square root sqrt(A).

        Args:
            A: Square matrix (n x n)

        Returns:
            B such that B @ B = A
        """
        ...

    # === Matrix Properties ===

    def det(self, A: np.ndarray) -> float:
        """Determinant of A."""
        ...

    def inv(self, A: np.ndarray) -> np.ndarray:
        """Matrix inverse A^(-1). Prefer solve() when possible."""
        ...

    def cond(self, A: np.ndarray, p: Optional[int] = None) -> float:
        """Condition number of A."""
        ...

    def rank(self, A: np.ndarray, tol: Optional[float] = None) -> int:
        """Matrix rank."""
        ...

    def norm(
        self,
        A: np.ndarray,
        ord: Optional[Union[int, float, str]] = None,
    ) -> float:
        """Matrix or vector norm."""
        ...


# =============================================================================
# Base Class
# =============================================================================


class BaseLinearAlgebra(ABC):
    """
    Base class for linear algebra backends.

    Provides common functionality and ensures protocol compliance.
    Subclasses should override methods for backend-specific implementations.
    """

    def __init__(self, config: Optional[LinAlgConfig] = None):
        self.config = config or LinAlgConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name."""
        ...

    # Default implementations using numpy (can be overridden)

    def det(self, A: np.ndarray) -> float:
        """Determinant of A."""
        return float(np.linalg.det(A))

    def inv(self, A: np.ndarray) -> np.ndarray:
        """Matrix inverse."""
        return np.linalg.inv(A)

    def cond(self, A: np.ndarray, p: Optional[int] = None) -> float:
        """Condition number."""
        return float(np.linalg.cond(A, p))

    def rank(self, A: np.ndarray, tol: Optional[float] = None) -> int:
        """Matrix rank."""
        return int(np.linalg.matrix_rank(A, tol=tol))

    def norm(
        self,
        A: np.ndarray,
        ord: Optional[Union[int, float, str]] = None,
    ) -> float:
        """Matrix or vector norm."""
        return float(np.linalg.norm(A, ord=ord))

    def qr(
        self,
        A: np.ndarray,
        mode: str = "reduced",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """QR decomposition."""
        return np.linalg.qr(A, mode=mode)

    def svd(
        self,
        A: np.ndarray,
        full_matrices: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Singular value decomposition."""
        return np.linalg.svd(A, full_matrices=full_matrices)

    def eigh(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Eigendecomposition of symmetric matrix."""
        return np.linalg.eigh(A)

    def eigvalsh(self, A: np.ndarray) -> np.ndarray:
        """Eigenvalues of symmetric matrix."""
        return np.linalg.eigvalsh(A)


# =============================================================================
# Backend Implementations
# =============================================================================


# Registry for backends
_LINALG_BACKENDS: Dict[str, Type[BaseLinearAlgebra]] = {}
_LINALG_ALIASES: Dict[str, str] = {}


def register_linalg_backend(
    name: str,
    aliases: Optional[List[str]] = None,
) -> Callable[[Type[BaseLinearAlgebra]], Type[BaseLinearAlgebra]]:
    """
    Decorator to register a linear algebra backend.

    Args:
        name: Primary identifier for the backend
        aliases: Alternative names

    Example:
        >>> @register_linalg_backend("custom", aliases=["my_backend"])
        ... class CustomLinearAlgebra(BaseLinearAlgebra):
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type[BaseLinearAlgebra]) -> Type[BaseLinearAlgebra]:
        _LINALG_BACKENDS[name] = cls
        for alias in aliases:
            _LINALG_ALIASES[alias] = name
        return cls

    return decorator


@register_linalg_backend("scipy", aliases=["default", "sp"])
class ScipyLinearAlgebra(BaseLinearAlgebra):
    """
    Scipy-based linear algebra backend.

    This is the default backend, providing full scipy.linalg functionality
    with robust algorithms (LAPACK under the hood).

    Features:
        - Full decomposition suite (Cholesky, LU, QR, SVD, eigen)
        - Matrix functions (exp, log, sqrt)
        - Structured solvers (banded, triangular)
        - High numerical precision

    Example:
        >>> linalg = ScipyLinearAlgebra()
        >>> L = linalg.cholesky(correlation_matrix)
        >>> x = linalg.solve(A, b)
    """

    @property
    def name(self) -> str:
        return "scipy"

    def cholesky(self, A: np.ndarray, lower: bool = True) -> np.ndarray:
        """Cholesky decomposition using scipy."""
        sla = _get_scipy_linalg()
        return sla.cholesky(A, lower=lower)

    def eigh(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Eigendecomposition using scipy."""
        sla = _get_scipy_linalg()
        return sla.eigh(A)

    def eigvalsh(self, A: np.ndarray) -> np.ndarray:
        """Eigenvalues of symmetric matrix using scipy."""
        sla = _get_scipy_linalg()
        return sla.eigvalsh(A)

    def lu(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LU decomposition with pivoting."""
        sla = _get_scipy_linalg()
        P, L, U = sla.lu(A)
        return P, L, U

    def solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve linear system Ax = b."""
        sla = _get_scipy_linalg()
        return sla.solve(A, b)

    def lstsq(
        self,
        A: np.ndarray,
        b: np.ndarray,
        rcond: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Least squares solution."""
        rcond = rcond if rcond is not None else self.config.rcond
        result = np.linalg.lstsq(A, b, rcond=rcond)
        return result

    def solve_triangular(
        self,
        A: np.ndarray,
        b: np.ndarray,
        lower: bool = True,
    ) -> np.ndarray:
        """Solve triangular system."""
        sla = _get_scipy_linalg()
        return sla.solve_triangular(A, b, lower=lower)

    def matrix_exp(self, A: np.ndarray) -> np.ndarray:
        """Matrix exponential exp(A)."""
        sla = _get_scipy_linalg()
        return sla.expm(A)

    def matrix_log(self, A: np.ndarray) -> np.ndarray:
        """Matrix logarithm log(A)."""
        sla = _get_scipy_linalg()
        return sla.logm(A)

    def matrix_sqrt(self, A: np.ndarray) -> np.ndarray:
        """Matrix square root."""
        sla = _get_scipy_linalg()
        return sla.sqrtm(A)


@register_linalg_backend("numpy", aliases=["np"])
class NumpyLinearAlgebra(BaseLinearAlgebra):
    """
    Numpy-based linear algebra backend.

    Lighter weight than scipy, uses only numpy.linalg.
    Does not include matrix functions (exp, log, sqrt).

    Use for:
        - Simpler deployments without scipy
        - Basic decompositions and solves
        - Environments with minimal dependencies

    Example:
        >>> linalg = NumpyLinearAlgebra()
        >>> L = linalg.cholesky(correlation_matrix)
        >>> x = linalg.solve(A, b)
    """

    @property
    def name(self) -> str:
        return "numpy"

    def cholesky(self, A: np.ndarray, lower: bool = True) -> np.ndarray:
        """Cholesky decomposition using numpy."""
        L = np.linalg.cholesky(A)
        return L if lower else L.T

    def lu(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LU decomposition - delegates to scipy if available."""
        try:
            sla = _get_scipy_linalg()
            return sla.lu(A)
        except ImportError:
            raise NotImplementedError(
                "LU decomposition requires scipy. Use ScipyLinearAlgebra backend."
            )

    def solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve linear system Ax = b."""
        return np.linalg.solve(A, b)

    def lstsq(
        self,
        A: np.ndarray,
        b: np.ndarray,
        rcond: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Least squares solution."""
        rcond = rcond if rcond is not None else self.config.rcond
        return np.linalg.lstsq(A, b, rcond=rcond)

    def solve_triangular(
        self,
        A: np.ndarray,
        b: np.ndarray,
        lower: bool = True,
    ) -> np.ndarray:
        """Solve triangular system - uses scipy if available, else numpy solve."""
        try:
            sla = _get_scipy_linalg()
            return sla.solve_triangular(A, b, lower=lower)
        except ImportError:
            # Fall back to general solve (less efficient but works)
            return np.linalg.solve(A, b)

    def matrix_exp(self, A: np.ndarray) -> np.ndarray:
        """Matrix exponential - requires scipy."""
        raise NotImplementedError(
            "matrix_exp requires scipy. Use ScipyLinearAlgebra backend."
        )

    def matrix_log(self, A: np.ndarray) -> np.ndarray:
        """Matrix logarithm - requires scipy."""
        raise NotImplementedError(
            "matrix_log requires scipy. Use ScipyLinearAlgebra backend."
        )

    def matrix_sqrt(self, A: np.ndarray) -> np.ndarray:
        """Matrix square root - requires scipy."""
        raise NotImplementedError(
            "matrix_sqrt requires scipy. Use ScipyLinearAlgebra backend."
        )


@register_linalg_backend("robust", aliases=["safe", "production"])
class RobustLinearAlgebra(BaseLinearAlgebra):
    """
    Robust linear algebra backend with automatic fallbacks.

    Features:
        - Cholesky with eigendecomposition fallback for near-singular matrices
        - Automatic regularization for ill-conditioned systems
        - Condition number warnings
        - Graceful degradation instead of exceptions

    Ideal for:
        - Production calibration pipelines
        - User-provided correlation matrices (may not be PSD)
        - Monte Carlo with edge cases

    Example:
        >>> linalg = RobustLinearAlgebra(regularization=1e-8, warn_condition=1e10)
        >>> # This would fail with standard Cholesky
        >>> L = linalg.cholesky(near_singular_correlation_matrix)

    Args:
        regularization: Small value added to diagonal for ill-conditioned matrices
        warn_condition: Condition number threshold for warnings
        fallback_to_eigh: If True, use eigendecomposition when Cholesky fails
    """

    def __init__(
        self,
        regularization: float = 1e-10,
        warn_condition: float = 1e12,
        fallback_to_eigh: bool = True,
        config: Optional[LinAlgConfig] = None,
    ):
        config = config or LinAlgConfig(
            regularization=regularization,
            warn_condition=warn_condition,
        )
        super().__init__(config)
        self.fallback_to_eigh = fallback_to_eigh

    @property
    def name(self) -> str:
        return "robust"

    def cholesky(self, A: np.ndarray, lower: bool = True) -> np.ndarray:
        """
        Robust Cholesky with fallback to regularization and eigendecomposition.

        Process:
            1. Try standard Cholesky
            2. If fails, add small regularization to diagonal
            3. If still fails, use eigendecomposition with clipped eigenvalues
        """
        sla = _get_scipy_linalg()

        # Try standard Cholesky first
        try:
            return sla.cholesky(A, lower=lower)
        except np.linalg.LinAlgError:
            pass

        # Try with regularization
        n = A.shape[0]
        A_reg = A + self.config.regularization * np.eye(n)
        try:
            return sla.cholesky(A_reg, lower=lower)
        except np.linalg.LinAlgError:
            pass

        # Fall back to eigendecomposition
        if self.fallback_to_eigh:
            warnings.warn(
                f"Cholesky failed, using eigendecomposition fallback "
                f"(regularization={self.config.regularization})"
            )
            return self._cholesky_via_eigh(A, lower)

        raise np.linalg.LinAlgError(
            "Matrix is not positive definite even with regularization"
        )

    def _cholesky_via_eigh(self, A: np.ndarray, lower: bool) -> np.ndarray:
        """Cholesky via eigendecomposition, clipping negative eigenvalues."""
        eigenvalues, eigenvectors = np.linalg.eigh(A)
        # Clip negative eigenvalues to small positive value
        eigenvalues = np.maximum(eigenvalues, self.config.regularization)
        sqrt_eig = np.sqrt(eigenvalues)
        L = eigenvectors @ np.diag(sqrt_eig)
        return L if lower else L.T

    def eigh(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Eigendecomposition using scipy."""
        sla = _get_scipy_linalg()
        return sla.eigh(A)

    def eigvalsh(self, A: np.ndarray) -> np.ndarray:
        """Eigenvalues of symmetric matrix using scipy."""
        sla = _get_scipy_linalg()
        return sla.eigvalsh(A)

    def lu(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """LU decomposition with pivoting."""
        sla = _get_scipy_linalg()
        return sla.lu(A)

    def solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve with condition number check and regularization if needed."""
        sla = _get_scipy_linalg()

        cond_num = np.linalg.cond(A)
        if cond_num > self.config.warn_condition:
            warnings.warn(f"Ill-conditioned matrix (cond={cond_num:.2e})")

        # If extremely ill-conditioned, regularize
        if cond_num > 1 / np.finfo(A.dtype).eps:
            n = A.shape[0]
            A_reg = A + self.config.regularization * np.eye(n)
            return sla.solve(A_reg, b)

        return sla.solve(A, b)

    def lstsq(
        self,
        A: np.ndarray,
        b: np.ndarray,
        rcond: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        """Least squares with automatic rcond selection."""
        # Use a reasonable default rcond for robustness
        if rcond is None:
            rcond = max(A.shape) * np.finfo(A.dtype).eps
        return np.linalg.lstsq(A, b, rcond=rcond)

    def solve_triangular(
        self,
        A: np.ndarray,
        b: np.ndarray,
        lower: bool = True,
    ) -> np.ndarray:
        """Solve triangular system."""
        sla = _get_scipy_linalg()
        return sla.solve_triangular(A, b, lower=lower)

    def matrix_exp(self, A: np.ndarray) -> np.ndarray:
        """Matrix exponential."""
        sla = _get_scipy_linalg()
        return sla.expm(A)

    def matrix_log(self, A: np.ndarray) -> np.ndarray:
        """Matrix logarithm with eigenvalue check."""
        sla = _get_scipy_linalg()
        # Check for negative real eigenvalues
        eigenvalues = np.linalg.eigvals(A)
        if np.any(np.real(eigenvalues) <= 0):
            warnings.warn(
                "Matrix has non-positive real eigenvalues, "
                "log may be inaccurate or complex"
            )
        return sla.logm(A)

    def matrix_sqrt(self, A: np.ndarray) -> np.ndarray:
        """Matrix square root."""
        sla = _get_scipy_linalg()
        return sla.sqrtm(A)


# =============================================================================
# Factory Functions
# =============================================================================


# Default backend instance
_default_backend: Optional[LinearAlgebraSolver] = None


def get_linalg_backend(
    name: str = "scipy",
    **kwargs,
) -> LinearAlgebraSolver:
    """
    Get a linear algebra backend by name.

    Args:
        name: Backend name ('scipy', 'numpy', 'robust')
        **kwargs: Backend-specific configuration

    Returns:
        LinearAlgebraSolver instance

    Example:
        >>> linalg = get_linalg_backend("robust", regularization=1e-8)
        >>> L = linalg.cholesky(correlation_matrix)
    """
    # Resolve alias
    if name in _LINALG_ALIASES:
        name = _LINALG_ALIASES[name]

    if name not in _LINALG_BACKENDS:
        available = list(_LINALG_BACKENDS.keys())
        raise ValueError(
            f"Unknown linear algebra backend: {name}. "
            f"Available: {available}"
        )

    backend_cls = _LINALG_BACKENDS[name]
    return backend_cls(**kwargs)


def get_default_linalg_backend() -> LinearAlgebraSolver:
    """
    Get the current default linear algebra backend.

    Returns ScipyLinearAlgebra by default.
    """
    global _default_backend
    if _default_backend is None:
        _default_backend = ScipyLinearAlgebra()
    return _default_backend


def set_default_linalg_backend(
    backend: Union[str, LinearAlgebraSolver],
) -> None:
    """
    Set the global default linear algebra backend.

    Args:
        backend: Backend instance or name string

    Example:
        >>> set_default_linalg_backend("robust")
        >>> # or
        >>> set_default_linalg_backend(RobustLinearAlgebra(regularization=1e-6))
    """
    global _default_backend
    if isinstance(backend, str):
        backend = get_linalg_backend(backend)
    _default_backend = backend


@contextmanager
def linalg_backend(backend: Union[str, LinearAlgebraSolver]):
    """
    Context manager to temporarily use a different linear algebra backend.

    Args:
        backend: Backend instance or name string

    Example:
        >>> with linalg_backend("robust"):
        ...     result = calibrate_model(data)  # Uses robust backend
        >>> # Back to default backend
    """
    global _default_backend
    old_backend = _default_backend

    if isinstance(backend, str):
        backend = get_linalg_backend(backend)

    _default_backend = backend
    try:
        yield backend
    finally:
        _default_backend = old_backend


# =============================================================================
# Discovery Functions
# =============================================================================


def get_available_linalg_backends() -> List[str]:
    """Return list of all registered backend names."""
    return sorted(_LINALG_BACKENDS.keys())


def get_linalg_backend_info(name: str) -> Dict[str, Any]:
    """
    Get metadata about a backend.

    Args:
        name: Backend name or alias

    Returns:
        Dictionary with backend information
    """
    if name in _LINALG_ALIASES:
        name = _LINALG_ALIASES[name]

    if name not in _LINALG_BACKENDS:
        return {}

    cls = _LINALG_BACKENDS[name]
    aliases = [k for k, v in _LINALG_ALIASES.items() if v == name]

    return {
        "name": name,
        "class": cls.__name__,
        "description": cls.__doc__ or "",
        "aliases": aliases,
    }


# =============================================================================
# Convenience Functions
# =============================================================================


def cholesky(
    A: np.ndarray,
    lower: bool = True,
    backend: Optional[Union[str, LinearAlgebraSolver]] = None,
) -> np.ndarray:
    """
    Cholesky decomposition using specified or default backend.

    Convenience function that uses the default backend if none specified.

    Example:
        >>> from quantpricer.numerics.linalg import cholesky
        >>> L = cholesky(correlation_matrix)
    """
    if backend is None:
        backend = get_default_linalg_backend()
    elif isinstance(backend, str):
        backend = get_linalg_backend(backend)
    return backend.cholesky(A, lower=lower)


def solve(
    A: np.ndarray,
    b: np.ndarray,
    backend: Optional[Union[str, LinearAlgebraSolver]] = None,
) -> np.ndarray:
    """
    Solve linear system Ax = b using specified or default backend.

    Example:
        >>> from quantpricer.numerics.linalg import solve
        >>> x = solve(A, b)
    """
    if backend is None:
        backend = get_default_linalg_backend()
    elif isinstance(backend, str):
        backend = get_linalg_backend(backend)
    return backend.solve(A, b)


def eigh(
    A: np.ndarray,
    backend: Optional[Union[str, LinearAlgebraSolver]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Eigendecomposition of symmetric matrix using specified or default backend.

    Example:
        >>> from quantpricer.numerics.linalg import eigh
        >>> eigenvalues, eigenvectors = eigh(covariance_matrix)
    """
    if backend is None:
        backend = get_default_linalg_backend()
    elif isinstance(backend, str):
        backend = get_linalg_backend(backend)
    return backend.eigh(A)


def eigvalsh(
    A: np.ndarray,
    backend: Optional[Union[str, LinearAlgebraSolver]] = None,
) -> np.ndarray:
    """
    Eigenvalues of symmetric matrix using specified or default backend.

    More efficient than eigh when only eigenvalues are needed.

    Example:
        >>> from quantpricer.numerics.linalg import eigvalsh
        >>> eigenvalues = eigvalsh(covariance_matrix)
    """
    if backend is None:
        backend = get_default_linalg_backend()
    elif isinstance(backend, str):
        backend = get_linalg_backend(backend)
    return backend.eigvalsh(A)


def matrix_exp(
    A: np.ndarray,
    backend: Optional[Union[str, LinearAlgebraSolver]] = None,
) -> np.ndarray:
    """
    Matrix exponential exp(A) using specified or default backend.

    Example:
        >>> from quantpricer.numerics.linalg import matrix_exp
        >>> P = matrix_exp(generator_matrix * time)
    """
    if backend is None:
        backend = get_default_linalg_backend()
    elif isinstance(backend, str):
        backend = get_linalg_backend(backend)
    return backend.matrix_exp(A)
