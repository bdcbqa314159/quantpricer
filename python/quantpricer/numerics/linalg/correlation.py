"""
Correlation matrix utilities.

Provides algorithms for repairing and manipulating correlation matrices:
- Nearest correlation matrix (Higham algorithm)
- Correlation matrix validation
- Rank reduction

Use Cases:
- Repair invalid correlation matrices from market data
- Ensure positive definiteness for Monte Carlo simulation
- Handle noisy/incomplete correlation estimates

Example:
    >>> from quantpricer.numerics.linalg.correlation import nearest_correlation_matrix
    >>> import numpy as np
    >>>
    >>> # Invalid correlation matrix (not positive definite)
    >>> C_invalid = np.array([
    ...     [1.0, 0.9, 0.9],
    ...     [0.9, 1.0, 0.9],
    ...     [0.9, 0.9, 1.0],
    ... ])
    >>> C_invalid[0, 2] = C_invalid[2, 0] = 0.1  # Makes it invalid
    >>>
    >>> # Repair it
    >>> C_valid = nearest_correlation_matrix(C_invalid)
    >>> np.linalg.eigvalsh(C_valid)  # All positive eigenvalues
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class NearestCorrelationResult:
    """Result of nearest correlation matrix computation.

    Attributes:
        matrix: The nearest valid correlation matrix
        iterations: Number of iterations used
        converged: Whether the algorithm converged
        frobenius_distance: Distance from input to result
        min_eigenvalue: Minimum eigenvalue of result
    """
    matrix: NDArray[np.float64]
    iterations: int
    converged: bool
    frobenius_distance: float
    min_eigenvalue: float


def nearest_correlation_matrix(
    A: NDArray[np.float64],
    weights: Optional[NDArray[np.float64]] = None,
    max_iterations: int = 100,
    tol: float = 1e-8,
    return_info: bool = False,
) -> NDArray[np.float64] | NearestCorrelationResult:
    """
    Compute the nearest correlation matrix in weighted Frobenius norm.

    Finds the nearest symmetric positive semidefinite matrix with unit diagonal
    to the input matrix A, using Higham's alternating projections algorithm.

    Algorithm:
        Alternates between:
        1. Project onto positive semidefinite cone (clip negative eigenvalues)
        2. Project onto unit diagonal constraint (set diagonal to 1)

    Args:
        A: Input matrix (should be approximately a correlation matrix)
        weights: Optional diagonal weights for the Frobenius norm.
                 Higher weights mean those elements are preserved more closely.
        max_iterations: Maximum number of alternating projections
        tol: Convergence tolerance (change in Frobenius norm)
        return_info: If True, return NearestCorrelationResult with metadata

    Returns:
        Nearest valid correlation matrix, or NearestCorrelationResult if return_info=True

    References:
        - Higham, N.J. (2002) "Computing the nearest correlation matrix"
        - Qi, H. and Sun, D. (2006) "A quadratically convergent Newton method"

    Example:
        >>> C = np.array([[1, 0.9, 0.7], [0.9, 1, 0.4], [0.7, 0.4, 1]])
        >>> # Perturb to make it invalid
        >>> C[0, 2] = C[2, 0] = 0.9  # Too high given other correlations
        >>> C_nearest = nearest_correlation_matrix(C)
    """
    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError(f"Input must be square, got shape {A.shape}")

    # Ensure symmetry
    A = (A + A.T) / 2

    # Initialize
    Y = A.copy()
    dS = np.zeros_like(A)

    if weights is not None:
        if np.any(weights <= 0):
            raise ValueError("All weights must be positive for weighted Frobenius norm")
        W = np.diag(weights)
        W_sqrt = np.diag(np.sqrt(weights))
        W_sqrt_inv = np.diag(1.0 / np.sqrt(weights))
    else:
        W = W_sqrt = W_sqrt_inv = None

    converged = False
    prev_norm = np.inf

    for iteration in range(max_iterations):
        # Dykstra's correction
        R = Y - dS

        # Project onto PSD cone
        if weights is not None:
            # Weighted projection
            R_weighted = W_sqrt @ R @ W_sqrt
            eigenvalues, eigenvectors = np.linalg.eigh(R_weighted)
            eigenvalues = np.maximum(eigenvalues, 0)
            X_weighted = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
            X = W_sqrt_inv @ X_weighted @ W_sqrt_inv
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(R)
            eigenvalues = np.maximum(eigenvalues, 0)
            X = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        # Update Dykstra correction
        dS = X - R

        # Project onto unit diagonal
        Y = X.copy()
        np.fill_diagonal(Y, 1.0)

        # Check convergence
        diff_norm = np.linalg.norm(Y - X, 'fro')
        if abs(diff_norm - prev_norm) < tol:
            converged = True
            break
        prev_norm = diff_norm

    # Ensure exact symmetry and unit diagonal
    result_matrix = (Y + Y.T) / 2
    np.fill_diagonal(result_matrix, 1.0)

    if return_info:
        frobenius_distance = np.linalg.norm(result_matrix - A, 'fro')
        min_eigenvalue = float(np.min(np.linalg.eigvalsh(result_matrix)))
        return NearestCorrelationResult(
            matrix=result_matrix,
            iterations=iteration + 1,
            converged=converged,
            frobenius_distance=frobenius_distance,
            min_eigenvalue=min_eigenvalue,
        )

    return result_matrix


def nearest_correlation_spectral(
    A: NDArray[np.float64],
    min_eigenvalue: float = 0.0,
) -> NDArray[np.float64]:
    """
    Fast nearest correlation matrix using spectral decomposition.

    Simpler but less accurate than Higham's algorithm.
    Clips negative eigenvalues and rescales to unit diagonal.

    Args:
        A: Input matrix
        min_eigenvalue: Minimum eigenvalue to allow (default 0 = PSD)

    Returns:
        Approximate nearest correlation matrix

    Note:
        This is faster but may not give the exact nearest matrix.
        Use nearest_correlation_matrix() for higher accuracy.
    """
    # Ensure symmetry
    A = (A + A.T) / 2

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(A)

    # Clip negative eigenvalues
    eigenvalues = np.maximum(eigenvalues, min_eigenvalue)

    # Reconstruct
    B = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    # Rescale to unit diagonal
    d = np.sqrt(np.diag(B))
    d[d < 1e-10] = 1.0  # Avoid division by zero
    D_inv = np.diag(1.0 / d)
    C = D_inv @ B @ D_inv

    # Ensure exact unit diagonal
    np.fill_diagonal(C, 1.0)

    return C


def is_valid_correlation_matrix(
    C: NDArray[np.float64],
    tol: float = 1e-8,
) -> Tuple[bool, str]:
    """
    Check if a matrix is a valid correlation matrix.

    A valid correlation matrix must be:
    1. Square
    2. Symmetric
    3. Have unit diagonal
    4. Have all elements in [-1, 1]
    5. Be positive semidefinite

    Args:
        C: Matrix to check
        tol: Tolerance for numerical checks

    Returns:
        (is_valid, reason) where reason describes the first failure found
    """
    n = C.shape[0]

    # Check square
    if C.shape != (n, n):
        return False, f"Not square: shape is {C.shape}"

    # Check symmetry
    if not np.allclose(C, C.T, atol=tol):
        max_diff = np.max(np.abs(C - C.T))
        return False, f"Not symmetric: max asymmetry = {max_diff:.2e}"

    # Check unit diagonal
    diag = np.diag(C)
    if not np.allclose(diag, 1.0, atol=tol):
        max_diff = np.max(np.abs(diag - 1.0))
        return False, f"Non-unit diagonal: max deviation = {max_diff:.2e}"

    # Check bounds
    if np.any(C < -1 - tol) or np.any(C > 1 + tol):
        min_val, max_val = np.min(C), np.max(C)
        return False, f"Elements out of bounds: min={min_val:.4f}, max={max_val:.4f}"

    # Check positive semidefinite
    eigenvalues = np.linalg.eigvalsh(C)
    min_eig = np.min(eigenvalues)
    if min_eig < -tol:
        return False, f"Not positive semidefinite: min eigenvalue = {min_eig:.2e}"

    return True, "Valid correlation matrix"


def correlation_matrix_rank(
    C: NDArray[np.float64],
    tol: float = 1e-8,
) -> int:
    """
    Compute the numerical rank of a correlation matrix.

    Args:
        C: Correlation matrix
        tol: Eigenvalue threshold for rank determination

    Returns:
        Numerical rank
    """
    eigenvalues = np.linalg.eigvalsh(C)
    return int(np.sum(eigenvalues > tol))


def reduce_correlation_rank(
    C: NDArray[np.float64],
    target_rank: int,
) -> NDArray[np.float64]:
    """
    Reduce correlation matrix to specified rank.

    Projects onto the nearest correlation matrix with rank <= target_rank.
    Useful for factor model approximations.

    Args:
        C: Correlation matrix (n x n)
        target_rank: Target rank (1 to n)

    Returns:
        Correlation matrix with reduced rank

    Example:
        >>> # Approximate with 3-factor model
        >>> C_approx = reduce_correlation_rank(C, 3)
    """
    n = C.shape[0]

    if target_rank < 1 or target_rank > n:
        raise ValueError(f"Target rank {target_rank} must be in [1, {n}]")

    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Keep only top eigenvalues (sorted ascending, so take from end)
    eigenvalues[:-target_rank] = 0

    # Reconstruct
    B = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    # Project back to correlation matrix
    return nearest_correlation_matrix(B)


def random_correlation_matrix(
    n: int,
    eigenvalue_distribution: str = "uniform",
    rng: Optional[np.random.Generator] = None,
) -> NDArray[np.float64]:
    """
    Generate a random valid correlation matrix.

    Useful for testing and simulation.

    Args:
        n: Matrix size
        eigenvalue_distribution: "uniform" or "exponential"
        rng: Random number generator

    Returns:
        Random correlation matrix (n x n)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Generate random orthogonal matrix via QR
    A = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(A)

    # Generate eigenvalues
    if eigenvalue_distribution == "uniform":
        eigenvalues = rng.uniform(0.1, 2.0, n)
    elif eigenvalue_distribution == "exponential":
        eigenvalues = rng.exponential(1.0, n)
    else:
        raise ValueError(f"Unknown distribution: {eigenvalue_distribution}")

    # Normalize eigenvalues to sum to n (trace of correlation matrix)
    eigenvalues = eigenvalues * n / np.sum(eigenvalues)

    # Build PSD matrix
    B = Q @ np.diag(eigenvalues) @ Q.T

    # Project to correlation matrix
    d = np.sqrt(np.diag(B))
    D_inv = np.diag(1.0 / d)
    C = D_inv @ B @ D_inv

    np.fill_diagonal(C, 1.0)

    return C
