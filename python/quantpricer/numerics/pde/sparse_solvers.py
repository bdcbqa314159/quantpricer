"""
Sparse Direct Solvers for Structured Matrices
==============================================

Efficient direct solvers for banded and structured sparse matrices
arising from PDE discretizations.

Components:
- Tridiagonal solver (Thomas algorithm)
- Pentadiagonal solver (direct)
- Block tridiagonal solver
- Cyclic reduction
- Sparse Cholesky for symmetric positive definite systems
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded, lu_factor, lu_solve
from scipy.sparse import diags, csc_matrix, linalg as sparse_linalg


@dataclass
class SparseFactorization:
    """
    Result of sparse matrix factorization.

    Attributes:
        factors: Factorization data (format depends on method)
        method: Factorization method used
        n_nonzeros: Number of nonzeros in factors
        bandwidth: Matrix bandwidth
    """
    factors: object
    method: str
    n_nonzeros: int = 0
    bandwidth: int = 0


class TridiagonalSolver:
    """
    Efficient solver for tridiagonal systems.

    Uses the Thomas algorithm (LU decomposition without pivoting)
    for O(n) complexity.

    System: [a_i, b_i, c_i] @ x = d

    Example:
        >>> solver = TridiagonalSolver()
        >>> x = solver.solve(a, b, c, d)
    """

    def solve(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve tridiagonal system using Thomas algorithm.

        Args:
            lower: Sub-diagonal (n-1 elements), a[1:n]
            diag: Main diagonal (n elements), b[0:n]
            upper: Super-diagonal (n-1 elements), c[0:n-1]
            rhs: Right-hand side (n elements)

        Returns:
            Solution vector
        """
        n = len(diag)
        if len(lower) != n - 1 or len(upper) != n - 1:
            raise ValueError("Diagonal lengths inconsistent")

        # Work arrays (avoid modifying inputs)
        c_prime = np.zeros(n - 1)
        d_prime = np.zeros(n)

        # Forward sweep with zero pivot detection
        if abs(diag[0]) < 1e-14:
            raise ValueError("Zero pivot encountered in Thomas algorithm at row 0")
        c_prime[0] = upper[0] / diag[0]
        d_prime[0] = rhs[0] / diag[0]

        for i in range(1, n - 1):
            denom = diag[i] - lower[i-1] * c_prime[i-1]
            if abs(denom) < 1e-14:
                raise ValueError(f"Zero pivot encountered in Thomas algorithm at row {i}")
            c_prime[i] = upper[i] / denom
            d_prime[i] = (rhs[i] - lower[i-1] * d_prime[i-1]) / denom

        denom_last = diag[n-1] - lower[n-2] * c_prime[n-2]
        if abs(denom_last) < 1e-14:
            raise ValueError(f"Zero pivot encountered in Thomas algorithm at row {n-1}")
        d_prime[n-1] = (rhs[n-1] - lower[n-2] * d_prime[n-2]) / denom_last

        # Back substitution
        x = np.zeros(n)
        x[n-1] = d_prime[n-1]

        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i+1]

        return x

    def solve_many(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve multiple systems with same tridiagonal matrix.

        Args:
            lower, diag, upper: Tridiagonal matrix
            rhs: Multiple right-hand sides (n, m) for m systems

        Returns:
            Solutions (n, m)
        """
        if rhs.ndim == 1:
            return self.solve(lower, diag, upper, rhs)

        n, m = rhs.shape
        result = np.zeros((n, m))

        # Factor once with zero pivot detection
        c_prime = np.zeros(n - 1)
        denoms = np.zeros(n)

        if abs(diag[0]) < 1e-14:
            raise ValueError("Zero pivot encountered in Thomas algorithm at row 0")
        c_prime[0] = upper[0] / diag[0]
        denoms[0] = diag[0]

        for i in range(1, n - 1):
            denoms[i] = diag[i] - lower[i-1] * c_prime[i-1]
            if abs(denoms[i]) < 1e-14:
                raise ValueError(f"Zero pivot encountered in Thomas algorithm at row {i}")
            c_prime[i] = upper[i] / denoms[i]

        denoms[n-1] = diag[n-1] - lower[n-2] * c_prime[n-2]
        if abs(denoms[n-1]) < 1e-14:
            raise ValueError(f"Zero pivot encountered in Thomas algorithm at row {n-1}")

        # Solve each system
        for k in range(m):
            d_prime = np.zeros(n)
            d_prime[0] = rhs[0, k] / denoms[0]

            for i in range(1, n - 1):
                d_prime[i] = (rhs[i, k] - lower[i-1] * d_prime[i-1]) / denoms[i]
            # Last row
            d_prime[n-1] = (rhs[n-1, k] - lower[n-2] * d_prime[n-2]) / denoms[n-1]

            result[n-1, k] = d_prime[n-1]
            for i in range(n - 2, -1, -1):
                result[i, k] = d_prime[i] - c_prime[i] * result[i+1, k]

        return result

    def factorize(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
    ) -> SparseFactorization:
        """
        Pre-factorize tridiagonal matrix for repeated solves.

        Args:
            lower, diag, upper: Tridiagonal matrix diagonals

        Returns:
            SparseFactorization object
        """
        n = len(diag)
        c_prime = np.zeros(n - 1)
        denoms = np.zeros(n)

        c_prime[0] = upper[0] / diag[0]
        denoms[0] = diag[0]

        for i in range(1, n - 1):
            denoms[i] = diag[i] - lower[i-1] * c_prime[i-1]
            c_prime[i] = upper[i] / denoms[i]

        denoms[n-1] = diag[n-1] - lower[n-2] * c_prime[n-2]

        return SparseFactorization(
            factors=(lower, c_prime, denoms),
            method="thomas",
            n_nonzeros=3 * n - 2,
            bandwidth=1,
        )

    def solve_factored(
        self,
        factorization: SparseFactorization,
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve using pre-computed factorization.

        Args:
            factorization: Result from factorize()
            rhs: Right-hand side

        Returns:
            Solution vector
        """
        lower, c_prime, denoms = factorization.factors
        n = len(denoms)

        d_prime = np.zeros(n)
        d_prime[0] = rhs[0] / denoms[0]

        for i in range(1, n):
            d_prime[i] = (rhs[i] - lower[i-1] * d_prime[i-1]) / denoms[i]

        x = np.zeros(n)
        x[n-1] = d_prime[n-1]

        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i+1]

        return x


class PentadiagonalSolver:
    """
    Solver for pentadiagonal systems.

    Solves systems with bandwidth 2 (5 diagonals).
    Common in 4th-order finite difference schemes.

    System structure:
    [d  u1  u2  0  ...]
    [l1  d  u1 u2  ...]
    [l2 l1  d  u1 u2 ...]
    [0  l2 l1  d  u1 ...]
    [...]
    """

    def solve(
        self,
        l2: NDArray[np.float64],
        l1: NDArray[np.float64],
        d: NDArray[np.float64],
        u1: NDArray[np.float64],
        u2: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve pentadiagonal system.

        Uses scipy's banded solver.

        Args:
            l2: Second sub-diagonal (n-2 elements)
            l1: First sub-diagonal (n-1 elements)
            d: Main diagonal (n elements)
            u1: First super-diagonal (n-1 elements)
            u2: Second super-diagonal (n-2 elements)
            rhs: Right-hand side

        Returns:
            Solution vector
        """
        n = len(d)

        # Build banded matrix format for scipy
        # ab[u + i - j, j] = a[i, j]
        # For bandwidth (2, 2): rows are [u2, u1, d, l1, l2]
        ab = np.zeros((5, n))

        # Upper diagonals
        ab[0, 2:] = u2
        ab[1, 1:] = u1

        # Main diagonal
        ab[2, :] = d

        # Lower diagonals
        ab[3, :-1] = l1
        ab[4, :-2] = l2

        return solve_banded((2, 2), ab, rhs)


class BlockTridiagonalSolver:
    """
    Solver for block tridiagonal systems.

    Each element in the tridiagonal structure is a dense block matrix.
    Common in coupled PDE systems and 2D problems.

    Structure:
    [B0  C0  0   ...]   [x0]   [d0]
    [A1  B1  C1  ...]   [x1]   [d1]
    [0   A2  B2  ...]   [x2] = [d2]
    [...]               [...]  [...]
    """

    def solve(
        self,
        A_blocks: List[NDArray[np.float64]],
        B_blocks: List[NDArray[np.float64]],
        C_blocks: List[NDArray[np.float64]],
        rhs_blocks: List[NDArray[np.float64]],
    ) -> List[NDArray[np.float64]]:
        """
        Solve block tridiagonal system.

        Args:
            A_blocks: Sub-diagonal blocks (n-1 blocks)
            B_blocks: Main diagonal blocks (n blocks)
            C_blocks: Super-diagonal blocks (n-1 blocks)
            rhs_blocks: Right-hand side blocks (n blocks)

        Returns:
            Solution blocks
        """
        n = len(B_blocks)
        block_size = B_blocks[0].shape[0]

        # Forward elimination (block version of Thomas algorithm)
        C_prime = [None] * (n - 1)
        d_prime = [None] * n

        # First block
        B_inv = np.linalg.inv(B_blocks[0])
        C_prime[0] = B_inv @ C_blocks[0]
        d_prime[0] = B_inv @ rhs_blocks[0]

        for i in range(1, n - 1):
            temp = B_blocks[i] - A_blocks[i-1] @ C_prime[i-1]
            temp_inv = np.linalg.inv(temp)
            C_prime[i] = temp_inv @ C_blocks[i]
            d_prime[i] = temp_inv @ (rhs_blocks[i] - A_blocks[i-1] @ d_prime[i-1])

        # Last block
        temp = B_blocks[n-1] - A_blocks[n-2] @ C_prime[n-2]
        d_prime[n-1] = np.linalg.solve(
            temp, rhs_blocks[n-1] - A_blocks[n-2] @ d_prime[n-2]
        )

        # Back substitution
        x_blocks = [None] * n
        x_blocks[n-1] = d_prime[n-1]

        for i in range(n - 2, -1, -1):
            x_blocks[i] = d_prime[i] - C_prime[i] @ x_blocks[i+1]

        return x_blocks


class CyclicReduction:
    """
    Cyclic reduction for tridiagonal systems.

    Parallel-friendly algorithm that reduces the system size by half
    at each step. Useful for GPU implementations.

    Complexity: O(n) operations, O(log n) parallel steps
    """

    def solve(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve using cyclic reduction.

        Note: n should be 2^k - 1 for optimal performance.

        Args:
            lower, diag, upper: Tridiagonal matrix
            rhs: Right-hand side

        Returns:
            Solution vector
        """
        n = len(diag)

        # Pad to nearest 2^k - 1 if needed
        target_n = 2 ** int(np.ceil(np.log2(n + 1))) - 1
        if n != target_n:
            # Fall back to standard solver for non-optimal sizes
            solver = TridiagonalSolver()
            return solver.solve(lower, diag, upper, rhs)

        # Work arrays
        a = np.zeros(n)
        b = diag.copy()
        c = np.zeros(n)
        d = rhs.copy()

        a[1:] = lower
        c[:-1] = upper

        # Forward reduction
        stride = 1
        while stride < n:
            new_stride = stride * 2

            for i in range(new_stride - 1, n, new_stride):
                if i - stride >= 0 and i + stride < n:
                    k1 = a[i] / b[i - stride]
                    k2 = c[i] / b[i + stride]

                    b[i] = b[i] - c[i - stride] * k1 - a[i + stride] * k2
                    d[i] = d[i] - d[i - stride] * k1 - d[i + stride] * k2
                    a[i] = -a[i - stride] * k1
                    c[i] = -c[i + stride] * k2

            stride = new_stride

        # Solve middle equation
        x = np.zeros(n)
        mid = n // 2
        x[mid] = d[mid] / b[mid]

        # Back substitution
        stride = stride // 2
        while stride >= 1:
            for i in range(stride - 1, n, stride * 2):
                if i != mid:
                    val = d[i]
                    if i - stride >= 0:
                        val -= a[i] * x[i - stride]
                    if i + stride < n:
                        val -= c[i] * x[i + stride]
                    x[i] = val / b[i]

            stride = stride // 2

        return x


class SparseCholeskyFactory:
    """
    Factory for sparse Cholesky factorization.

    For symmetric positive definite matrices arising from
    elliptic PDE discretizations.
    """

    @staticmethod
    def factor_poisson_2d(
        nx: int,
        ny: int,
        h: float,
    ) -> SparseFactorization:
        """
        Create sparse Cholesky factorization for 2D Poisson operator.

        The 5-point Laplacian stencil on an nx x ny grid.

        Args:
            nx: Grid points in x
            ny: Grid points in y
            h: Grid spacing

        Returns:
            SparseFactorization for repeated solves
        """
        n = nx * ny
        h2_inv = 1.0 / (h * h)

        # Build sparse matrix in CSC format
        # Main diagonal: 4/h²
        # Off-diagonals: -1/h²

        diagonals = [
            -np.ones(n - 1) * h2_inv,      # sub-diagonal
            4 * np.ones(n) * h2_inv,        # main diagonal
            -np.ones(n - 1) * h2_inv,      # super-diagonal
            -np.ones(n - nx) * h2_inv,     # nx below
            -np.ones(n - nx) * h2_inv,     # nx above
        ]

        offsets = [-1, 0, 1, -nx, nx]

        A = diags(diagonals, offsets, format='csc')

        # Sparse LU factorization (not Cholesky, but more robust)
        lu = sparse_linalg.splu(A)

        return SparseFactorization(
            factors=lu,
            method="sparse_lu",
            n_nonzeros=A.nnz,
            bandwidth=nx,
        )

    @staticmethod
    def solve_factored(
        factorization: SparseFactorization,
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve using sparse factorization.

        Args:
            factorization: Result from factor_poisson_2d
            rhs: Right-hand side (flattened)

        Returns:
            Solution vector
        """
        lu = factorization.factors
        return lu.solve(rhs)


def solve_tridiagonal_periodic(
    lower: NDArray[np.float64],
    diag: NDArray[np.float64],
    upper: NDArray[np.float64],
    rhs: NDArray[np.float64],
    corner_lower: float,
    corner_upper: float,
) -> NDArray[np.float64]:
    """
    Solve periodic (cyclic) tridiagonal system.

    System has additional corner elements connecting first and last rows.

    Uses Sherman-Morrison formula to reduce to two standard tridiagonal solves.

    Args:
        lower, diag, upper: Standard tridiagonal diagonals
        rhs: Right-hand side
        corner_lower: A[n-1, 0] element
        corner_upper: A[0, n-1] element

    Returns:
        Solution vector
    """
    n = len(diag)
    solver = TridiagonalSolver()

    # Sherman-Morrison: (A + u v^T) x = b
    # where u = [gamma, 0, ..., 0, corner_lower]^T
    # and v = [1, 0, ..., 0, corner_upper/gamma]^T
    # with gamma = -diag[0]

    gamma = -diag[0]

    # Modified diagonal
    diag_mod = diag.copy()
    diag_mod[0] -= gamma
    diag_mod[n-1] -= corner_lower * corner_upper / gamma

    # Solve A' y = b
    y = solver.solve(lower, diag_mod, upper, rhs)

    # Solve A' z = u
    u = np.zeros(n)
    u[0] = gamma
    u[n-1] = corner_lower
    z = solver.solve(lower, diag_mod, upper, u)

    # Build v
    v = np.zeros(n)
    v[0] = 1.0
    v[n-1] = corner_upper / gamma

    # Sherman-Morrison formula: x = y - (v·y)/(1 + v·z) * z
    vy = np.dot(v, y)
    vz = np.dot(v, z)

    x = y - (vy / (1 + vz)) * z

    return x
