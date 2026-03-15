"""
Tridiagonal Matrix Solvers
==========================

Efficient solvers for tridiagonal linear systems.

The Thomas algorithm (TDMA) provides O(n) complexity
for solving tridiagonal systems, essential for efficient
1D PDE solving with implicit time-stepping.
"""

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver


@dataclass
class ThomasAlgorithm:
    """
    Thomas algorithm (TDMA) for tridiagonal systems.

    Solves Ax = b where A is tridiagonal in O(n) time.

    The algorithm consists of two phases:
    1. Forward elimination: Transform to upper triangular
    2. Back substitution: Solve for x from bottom up

    Example:
        >>> solver = ThomasAlgorithm()
        >>> # Solve: [2 -1  0] [x0]   [1]
        >>> #        [-1 2 -1] [x1] = [0]
        >>> #        [0 -1  2] [x2]   [1]
        >>> lower = np.array([-1.0, -1.0])
        >>> diag = np.array([2.0, 2.0, 2.0])
        >>> upper = np.array([-1.0, -1.0])
        >>> rhs = np.array([1.0, 0.0, 1.0])
        >>> x = solver.solve(lower, diag, upper, rhs)
    """

    def solve(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve tridiagonal system Ax = b using Thomas algorithm.

        Args:
            lower: Sub-diagonal elements (n-1 elements, indices 1 to n-1)
            diag: Main diagonal elements (n elements)
            upper: Super-diagonal elements (n-1 elements, indices 0 to n-2)
            rhs: Right-hand side vector (n elements)

        Returns:
            Solution vector x (n elements)

        Note:
            Input arrays are not modified. The algorithm creates
            working copies internally.
        """
        n = len(diag)

        if n == 0:
            return np.array([], dtype=np.float64)

        if n == 1:
            if abs(diag[0]) < 1e-14:
                raise ValueError("Singular tridiagonal matrix: zero diagonal element")
            return np.array([rhs[0] / diag[0]], dtype=np.float64)

        # Working arrays for forward elimination
        c_prime = np.zeros(n - 1, dtype=np.float64)
        d_prime = np.zeros(n, dtype=np.float64)

        # Scale-relative tolerance for singularity detection
        scale = max(np.abs(diag).max(), np.abs(lower).max(), np.abs(upper).max(), 1.0)
        tol = 1e-14 * scale

        # Forward elimination
        if abs(diag[0]) < tol:
            raise ValueError("Singular or ill-conditioned tridiagonal matrix at row 0")
        c_prime[0] = upper[0] / diag[0]
        d_prime[0] = rhs[0] / diag[0]

        for i in range(1, n - 1):
            denom = diag[i] - lower[i - 1] * c_prime[i - 1]
            if abs(denom) < tol:
                raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {i}")
            c_prime[i] = upper[i] / denom
            d_prime[i] = (rhs[i] - lower[i - 1] * d_prime[i - 1]) / denom

        # Last row
        denom = diag[n - 1] - lower[n - 2] * c_prime[n - 2]
        if abs(denom) < tol:
            raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {n - 1}")
        d_prime[n - 1] = (rhs[n - 1] - lower[n - 2] * d_prime[n - 2]) / denom

        # Back substitution
        x = np.zeros(n, dtype=np.float64)
        x[n - 1] = d_prime[n - 1]

        for i in range(n - 2, -1, -1):
            x[i] = d_prime[i] - c_prime[i] * x[i + 1]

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

        More efficient than calling solve() multiple times
        when the matrix is the same but RHS differs.

        Args:
            lower: Sub-diagonal (n-1 elements)
            diag: Main diagonal (n elements)
            upper: Super-diagonal (n-1 elements)
            rhs: Right-hand side matrix (n, m) for m systems

        Returns:
            Solution matrix (n, m)
        """
        n = len(diag)

        if rhs.ndim == 1:
            return self.solve(lower, diag, upper, rhs)

        m = rhs.shape[1]

        if n == 0:
            return np.array([], dtype=np.float64).reshape(0, m)

        if n == 1:
            if abs(diag[0]) < 1e-14:
                raise ValueError("Singular tridiagonal matrix: zero diagonal element")
            return (rhs / diag[0]).reshape(1, m)

        # Working arrays
        c_prime = np.zeros(n - 1, dtype=np.float64)
        d_prime = np.zeros((n, m), dtype=np.float64)

        # Scale-relative tolerance for singularity detection
        scale = max(np.abs(diag).max(), np.abs(lower).max(), np.abs(upper).max(), 1.0)
        tol = 1e-14 * scale

        # Forward elimination (c_prime is same for all RHS)
        if abs(diag[0]) < tol:
            raise ValueError("Singular or ill-conditioned tridiagonal matrix at row 0")
        c_prime[0] = upper[0] / diag[0]
        d_prime[0, :] = rhs[0, :] / diag[0]

        for i in range(1, n - 1):
            denom = diag[i] - lower[i - 1] * c_prime[i - 1]
            if abs(denom) < tol:
                raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {i}")
            c_prime[i] = upper[i] / denom
            d_prime[i, :] = (rhs[i, :] - lower[i - 1] * d_prime[i - 1, :]) / denom

        # Last row
        denom = diag[n - 1] - lower[n - 2] * c_prime[n - 2]
        if abs(denom) < tol:
            raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {n - 1}")
        d_prime[n - 1, :] = (rhs[n - 1, :] - lower[n - 2] * d_prime[n - 2, :]) / denom

        # Back substitution
        x = np.zeros((n, m), dtype=np.float64)
        x[n - 1, :] = d_prime[n - 1, :]

        for i in range(n - 2, -1, -1):
            x[i, :] = d_prime[i, :] - c_prime[i] * x[i + 1, :]

        return x

    def solve_inplace(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve tridiagonal system, modifying arrays in place.

        More memory-efficient but destroys input arrays.

        Args:
            lower: Sub-diagonal (modified in place)
            diag: Main diagonal (modified in place)
            upper: Super-diagonal (modified in place)
            rhs: Right-hand side (modified in place, becomes solution)

        Returns:
            Solution vector (same array as rhs)
        """
        n = len(diag)

        if n == 0:
            return rhs

        # Scale-relative tolerance for singularity detection
        scale = max(np.abs(diag).max(), np.abs(lower).max() if len(lower) > 0 else 0.0,
                    np.abs(upper).max() if len(upper) > 0 else 0.0, 1.0)
        tol = 1e-14 * scale

        if n == 1:
            if abs(diag[0]) < tol:
                raise ValueError("Singular tridiagonal matrix: zero diagonal element")
            rhs[0] /= diag[0]
            return rhs

        # Forward elimination
        if abs(diag[0]) < tol:
            raise ValueError("Singular or ill-conditioned tridiagonal matrix at row 0")
        upper[0] /= diag[0]
        rhs[0] /= diag[0]

        for i in range(1, n - 1):
            denom = diag[i] - lower[i - 1] * upper[i - 1]
            if abs(denom) < tol:
                raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {i}")
            upper[i] /= denom
            rhs[i] = (rhs[i] - lower[i - 1] * rhs[i - 1]) / denom

        # Last row
        denom = diag[n - 1] - lower[n - 2] * upper[n - 2]
        if abs(denom) < tol:
            raise ValueError(f"Singular or ill-conditioned tridiagonal matrix at row {n - 1}")
        rhs[n - 1] = (rhs[n - 1] - lower[n - 2] * rhs[n - 2]) / denom

        # Back substitution
        for i in range(n - 2, -1, -1):
            rhs[i] -= upper[i] * rhs[i + 1]

        return rhs


@dataclass
class CyclicTridiagonalSolver:
    """
    Solver for cyclic (periodic) tridiagonal systems.

    Useful for periodic boundary conditions.

    The matrix has the form:
    [d0  u0   0  ...  0  l0]
    [l1  d1  u1  ...  0   0]
    [ 0  l2  d2  ... 0    0]
    [... ... ... ... ...  .]
    [u_{n-1} 0 ... l_{n-1} d_{n-1}]
    """

    _thomas: ThomasAlgorithm = None

    def __post_init__(self):
        if self._thomas is None:
            object.__setattr__(self, "_thomas", ThomasAlgorithm())

    def solve(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
        corner_lower: float,
        corner_upper: float,
    ) -> NDArray[np.float64]:
        """
        Solve cyclic tridiagonal system using Sherman-Morrison formula.

        Args:
            lower: Sub-diagonal (n elements, first is corner)
            diag: Main diagonal (n elements)
            upper: Super-diagonal (n elements, last is corner)
            rhs: Right-hand side (n elements)
            corner_lower: Lower-left corner element
            corner_upper: Upper-right corner element

        Returns:
            Solution vector (n elements)
        """
        n = len(diag)

        if n < 3:
            raise ValueError("Cyclic system requires n >= 3")

        # Sherman-Morrison: (A + uv^T)x = b
        # where A is regular tridiagonal and uv^T captures corners

        # Modify diagonal to remove corners
        # gamma should be non-zero; use -diag[0] but guard against near-zero diag[0]
        if abs(diag[0]) < 1e-14:
            # If diag[0] is near-zero, use a different gamma value
            gamma = -1.0
        else:
            gamma = -diag[0]
        diag_mod = diag.copy()
        diag_mod[0] -= gamma
        diag_mod[n - 1] -= corner_lower * corner_upper / gamma

        # Solve Ay = b
        y = self._thomas.solve(lower[1:], diag_mod, upper[:-1], rhs)

        # Solve Az = u where u = [gamma, 0, ..., 0, corner_upper]
        u = np.zeros(n)
        u[0] = gamma
        u[n - 1] = corner_upper
        z = self._thomas.solve(lower[1:], diag_mod, upper[:-1], u)

        # Combine: x = y - (v^T y / (1 + v^T z)) z
        # where v = [1, 0, ..., 0, corner_lower/gamma]
        v_dot_y = y[0] + corner_lower / gamma * y[n - 1]
        v_dot_z = z[0] + corner_lower / gamma * z[n - 1]

        # Guard against singular denominator in Sherman-Morrison formula
        denom = 1 + v_dot_z
        if abs(denom) < 1e-14:
            denom = 1e-14 if denom >= 0 else -1e-14

        x = y - (v_dot_y / denom) * z

        return x


def get_default_tridiagonal_solver() -> ThomasAlgorithm:
    """Get default tridiagonal solver (Thomas algorithm)."""
    return ThomasAlgorithm()
