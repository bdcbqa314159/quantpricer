"""
Multigrid Solvers for Elliptic PDEs
===================================

Implements geometric multigrid methods for solving elliptic PDEs
such as Poisson and diffusion equations.

Multigrid achieves O(n) complexity by using a hierarchy of grids
to efficiently eliminate errors at all frequencies.

Components:
- Smoothers: Jacobi, Gauss-Seidel, Red-Black Gauss-Seidel
- Transfer operators: Restriction, Prolongation
- Cycle types: V-cycle, W-cycle, Full Multigrid (FMG)
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray


class SmootherType(Enum):
    """Smoother types for multigrid."""
    JACOBI = "jacobi"
    GAUSS_SEIDEL = "gauss_seidel"
    RED_BLACK_GS = "red_black_gs"
    SOR = "sor"  # Successive Over-Relaxation


class CycleType(Enum):
    """Multigrid cycle types."""
    V_CYCLE = "v_cycle"
    W_CYCLE = "w_cycle"
    F_CYCLE = "f_cycle"


@dataclass
class MultigridResult:
    """
    Result from multigrid solver.

    Attributes:
        solution: Solution array
        residual_norm: Final residual norm
        iterations: Number of iterations performed
        converged: Whether solver converged
        residual_history: Residual norm at each iteration
    """
    solution: NDArray[np.float64]
    residual_norm: float
    iterations: int
    converged: bool
    residual_history: List[float] = field(default_factory=list)


class Smoother:
    """
    Smoothers for multigrid.

    Smoothers reduce high-frequency error components, preparing
    the residual for coarse-grid correction.
    """

    def __init__(
        self,
        smoother_type: SmootherType = SmootherType.GAUSS_SEIDEL,
        omega: float = 1.0,
    ):
        """
        Initialize smoother.

        Args:
            smoother_type: Type of smoother
            omega: Relaxation parameter (for SOR/weighted Jacobi).
                   Must be in (0, 2) for convergence.
        """
        if omega <= 0 or omega >= 2:
            raise ValueError(
                f"Relaxation parameter omega must be in (0, 2) for convergence, "
                f"got {omega}. omega=1 gives Gauss-Seidel, omega>1 is over-relaxation, "
                f"omega<1 is under-relaxation."
            )
        self.smoother_type = smoother_type
        self.omega = omega

    def smooth(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        n_sweeps: int = 2,
    ) -> NDArray[np.float64]:
        """
        Apply smoothing sweeps for 2D Poisson equation.

        Solves: -Δu = f with Dirichlet BC (u=0 on boundary)

        Args:
            u: Current solution estimate (modified in place)
            f: Right-hand side
            h: Grid spacing
            n_sweeps: Number of smoothing sweeps

        Returns:
            Smoothed solution
        """
        if self.smoother_type == SmootherType.JACOBI:
            return self._jacobi_smooth(u, f, h, n_sweeps)
        elif self.smoother_type == SmootherType.GAUSS_SEIDEL:
            return self._gauss_seidel_smooth(u, f, h, n_sweeps)
        elif self.smoother_type == SmootherType.RED_BLACK_GS:
            return self._red_black_smooth(u, f, h, n_sweeps)
        elif self.smoother_type == SmootherType.SOR:
            return self._sor_smooth(u, f, h, n_sweeps)
        else:
            raise ValueError(f"Unknown smoother type: {self.smoother_type}")

    def _jacobi_smooth(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        n_sweeps: int,
    ) -> NDArray[np.float64]:
        """Weighted Jacobi smoother."""
        h2 = h * h
        ny, nx = u.shape

        for _ in range(n_sweeps):
            u_old = u.copy()
            for i in range(1, ny - 1):
                for j in range(1, nx - 1):
                    u_new = 0.25 * (
                        u_old[i-1, j] + u_old[i+1, j] +
                        u_old[i, j-1] + u_old[i, j+1] +
                        h2 * f[i, j]
                    )
                    u[i, j] = (1 - self.omega) * u_old[i, j] + self.omega * u_new

        return u

    def _gauss_seidel_smooth(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        n_sweeps: int,
    ) -> NDArray[np.float64]:
        """Gauss-Seidel smoother (lexicographic ordering)."""
        h2 = h * h
        ny, nx = u.shape

        for _ in range(n_sweeps):
            for i in range(1, ny - 1):
                for j in range(1, nx - 1):
                    u[i, j] = 0.25 * (
                        u[i-1, j] + u[i+1, j] +
                        u[i, j-1] + u[i, j+1] +
                        h2 * f[i, j]
                    )

        return u

    def _red_black_smooth(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        n_sweeps: int,
    ) -> NDArray[np.float64]:
        """Red-Black Gauss-Seidel smoother (better parallelization)."""
        h2 = h * h
        ny, nx = u.shape

        for _ in range(n_sweeps):
            # Red points (i + j even)
            for i in range(1, ny - 1):
                for j in range(1, nx - 1):
                    if (i + j) % 2 == 0:
                        u[i, j] = 0.25 * (
                            u[i-1, j] + u[i+1, j] +
                            u[i, j-1] + u[i, j+1] +
                            h2 * f[i, j]
                        )

            # Black points (i + j odd)
            for i in range(1, ny - 1):
                for j in range(1, nx - 1):
                    if (i + j) % 2 == 1:
                        u[i, j] = 0.25 * (
                            u[i-1, j] + u[i+1, j] +
                            u[i, j-1] + u[i, j+1] +
                            h2 * f[i, j]
                        )

        return u

    def _sor_smooth(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        n_sweeps: int,
    ) -> NDArray[np.float64]:
        """Successive Over-Relaxation smoother."""
        h2 = h * h
        ny, nx = u.shape

        for _ in range(n_sweeps):
            for i in range(1, ny - 1):
                for j in range(1, nx - 1):
                    u_gs = 0.25 * (
                        u[i-1, j] + u[i+1, j] +
                        u[i, j-1] + u[i, j+1] +
                        h2 * f[i, j]
                    )
                    u[i, j] = (1 - self.omega) * u[i, j] + self.omega * u_gs

        return u


class TransferOperators:
    """
    Inter-grid transfer operators for multigrid.

    Restriction: Fine grid → Coarse grid (aggregate information)
    Prolongation: Coarse grid → Fine grid (interpolate correction)
    """

    @staticmethod
    def restrict_full_weighting(u_fine: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Full weighting restriction (2D).

        Uses stencil:
        [1  2  1]     1
        [2  4  2] × ----
        [1  2  1]    16

        Args:
            u_fine: Fine grid solution

        Returns:
            Coarse grid solution
        """
        ny_fine, nx_fine = u_fine.shape
        ny_coarse = (ny_fine - 1) // 2 + 1
        nx_coarse = (nx_fine - 1) // 2 + 1

        u_coarse = np.zeros((ny_coarse, nx_coarse))

        # Interior points with full weighting
        for i in range(1, ny_coarse - 1):
            for j in range(1, nx_coarse - 1):
                i_fine = 2 * i
                j_fine = 2 * j
                u_coarse[i, j] = (
                    4 * u_fine[i_fine, j_fine] +
                    2 * (u_fine[i_fine-1, j_fine] + u_fine[i_fine+1, j_fine] +
                         u_fine[i_fine, j_fine-1] + u_fine[i_fine, j_fine+1]) +
                    (u_fine[i_fine-1, j_fine-1] + u_fine[i_fine-1, j_fine+1] +
                     u_fine[i_fine+1, j_fine-1] + u_fine[i_fine+1, j_fine+1])
                ) / 16.0

        # Boundary points (direct injection)
        u_coarse[0, :] = u_fine[0, ::2][:nx_coarse]
        u_coarse[-1, :] = u_fine[-1, ::2][:nx_coarse]
        u_coarse[:, 0] = u_fine[::2, 0][:ny_coarse]
        u_coarse[:, -1] = u_fine[::2, -1][:ny_coarse]

        return u_coarse

    @staticmethod
    def restrict_injection(u_fine: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Simple injection restriction (2D).

        Takes every other point.

        Args:
            u_fine: Fine grid solution

        Returns:
            Coarse grid solution
        """
        return u_fine[::2, ::2].copy()

    @staticmethod
    def prolong_bilinear(u_coarse: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Bilinear prolongation (2D).

        Interpolates coarse grid values to fine grid.

        Args:
            u_coarse: Coarse grid solution

        Returns:
            Fine grid solution
        """
        ny_coarse, nx_coarse = u_coarse.shape
        ny_fine = 2 * (ny_coarse - 1) + 1
        nx_fine = 2 * (nx_coarse - 1) + 1

        u_fine = np.zeros((ny_fine, nx_fine))

        # Coarse grid points (direct copy)
        u_fine[::2, ::2] = u_coarse

        # Horizontal interpolation (odd j, even i)
        for i in range(0, ny_fine, 2):
            for j in range(1, nx_fine, 2):
                i_coarse = i // 2
                j_coarse = j // 2
                if j_coarse + 1 < nx_coarse:
                    u_fine[i, j] = 0.5 * (u_coarse[i_coarse, j_coarse] +
                                           u_coarse[i_coarse, j_coarse + 1])

        # Vertical interpolation (even j, odd i)
        for i in range(1, ny_fine, 2):
            for j in range(0, nx_fine, 2):
                i_coarse = i // 2
                j_coarse = j // 2
                if i_coarse + 1 < ny_coarse:
                    u_fine[i, j] = 0.5 * (u_coarse[i_coarse, j_coarse] +
                                           u_coarse[i_coarse + 1, j_coarse])

        # Center points (odd i, odd j)
        for i in range(1, ny_fine, 2):
            for j in range(1, nx_fine, 2):
                i_coarse = i // 2
                j_coarse = j // 2
                if i_coarse + 1 < ny_coarse and j_coarse + 1 < nx_coarse:
                    u_fine[i, j] = 0.25 * (
                        u_coarse[i_coarse, j_coarse] +
                        u_coarse[i_coarse + 1, j_coarse] +
                        u_coarse[i_coarse, j_coarse + 1] +
                        u_coarse[i_coarse + 1, j_coarse + 1]
                    )

        return u_fine


def compute_residual(
    u: NDArray[np.float64],
    f: NDArray[np.float64],
    h: float,
) -> NDArray[np.float64]:
    """
    Compute residual r = f - Au for 2D Poisson equation.

    A is the 5-point Laplacian stencil: -Δu = f

    Args:
        u: Current solution
        f: Right-hand side
        h: Grid spacing

    Returns:
        Residual array
    """
    ny, nx = u.shape
    r = np.zeros_like(u)
    h2_inv = 1.0 / (h * h)

    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            laplacian = h2_inv * (
                u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1] - 4 * u[i, j]
            )
            r[i, j] = f[i, j] + laplacian  # -Δu = f, so r = f - (-Δu)

    return r


class MultigridSolver:
    """
    Geometric Multigrid Solver for 2D Poisson equation.

    Solves: -Δu = f with Dirichlet boundary conditions

    Uses a hierarchy of grids to efficiently eliminate errors
    at all frequencies, achieving O(n) complexity.

    Example:
        >>> solver = MultigridSolver(n_levels=5)
        >>> # Solve -Δu = f on [0,1]² with u=0 on boundary
        >>> result = solver.solve(f, h=1/64)
        >>> print(f"Converged in {result.iterations} iterations")
    """

    def __init__(
        self,
        n_levels: int = 5,
        smoother_type: SmootherType = SmootherType.GAUSS_SEIDEL,
        cycle_type: CycleType = CycleType.V_CYCLE,
        pre_smoothing: int = 2,
        post_smoothing: int = 2,
        omega: float = 1.0,
    ):
        """
        Initialize multigrid solver.

        Args:
            n_levels: Number of grid levels
            smoother_type: Type of smoother to use
            cycle_type: Type of multigrid cycle
            pre_smoothing: Number of pre-smoothing sweeps
            post_smoothing: Number of post-smoothing sweeps
            omega: Relaxation parameter for smoother
        """
        self.n_levels = n_levels
        self.cycle_type = cycle_type
        self.pre_smoothing = pre_smoothing
        self.post_smoothing = post_smoothing
        self.smoother = Smoother(smoother_type, omega)
        self.transfer = TransferOperators()

    def solve(
        self,
        f: NDArray[np.float64],
        h: float,
        u0: Optional[NDArray[np.float64]] = None,
        tol: float = 1e-10,
        max_iter: int = 100,
    ) -> MultigridResult:
        """
        Solve the Poisson equation using multigrid.

        Args:
            f: Right-hand side (includes boundary values as zeros)
            h: Fine grid spacing
            u0: Initial guess (zeros if not provided)
            tol: Convergence tolerance (relative residual)
            max_iter: Maximum iterations

        Returns:
            MultigridResult with solution and convergence info
        """
        if u0 is None:
            u = np.zeros_like(f)
        else:
            u = u0.copy()

        # Compute initial residual norm
        r = compute_residual(u, f, h)
        r0_norm = np.linalg.norm(r)
        if r0_norm < 1e-15:
            return MultigridResult(
                solution=u,
                residual_norm=r0_norm,
                iterations=0,
                converged=True,
                residual_history=[r0_norm],
            )

        residual_history = [r0_norm]

        for iteration in range(max_iter):
            # Apply one multigrid cycle
            u = self._mg_cycle(u, f, h, level=0)

            # Compute new residual
            r = compute_residual(u, f, h)
            r_norm = np.linalg.norm(r)
            residual_history.append(r_norm)

            # Check convergence
            if r_norm < tol * r0_norm:
                return MultigridResult(
                    solution=u,
                    residual_norm=r_norm,
                    iterations=iteration + 1,
                    converged=True,
                    residual_history=residual_history,
                )

        return MultigridResult(
            solution=u,
            residual_norm=r_norm,
            iterations=max_iter,
            converged=False,
            residual_history=residual_history,
        )

    def _mg_cycle(
        self,
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
        level: int,
    ) -> NDArray[np.float64]:
        """
        Apply one multigrid cycle.

        Args:
            u: Current solution at this level
            f: Right-hand side at this level
            h: Grid spacing at this level
            level: Current level (0 = finest)

        Returns:
            Updated solution
        """
        # Coarsest level - solve directly
        if level == self.n_levels - 1 or min(u.shape) <= 3:
            # Direct solve with many smoothing iterations
            return self.smoother.smooth(u, f, h, n_sweeps=50)

        # Pre-smoothing
        u = self.smoother.smooth(u, f, h, self.pre_smoothing)

        # Compute residual
        r = compute_residual(u, f, h)

        # Restrict residual to coarse grid
        r_coarse = self.transfer.restrict_full_weighting(r)
        h_coarse = 2 * h

        # Initialize coarse grid correction to zero
        e_coarse = np.zeros_like(r_coarse)

        # Recursive call(s)
        if self.cycle_type == CycleType.V_CYCLE:
            e_coarse = self._mg_cycle(e_coarse, r_coarse, h_coarse, level + 1)
        elif self.cycle_type == CycleType.W_CYCLE:
            e_coarse = self._mg_cycle(e_coarse, r_coarse, h_coarse, level + 1)
            e_coarse = self._mg_cycle(e_coarse, r_coarse, h_coarse, level + 1)
        elif self.cycle_type == CycleType.F_CYCLE:
            # F-cycle: V-cycle followed by another recursive call
            e_coarse = self._mg_cycle(e_coarse, r_coarse, h_coarse, level + 1)
            if level < self.n_levels - 2:
                e_coarse = self._mg_cycle(e_coarse, r_coarse, h_coarse, level + 1)

        # Prolongate correction to fine grid
        e_fine = self.transfer.prolong_bilinear(e_coarse)

        # Ensure shapes match (handle boundary)
        if e_fine.shape != u.shape:
            e_fine_full = np.zeros_like(u)
            min_ny = min(e_fine.shape[0], u.shape[0])
            min_nx = min(e_fine.shape[1], u.shape[1])
            e_fine_full[:min_ny, :min_nx] = e_fine[:min_ny, :min_nx]
            e_fine = e_fine_full

        # Add correction
        u = u + e_fine

        # Post-smoothing
        u = self.smoother.smooth(u, f, h, self.post_smoothing)

        return u


class FullMultigrid:
    """
    Full Multigrid (FMG) solver.

    FMG provides a better initial guess by solving on progressively
    finer grids, achieving discretization-level accuracy in O(n) work.

    The FMG algorithm:

    1. Restrict f to all coarse levels
    2. Solve on coarsest level
    3. For each finer level:

       a. Prolongate coarse solution as initial guess
       b. Apply V-cycles to converge

    Example::

        >>> fmg = FullMultigrid(n_levels=5)
        >>> result = fmg.solve(f, h=1/64)
    """

    def __init__(
        self,
        n_levels: int = 5,
        smoother_type: SmootherType = SmootherType.GAUSS_SEIDEL,
        cycles_per_level: int = 1,
        pre_smoothing: int = 2,
        post_smoothing: int = 2,
    ):
        """
        Initialize FMG solver.

        Args:
            n_levels: Number of grid levels
            smoother_type: Type of smoother
            cycles_per_level: V-cycles per level (usually 1-2)
            pre_smoothing: Pre-smoothing sweeps
            post_smoothing: Post-smoothing sweeps
        """
        self.n_levels = n_levels
        self.cycles_per_level = cycles_per_level
        self.mg_solver = MultigridSolver(
            n_levels=n_levels,
            smoother_type=smoother_type,
            cycle_type=CycleType.V_CYCLE,
            pre_smoothing=pre_smoothing,
            post_smoothing=post_smoothing,
        )
        self.transfer = TransferOperators()

    def solve(
        self,
        f: NDArray[np.float64],
        h: float,
    ) -> MultigridResult:
        """
        Solve using Full Multigrid.

        Args:
            f: Right-hand side on finest grid
            h: Fine grid spacing

        Returns:
            MultigridResult with solution
        """
        # Build hierarchy of right-hand sides
        f_levels = [f]
        h_levels = [h]

        current_f = f
        current_h = h
        for _ in range(self.n_levels - 1):
            if min(current_f.shape) <= 3:
                break
            current_f = self.transfer.restrict_full_weighting(current_f)
            current_h = 2 * current_h
            f_levels.append(current_f)
            h_levels.append(current_h)

        # Solve on coarsest level
        u = np.zeros_like(f_levels[-1])
        u = self.mg_solver.smoother.smooth(u, f_levels[-1], h_levels[-1], n_sweeps=50)

        # Work up through levels
        for level in range(len(f_levels) - 2, -1, -1):
            # Prolongate to finer level
            u = self.transfer.prolong_bilinear(u)

            # Ensure correct size
            target_shape = f_levels[level].shape
            if u.shape != target_shape:
                u_new = np.zeros(target_shape)
                min_ny = min(u.shape[0], target_shape[0])
                min_nx = min(u.shape[1], target_shape[1])
                u_new[:min_ny, :min_nx] = u[:min_ny, :min_nx]
                u = u_new

            # Apply V-cycles
            for _ in range(self.cycles_per_level):
                u = self.mg_solver._mg_cycle(u, f_levels[level], h_levels[level], 0)

        # Final residual
        r = compute_residual(u, f, h)
        r_norm = np.linalg.norm(r)

        return MultigridResult(
            solution=u,
            residual_norm=r_norm,
            iterations=self.cycles_per_level * len(f_levels),
            converged=True,
            residual_history=[r_norm],
        )


def create_poisson_rhs(
    n: int,
    source_func: Callable[[float, float], float],
) -> Tuple[NDArray[np.float64], float]:
    """
    Create right-hand side for Poisson equation on [0,1]².

    Args:
        n: Number of interior points per dimension
        source_func: Source function f(x, y)

    Returns:
        (rhs array including boundary, grid spacing h)
    """
    h = 1.0 / (n + 1)
    f = np.zeros((n + 2, n + 2))

    for i in range(1, n + 1):
        y = i * h
        for j in range(1, n + 1):
            x = j * h
            f[i, j] = source_func(x, y)

    return f, h
