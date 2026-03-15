"""
Adaptive Mesh Refinement (AMR)
==============================

Implements adaptive mesh refinement for PDEs with local solution features.

Components:
- Error estimators (gradient-based, residual-based, recovery-based)
- Refinement strategies (h-refinement, hierarchical)
- Coarsening criteria
- Patch-based AMR for structured grids
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, Tuple, List, Union
import numpy as np
from numpy.typing import NDArray


class RefinementCriterion(Enum):
    """Criteria for mesh refinement."""
    GRADIENT = "gradient"  # Based on solution gradient
    CURVATURE = "curvature"  # Based on second derivative
    RESIDUAL = "residual"  # Based on PDE residual
    INTERPOLATION = "interpolation"  # Interpolation error estimate
    FEATURE = "feature"  # Feature-based (discontinuities)


class RefinementStrategy(Enum):
    """Refinement strategies."""
    H_REFINEMENT = "h"  # Subdivide cells
    P_REFINEMENT = "p"  # Increase polynomial order
    HP_REFINEMENT = "hp"  # Combined h-p refinement


@dataclass
class RefinementCell:
    """
    A cell in the adaptive mesh.

    Attributes:
        level: Refinement level (0 = coarsest)
        i_min, i_max: Index range in parent grid (y-direction)
        j_min, j_max: Index range in parent grid (x-direction)
        x_min, x_max: Physical x-coordinates
        y_min, y_max: Physical y-coordinates
        is_leaf: Whether this is a leaf cell (not refined)
        children: List of child cells if refined
        error_indicator: Estimated error in this cell
    """
    level: int
    i_min: int
    i_max: int
    j_min: int
    j_max: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    is_leaf: bool = True
    children: List["RefinementCell"] = field(default_factory=list)
    error_indicator: float = 0.0


@dataclass
class AMRGrid:
    """
    Adaptive mesh refinement grid structure.

    Attributes:
        base_nx, base_ny: Base grid dimensions
        x_range, y_range: Physical domain
        max_level: Maximum refinement level
        cells: List of all cells
        leaf_cells: List of leaf (active) cells
        solution: Current solution values
    """
    base_nx: int
    base_ny: int
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    max_level: int = 5
    cells: List[RefinementCell] = field(default_factory=list)
    leaf_cells: List[RefinementCell] = field(default_factory=list)
    solution: Optional[NDArray[np.float64]] = None


class ErrorEstimator:
    """
    Error estimators for adaptive mesh refinement.

    Provides various methods to estimate local discretization error.
    """

    @staticmethod
    def gradient_indicator(
        u: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Gradient-based error indicator.

        Large gradients indicate regions needing refinement.

        Args:
            u: Solution array
            h: Grid spacing

        Returns:
            Error indicator at each point
        """
        ny, nx = u.shape
        indicator = np.zeros_like(u)

        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                # Compute gradient magnitude
                du_dx = (u[i, j+1] - u[i, j-1]) / (2 * h)
                du_dy = (u[i+1, j] - u[i-1, j]) / (2 * h)
                indicator[i, j] = np.sqrt(du_dx**2 + du_dy**2) * h

        return indicator

    @staticmethod
    def curvature_indicator(
        u: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Curvature-based error indicator.

        Based on second derivatives (Laplacian).

        Args:
            u: Solution array
            h: Grid spacing

        Returns:
            Error indicator at each point
        """
        ny, nx = u.shape
        indicator = np.zeros_like(u)
        h2 = h * h

        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                laplacian = (
                    u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1] - 4*u[i, j]
                ) / h2
                indicator[i, j] = abs(laplacian) * h2

        return indicator

    @staticmethod
    def residual_indicator(
        u: NDArray[np.float64],
        f: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Residual-based error indicator.

        For Poisson equation: -Δu = f
        Residual r = f + Δu indicates discretization error.

        Args:
            u: Solution array
            f: Right-hand side
            h: Grid spacing

        Returns:
            Error indicator (scaled residual)
        """
        ny, nx = u.shape
        indicator = np.zeros_like(u)
        h2 = h * h

        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                laplacian = (
                    u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1] - 4*u[i, j]
                ) / h2
                residual = f[i, j] + laplacian
                indicator[i, j] = abs(residual) * h2

        return indicator

    @staticmethod
    def interpolation_error(
        u_fine: NDArray[np.float64],
        u_coarse: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Interpolation error indicator.

        Compares fine grid solution to interpolated coarse grid solution.

        Args:
            u_fine: Fine grid solution
            u_coarse: Coarse grid solution (will be interpolated)

        Returns:
            Error indicator on fine grid
        """
        # Interpolate coarse to fine
        ny_fine, nx_fine = u_fine.shape
        ny_coarse, nx_coarse = u_coarse.shape

        u_interp = np.zeros_like(u_fine)

        # Bilinear interpolation from coarse to fine
        for i in range(ny_fine):
            for j in range(nx_fine):
                # Map to coarse grid coordinates
                i_c = i * (ny_coarse - 1) / (ny_fine - 1)
                j_c = j * (nx_coarse - 1) / (nx_fine - 1)

                i0 = int(np.floor(i_c))
                j0 = int(np.floor(j_c))
                i1 = min(i0 + 1, ny_coarse - 1)
                j1 = min(j0 + 1, nx_coarse - 1)

                di = i_c - i0
                dj = j_c - j0

                u_interp[i, j] = (
                    (1 - di) * (1 - dj) * u_coarse[i0, j0] +
                    (1 - di) * dj * u_coarse[i0, j1] +
                    di * (1 - dj) * u_coarse[i1, j0] +
                    di * dj * u_coarse[i1, j1]
                )

        return np.abs(u_fine - u_interp)

    @staticmethod
    def zienkiewicz_zhu(
        u: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Zienkiewicz-Zhu recovery-based error estimator.

        Recovers a smoother gradient field and compares to FD gradient.

        Args:
            u: Solution array
            h: Grid spacing

        Returns:
            Error indicator
        """
        ny, nx = u.shape

        # Compute FD gradient
        grad_x = np.zeros_like(u)
        grad_y = np.zeros_like(u)

        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                grad_x[i, j] = (u[i, j+1] - u[i, j-1]) / (2 * h)
                grad_y[i, j] = (u[i+1, j] - u[i-1, j]) / (2 * h)

        # Recover smoother gradient using averaging
        grad_x_smooth = np.zeros_like(grad_x)
        grad_y_smooth = np.zeros_like(grad_y)

        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                # Average over 9-point stencil
                count = 0
                gx_sum = 0.0
                gy_sum = 0.0
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        if 0 <= i + di < ny and 0 <= j + dj < nx:
                            gx_sum += grad_x[i + di, j + dj]
                            gy_sum += grad_y[i + di, j + dj]
                            count += 1
                grad_x_smooth[i, j] = gx_sum / count
                grad_y_smooth[i, j] = gy_sum / count

        # Error is difference between recovered and FD gradient
        indicator = np.sqrt(
            (grad_x - grad_x_smooth)**2 + (grad_y - grad_y_smooth)**2
        ) * h

        return indicator


class AdaptiveMeshRefinement:
    """
    Adaptive Mesh Refinement manager.

    Manages the refinement and coarsening of a mesh based on
    error indicators.

    Example:
        >>> amr = AdaptiveMeshRefinement(
        ...     base_nx=32, base_ny=32,
        ...     x_range=(0, 1), y_range=(0, 1),
        ...     max_level=4
        ... )
        >>> # Solve on initial grid
        >>> u = solve_poisson(amr.get_grid(), f)
        >>> # Refine based on error
        >>> amr.adapt(u, ErrorEstimator.gradient_indicator)
        >>> # Get refined grid points
        >>> x, y = amr.get_coordinates()
    """

    def __init__(
        self,
        base_nx: int,
        base_ny: int,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        max_level: int = 5,
        refine_threshold: float = 0.5,
        coarsen_threshold: float = 0.1,
    ):
        """
        Initialize AMR.

        Args:
            base_nx, base_ny: Base grid dimensions
            x_range, y_range: Physical domain
            max_level: Maximum refinement level
            refine_threshold: Refine if indicator > threshold * max_indicator
            coarsen_threshold: Coarsen if indicator < threshold * max_indicator
        """
        self.base_nx = base_nx
        self.base_ny = base_ny
        self.x_range = x_range
        self.y_range = y_range
        self.max_level = max_level
        self.refine_threshold = refine_threshold
        self.coarsen_threshold = coarsen_threshold

        # Initialize with base grid
        self._initialize_base_grid()

    def _initialize_base_grid(self):
        """Create initial base grid structure."""
        hx = (self.x_range[1] - self.x_range[0]) / self.base_nx
        hy = (self.y_range[1] - self.y_range[0]) / self.base_ny

        self.cells = []
        self.leaf_cells = []

        # Create base level cells
        for i in range(self.base_ny):
            for j in range(self.base_nx):
                cell = RefinementCell(
                    level=0,
                    i_min=i, i_max=i+1,
                    j_min=j, j_max=j+1,
                    x_min=self.x_range[0] + j * hx,
                    x_max=self.x_range[0] + (j + 1) * hx,
                    y_min=self.y_range[0] + i * hy,
                    y_max=self.y_range[0] + (i + 1) * hy,
                    is_leaf=True,
                )
                self.cells.append(cell)
                self.leaf_cells.append(cell)

    def get_grid_spacing(self, level: int = 0) -> Tuple[float, float]:
        """Get grid spacing at given refinement level."""
        hx = (self.x_range[1] - self.x_range[0]) / (self.base_nx * 2**level)
        hy = (self.y_range[1] - self.y_range[0]) / (self.base_ny * 2**level)
        return hx, hy

    def get_finest_level(self) -> int:
        """Get the finest refinement level in the grid."""
        if not self.leaf_cells:
            return 0
        return max(cell.level for cell in self.leaf_cells)

    def adapt(
        self,
        u: NDArray[np.float64],
        h: float,
        criterion: RefinementCriterion = RefinementCriterion.GRADIENT,
        f: Optional[NDArray[np.float64]] = None,
    ) -> Tuple[List[RefinementCell], List[RefinementCell]]:
        """
        Adapt mesh based on error indicator.

        Args:
            u: Current solution
            h: Grid spacing
            criterion: Refinement criterion
            f: Right-hand side (for residual criterion)

        Returns:
            (cells_to_refine, cells_to_coarsen)
        """
        # Compute error indicator
        if criterion == RefinementCriterion.GRADIENT:
            indicator = ErrorEstimator.gradient_indicator(u, h)
        elif criterion == RefinementCriterion.CURVATURE:
            indicator = ErrorEstimator.curvature_indicator(u, h)
        elif criterion == RefinementCriterion.RESIDUAL:
            if f is None:
                raise ValueError("RHS f required for residual criterion")
            indicator = ErrorEstimator.residual_indicator(u, f, h)
        else:
            indicator = ErrorEstimator.gradient_indicator(u, h)

        max_indicator = np.max(indicator)
        if max_indicator < 1e-15:
            return [], []

        # Determine cells to refine/coarsen
        cells_to_refine = []
        cells_to_coarsen = []

        for cell in self.leaf_cells:
            # Get average indicator in cell
            i_slice = slice(cell.i_min, cell.i_max + 1)
            j_slice = slice(cell.j_min, cell.j_max + 1)

            if (cell.i_max < indicator.shape[0] and
                cell.j_max < indicator.shape[1]):
                cell_indicator = np.mean(indicator[i_slice, j_slice])
                cell.error_indicator = cell_indicator

                if (cell_indicator > self.refine_threshold * max_indicator and
                    cell.level < self.max_level):
                    cells_to_refine.append(cell)
                elif (cell_indicator < self.coarsen_threshold * max_indicator and
                      cell.level > 0):
                    cells_to_coarsen.append(cell)

        return cells_to_refine, cells_to_coarsen

    def refine_cell(self, cell: RefinementCell) -> List[RefinementCell]:
        """
        Refine a cell into four children (2D).

        Args:
            cell: Cell to refine

        Returns:
            List of four new child cells
        """
        if not cell.is_leaf:
            return cell.children

        if cell.level >= self.max_level:
            return []

        cell.is_leaf = False
        self.leaf_cells.remove(cell)

        # Create four children
        x_mid = (cell.x_min + cell.x_max) / 2
        y_mid = (cell.y_min + cell.y_max) / 2
        i_mid = (cell.i_min + cell.i_max) // 2
        j_mid = (cell.j_min + cell.j_max) // 2

        children = [
            RefinementCell(
                level=cell.level + 1,
                i_min=cell.i_min, i_max=i_mid,
                j_min=cell.j_min, j_max=j_mid,
                x_min=cell.x_min, x_max=x_mid,
                y_min=cell.y_min, y_max=y_mid,
            ),
            RefinementCell(
                level=cell.level + 1,
                i_min=cell.i_min, i_max=i_mid,
                j_min=j_mid, j_max=cell.j_max,
                x_min=x_mid, x_max=cell.x_max,
                y_min=cell.y_min, y_max=y_mid,
            ),
            RefinementCell(
                level=cell.level + 1,
                i_min=i_mid, i_max=cell.i_max,
                j_min=cell.j_min, j_max=j_mid,
                x_min=cell.x_min, x_max=x_mid,
                y_min=y_mid, y_max=cell.y_max,
            ),
            RefinementCell(
                level=cell.level + 1,
                i_min=i_mid, i_max=cell.i_max,
                j_min=j_mid, j_max=cell.j_max,
                x_min=x_mid, x_max=cell.x_max,
                y_min=y_mid, y_max=cell.y_max,
            ),
        ]

        cell.children = children
        self.cells.extend(children)
        self.leaf_cells.extend(children)

        return children

    def refine_cells(
        self,
        cells: List[RefinementCell],
    ) -> List[RefinementCell]:
        """
        Refine multiple cells.

        Args:
            cells: Cells to refine

        Returns:
            All new child cells created
        """
        all_children = []
        for cell in cells:
            children = self.refine_cell(cell)
            all_children.extend(children)
        return all_children

    def get_composite_grid(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Get coordinates for all leaf cells.

        Returns:
            (x_coords, y_coords) as 1D arrays for scattered data
        """
        x_list = []
        y_list = []

        for cell in self.leaf_cells:
            hx, hy = self.get_grid_spacing(cell.level)
            x = np.linspace(cell.x_min, cell.x_max, 3)  # 3 points per cell
            y = np.linspace(cell.y_min, cell.y_max, 3)
            for yi in y:
                for xi in x:
                    x_list.append(xi)
                    y_list.append(yi)

        return np.array(x_list), np.array(y_list)

    def summary(self) -> str:
        """Return summary of current grid state."""
        level_counts = {}
        for cell in self.leaf_cells:
            level_counts[cell.level] = level_counts.get(cell.level, 0) + 1

        lines = [
            f"AMR Grid Summary:",
            f"  Base grid: {self.base_nx} x {self.base_ny}",
            f"  Total cells: {len(self.cells)}",
            f"  Leaf cells: {len(self.leaf_cells)}",
            f"  Level distribution:",
        ]
        for level in sorted(level_counts.keys()):
            lines.append(f"    Level {level}: {level_counts[level]} cells")

        return "\n".join(lines)


def create_refined_grid(
    nx: int,
    ny: int,
    refine_region: Callable[[float, float], bool],
    x_range: Tuple[float, float] = (0, 1),
    y_range: Tuple[float, float] = (0, 1),
    n_levels: int = 2,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Create a locally refined grid based on a region function.

    Args:
        nx, ny: Base grid dimensions
        refine_region: Function(x, y) -> bool indicating refinement regions
        x_range, y_range: Domain
        n_levels: Number of refinement levels

    Returns:
        (x, y, spacing) - coordinates and local grid spacing
    """
    # Start with base grid
    hx_base = (x_range[1] - x_range[0]) / nx
    hy_base = (y_range[1] - y_range[0]) / ny

    points = []

    # Generate points with local refinement
    for i in range(ny + 1):
        for j in range(nx + 1):
            x = x_range[0] + j * hx_base
            y = y_range[0] + i * hy_base

            if refine_region(x, y):
                # Add refined points
                for level in range(n_levels):
                    factor = 2 ** (level + 1)
                    hx_fine = hx_base / factor
                    hy_fine = hy_base / factor
                    for di in range(-1, 2):
                        for dj in range(-1, 2):
                            xf = x + dj * hx_fine / 2
                            yf = y + di * hy_fine / 2
                            if (x_range[0] <= xf <= x_range[1] and
                                y_range[0] <= yf <= y_range[1]):
                                h = min(hx_fine, hy_fine)
                                points.append((xf, yf, h))
            else:
                points.append((x, y, min(hx_base, hy_base)))

    # Remove duplicates
    points = list(set(points))
    points.sort(key=lambda p: (p[1], p[0]))

    x_arr = np.array([p[0] for p in points])
    y_arr = np.array([p[1] for p in points])
    h_arr = np.array([p[2] for p in points])

    return x_arr, y_arr, h_arr
