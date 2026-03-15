"""
Finite Element Mesh
===================

1D mesh infrastructure for finite element methods.

Provides:
- Uniform meshes
- Refined meshes (concentrated near a point)
- Adaptive refinement based on solution gradient
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np
from numpy.typing import NDArray


@dataclass
class Mesh1D:
    """
    1D finite element mesh.

    A mesh consists of nodes (vertices) and elements (intervals).
    For a mesh with n nodes, there are n-1 elements.

    Attributes:
        nodes: Array of node positions (sorted)
        n_nodes: Number of nodes
        n_elements: Number of elements (n_nodes - 1)

    Example:
        >>> mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        >>> mesh.n_nodes
        3
        >>> mesh.n_elements
        2
        >>> mesh.element_sizes()
        array([0.5, 0.5])
    """

    nodes: NDArray[np.float64]

    def __post_init__(self):
        """Validate and sort nodes."""
        self.nodes = np.sort(np.asarray(self.nodes, dtype=np.float64))
        if len(self.nodes) < 2:
            raise ValueError("Mesh must have at least 2 nodes")

    @property
    def n_nodes(self) -> int:
        """Number of nodes in mesh."""
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        """Number of elements (intervals)."""
        return self.n_nodes - 1

    @property
    def x_min(self) -> float:
        """Left boundary."""
        return float(self.nodes[0])

    @property
    def x_max(self) -> float:
        """Right boundary."""
        return float(self.nodes[-1])

    def element_sizes(self) -> NDArray[np.float64]:
        """Return array of element sizes (h_e for each element)."""
        return np.diff(self.nodes)

    def element_nodes(self, element_idx: int) -> tuple[float, float]:
        """Return (left, right) node positions for element."""
        return float(self.nodes[element_idx]), float(self.nodes[element_idx + 1])

    def element_size(self, element_idx: int) -> float:
        """Return size of element."""
        return float(self.nodes[element_idx + 1] - self.nodes[element_idx])

    def find_element(self, x: float) -> int:
        """
        Find element containing point x.

        Returns element index such that nodes[idx] <= x <= nodes[idx+1].
        """
        if x <= self.nodes[0]:
            return 0
        if x >= self.nodes[-1]:
            return self.n_elements - 1
        return int(np.searchsorted(self.nodes, x, side="right") - 1)

    def refine(self, element_indices: Optional[Sequence[int]] = None) -> "Mesh1D":
        """
        Refine mesh by bisecting specified elements.

        Args:
            element_indices: Elements to refine. If None, refine all.

        Returns:
            New refined mesh.
        """
        if element_indices is None:
            element_indices = range(self.n_elements)

        # Compute midpoints of elements to refine
        new_nodes = list(self.nodes)
        for idx in sorted(element_indices, reverse=True):
            left, right = self.element_nodes(idx)
            mid = 0.5 * (left + right)
            # Insert midpoint
            insert_pos = idx + 1
            new_nodes.insert(insert_pos, mid)

        return Mesh1D(nodes=np.array(new_nodes))

    def refine_near(
        self,
        x_center: float,
        width: float,
        n_refinements: int = 1,
    ) -> "Mesh1D":
        """
        Refine elements near a point.

        Useful for concentrating nodes near strike or barrier.

        Args:
            x_center: Center point for refinement
            width: Refine elements within this distance of x_center
            n_refinements: Number of refinement passes

        Returns:
            New refined mesh.
        """
        mesh = self
        for _ in range(n_refinements):
            # Find elements to refine
            elements_to_refine = []
            for i in range(mesh.n_elements):
                left, right = mesh.element_nodes(i)
                # Check if element overlaps refinement region
                if right >= x_center - width and left <= x_center + width:
                    elements_to_refine.append(i)
            mesh = mesh.refine(elements_to_refine)
        return mesh


def create_uniform_mesh(
    x_min: float,
    x_max: float,
    n_elements: int,
) -> Mesh1D:
    """
    Create uniform mesh with equal element sizes.

    Args:
        x_min: Left boundary
        x_max: Right boundary
        n_elements: Number of elements

    Returns:
        Uniform mesh with n_elements + 1 nodes.
    """
    nodes = np.linspace(x_min, x_max, n_elements + 1)
    return Mesh1D(nodes=nodes)


def create_refined_mesh(
    x_min: float,
    x_max: float,
    x_center: float,
    n_elements: int,
    concentration: float = 0.5,
) -> Mesh1D:
    """
    Create mesh refined near a center point.

    Uses sinh transformation to concentrate nodes.

    Args:
        x_min: Left boundary
        x_max: Right boundary
        x_center: Point where mesh is finest
        n_elements: Number of elements
        concentration: Controls refinement (0=uniform, 1=very concentrated)

    Returns:
        Mesh with nodes concentrated near x_center.
    """
    if concentration <= 0:
        return create_uniform_mesh(x_min, x_max, n_elements)

    # Uniform parameter
    xi = np.linspace(0, 1, n_elements + 1)

    # Sinh transformation centered at x_center
    # Map x_center to xi_center in [0, 1]
    xi_center = (x_center - x_min) / (x_max - x_min)
    xi_center = np.clip(xi_center, 0.01, 0.99)  # Keep away from boundaries

    # Sinh stretching parameter
    alpha = concentration * 5.0  # Scale concentration

    # Transform
    def sinh_transform(xi_val):
        # Shift to center, apply sinh, shift back
        shifted = xi_val - xi_center
        stretched = np.sinh(alpha * shifted) / np.sinh(alpha * max(abs(xi_center), abs(1 - xi_center)))
        # Rescale to [0, 1]
        return xi_center + stretched * min(xi_center, 1 - xi_center) / max(abs(shifted.max()), abs(shifted.min()), 1e-10)

    # Apply transformation
    xi_transformed = np.zeros_like(xi)
    for i, x in enumerate(xi):
        if x <= xi_center:
            # Left side
            t = x / xi_center if xi_center > 0 else 0
            xi_transformed[i] = xi_center * (1 - np.sinh(alpha * (1 - t)) / np.sinh(alpha))
        else:
            # Right side
            t = (x - xi_center) / (1 - xi_center) if xi_center < 1 else 0
            xi_transformed[i] = xi_center + (1 - xi_center) * np.sinh(alpha * t) / np.sinh(alpha)

    # Map to physical coordinates
    nodes = x_min + xi_transformed * (x_max - x_min)

    return Mesh1D(nodes=nodes)


def create_option_mesh(
    spot: float,
    strike: float,
    volatility: float,
    maturity: float,
    n_elements: int = 100,
    n_stdev: float = 5.0,
    concentration: float = 0.4,
) -> Mesh1D:
    """
    Create mesh suitable for option pricing.

    Mesh is in log-space (x = ln(S)) with concentration near strike.

    Args:
        spot: Current spot price
        strike: Strike price
        volatility: Volatility
        maturity: Time to maturity
        n_elements: Number of elements
        n_stdev: Number of standard deviations for domain
        concentration: Mesh refinement near strike (0=uniform)

    Returns:
        Mesh in log-space coordinates.
    """
    # Domain in log-space
    x_spot = np.log(spot)
    x_strike = np.log(strike)

    # Domain boundaries
    sigma_sqrt_T = volatility * np.sqrt(maturity)
    x_min = x_spot - n_stdev * sigma_sqrt_T
    x_max = x_spot + n_stdev * sigma_sqrt_T

    # Create mesh concentrated near strike
    return create_refined_mesh(
        x_min=x_min,
        x_max=x_max,
        x_center=x_strike,
        n_elements=n_elements,
        concentration=concentration,
    )
