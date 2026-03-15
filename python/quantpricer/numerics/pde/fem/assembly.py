"""
Finite Element Matrix Assembly
==============================

Assembly of global matrices from local element contributions.

The global matrix A is assembled by summing local element matrices:
A_IJ += A^e_ij

where I, J are global node indices and i, j are local (element) indices.

For P1 elements (linear), each element contributes to a 2x2 block.
For P2 elements (quadratic), each element contributes to a 3x3 block.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from quantpricer.numerics.pde.fem.mesh import Mesh1D
from quantpricer.numerics.pde.fem.basis_functions import BasisFunction, LinearBasis


def _get_global_dof_indices(
    element_idx: int,
    basis: BasisFunction,
    n_elements: int,
) -> NDArray[np.int64]:
    """
    Get global DOF (degree of freedom) indices for an element.

    For P1 (linear): element e has nodes [e, e+1]
    For P2 (quadratic): element e has nodes [2*e, 2*e+1, 2*e+2]

    Args:
        element_idx: Element index
        basis: Basis function type
        n_elements: Total number of elements

    Returns:
        Array of global node indices for this element.
    """
    if basis.order == 1:
        # P1: 2 nodes per element, consecutive numbering
        return np.array([element_idx, element_idx + 1], dtype=np.int64)
    elif basis.order == 2:
        # P2: 3 nodes per element (left, middle, right)
        # Middle nodes are numbered after all vertex nodes
        # Vertices: 0, 1, ..., n_elements
        # Midpoints: n_elements+1, n_elements+2, ...
        # Element e: vertex_left = e, vertex_right = e+1
        #            midpoint = n_elements + 1 + e
        return np.array([
            element_idx,  # left vertex
            n_elements + 1 + element_idx,  # midpoint
            element_idx + 1,  # right vertex
        ], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported basis order: {basis.order}")


def _get_total_dofs(n_elements: int, basis: BasisFunction) -> int:
    """Get total number of degrees of freedom."""
    if basis.order == 1:
        return n_elements + 1  # n_elements + 1 vertices
    elif basis.order == 2:
        return 2 * n_elements + 1  # vertices + midpoints
    else:
        raise ValueError(f"Unsupported basis order: {basis.order}")


def assemble_mass_matrix(
    mesh: Mesh1D,
    basis: Optional[BasisFunction] = None,
) -> sparse.csr_matrix:
    """
    Assemble global mass matrix.

    M_IJ = sum_e integral_{Omega_e} phi_I * phi_J dx

    For each element e with size h_e:
    M^e_ij = h_e * M^ref_ij

    where M^ref is the reference element mass matrix.

    Args:
        mesh: The 1D mesh
        basis: Basis functions (default: P1 linear)

    Returns:
        Sparse CSR mass matrix.
    """
    if basis is None:
        basis = LinearBasis()

    n_elements = mesh.n_elements
    n_dofs = _get_total_dofs(n_elements, basis)

    # Get local reference mass matrix
    M_local = basis.local_mass_matrix()

    # Assemble global matrix using COO format for efficiency
    row_indices = []
    col_indices = []
    data = []

    for e in range(n_elements):
        h_e = mesh.element_size(e)
        dofs = _get_global_dof_indices(e, basis, n_elements)

        # Local mass matrix scaled by element size
        M_e = h_e * M_local

        # Add contributions to global matrix
        for i, I in enumerate(dofs):
            for j, J in enumerate(dofs):
                row_indices.append(I)
                col_indices.append(J)
                data.append(M_e[i, j])

    # Build sparse matrix
    M = sparse.coo_matrix(
        (data, (row_indices, col_indices)),
        shape=(n_dofs, n_dofs),
    ).tocsr()

    return M


def assemble_stiffness_matrix(
    mesh: Mesh1D,
    basis: Optional[BasisFunction] = None,
    coefficient: float = 1.0,
) -> sparse.csr_matrix:
    """
    Assemble global stiffness matrix.

    K_IJ = sum_e integral_{Omega_e} c * dphi_I/dx * dphi_J/dx dx

    For each element e with size h_e:
    K^e_ij = (c / h_e) * K^ref_ij

    The 1/h_e factor comes from the chain rule: d/dx = (1/h_e) * d/dxi

    Args:
        mesh: The 1D mesh
        basis: Basis functions (default: P1 linear)
        coefficient: Diffusion coefficient (e.g., sigma^2/2)

    Returns:
        Sparse CSR stiffness matrix.
    """
    if basis is None:
        basis = LinearBasis()

    n_elements = mesh.n_elements
    n_dofs = _get_total_dofs(n_elements, basis)

    # Get local reference stiffness matrix
    K_local = basis.local_stiffness_matrix()

    # Assemble
    row_indices = []
    col_indices = []
    data = []

    for e in range(n_elements):
        h_e = mesh.element_size(e)
        dofs = _get_global_dof_indices(e, basis, n_elements)

        # Local stiffness matrix: (coefficient / h_e) * K_ref
        # The 1/h_e comes from: d/dx = (1/h_e) d/dxi, so we get (1/h_e)^2 * h_e = 1/h_e
        K_e = (coefficient / h_e) * K_local

        for i, I in enumerate(dofs):
            for j, J in enumerate(dofs):
                row_indices.append(I)
                col_indices.append(J)
                data.append(K_e[i, j])

    K = sparse.coo_matrix(
        (data, (row_indices, col_indices)),
        shape=(n_dofs, n_dofs),
    ).tocsr()

    return K


def assemble_convection_matrix(
    mesh: Mesh1D,
    basis: Optional[BasisFunction] = None,
    coefficient: float = 1.0,
) -> sparse.csr_matrix:
    """
    Assemble global convection matrix.

    C_IJ = sum_e integral_{Omega_e} c * phi_I * dphi_J/dx dx

    For each element e with size h_e:
    C^e_ij = c * C^ref_ij

    Note: The h_e from dx and 1/h_e from d/dx cancel.

    Args:
        mesh: The 1D mesh
        basis: Basis functions (default: P1 linear)
        coefficient: Convection coefficient (e.g., r - q - sigma^2/2)

    Returns:
        Sparse CSR convection matrix.
    """
    if basis is None:
        basis = LinearBasis()

    n_elements = mesh.n_elements
    n_dofs = _get_total_dofs(n_elements, basis)

    # Get local reference convection matrix
    C_local = basis.local_convection_matrix()

    # Assemble
    row_indices = []
    col_indices = []
    data = []

    for e in range(n_elements):
        dofs = _get_global_dof_indices(e, basis, n_elements)

        # Local convection matrix (h_e cancels between dx and d/dxi)
        C_e = coefficient * C_local

        for i, I in enumerate(dofs):
            for j, J in enumerate(dofs):
                row_indices.append(I)
                col_indices.append(J)
                data.append(C_e[i, j])

    C = sparse.coo_matrix(
        (data, (row_indices, col_indices)),
        shape=(n_dofs, n_dofs),
    ).tocsr()

    return C


@dataclass
class SystemMatrices:
    """
    Collection of assembled FEM matrices.

    Attributes:
        M: Mass matrix
        K: Stiffness matrix (diffusion)
        C: Convection matrix
        n_dofs: Number of degrees of freedom
    """

    M: sparse.csr_matrix
    K: sparse.csr_matrix
    C: sparse.csr_matrix
    n_dofs: int


def assemble_system_matrices(
    mesh: Mesh1D,
    basis: Optional[BasisFunction] = None,
    diffusion_coeff: float = 1.0,
    convection_coeff: float = 0.0,
) -> SystemMatrices:
    """
    Assemble all system matrices for a convection-diffusion problem.

    Args:
        mesh: The 1D mesh
        basis: Basis functions (default: P1 linear)
        diffusion_coeff: Coefficient for stiffness (sigma^2/2)
        convection_coeff: Coefficient for convection (r - q - sigma^2/2)

    Returns:
        SystemMatrices containing M, K, C.
    """
    if basis is None:
        basis = LinearBasis()

    M = assemble_mass_matrix(mesh, basis)
    K = assemble_stiffness_matrix(mesh, basis, diffusion_coeff)
    C = assemble_convection_matrix(mesh, basis, convection_coeff)

    n_dofs = M.shape[0]

    return SystemMatrices(M=M, K=K, C=C, n_dofs=n_dofs)


def get_node_coordinates(
    mesh: Mesh1D,
    basis: BasisFunction,
) -> NDArray[np.float64]:
    """
    Get coordinates of all DOF nodes.

    For P1: just the mesh nodes
    For P2: mesh nodes + midpoints

    Args:
        mesh: The 1D mesh
        basis: Basis functions

    Returns:
        Array of node coordinates (length = n_dofs)
    """
    if basis.order == 1:
        return mesh.nodes.copy()
    elif basis.order == 2:
        # Vertices first, then midpoints
        n_elements = mesh.n_elements
        n_dofs = 2 * n_elements + 1

        coords = np.zeros(n_dofs)

        # Vertices (indices 0 to n_elements)
        coords[: n_elements + 1] = mesh.nodes

        # Midpoints (indices n_elements+1 to 2*n_elements)
        for e in range(n_elements):
            left, right = mesh.element_nodes(e)
            coords[n_elements + 1 + e] = 0.5 * (left + right)

        return coords
    else:
        raise ValueError(f"Unsupported basis order: {basis.order}")
