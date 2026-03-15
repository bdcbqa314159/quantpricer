"""
RBF-FD Stencil and Weight Computation
=====================================

Compute finite difference weights using local RBF interpolation.

The RBF-FD approach:
1. Select k nearest neighbors for each node (stencil)
2. Set up local RBF interpolation problem
3. Solve for interpolation coefficients
4. Apply differential operator to get weights

For a differential operator L, the weights w satisfy:
    L[f](x_i) ≈ Σ_j w_j f(x_j)

where the sum is over stencil nodes.

The key advantage: results in sparse differentiation matrices,
unlike global RBF which gives dense matrices.
"""

from dataclasses import dataclass
from typing import Optional, Sequence
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree
from scipy import sparse

from quantpricer.numerics.pde.meshless.rbf import (
    RadialBasisFunction,
    GaussianRBF,
    PolyharmonicRBF,
)


def find_stencil(
    nodes: NDArray[np.float64],
    center_idx: int,
    stencil_size: int,
    tree: Optional[KDTree] = None,
) -> NDArray[np.int64]:
    """
    Find k nearest neighbors for a node (stencil).

    Args:
        nodes: All node coordinates (n_nodes x dim)
        center_idx: Index of center node
        stencil_size: Number of nodes in stencil (including center)
        tree: Optional pre-built KDTree

    Returns:
        Indices of stencil nodes (includes center)
    """
    if tree is None:
        tree = KDTree(nodes)

    center = nodes[center_idx]
    _, indices = tree.query(center, k=stencil_size)

    return np.asarray(indices, dtype=np.int64)


@dataclass
class RBFFDWeights:
    """
    Container for RBF-FD differentiation weights.

    Attributes:
        center_idx: Index of center node
        stencil_indices: Indices of stencil nodes
        weights_value: Weights for function evaluation (identity)
        weights_dx: Weights for first derivative ∂/∂x
        weights_dxx: Weights for second derivative ∂²/∂x²
        weights_dy: Weights for ∂/∂y (if 2D+)
        weights_dyy: Weights for ∂²/∂y²
        weights_dxy: Weights for mixed derivative ∂²/∂x∂y
    """

    center_idx: int
    stencil_indices: NDArray[np.int64]
    weights_value: NDArray[np.float64]
    weights_dx: NDArray[np.float64]
    weights_dxx: NDArray[np.float64]
    weights_dy: Optional[NDArray[np.float64]] = None
    weights_dyy: Optional[NDArray[np.float64]] = None
    weights_dxy: Optional[NDArray[np.float64]] = None


def compute_rbf_fd_weights(
    nodes: NDArray[np.float64],
    center_idx: int,
    stencil_indices: NDArray[np.int64],
    rbf: RadialBasisFunction,
    poly_degree: int = 1,
) -> RBFFDWeights:
    """
    Compute RBF-FD weights for differential operators.

    Uses RBF interpolation with polynomial augmentation.
    The weights w satisfy: L[f](x_c) ≈ Σ_j w_j f(x_j)

    Method:
    1. Build interpolation matrix A from RBF values
    2. For operator L, build RHS vector b = [L[φ_j](x_c), L[p_k](x_c)]
    3. Solve augmented system for weights

    Args:
        nodes: All node coordinates (n_nodes x dim)
        center_idx: Index of center node
        stencil_indices: Indices of stencil nodes
        rbf: Radial basis function
        poly_degree: Degree of polynomial augmentation (0, 1, or 2)

    Returns:
        RBFFDWeights with weights for various operators
    """
    nodes = np.atleast_2d(nodes)
    dim = nodes.shape[1]
    n_stencil = len(stencil_indices)

    # Extract stencil nodes (shift to center for numerical stability)
    stencil_nodes = nodes[stencil_indices]
    center = nodes[center_idx]

    # Shift coordinates to center
    shifted_nodes = stencil_nodes - center
    shifted_center = np.zeros(dim)

    # Build RBF matrix A_ij = φ(||x_i - x_j||) using shifted coords
    diff = shifted_nodes[:, np.newaxis, :] - shifted_nodes[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))
    A = rbf(dist)

    # Build polynomial matrix P
    if dim == 1:
        x = shifted_nodes[:, 0]
        if poly_degree == 0:
            P = np.ones((n_stencil, 1))
        elif poly_degree == 1:
            P = np.column_stack([np.ones(n_stencil), x])
        else:  # degree 2
            P = np.column_stack([np.ones(n_stencil), x, x**2])
    elif dim == 2:
        x = shifted_nodes[:, 0]
        y = shifted_nodes[:, 1]
        if poly_degree == 0:
            P = np.ones((n_stencil, 1))
        elif poly_degree == 1:
            P = np.column_stack([np.ones(n_stencil), x, y])
        else:  # degree 2
            P = np.column_stack([np.ones(n_stencil), x, y, x**2, x * y, y**2])
    else:
        if poly_degree == 0:
            P = np.ones((n_stencil, 1))
        else:
            P = np.column_stack([np.ones(n_stencil), shifted_nodes])

    n_poly = P.shape[1]

    # Augmented system matrix
    M = np.zeros((n_stencil + n_poly, n_stencil + n_poly))
    M[:n_stencil, :n_stencil] = A
    M[:n_stencil, n_stencil:] = P
    M[n_stencil:, :n_stencil] = P.T

    # Distance from center (shifted) to each stencil node
    dist_to_center = np.sqrt(np.sum(shifted_nodes**2, axis=1))

    def compute_weights(operator: str) -> NDArray[np.float64]:
        """Compute weights for a specific operator."""
        rhs = np.zeros(n_stencil + n_poly)

        for j in range(n_stencil):
            xj = shifted_nodes[j]  # Relative to center
            r = dist_to_center[j]

            if operator == "identity":
                rhs[j] = rbf(np.array([r]))[0]
            elif operator == "dx":
                if r < 1e-14:
                    rhs[j] = 0.0
                else:
                    # ∂φ/∂x at center, where φ depends on ||x - x_j||
                    # At x=0 (center), r = ||0 - x_j|| = ||-x_j||
                    # ∂r/∂x = (x - x_j)/r = -x_j/r at x=0
                    # ∂φ/∂x = (dφ/dr)(-x_j/r)
                    dphi_dr = rbf.derivative(np.array([r]))[0]
                    rhs[j] = dphi_dr * (-xj[0]) / r
            elif operator == "dxx":
                if r < 1e-14:
                    # At r=0, use L'Hopital or known limit
                    # For most RBFs, d²φ/dx² at r=0 is related to second derivative
                    d2phi = rbf.second_derivative(np.array([1e-10]))[0]
                    rhs[j] = d2phi / dim if dim > 0 else d2phi
                else:
                    dphi_dr = rbf.derivative(np.array([r]))[0]
                    d2phi_dr2 = rbf.second_derivative(np.array([r]))[0]
                    # ∂²φ/∂x² = d²φ/dr² (∂r/∂x)² + dφ/dr ∂²r/∂x²
                    # ∂r/∂x = -x_j/r, ∂²r/∂x² = -1/r + x_j²/r³ = (x_j² - r²)/r³
                    # In 1D: ∂r/∂x = -x_j/|x_j| = sign(-x_j), ∂²r/∂x² = 0 (for |x|)
                    # Actually for r = ||x - x_j||, at x=0:
                    # ∂r/∂x = -x_j/r
                    # (∂r/∂x)² = x_j²/r²
                    # ∂²r/∂x² = -1/r + x_j²/r³ = (-r² + x_j²)/r³
                    if dim == 1:
                        # 1D: r = |x_j|, ∂r/∂x = sign(-x_j), ∂²r/∂x² = 0
                        rhs[j] = d2phi_dr2
                    else:
                        drhs_dx_sq = xj[0]**2 / r**2
                        d2r_dx2 = (xj[0]**2 - r**2) / r**3 + 1/r
                        rhs[j] = d2phi_dr2 * drhs_dx_sq + dphi_dr * d2r_dx2
            elif operator == "dy" and dim >= 2:
                if r < 1e-14:
                    rhs[j] = 0.0
                else:
                    dphi_dr = rbf.derivative(np.array([r]))[0]
                    rhs[j] = dphi_dr * (-xj[1]) / r
            elif operator == "dyy" and dim >= 2:
                if r < 1e-14:
                    d2phi = rbf.second_derivative(np.array([1e-10]))[0]
                    rhs[j] = d2phi / dim
                else:
                    dphi_dr = rbf.derivative(np.array([r]))[0]
                    d2phi_dr2 = rbf.second_derivative(np.array([r]))[0]
                    drhs_dy_sq = xj[1]**2 / r**2
                    d2r_dy2 = (xj[1]**2 - r**2) / r**3 + 1/r
                    rhs[j] = d2phi_dr2 * drhs_dy_sq + dphi_dr * d2r_dy2
            elif operator == "dxy" and dim >= 2:
                if r < 1e-14:
                    rhs[j] = 0.0
                else:
                    dphi_dr = rbf.derivative(np.array([r]))[0]
                    d2phi_dr2 = rbf.second_derivative(np.array([r]))[0]
                    # ∂²φ/∂x∂y = d²φ/dr² (∂r/∂x)(∂r/∂y) + dφ/dr ∂²r/∂x∂y
                    dr_dx = -xj[0] / r
                    dr_dy = -xj[1] / r
                    d2r_dxdy = xj[0] * xj[1] / r**3
                    rhs[j] = d2phi_dr2 * dr_dx * dr_dy + dphi_dr * d2r_dxdy

        # Polynomial part of RHS
        # At center (shifted coords = 0)
        if operator == "identity":
            if dim == 1:
                if poly_degree == 0:
                    rhs[n_stencil:] = [1]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [1, 0]  # 1, x at x=0
                else:
                    rhs[n_stencil:] = [1, 0, 0]  # 1, x, x² at x=0
            elif dim == 2:
                if poly_degree == 0:
                    rhs[n_stencil:] = [1]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [1, 0, 0]
                else:
                    rhs[n_stencil:] = [1, 0, 0, 0, 0, 0]
        elif operator == "dx":
            if dim == 1:
                if poly_degree == 0:
                    rhs[n_stencil:] = [0]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [0, 1]  # d/dx of [1, x]
                else:
                    rhs[n_stencil:] = [0, 1, 0]  # d/dx of [1, x, x²] at x=0
            elif dim == 2:
                if poly_degree == 0:
                    rhs[n_stencil:] = [0]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [0, 1, 0]
                else:
                    rhs[n_stencil:] = [0, 1, 0, 0, 0, 0]  # at origin
        elif operator == "dxx":
            if dim == 1:
                if poly_degree == 0:
                    rhs[n_stencil:] = [0]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [0, 0]
                else:
                    rhs[n_stencil:] = [0, 0, 2]  # d²/dx² of x² = 2
            elif dim == 2:
                if poly_degree == 0:
                    rhs[n_stencil:] = [0]
                elif poly_degree == 1:
                    rhs[n_stencil:] = [0, 0, 0]
                else:
                    rhs[n_stencil:] = [0, 0, 0, 2, 0, 0]
        elif operator == "dy" and dim >= 2:
            if poly_degree == 0:
                rhs[n_stencil:] = [0]
            elif poly_degree == 1:
                rhs[n_stencil:] = [0, 0, 1]
            else:
                rhs[n_stencil:] = [0, 0, 1, 0, 0, 0]
        elif operator == "dyy" and dim >= 2:
            if poly_degree == 0:
                rhs[n_stencil:] = [0]
            elif poly_degree == 1:
                rhs[n_stencil:] = [0, 0, 0]
            else:
                rhs[n_stencil:] = [0, 0, 0, 0, 0, 2]
        elif operator == "dxy" and dim >= 2:
            if poly_degree == 0:
                rhs[n_stencil:] = [0]
            elif poly_degree == 1:
                rhs[n_stencil:] = [0, 0, 0]
            else:
                rhs[n_stencil:] = [0, 0, 0, 0, 1, 0]

        # Solve system
        try:
            coeffs = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            coeffs = np.linalg.lstsq(M, rhs, rcond=1e-10)[0]

        return coeffs[:n_stencil]

    # Compute all weights
    weights_value = compute_weights("identity")
    weights_dx = compute_weights("dx")
    weights_dxx = compute_weights("dxx")

    if dim == 1:
        return RBFFDWeights(
            center_idx=center_idx,
            stencil_indices=stencil_indices,
            weights_value=weights_value,
            weights_dx=weights_dx,
            weights_dxx=weights_dxx,
        )
    else:
        weights_dy = compute_weights("dy")
        weights_dyy = compute_weights("dyy")
        weights_dxy = compute_weights("dxy")
        return RBFFDWeights(
            center_idx=center_idx,
            stencil_indices=stencil_indices,
            weights_value=weights_value,
            weights_dx=weights_dx,
            weights_dxx=weights_dxx,
            weights_dy=weights_dy,
            weights_dyy=weights_dyy,
            weights_dxy=weights_dxy,
        )


def compute_differentiation_matrix(
    nodes: NDArray[np.float64],
    stencil_size: int,
    rbf: RadialBasisFunction,
    derivative: str = "dx",
    poly_degree: int = 1,
) -> sparse.csr_matrix:
    """
    Compute sparse differentiation matrix for all nodes.

    Args:
        nodes: Node coordinates (n_nodes x dim)
        stencil_size: Number of nodes per stencil
        rbf: Radial basis function
        derivative: Which derivative ('dx', 'dxx', 'dy', 'dyy', 'dxy')
        poly_degree: Polynomial augmentation degree

    Returns:
        Sparse n_nodes x n_nodes differentiation matrix
    """
    nodes = np.atleast_2d(nodes)
    n_nodes = nodes.shape[0]

    # Build KD-tree for efficient neighbor search
    tree = KDTree(nodes)

    # Build sparse matrix
    row_indices = []
    col_indices = []
    data = []

    for i in range(n_nodes):
        stencil_idx = find_stencil(nodes, i, stencil_size, tree)
        weights = compute_rbf_fd_weights(nodes, i, stencil_idx, rbf, poly_degree)

        # Select appropriate weights
        if derivative == "value":
            w = weights.weights_value
        elif derivative == "dx":
            w = weights.weights_dx
        elif derivative == "dxx":
            w = weights.weights_dxx
        elif derivative == "dy":
            w = weights.weights_dy
        elif derivative == "dyy":
            w = weights.weights_dyy
        elif derivative == "dxy":
            w = weights.weights_dxy
        else:
            raise ValueError(f"Unknown derivative: {derivative}")

        for j, idx in enumerate(stencil_idx):
            row_indices.append(i)
            col_indices.append(idx)
            data.append(w[j])

    D = sparse.csr_matrix(
        (data, (row_indices, col_indices)),
        shape=(n_nodes, n_nodes),
    )

    return D
