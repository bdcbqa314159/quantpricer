"""
Basket Option Pricing using RBF-FD
==================================

High-dimensional option pricing using radial basis function finite differences.

The RBF-FD method is meshless, making it well-suited for multi-asset problems
where structured grids become impractical due to the curse of dimensionality.

For a basket of N assets, the PDE in log-space is:
    ∂V/∂t + Σ μ_i ∂V/∂x_i + 0.5 Σ_ij σ_i σ_j ρ_ij ∂²V/∂x_i∂x_j - rV = 0

where:
- x_i = ln(S_i)
- μ_i = r - q_i - 0.5 σ_i²
- ρ_ij = correlation between assets i and j

The RBF-FD approach:
1. Generate scattered nodes in N-D domain
2. For each node, find local stencil of nearest neighbors
3. Compute RBF-FD weights for each derivative
4. Assemble sparse differentiation matrices
5. Time-step using θ-scheme

References:
    Fasshauer, G.E. (2007). "Meshfree Approximation Methods with MATLAB"
    Hon, Y.C. and Mao, X.Z. (1999). "A radial basis function method for
    solving options pricing model"
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


@dataclass
class BasketOptionResult:
    """Result from basket option pricing."""

    price: float
    deltas: Optional[NDArray[np.float64]] = None  # Delta for each asset
    n_nodes: int = 0
    n_time_steps: int = 0

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


def generate_nodes_2d(
    x1_min: float,
    x1_max: float,
    x2_min: float,
    x2_max: float,
    n_nodes: int,
    seed: int = 42,
) -> NDArray[np.float64]:
    """
    Generate quasi-random nodes in 2D domain using Halton sequence.

    Args:
        x1_min, x1_max: Domain bounds in first dimension
        x2_min, x2_max: Domain bounds in second dimension
        n_nodes: Total number of nodes
        seed: Random seed for jittering

    Returns:
        (n_nodes, 2) array of node coordinates
    """
    # Halton sequence for better space-filling
    def halton(n, base):
        result = np.zeros(n)
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f = f / base
                r = r + f * (idx % base)
                idx = idx // base
            result[i] = r
        return result

    # Generate Halton points in [0, 1]²
    h1 = halton(n_nodes, 2)
    h2 = halton(n_nodes, 3)

    # Map to domain
    x1 = x1_min + (x1_max - x1_min) * h1
    x2 = x2_min + (x2_max - x2_min) * h2

    # Add small jitter for better conditioning
    rng = np.random.default_rng(seed)
    jitter = 0.01 * min(x1_max - x1_min, x2_max - x2_min) / np.sqrt(n_nodes)
    x1 += rng.normal(0, jitter, n_nodes)
    x2 += rng.normal(0, jitter, n_nodes)

    # Clip to domain
    x1 = np.clip(x1, x1_min, x1_max)
    x2 = np.clip(x2, x2_min, x2_max)

    return np.column_stack([x1, x2])


def find_boundary_nodes(
    nodes: NDArray[np.float64],
    x1_min: float,
    x1_max: float,
    x2_min: float,
    x2_max: float,
    tol: float = 0.1,
) -> Tuple[NDArray[np.int64], NDArray[np.int64]]:
    """
    Find indices of boundary and interior nodes.

    Args:
        nodes: (n, 2) array of node coordinates
        x1_min, x1_max, x2_min, x2_max: Domain bounds
        tol: Relative tolerance for boundary detection

    Returns:
        (boundary_indices, interior_indices)
    """
    x1, x2 = nodes[:, 0], nodes[:, 1]

    # Determine boundary tolerance
    tol1 = tol * (x1_max - x1_min)
    tol2 = tol * (x2_max - x2_min)

    # Find boundary nodes
    on_boundary = (
        (np.abs(x1 - x1_min) < tol1) |
        (np.abs(x1 - x1_max) < tol1) |
        (np.abs(x2 - x2_min) < tol2) |
        (np.abs(x2 - x2_max) < tol2)
    )

    boundary_idx = np.where(on_boundary)[0]
    interior_idx = np.where(~on_boundary)[0]

    return boundary_idx, interior_idx


def compute_rbf_fd_weights_2d(
    center: NDArray[np.float64],
    stencil: NDArray[np.float64],
    epsilon: float = 1.0,
    poly_degree: int = 1,
) -> Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """
    Compute RBF-FD weights for 2D derivatives.

    Uses polyharmonic spline RBF: φ(r) = r³

    Args:
        center: (2,) center point
        stencil: (k, 2) stencil points including center
        epsilon: Shape parameter (not used for PHS)
        poly_degree: Polynomial augmentation degree

    Returns:
        Tuple of weights (w_val, w_dx1, w_dx2, w_dx1x1, w_dx2x2, w_dx1x2)
        Each is (k,) array
    """
    k = len(stencil)

    # Build distance matrix
    diff = stencil[:, np.newaxis, :] - stencil[np.newaxis, :, :]  # (k, k, 2)
    r = np.sqrt(np.sum(diff**2, axis=2))  # (k, k)

    # Polyharmonic spline: φ(r) = r³
    Phi = r**3  # (k, k)

    # Polynomial terms for 2D with degree 1: [1, x1, x2]
    if poly_degree >= 0:
        n_poly = (poly_degree + 1) * (poly_degree + 2) // 2
    else:
        n_poly = 0

    # Build augmented system
    if n_poly > 0:
        # Center the stencil
        x = stencil - center

        # Polynomial matrix
        if poly_degree >= 1:
            P = np.column_stack([np.ones(k), x[:, 0], x[:, 1]])
        else:
            P = np.ones((k, 1))

        # Augmented system matrix
        A = np.zeros((k + n_poly, k + n_poly))
        A[:k, :k] = Phi
        A[:k, k:k+n_poly] = P
        A[k:k+n_poly, :k] = P.T
    else:
        A = Phi

    # Right-hand sides for different derivatives at center (first point)
    # Find index of center in stencil
    center_diffs = np.sum((stencil - center)**2, axis=1)
    center_idx = np.argmin(center_diffs)

    x = stencil - center

    # Value at center
    rhs_val = np.zeros(k + n_poly if n_poly > 0 else k)
    rhs_val[center_idx] = 0  # φ(0) = 0 for PHS

    # For derivatives, we need the RBF derivatives at the stencil points
    # evaluated at the center

    # ∂φ/∂x1 at center from each stencil point
    # φ(r) = r³, ∂φ/∂x1 = 3r * (x1/r) = 3x1 r (if r > 0)
    # For r->0, derivative is 0
    eps = 1e-12
    r_safe = np.maximum(r[center_idx, :], eps)
    dphi_dx1 = np.where(r[center_idx, :] > eps,
                        3 * x[:, 0] * r[center_idx, :], 0)
    dphi_dx2 = np.where(r[center_idx, :] > eps,
                        3 * x[:, 1] * r[center_idx, :], 0)

    # Second derivatives
    # ∂²φ/∂x1² = 3r + 3x1 * (x1/r) = 3r + 3x1²/r = 3(r² + x1²)/r = 3(x1² + x2² + x1²)/r
    # Actually: φ = r³, ∂φ/∂x1 = 3r²(∂r/∂x1) = 3r² * x1/r = 3rx1
    # ∂²φ/∂x1² = 3x1(∂r/∂x1) + 3r = 3x1²/r + 3r = 3(x1² + r²)/r = 3(x1² + x1² + x2²)/r
    # Wait, let me redo this...
    # r = sqrt(x1² + x2²)
    # φ = r³
    # ∂φ/∂x1 = 3r² * x1/r = 3rx1
    # ∂²φ/∂x1² = 3(r + x1 * x1/r) = 3(r + x1²/r) = 3(r² + x1²)/r
    #          = 3(x1² + x2² + x1²)/r = 3(2x1² + x2²)/r

    d2phi_dx1x1 = np.where(r[center_idx, :] > eps,
                           3 * (2*x[:, 0]**2 + x[:, 1]**2) / r_safe, 0)
    d2phi_dx2x2 = np.where(r[center_idx, :] > eps,
                           3 * (x[:, 0]**2 + 2*x[:, 1]**2) / r_safe, 0)

    # Cross derivative
    # ∂²φ/∂x1∂x2 = ∂/∂x2(3rx1) = 3x1 * x2/r
    d2phi_dx1x2 = np.where(r[center_idx, :] > eps,
                           3 * x[:, 0] * x[:, 1] / r_safe, 0)

    # Build RHS for each derivative
    def make_rhs(dphi_vals, poly_deriv_vals):
        rhs = np.zeros(k + n_poly if n_poly > 0 else k)
        rhs[:k] = dphi_vals
        if n_poly > 0:
            rhs[k:k+n_poly] = poly_deriv_vals
        return rhs

    # Polynomial derivative values at center
    # For degree 1: P = [1, x1, x2]
    # ∂P/∂x1 = [0, 1, 0]
    # ∂P/∂x2 = [0, 0, 1]
    # ∂²P/∂x1² = [0, 0, 0]
    # etc.

    if poly_degree >= 1:
        p_dx1 = np.array([0, 1, 0])
        p_dx2 = np.array([0, 0, 1])
        p_dx1x1 = np.array([0, 0, 0])
        p_dx2x2 = np.array([0, 0, 0])
        p_dx1x2 = np.array([0, 0, 0])
    else:
        p_dx1 = np.array([0])
        p_dx2 = np.array([0])
        p_dx1x1 = np.array([0])
        p_dx2x2 = np.array([0])
        p_dx1x2 = np.array([0])

    rhs_dx1 = make_rhs(dphi_dx1, p_dx1)
    rhs_dx2 = make_rhs(dphi_dx2, p_dx2)
    rhs_dx1x1 = make_rhs(d2phi_dx1x1, p_dx1x1)
    rhs_dx2x2 = make_rhs(d2phi_dx2x2, p_dx2x2)
    rhs_dx1x2 = make_rhs(d2phi_dx1x2, p_dx1x2)

    # Solve systems
    try:
        coeffs_dx1 = np.linalg.solve(A, rhs_dx1)
        coeffs_dx2 = np.linalg.solve(A, rhs_dx2)
        coeffs_dx1x1 = np.linalg.solve(A, rhs_dx1x1)
        coeffs_dx2x2 = np.linalg.solve(A, rhs_dx2x2)
        coeffs_dx1x2 = np.linalg.solve(A, rhs_dx1x2)
    except np.linalg.LinAlgError:
        # Fallback to pseudoinverse
        A_pinv = np.linalg.pinv(A)
        coeffs_dx1 = A_pinv @ rhs_dx1
        coeffs_dx2 = A_pinv @ rhs_dx2
        coeffs_dx1x1 = A_pinv @ rhs_dx1x1
        coeffs_dx2x2 = A_pinv @ rhs_dx2x2
        coeffs_dx1x2 = A_pinv @ rhs_dx1x2

    # Extract weights (first k entries)
    return (
        coeffs_dx1[:k],
        coeffs_dx2[:k],
        coeffs_dx1x1[:k],
        coeffs_dx2x2[:k],
        coeffs_dx1x2[:k],
    )


@dataclass
class BasketOptionPricer:
    """
    RBF-FD pricer for 2-asset basket options.

    Uses radial basis function finite differences on a meshless grid
    to solve the 2D Black-Scholes PDE.

    Example:
        >>> from quantpricer.numerics.pde.meshless import BasketOptionPricer
        >>> pricer = BasketOptionPricer(n_nodes=500)
        >>> result = pricer.price_european(
        ...     spots=[100, 100],
        ...     weights=[0.5, 0.5],
        ...     strike=100,
        ...     maturity=1.0,
        ...     volatilities=[0.2, 0.3],
        ...     correlation=0.5,
        ...     rate=0.05,
        ...     is_call=True,
        ... )
        >>> print(f"Price: {result.price:.4f}")

    Attributes:
        n_nodes: Total number of scattered nodes
        n_time_steps: Number of time steps
        stencil_size: Number of neighbors in each stencil
        n_stdev: Domain size in standard deviations
        theta: Time-stepping parameter (0.5 = Crank-Nicolson)
    """

    n_nodes: int = 500
    n_time_steps: int = 100
    stencil_size: int = 15
    n_stdev: float = 4.0
    theta: float = 0.5

    def price_european(
        self,
        spots: List[float],
        weights: List[float],
        strike: float,
        maturity: float,
        volatilities: List[float],
        correlation: float,
        rate: float,
        dividends: Optional[List[float]] = None,
        is_call: bool = True,
    ) -> BasketOptionResult:
        """
        Price European basket option on 2 assets.

        Args:
            spots: [S1, S2] current asset prices
            weights: [w1, w2] basket weights (should sum to 1)
            strike: Strike price
            maturity: Time to maturity
            volatilities: [σ1, σ2] asset volatilities
            correlation: Correlation between assets
            rate: Risk-free rate
            dividends: [q1, q2] dividend yields (default 0)
            is_call: True for call, False for put

        Returns:
            BasketOptionResult with price
        """
        if len(spots) != 2:
            raise ValueError("This implementation supports exactly 2 assets")

        S1, S2 = spots
        w1, w2 = weights
        sigma1, sigma2 = volatilities
        rho = correlation
        r = rate
        T = maturity

        if dividends is None:
            q1, q2 = 0.0, 0.0
        else:
            q1, q2 = dividends

        # Domain in log-space
        x1_spot = np.log(S1)
        x2_spot = np.log(S2)

        sigma1_sqrt_T = sigma1 * np.sqrt(T)
        sigma2_sqrt_T = sigma2 * np.sqrt(T)

        x1_min = x1_spot - self.n_stdev * sigma1_sqrt_T
        x1_max = x1_spot + self.n_stdev * sigma1_sqrt_T
        x2_min = x2_spot - self.n_stdev * sigma2_sqrt_T
        x2_max = x2_spot + self.n_stdev * sigma2_sqrt_T

        # Generate nodes
        nodes = generate_nodes_2d(
            x1_min, x1_max, x2_min, x2_max, self.n_nodes
        )
        n = len(nodes)

        # PDE coefficients
        mu1 = r - q1 - 0.5 * sigma1**2
        mu2 = r - q2 - 0.5 * sigma2**2
        D11 = 0.5 * sigma1**2
        D22 = 0.5 * sigma2**2
        D12 = rho * sigma1 * sigma2

        # Build differentiation matrices using RBF-FD
        tree = cKDTree(nodes)

        # Initialize sparse matrices
        D1_data, D1_row, D1_col = [], [], []
        D2_data, D2_row, D2_col = [], [], []
        D11_data, D11_row, D11_col = [], [], []
        D22_data, D22_row, D22_col = [], [], []
        D12_data, D12_row, D12_col = [], [], []

        for i in range(n):
            # Find stencil
            _, idx = tree.query(nodes[i], k=min(self.stencil_size, n))
            stencil = nodes[idx]

            # Compute weights
            w_dx1, w_dx2, w_dx1x1, w_dx2x2, w_dx1x2 = compute_rbf_fd_weights_2d(
                nodes[i], stencil
            )

            # Store in sparse format
            for j, ii in enumerate(idx):
                D1_data.append(w_dx1[j])
                D1_row.append(i)
                D1_col.append(ii)

                D2_data.append(w_dx2[j])
                D2_row.append(i)
                D2_col.append(ii)

                D11_data.append(w_dx1x1[j])
                D11_row.append(i)
                D11_col.append(ii)

                D22_data.append(w_dx2x2[j])
                D22_row.append(i)
                D22_col.append(ii)

                D12_data.append(w_dx1x2[j])
                D12_row.append(i)
                D12_col.append(ii)

        # Build sparse matrices
        D1 = sparse.csr_matrix((D1_data, (D1_row, D1_col)), shape=(n, n))
        D2 = sparse.csr_matrix((D2_data, (D2_row, D2_col)), shape=(n, n))
        D_11 = sparse.csr_matrix((D11_data, (D11_row, D11_col)), shape=(n, n))
        D_22 = sparse.csr_matrix((D22_data, (D22_row, D22_col)), shape=(n, n))
        D_12 = sparse.csr_matrix((D12_data, (D12_row, D12_col)), shape=(n, n))

        # Spatial operator: L = μ1*D1 + μ2*D2 + D11*D_11 + D22*D_22 + D12*D_12 - r*I
        I = sparse.eye(n)
        L = mu1 * D1 + mu2 * D2 + D11 * D_11 + D22 * D_22 + D12 * D_12 - r * I

        # Terminal condition
        S1_grid = np.exp(nodes[:, 0])
        S2_grid = np.exp(nodes[:, 1])
        basket = w1 * S1_grid + w2 * S2_grid

        if is_call:
            V = np.maximum(basket - strike, 0.0)
        else:
            V = np.maximum(strike - basket, 0.0)

        # Time stepping
        dt = T / self.n_time_steps
        theta = self.theta

        # LHS and RHS matrices
        LHS = I - theta * dt * L
        RHS = I + (1 - theta) * dt * L

        # Identify boundary nodes
        boundary_idx, interior_idx = find_boundary_nodes(
            nodes, x1_min, x1_max, x2_min, x2_max
        )

        # Time stepping (backward)
        for n_step in range(self.n_time_steps):
            tau = (n_step + 1) * dt

            # RHS
            rhs = RHS @ V

            # Boundary conditions
            for idx in boundary_idx:
                # Approximate boundary value
                x1, x2 = nodes[idx]
                s1, s2 = np.exp(x1), np.exp(x2)
                b = w1 * s1 + w2 * s2

                if is_call:
                    # Call: V ≈ max(B - K*e^{-r*tau}, 0) on boundary
                    rhs[idx] = max(b - strike * np.exp(-r * tau), 0.0)
                else:
                    # Put: V ≈ max(K*e^{-r*tau} - B, 0) on boundary
                    rhs[idx] = max(strike * np.exp(-r * tau) - b, 0.0)

            # Solve
            V = spsolve(LHS, rhs)

        # Interpolate at spot
        spot_node = np.array([[x1_spot, x2_spot]])
        _, nearest_idx = tree.query(spot_node, k=min(self.stencil_size, n))
        nearest_idx = nearest_idx[0]

        # Simple inverse distance weighted interpolation
        dists = np.sqrt(np.sum((nodes[nearest_idx] - spot_node)**2, axis=1))
        eps = 1e-10
        weights_interp = 1.0 / (dists + eps)
        weights_interp /= weights_interp.sum()
        price = np.dot(weights_interp, V[nearest_idx])

        return BasketOptionResult(
            price=max(price, 0.0),
            n_nodes=n,
            n_time_steps=self.n_time_steps,
        )


def get_default_basket_pricer(
    n_nodes: int = 500,
    n_time_steps: int = 100,
) -> BasketOptionPricer:
    """Get default basket option pricer."""
    return BasketOptionPricer(n_nodes=n_nodes, n_time_steps=n_time_steps)
