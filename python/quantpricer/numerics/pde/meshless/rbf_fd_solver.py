"""
RBF-FD Solver for Option Pricing
================================

Meshless RBF-FD solver for the Black-Scholes PDE.

The Black-Scholes PDE in log-space (x = ln(S)):

    ∂V/∂t + μ ∂V/∂x + (σ²/2) ∂²V/∂x² - rV = 0

where μ = r - q - σ²/2.

The RBF-FD approach:
1. Scatter nodes in the computational domain
2. Compute differentiation matrices D_x, D_xx using local RBF stencils
3. Form PDE operator: L = μ*D_x + (σ²/2)*D_xx - r*I
4. Time-step using θ-scheme

Advantages over FDM:
- Works with scattered nodes (no structured grid required)
- Naturally handles adaptive node placement
- Extends easily to higher dimensions
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

from quantpricer.numerics.pde.meshless.rbf import (
    RadialBasisFunction,
    GaussianRBF,
    PolyharmonicRBF,
    estimate_shape_parameter,
)
from quantpricer.numerics.pde.meshless.stencil import (
    compute_differentiation_matrix,
)


@dataclass
class RBFFDResult:
    """
    Result from RBF-FD option pricing.

    Attributes:
        price: Option price at spot
        delta: Delta (dV/dS)
        gamma: Gamma (d²V/dS²)
        solution: Solution at all nodes
        nodes: Node coordinates (in log-space)
        n_nodes: Number of nodes
        stencil_size: Stencil size used
    """

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    solution: Optional[NDArray[np.float64]] = None
    nodes: Optional[NDArray[np.float64]] = None
    n_nodes: int = 0
    stencil_size: int = 0

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


@dataclass
class RBFFDSolver1D:
    """
    1D RBF-FD solver for Black-Scholes PDE.

    Uses local RBF interpolation to compute finite difference weights,
    then solves the PDE using standard time-stepping.

    Example:
        >>> from quantpricer.numerics.pde.meshless import RBFFDSolver1D
        >>> solver = RBFFDSolver1D(n_nodes=100, stencil_size=5)
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_call=True,
        ... )
        >>> print(f"Price: {result.price:.4f}")
    """

    n_nodes: int = 100  # Number of interior nodes
    n_time: int = 100  # Number of time steps
    stencil_size: int = 5  # Nodes per stencil (typically 3-7 for 1D)
    theta: float = 0.5  # 0=explicit, 1=implicit, 0.5=Crank-Nicolson
    n_stdev: float = 5.0  # Domain size in std devs
    rbf_type: str = "polyharmonic"  # 'gaussian', 'mq', 'imq', 'polyharmonic'
    poly_degree: int = 2  # Polynomial augmentation degree
    node_distribution: str = "clustered"  # 'uniform' or 'clustered'

    def __post_init__(self):
        """Validate parameters."""
        if self.n_nodes < 10:
            raise ValueError("Need at least 10 nodes")
        if self.stencil_size < 3:
            raise ValueError("Stencil size must be at least 3")
        if self.stencil_size > self.n_nodes:
            raise ValueError("Stencil size cannot exceed n_nodes")

    def _create_nodes(
        self,
        x_min: float,
        x_max: float,
        x_strike: float,
    ) -> NDArray[np.float64]:
        """
        Create 1D node distribution.

        Args:
            x_min: Left boundary (log-space)
            x_max: Right boundary (log-space)
            x_strike: Strike location (log-space) for clustering

        Returns:
            Array of node positions
        """
        if self.node_distribution == "uniform":
            return np.linspace(x_min, x_max, self.n_nodes)
        elif self.node_distribution == "clustered":
            # Sinh clustering near strike
            xi = np.linspace(0, 1, self.n_nodes)
            xi_center = (x_strike - x_min) / (x_max - x_min)
            xi_center = np.clip(xi_center, 0.1, 0.9)

            alpha = 2.0  # Clustering strength

            # Transform
            nodes_xi = np.zeros_like(xi)
            for i, t in enumerate(xi):
                if t <= xi_center:
                    s = t / xi_center
                    nodes_xi[i] = xi_center * (1 - np.sinh(alpha * (1 - s)) / np.sinh(alpha))
                else:
                    s = (t - xi_center) / (1 - xi_center)
                    nodes_xi[i] = xi_center + (1 - xi_center) * np.sinh(alpha * s) / np.sinh(alpha)

            return x_min + nodes_xi * (x_max - x_min)
        else:
            raise ValueError(f"Unknown node distribution: {self.node_distribution}")

    def _get_rbf(self, nodes: NDArray[np.float64]) -> RadialBasisFunction:
        """Get RBF with appropriate shape parameter."""
        if self.rbf_type == "polyharmonic":
            return PolyharmonicRBF(k=3)
        else:
            # Estimate shape parameter
            epsilon = estimate_shape_parameter(nodes.reshape(-1, 1))
            if self.rbf_type == "gaussian":
                return GaussianRBF(epsilon=epsilon)
            elif self.rbf_type == "mq":
                from quantpricer.numerics.pde.meshless.rbf import MultiquadricRBF
                return MultiquadricRBF(epsilon=epsilon)
            elif self.rbf_type == "imq":
                from quantpricer.numerics.pde.meshless.rbf import InverseMultiquadricRBF
                return InverseMultiquadricRBF(epsilon=epsilon)
            else:
                raise ValueError(f"Unknown RBF type: {self.rbf_type}")

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> RBFFDResult:
        """
        Price European option using RBF-FD.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            RBFFDResult with price and Greeks.
        """
        # Domain setup in log-space
        sigma = volatility
        x_spot = np.log(spot)
        x_strike = np.log(strike)

        sigma_sqrt_T = sigma * np.sqrt(maturity)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Create nodes
        nodes = self._create_nodes(x_min, x_max, x_strike)
        n_nodes = len(nodes)
        nodes_2d = nodes.reshape(-1, 1)  # For stencil computation

        # Get RBF
        rbf = self._get_rbf(nodes)

        # Build differentiation matrices
        D_x = compute_differentiation_matrix(
            nodes_2d, self.stencil_size, rbf, "dx", self.poly_degree
        )
        D_xx = compute_differentiation_matrix(
            nodes_2d, self.stencil_size, rbf, "dxx", self.poly_degree
        )

        # PDE coefficients
        mu = rate - dividend - 0.5 * sigma**2
        diffusion = 0.5 * sigma**2

        # PDE: ∂V/∂t + μ∂V/∂x + D∂²V/∂x² - rV = 0
        # Rearranged: ∂V/∂t = -μ∂V/∂x - D∂²V/∂x² + rV
        # For backward time τ = T - t: ∂V/∂τ = μ∂V/∂x + D∂²V/∂x² - rV = A*V
        # where A = μ*D_x + D*D_xx - r*I
        I = sparse.eye(n_nodes, format="csr")
        A = mu * D_x + diffusion * D_xx - rate * I

        # Time stepping
        dt = maturity / self.n_time

        # θ-scheme for ∂V/∂τ = A*V:
        # (I - θ*dt*A) V^{n+1} = (I + (1-θ)*dt*A) V^n
        LHS = I - self.theta * dt * A
        RHS_matrix = I + (1 - self.theta) * dt * A

        # Initial condition: payoff at maturity
        S_nodes = np.exp(nodes)
        if is_call:
            V = np.maximum(S_nodes - strike, 0.0)
        else:
            V = np.maximum(strike - S_nodes, 0.0)

        # Boundary values
        S_min, S_max = np.exp(x_min), np.exp(x_max)

        # Time stepping (backward from maturity)
        for n in range(self.n_time):
            tau = (n + 1) * dt
            discount = np.exp(-rate * tau)

            # Boundary conditions
            if is_call:
                bc_left = 0.0
                bc_right = max(S_max * np.exp(-dividend * tau) - strike * discount, 0.0)
            else:
                bc_left = max(strike * discount - S_min * np.exp(-dividend * tau), 0.0)
                bc_right = 0.0

            # RHS
            rhs = RHS_matrix @ V

            # Apply boundary conditions (modify first and last rows)
            LHS_bc = LHS.tolil()
            rhs_bc = rhs.copy()

            # Left boundary
            LHS_bc[0, :] = 0
            LHS_bc[0, 0] = 1
            rhs_bc[0] = bc_left

            # Right boundary
            LHS_bc[-1, :] = 0
            LHS_bc[-1, -1] = 1
            rhs_bc[-1] = bc_right

            # Solve
            V = spsolve(LHS_bc.tocsr(), rhs_bc)

        # Interpolate to spot
        price = self._interpolate(nodes, V, x_spot)

        # Compute Greeks
        delta, gamma = self._compute_greeks(nodes, V, x_spot, spot)

        return RBFFDResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            solution=V,
            nodes=nodes,
            n_nodes=n_nodes,
            stencil_size=self.stencil_size,
        )

    def price_american(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> RBFFDResult:
        """
        Price American option using RBF-FD with early exercise.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            RBFFDResult with price and Greeks.
        """
        # Domain setup
        sigma = volatility
        x_spot = np.log(spot)
        x_strike = np.log(strike)

        sigma_sqrt_T = sigma * np.sqrt(maturity)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Create nodes
        nodes = self._create_nodes(x_min, x_max, x_strike)
        n_nodes = len(nodes)
        nodes_2d = nodes.reshape(-1, 1)

        # Get RBF and build matrices
        rbf = self._get_rbf(nodes)
        D_x = compute_differentiation_matrix(
            nodes_2d, self.stencil_size, rbf, "dx", self.poly_degree
        )
        D_xx = compute_differentiation_matrix(
            nodes_2d, self.stencil_size, rbf, "dxx", self.poly_degree
        )

        # PDE operator (same as European)
        mu = rate - dividend - 0.5 * sigma**2
        diffusion = 0.5 * sigma**2

        I = sparse.eye(n_nodes, format="csr")
        A = mu * D_x + diffusion * D_xx - rate * I

        dt = maturity / self.n_time
        LHS = I - self.theta * dt * A
        RHS_matrix = I + (1 - self.theta) * dt * A

        # Initial condition and payoff
        S_nodes = np.exp(nodes)
        if is_call:
            payoff = np.maximum(S_nodes - strike, 0.0)
        else:
            payoff = np.maximum(strike - S_nodes, 0.0)

        V = payoff.copy()

        # Boundaries
        S_min, S_max = np.exp(x_min), np.exp(x_max)

        # Time stepping with early exercise
        for n in range(self.n_time):
            tau = (n + 1) * dt
            discount = np.exp(-rate * tau)

            if is_call:
                bc_left = 0.0
                bc_right = max(S_max - strike, 0.0)
            else:
                bc_left = max(strike - S_min, 0.0)
                bc_right = 0.0

            rhs = RHS_matrix @ V

            LHS_bc = LHS.tolil()
            rhs_bc = rhs.copy()

            LHS_bc[0, :] = 0
            LHS_bc[0, 0] = 1
            rhs_bc[0] = bc_left

            LHS_bc[-1, :] = 0
            LHS_bc[-1, -1] = 1
            rhs_bc[-1] = bc_right

            V_new = spsolve(LHS_bc.tocsr(), rhs_bc)

            # Apply early exercise constraint
            V = np.maximum(V_new, payoff)

        # Interpolate to spot
        price = self._interpolate(nodes, V, x_spot)
        delta, gamma = self._compute_greeks(nodes, V, x_spot, spot)

        return RBFFDResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            solution=V,
            nodes=nodes,
            n_nodes=n_nodes,
            stencil_size=self.stencil_size,
        )

    def _interpolate(
        self,
        nodes: NDArray[np.float64],
        V: NDArray[np.float64],
        x: float,
    ) -> float:
        """Interpolate solution at point x using linear interpolation."""
        idx = np.searchsorted(nodes, x, side="right") - 1
        idx = np.clip(idx, 0, len(nodes) - 2)

        x_left = nodes[idx]
        x_right = nodes[idx + 1]
        t = (x - x_left) / (x_right - x_left)

        return float((1 - t) * V[idx] + t * V[idx + 1])

    def _compute_greeks(
        self,
        nodes: NDArray[np.float64],
        V: NDArray[np.float64],
        x_spot: float,
        spot: float,
    ) -> tuple[Optional[float], Optional[float]]:
        """Compute delta and gamma using finite differences."""
        idx = np.searchsorted(nodes, x_spot, side="right") - 1
        idx = np.clip(idx, 1, len(nodes) - 2)

        x_m = nodes[idx - 1]
        x_0 = nodes[idx]
        x_p = nodes[idx + 1]

        V_m = V[idx - 1]
        V_0 = V[idx]
        V_p = V[idx + 1]

        # Central differences
        dVdx = (V_p - V_m) / (x_p - x_m)

        h1 = x_0 - x_m
        h2 = x_p - x_0
        d2Vdx2 = 2 * (V_m / (h1 * (h1 + h2)) - V_0 / (h1 * h2) + V_p / (h2 * (h1 + h2)))

        # Convert to S-space
        delta = dVdx / spot
        gamma = (d2Vdx2 - dVdx) / spot**2

        return float(delta), float(gamma)


def get_default_rbffd_solver(
    n_nodes: int = 100,
    stencil_size: int = 5,
) -> RBFFDSolver1D:
    """Get default RBF-FD solver."""
    return RBFFDSolver1D(n_nodes=n_nodes, stencil_size=stencil_size)
