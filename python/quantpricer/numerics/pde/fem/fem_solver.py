"""
Finite Element Solver for Option Pricing
========================================

Galerkin FEM solver for the Black-Scholes PDE.

The Black-Scholes PDE in log-space (x = ln(S)):

    ∂V/∂t + μ ∂V/∂x + (σ²/2) ∂²V/∂x² - rV = 0

where μ = r - q - σ²/2.

Weak form (after integration by parts):

    M dV/dt + C V - K V - r M V = 0

where:
- M: Mass matrix (∫ φ_i φ_j dx)
- K: Stiffness matrix ((σ²/2) ∫ φ'_i φ'_j dx)
- C: Convection matrix (μ ∫ φ_i φ'_j dx)

Time discretization uses θ-scheme (θ=0.5 for Crank-Nicolson).
"""

from dataclasses import dataclass, field
from typing import Optional, Callable
import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

from quantpricer.numerics.pde.fem.mesh import Mesh1D, create_option_mesh
from quantpricer.numerics.pde.fem.basis_functions import (
    BasisFunction,
    LinearBasis,
    QuadraticBasis,
    get_basis,
)
from quantpricer.numerics.pde.fem.assembly import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    assemble_convection_matrix,
    get_node_coordinates,
    _get_total_dofs,
)


@dataclass
class FEMResult:
    """
    Result from FEM option pricing.

    Attributes:
        price: Option price at spot
        delta: Delta (dV/dS)
        gamma: Gamma (d²V/dS²)
        solution: Solution vector at all DOFs
        mesh: The mesh used
        n_elements: Number of elements
        basis_order: Polynomial order of basis
    """

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    solution: Optional[NDArray[np.float64]] = None
    mesh: Optional[Mesh1D] = None
    n_elements: int = 0
    basis_order: int = 1

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


@dataclass
class FEMSolver1D:
    """
    1D Finite Element solver for Black-Scholes PDE.

    Uses Galerkin FEM with P1 (linear) or P2 (quadratic) basis functions.
    Time stepping via θ-scheme (Crank-Nicolson by default).

    Example:
        >>> from quantpricer.numerics.pde.fem import FEMSolver1D
        >>> solver = FEMSolver1D(n_elements=100, basis_order=1)
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, dividend=0.0,
        ...     is_call=True,
        ... )
        >>> print(f"Price: {result.price:.4f}")
    """

    n_elements: int = 100  # Number of mesh elements
    n_time: int = 100  # Number of time steps
    basis_order: int = 1  # 1 for P1 (linear), 2 for P2 (quadratic)
    theta: float = 0.5  # 0=explicit, 1=implicit, 0.5=Crank-Nicolson
    n_stdev: float = 5.0  # Domain size in std devs
    mesh_concentration: float = 0.4  # Mesh refinement near strike

    def __post_init__(self):
        """Validate parameters."""
        if self.n_elements < 10:
            raise ValueError("Need at least 10 elements")
        if self.n_time < 10:
            raise ValueError("Need at least 10 time steps")
        if self.basis_order not in (1, 2):
            raise ValueError("basis_order must be 1 (P1) or 2 (P2)")
        if not 0 <= self.theta <= 1:
            raise ValueError("theta must be in [0, 1]")

    def _create_mesh(
        self,
        spot: float,
        strike: float,
        volatility: float,
        maturity: float,
    ) -> Mesh1D:
        """Create mesh for option pricing."""
        return create_option_mesh(
            spot=spot,
            strike=strike,
            volatility=volatility,
            maturity=maturity,
            n_elements=self.n_elements,
            n_stdev=self.n_stdev,
            concentration=self.mesh_concentration,
        )

    def _get_basis(self) -> BasisFunction:
        """Get basis functions."""
        return get_basis(self.basis_order)

    def _apply_dirichlet_bc(
        self,
        matrix: sparse.csr_matrix,
        rhs: NDArray[np.float64],
        bc_indices: list[int],
        bc_values: NDArray[np.float64],
    ) -> tuple[sparse.csr_matrix, NDArray[np.float64]]:
        """
        Apply Dirichlet boundary conditions.

        Modifies matrix row to identity and RHS to prescribed value.
        """
        matrix = matrix.tolil()  # Convert to LIL for efficient row modification

        for idx, val in zip(bc_indices, bc_values):
            # Clear row
            matrix[idx, :] = 0
            # Set diagonal to 1
            matrix[idx, idx] = 1
            # Set RHS
            rhs[idx] = val

        return matrix.tocsr(), rhs

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> FEMResult:
        """
        Price European option using FEM.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            FEMResult with price, delta, gamma.
        """
        # Create mesh in log-space
        mesh = self._create_mesh(spot, strike, volatility, maturity)
        basis = self._get_basis()

        # Get node coordinates
        x_nodes = get_node_coordinates(mesh, basis)
        n_dofs = len(x_nodes)

        # PDE coefficients
        sigma = volatility
        mu = rate - dividend - 0.5 * sigma**2  # Drift in log-space

        # Assemble matrices
        M = assemble_mass_matrix(mesh, basis)
        K = assemble_stiffness_matrix(mesh, basis, 0.5 * sigma**2)
        C = assemble_convection_matrix(mesh, basis, mu)

        # System matrix: A = -C + K + r*M
        # The PDE is: M dV/dt + C V - K V - r M V = 0
        # So: M dV/dt = (K - C + r M) V = -A V where A = C - K - r M
        # For backward stepping (τ = T - t): M dV/dτ = A V
        A = C - K - rate * M

        # Time stepping
        dt = maturity / self.n_time

        # θ-scheme matrices
        # (M - θ dt A) V^{n+1} = (M + (1-θ) dt A) V^n
        LHS = M - self.theta * dt * A
        RHS_matrix = M + (1 - self.theta) * dt * A

        # Initial condition: payoff at maturity
        S_nodes = np.exp(x_nodes)
        if is_call:
            V = np.maximum(S_nodes - strike, 0.0)
        else:
            V = np.maximum(strike - S_nodes, 0.0)

        # Boundary condition values
        x_min, x_max = mesh.x_min, mesh.x_max
        S_min, S_max = np.exp(x_min), np.exp(x_max)

        # Time stepping (backward from maturity to now)
        for n in range(self.n_time):
            tau = (n + 1) * dt  # Time from maturity
            t = maturity - tau  # Time from now

            # Boundary conditions at current time
            discount = np.exp(-rate * tau)
            if is_call:
                # Call: V(S_min) ≈ 0, V(S_max) ≈ S_max - K*e^{-r*tau}
                bc_left = 0.0
                bc_right = max(S_max * np.exp(-dividend * tau) - strike * discount, 0.0)
            else:
                # Put: V(S_min) ≈ K*e^{-r*tau} - S_min, V(S_max) ≈ 0
                bc_left = max(strike * discount - S_min * np.exp(-dividend * tau), 0.0)
                bc_right = 0.0

            # RHS
            rhs = RHS_matrix @ V

            # Apply boundary conditions
            bc_indices = [0, n_dofs - 1]
            bc_values = np.array([bc_left, bc_right])

            LHS_bc, rhs_bc = self._apply_dirichlet_bc(
                LHS.copy(), rhs.copy(), bc_indices, bc_values
            )

            # Solve
            V = spsolve(LHS_bc, rhs_bc)

        # Interpolate to spot
        x_spot = np.log(spot)
        price = self._interpolate(x_nodes, V, x_spot, basis)

        # Compute Greeks via finite differences on the solution
        delta, gamma = self._compute_greeks(x_nodes, V, x_spot, spot, basis)

        return FEMResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            solution=V,
            mesh=mesh,
            n_elements=self.n_elements,
            basis_order=self.basis_order,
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
    ) -> FEMResult:
        """
        Price American option using FEM with penalty method.

        Uses projected SOR / penalty approach for early exercise constraint.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            FEMResult with price, delta, gamma.
        """
        # Create mesh in log-space
        mesh = self._create_mesh(spot, strike, volatility, maturity)
        basis = self._get_basis()

        # Get node coordinates
        x_nodes = get_node_coordinates(mesh, basis)
        n_dofs = len(x_nodes)

        # PDE coefficients
        sigma = volatility
        mu = rate - dividend - 0.5 * sigma**2

        # Assemble matrices
        M = assemble_mass_matrix(mesh, basis)
        K = assemble_stiffness_matrix(mesh, basis, 0.5 * sigma**2)
        C = assemble_convection_matrix(mesh, basis, mu)

        A = C - K - rate * M

        # Time stepping
        dt = maturity / self.n_time

        LHS = M - self.theta * dt * A
        RHS_matrix = M + (1 - self.theta) * dt * A

        # Initial condition and payoff
        S_nodes = np.exp(x_nodes)
        if is_call:
            payoff = np.maximum(S_nodes - strike, 0.0)
        else:
            payoff = np.maximum(strike - S_nodes, 0.0)

        V = payoff.copy()

        # Boundary values
        x_min, x_max = mesh.x_min, mesh.x_max
        S_min, S_max = np.exp(x_min), np.exp(x_max)

        # Time stepping with early exercise
        for n in range(self.n_time):
            tau = (n + 1) * dt
            t = maturity - tau

            # Update payoff for current time (for American, payoff is time-independent)
            # But we still need to apply exercise constraint

            # Boundary conditions
            discount = np.exp(-rate * tau)
            if is_call:
                bc_left = 0.0
                bc_right = max(S_max - strike, 0.0)  # Intrinsic at boundary
            else:
                bc_left = max(strike - S_min, 0.0)
                bc_right = 0.0

            # RHS
            rhs = RHS_matrix @ V

            # Apply boundary conditions
            bc_indices = [0, n_dofs - 1]
            bc_values = np.array([bc_left, bc_right])

            LHS_bc, rhs_bc = self._apply_dirichlet_bc(
                LHS.copy(), rhs.copy(), bc_indices, bc_values
            )

            # Solve
            V_new = spsolve(LHS_bc, rhs_bc)

            # Apply early exercise constraint
            V = np.maximum(V_new, payoff)

        # Interpolate to spot
        x_spot = np.log(spot)
        price = self._interpolate(x_nodes, V, x_spot, basis)

        # Greeks
        delta, gamma = self._compute_greeks(x_nodes, V, x_spot, spot, basis)

        return FEMResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            solution=V,
            mesh=mesh,
            n_elements=self.n_elements,
            basis_order=self.basis_order,
        )

    def _interpolate(
        self,
        x_nodes: NDArray[np.float64],
        V: NDArray[np.float64],
        x: float,
        basis: BasisFunction,
    ) -> float:
        """
        Interpolate solution at point x.

        For P1: linear interpolation
        For P2: quadratic interpolation using element basis
        """
        # Find containing element
        idx = np.searchsorted(x_nodes[: self.n_elements + 1], x, side="right") - 1
        idx = np.clip(idx, 0, self.n_elements - 1)

        if basis.order == 1:
            # Linear interpolation
            x_left = x_nodes[idx]
            x_right = x_nodes[idx + 1]
            t = (x - x_left) / (x_right - x_left)
            return float((1 - t) * V[idx] + t * V[idx + 1])
        else:
            # P2: quadratic interpolation
            # Nodes: idx (left), n_elements+1+idx (mid), idx+1 (right)
            i_left = idx
            i_mid = self.n_elements + 1 + idx
            i_right = idx + 1

            x_left = x_nodes[i_left]
            x_right = x_nodes[i_right]

            # Map to reference element [0, 1]
            xi = (x - x_left) / (x_right - x_left)

            # Evaluate P2 basis
            phi = basis.evaluate(np.array([xi]))[0]

            return float(phi[0] * V[i_left] + phi[1] * V[i_mid] + phi[2] * V[i_right])

    def _compute_greeks(
        self,
        x_nodes: NDArray[np.float64],
        V: NDArray[np.float64],
        x_spot: float,
        spot: float,
        basis: BasisFunction,
    ) -> tuple[Optional[float], Optional[float]]:
        """
        Compute delta and gamma from solution.

        Delta = dV/dS = (1/S) dV/dx
        Gamma = d²V/dS² = (1/S²)(d²V/dx² - dV/dx)

        We always use finite differences on the vertex nodes (not midpoints)
        for stability and consistency between P1 and P2.
        """
        # Get vertex nodes only (first n_elements + 1 nodes for both P1 and P2)
        n_vertices = self.n_elements + 1
        x_vertices = x_nodes[:n_vertices]
        V_vertices = V[:n_vertices]

        # Find element containing spot using vertices
        idx = np.searchsorted(x_vertices, x_spot, side="right") - 1
        idx = np.clip(idx, 1, n_vertices - 2)  # Need neighbors for FD

        # Use finite differences on vertex nodes
        x_m = x_vertices[idx - 1]
        x_0 = x_vertices[idx]
        x_p = x_vertices[idx + 1]

        V_m = V_vertices[idx - 1]
        V_0 = V_vertices[idx]
        V_p = V_vertices[idx + 1]

        # dV/dx via central difference
        dVdx = (V_p - V_m) / (x_p - x_m)

        # d²V/dx² via second-order FD
        h1 = x_0 - x_m
        h2 = x_p - x_0
        d2Vdx2 = 2 * (V_m / (h1 * (h1 + h2)) - V_0 / (h1 * h2) + V_p / (h2 * (h1 + h2)))

        # Convert to S-derivatives
        # dV/dS = (1/S) dV/dx
        # d²V/dS² = (1/S²)(d²V/dx² - dV/dx)
        delta = dVdx / spot
        gamma = (d2Vdx2 - dVdx) / spot**2

        return float(delta), float(gamma)


def get_default_fem_solver(
    n_elements: int = 100,
    basis_order: int = 1,
) -> FEMSolver1D:
    """Get default FEM solver."""
    return FEMSolver1D(n_elements=n_elements, basis_order=basis_order)
