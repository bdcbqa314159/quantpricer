"""
Chebyshev Pseudo-Spectral Method for Option Pricing
====================================================

Spectral method using Chebyshev polynomials for solving the Black-Scholes PDE.

The Chebyshev pseudo-spectral method achieves exponential convergence for smooth
problems by representing the solution as a sum of Chebyshev polynomials.

Key features:
- Chebyshev-Gauss-Lobatto (CGL) grid points for optimal interpolation
- Spectral differentiation matrices for high-accuracy derivatives
- Natural clustering of points near boundaries
- Exponential convergence for smooth solutions

References:
    Trefethen, L.N. (2000). "Spectral Methods in MATLAB"
    Kopriva, D.A. (2009). "Implementing Spectral Methods for PDEs"
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray
from scipy import linalg


def chebyshev_points(n: int) -> NDArray[np.float64]:
    """
    Compute Chebyshev-Gauss-Lobatto (CGL) points on [-1, 1].

    x_j = cos(jπ/N), j = 0, 1, ..., N

    These are the extrema of the Chebyshev polynomial T_N(x).

    Args:
        n: Number of points (n+1 total including endpoints)

    Returns:
        Array of n+1 CGL points in descending order (from 1 to -1)
    """
    j = np.arange(n + 1)
    return np.cos(np.pi * j / n)


def chebyshev_diff_matrix(n: int) -> NDArray[np.float64]:
    """
    Compute the Chebyshev spectral differentiation matrix.

    The matrix D satisfies: (d/dx)f(x_j) ≈ Σ D_jk f(x_k)

    Uses the formula from Trefethen (2000), Spectral Methods in MATLAB.

    Args:
        n: Degree (n+1 points)

    Returns:
        (n+1) x (n+1) differentiation matrix
    """
    if n == 0:
        return np.array([[0.0]])

    x = chebyshev_points(n)
    c = np.ones(n + 1)
    c[0] = 2.0
    c[n] = 2.0
    c = c * ((-1.0) ** np.arange(n + 1))

    # Use outer product formulation
    # dX[j,k] = x[j] - x[k]
    X = np.tile(x.reshape(-1, 1), (1, n + 1))
    dX = X - X.T

    # Off-diagonal entries: D[j,k] = c[j]/c[k] / (x[j] - x[k])
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))

    # Diagonal entries (negative sum of rows)
    D = D - np.diag(D.sum(axis=1))

    return D


def chebyshev_second_diff_matrix(n: int) -> NDArray[np.float64]:
    """
    Compute second derivative matrix D^2.

    Args:
        n: Degree (n+1 points)

    Returns:
        (n+1) x (n+1) second differentiation matrix
    """
    D = chebyshev_diff_matrix(n)
    return D @ D


def map_to_physical_domain(
    x_cheb: NDArray[np.float64],
    x_min: float,
    x_max: float,
) -> NDArray[np.float64]:
    """
    Map Chebyshev points from [-1, 1] to physical domain [x_min, x_max].

    Linear mapping: x_phys = (x_max - x_min)/2 * x_cheb + (x_max + x_min)/2

    Args:
        x_cheb: Chebyshev points in [-1, 1]
        x_min: Lower bound of physical domain
        x_max: Upper bound of physical domain

    Returns:
        Points mapped to physical domain
    """
    return 0.5 * (x_max - x_min) * x_cheb + 0.5 * (x_max + x_min)


def scale_diff_matrix(
    D: NDArray[np.float64],
    x_min: float,
    x_max: float,
) -> NDArray[np.float64]:
    """
    Scale differentiation matrix for physical domain.

    For linear mapping x = ax_cheb + b, we have d/dx = (1/a) d/dx_cheb.

    Args:
        D: Differentiation matrix for [-1, 1]
        x_min: Lower bound of physical domain
        x_max: Upper bound of physical domain

    Returns:
        Scaled differentiation matrix

    Raises:
        ValueError: If x_max <= x_min
    """
    if x_max <= x_min:
        raise ValueError(f"x_max must be greater than x_min, got x_max={x_max}, x_min={x_min}")
    scale = 2.0 / (x_max - x_min)
    return scale * D


@dataclass
class ChebyshevResult:
    """Result from Chebyshev spectral option pricing."""

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None
    n_points: int = 0
    n_time_steps: int = 0

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


@dataclass
class ChebyshevSolver:
    """
    Chebyshev pseudo-spectral solver for option pricing.

    Solves the Black-Scholes PDE using Chebyshev collocation.

    The PDE in log-space (x = ln(S))::

        ∂V/∂t + μ ∂V/∂x + D ∂²V/∂x² - rV = 0

    where μ = r - q - σ²/2, D = σ²/2

    Example:
        >>> from quantpricer.numerics.pde.spectral import ChebyshevSolver
        >>> solver = ChebyshevSolver(n_points=64, n_time_steps=100)
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_call=True,
        ... )
        >>> print(f"Price: {result.price:.6f}")

    Attributes:
        n_points: Number of Chebyshev collocation points
        n_time_steps: Number of time steps
        n_stdev: Domain size in standard deviations from spot
        theta: Time-stepping parameter (0.5 = Crank-Nicolson)
    """

    n_points: int = 64
    n_time_steps: int = 100
    n_stdev: float = 5.0
    theta: float = 0.5  # Crank-Nicolson

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> ChebyshevResult:
        """
        Price European option using Chebyshev spectral method.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            ChebyshevResult with price and Greeks.
        """
        sigma = volatility
        r = rate
        q = dividend
        T = maturity
        N = self.n_points
        M = self.n_time_steps

        # Domain setup in log-space
        x_spot = np.log(spot)
        sigma_sqrt_T = sigma * np.sqrt(T)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Chebyshev grid
        x_cheb = chebyshev_points(N)
        x = map_to_physical_domain(x_cheb, x_min, x_max)
        S = np.exp(x)

        # Differentiation matrices (scaled for physical domain)
        D1 = chebyshev_diff_matrix(N)
        D1_scaled = scale_diff_matrix(D1, x_min, x_max)
        D2_scaled = D1_scaled @ D1_scaled

        # PDE coefficients
        mu = r - q - 0.5 * sigma**2
        diff_coeff = 0.5 * sigma**2

        # Build spatial operator L = μ D1 + D D2 - r I
        # Note: ∂V/∂τ = L V (where τ = T - t, backward time)
        L = mu * D1_scaled + diff_coeff * D2_scaled - r * np.eye(N + 1)

        # Terminal condition (payoff at maturity)
        if is_call:
            V = np.maximum(S - strike, 0.0)
        else:
            V = np.maximum(strike - S, 0.0)

        # Time stepping parameters
        dt = T / M
        theta = self.theta

        # For implicit/Crank-Nicolson, we need to handle boundaries
        # Interior points: indices 1 to N-1
        # Boundary points: indices 0 and N

        # Extract interior operator
        L_int = L[1:N, 1:N]
        I_int = np.eye(N - 1)

        # LHS and RHS matrices for theta-scheme
        # (I - θ dt L) V^{n+1} = (I + (1-θ) dt L) V^n
        A = I_int - theta * dt * L_int
        B = I_int + (1 - theta) * dt * L_int

        # Time stepping (backward from maturity)
        for n in range(M):
            # Current boundary values
            V_left = V[N]   # x = x_min (S small)
            V_right = V[0]  # x = x_max (S large)

            # Boundary conditions for European options
            tau = (n + 1) * dt  # Time to maturity at next step

            if is_call:
                # V(S_min) ≈ 0
                V_bc_left = 0.0
                # V(S_max) ≈ S_max - K e^{-r τ}
                V_bc_right = S[0] * np.exp(-q * tau) - strike * np.exp(-r * tau)
                V_bc_right = max(V_bc_right, 0.0)
            else:
                # V(S_min) ≈ K e^{-r τ} - S_min
                V_bc_left = strike * np.exp(-r * tau) - S[N] * np.exp(-q * tau)
                V_bc_left = max(V_bc_left, 0.0)
                # V(S_max) ≈ 0
                V_bc_right = 0.0

            # RHS with boundary contributions
            rhs = B @ V[1:N]

            # Add boundary contributions from explicit part
            rhs += (1 - theta) * dt * (
                L[1:N, 0] * V_right + L[1:N, N] * V_left
            )

            # Add boundary contributions from implicit part (known BCs)
            rhs += theta * dt * (
                L[1:N, 0] * V_bc_right + L[1:N, N] * V_bc_left
            )

            # Solve for interior values
            V_new = np.zeros(N + 1)
            V_new[1:N] = linalg.solve(A, rhs)
            V_new[0] = V_bc_right
            V_new[N] = V_bc_left

            V = V_new

        # Interpolate price at spot using barycentric formula
        price = self._barycentric_interpolate(x_cheb, V, x_spot, x_min, x_max)

        # Compute Greeks
        delta, gamma = self._compute_greeks(
            x_cheb, V, x_spot, spot, x_min, x_max, D1_scaled
        )

        return ChebyshevResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            n_points=N + 1,
            n_time_steps=M,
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
    ) -> ChebyshevResult:
        """
        Price American option using Chebyshev spectral method with penalty.

        Uses penalty method to enforce early exercise constraint.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            ChebyshevResult with price and Greeks.
        """
        # For American calls without dividends, equal to European
        if is_call and dividend == 0:
            return self.price_european(
                spot, strike, maturity, volatility, rate, dividend, is_call
            )

        sigma = volatility
        r = rate
        q = dividend
        T = maturity
        N = self.n_points
        M = self.n_time_steps

        # Domain setup
        x_spot = np.log(spot)
        sigma_sqrt_T = sigma * np.sqrt(T)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Chebyshev grid
        x_cheb = chebyshev_points(N)
        x = map_to_physical_domain(x_cheb, x_min, x_max)
        S = np.exp(x)

        # Differentiation matrices
        D1 = chebyshev_diff_matrix(N)
        D1_scaled = scale_diff_matrix(D1, x_min, x_max)
        D2_scaled = D1_scaled @ D1_scaled

        # PDE coefficients
        mu = r - q - 0.5 * sigma**2
        diff_coeff = 0.5 * sigma**2

        # Spatial operator
        L = mu * D1_scaled + diff_coeff * D2_scaled - r * np.eye(N + 1)

        # Terminal condition
        if is_call:
            intrinsic = np.maximum(S - strike, 0.0)
        else:
            intrinsic = np.maximum(strike - S, 0.0)
        V = intrinsic.copy()

        # Time stepping
        dt = T / M
        theta = self.theta

        L_int = L[1:N, 1:N]
        I_int = np.eye(N - 1)
        A = I_int - theta * dt * L_int
        B = I_int + (1 - theta) * dt * L_int

        for n in range(M):
            tau = (n + 1) * dt

            # Boundary conditions
            if is_call:
                V_bc_left = 0.0
                V_bc_right = max(S[0] * np.exp(-q * tau) - strike * np.exp(-r * tau), 0.0)
            else:
                V_bc_left = max(strike * np.exp(-r * tau) - S[N] * np.exp(-q * tau), 0.0)
                V_bc_right = 0.0

            # RHS
            rhs = B @ V[1:N]
            rhs += (1 - theta) * dt * (L[1:N, 0] * V[0] + L[1:N, N] * V[N])
            rhs += theta * dt * (L[1:N, 0] * V_bc_right + L[1:N, N] * V_bc_left)

            # Solve
            V_new = np.zeros(N + 1)
            V_new[1:N] = linalg.solve(A, rhs)
            V_new[0] = V_bc_right
            V_new[N] = V_bc_left

            # Early exercise constraint
            V = np.maximum(V_new, intrinsic)

        # Interpolate at spot
        price = self._barycentric_interpolate(x_cheb, V, x_spot, x_min, x_max)

        # Greeks
        delta, gamma = self._compute_greeks(
            x_cheb, V, x_spot, spot, x_min, x_max, D1_scaled
        )

        return ChebyshevResult(
            price=max(price, intrinsic[np.argmin(np.abs(x - x_spot))]),
            delta=delta,
            gamma=gamma,
            n_points=N + 1,
            n_time_steps=M,
        )

    def _barycentric_interpolate(
        self,
        x_cheb: NDArray[np.float64],
        V: NDArray[np.float64],
        x_target: float,
        x_min: float,
        x_max: float,
    ) -> float:
        """
        Barycentric interpolation at Chebyshev points.

        Uses barycentric formula for stable interpolation.
        """
        N = len(x_cheb) - 1

        # Map target to [-1, 1]
        xi = 2.0 * (x_target - x_min) / (x_max - x_min) - 1.0

        # Barycentric weights
        w = np.ones(N + 1)
        w[0] = 0.5
        w[N] = 0.5
        w = w * ((-1.0) ** np.arange(N + 1))

        # Check if xi is a grid point
        diff = xi - x_cheb
        if np.any(np.abs(diff) < 1e-14):
            idx = np.argmin(np.abs(diff))
            return V[idx]

        # Barycentric formula
        terms = w / diff
        return np.dot(terms, V) / np.sum(terms)

    def _compute_greeks(
        self,
        x_cheb: NDArray[np.float64],
        V: NDArray[np.float64],
        x_spot: float,
        spot: float,
        x_min: float,
        x_max: float,
        D1_scaled: NDArray[np.float64],
    ) -> Tuple[float, float]:
        """
        Compute Delta and Gamma using spectral differentiation.
        """
        # dV/dx using spectral differentiation
        dV_dx = D1_scaled @ V

        # d²V/dx² using spectral differentiation
        d2V_dx2 = D1_scaled @ dV_dx

        # Interpolate derivatives at spot
        dV_dx_spot = self._barycentric_interpolate(
            x_cheb, dV_dx, x_spot, x_min, x_max
        )
        d2V_dx2_spot = self._barycentric_interpolate(
            x_cheb, d2V_dx2, x_spot, x_min, x_max
        )

        # Convert to S-space
        # dV/dS = (1/S) dV/dx
        # d²V/dS² = (1/S²)(d²V/dx² - dV/dx)
        delta = dV_dx_spot / spot
        gamma = (d2V_dx2_spot - dV_dx_spot) / spot**2

        return delta, gamma


def get_default_chebyshev_solver(
    n_points: int = 64,
    n_time_steps: int = 100,
) -> ChebyshevSolver:
    """Get default Chebyshev spectral solver."""
    return ChebyshevSolver(n_points=n_points, n_time_steps=n_time_steps)
