"""
2D Finite Difference Operators
==============================

Differential operators for 2D PDE problems.

For the Heston PDE in (x, v) where x = ln(S):

∂V/∂t + L[V] = 0

L[V] = L1[V] + L2[V] + L0[V] - rV

where:
- L1[V]: x-direction (log-spot)
  = (r - q - v/2) ∂V/∂x + (v/2) ∂²V/∂x²

- L2[V]: v-direction (variance)
  = κ(θ - v) ∂V/∂v + (σ²v/2) ∂²V/∂v²

- L0[V]: Mixed derivative (correlation)
  = ρσv ∂²V/∂x∂v
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.tridiagonal import ThomasAlgorithm


@dataclass
class HestonOperators:
    """
    Finite difference operators for Heston PDE.

    Builds the tridiagonal matrices for each direction and
    the explicit matrix for mixed derivatives.

    Heston PDE::

        ∂V/∂t = -(r-q-v/2)∂V/∂x - (v/2)∂²V/∂x²
                - κ(θ-v)∂V/∂v - (σ²v/2)∂²V/∂v²
                - ρσv ∂²V/∂x∂v + rV
    """

    # Model parameters
    rate: float  # r
    dividend: float  # q
    kappa: float  # Mean reversion speed
    theta: float  # Long-term variance
    sigma: float  # Vol of vol
    rho: float  # Correlation

    # Grid
    x: NDArray[np.float64]  # Log-spot points
    v: NDArray[np.float64]  # Variance points
    dx: float  # Spacing in x
    dv: NDArray[np.float64]  # Spacing in v (can be non-uniform)

    def __post_init__(self):
        self.nx = len(self.x)
        self.nv = len(self.v)

        # Precompute coefficients
        self._precompute_coefficients()

    def _precompute_coefficients(self):
        """Precompute FD coefficients for each variance level."""
        # For each v level, we have different coefficients in x-direction
        # because the diffusion depends on v

        # X-direction coefficients (vary with v)
        # L1[V] = a1(v) V_{i-1,j} + b1(v) V_{i,j} + c1(v) V_{i+1,j}
        self._a1 = np.zeros((self.nx, self.nv))  # Lower diagonal
        self._b1 = np.zeros((self.nx, self.nv))  # Main diagonal
        self._c1 = np.zeros((self.nx, self.nv))  # Upper diagonal

        # V-direction coefficients (vary with v due to σ²v term)
        self._a2 = np.zeros((self.nx, self.nv))
        self._b2 = np.zeros((self.nx, self.nv))
        self._c2 = np.zeros((self.nx, self.nv))

        dx = self.dx
        r, q = self.rate, self.dividend

        for j, vj in enumerate(self.v):
            # X-direction operator L1 for backward PDE (∂V/∂τ = L[V])
            # L1[V] = (r - q - v/2) ∂V/∂x + (v/2) ∂²V/∂x²
            drift_x = r - q - 0.5 * vj  # Positive for backward stepping
            diff_x = 0.5 * vj

            # Central differences
            # ∂V/∂x ≈ (V_{i+1} - V_{i-1}) / (2*dx)
            # ∂²V/∂x² ≈ (V_{i+1} - 2*V_{i} + V_{i-1}) / dx²

            conv_coeff = drift_x / (2 * dx)  # Convection
            diff_coeff = diff_x / (dx * dx)  # Diffusion

            self._a1[:, j] = diff_coeff - conv_coeff  # V_{i-1}
            self._b1[:, j] = -2 * diff_coeff  # V_{i}
            self._c1[:, j] = diff_coeff + conv_coeff  # V_{i+1}

        # V-direction coefficients
        for j in range(self.nv):
            vj = self.v[j]

            # Use average spacing for interior points
            if j == 0:
                dv_minus = self.dv[0]
                dv_plus = self.dv[0]
            elif j == self.nv - 1:
                dv_minus = self.dv[-1]
                dv_plus = self.dv[-1]
            else:
                dv_minus = self.dv[j - 1]
                dv_plus = self.dv[j]

            dv_avg = 0.5 * (dv_minus + dv_plus)

            # Guard against division by zero for very small grid spacing
            if dv_avg < 1e-14:
                dv_avg = 1e-14

            # L2[V] = κ(θ-v)∂V/∂v + (σ²v/2)∂²V/∂v²  (backward stepping)
            drift_v = self.kappa * (self.theta - vj)
            diff_v = 0.5 * self.sigma**2 * vj

            # Finite differences (central, adjusted for non-uniform)
            conv_coeff = drift_v / (2 * dv_avg)
            diff_coeff = diff_v / (dv_avg * dv_avg)

            self._a2[:, j] = diff_coeff - conv_coeff
            self._b2[:, j] = -2 * diff_coeff
            self._c2[:, j] = diff_coeff + conv_coeff

    def apply_L1(
        self,
        V: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Apply x-direction operator L1[V].

        Args:
            V: Solution array (nx, nv)

        Returns:
            L1[V] array (nx, nv)
        """
        result = np.zeros_like(V)

        for j in range(self.nv):
            # Interior points
            for i in range(1, self.nx - 1):
                result[i, j] = (
                    self._a1[i, j] * V[i - 1, j]
                    + self._b1[i, j] * V[i, j]
                    + self._c1[i, j] * V[i + 1, j]
                )

        return result

    def apply_L2(
        self,
        V: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Apply v-direction operator L2[V].

        Args:
            V: Solution array (nx, nv)

        Returns:
            L2[V] array (nx, nv)
        """
        result = np.zeros_like(V)

        for i in range(self.nx):
            # Interior points in v
            for j in range(1, self.nv - 1):
                result[i, j] = (
                    self._a2[i, j] * V[i, j - 1]
                    + self._b2[i, j] * V[i, j]
                    + self._c2[i, j] * V[i, j + 1]
                )

        return result

    def apply_L0(
        self,
        V: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Apply mixed derivative operator L0[V] = -ρσv ∂²V/∂x∂v.

        Uses central differences for the cross derivative.

        Args:
            V: Solution array (nx, nv)

        Returns:
            L0[V] array (nx, nv)
        """
        result = np.zeros_like(V)
        dx = self.dx

        for j in range(1, self.nv - 1):
            vj = self.v[j]
            dv_avg = 0.5 * (self.dv[j - 1] + self.dv[j])

            # Cross derivative coefficient for backward stepping
            # L0[V] = ρσv ∂²V/∂x∂v
            # ∂²V/∂x∂v ≈ (V_{i+1,j+1} - V_{i+1,j-1} - V_{i-1,j+1} + V_{i-1,j-1}) / (4*dx*dv)
            coeff = self.rho * self.sigma * vj / (4 * dx * dv_avg)

            for i in range(1, self.nx - 1):
                result[i, j] = coeff * (
                    V[i + 1, j + 1] - V[i + 1, j - 1] - V[i - 1, j + 1] + V[i - 1, j - 1]
                )

        return result

    def apply_discount(
        self,
        V: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Apply discount term rV.

        Args:
            V: Solution array (nx, nv)

        Returns:
            rV array
        """
        return self.rate * V

    def get_x_tridiag_coeffs(
        self,
        j: int,
        dt: float,
        theta: float,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        Get tridiagonal coefficients for x-direction implicit solve.

        Returns coefficients for system: (I - θ*dt*L1) V = RHS

        Args:
            j: Variance index
            dt: Time step
            theta: Implicitness parameter

        Returns:
            (lower, diag, upper) tridiagonal coefficients
        """
        n = self.nx

        lower = np.zeros(n - 1)
        diag = np.ones(n)
        upper = np.zeros(n - 1)

        # Interior points
        # Discount is handled in explicit step, not here
        for i in range(1, n - 1):
            lower[i - 1] = -theta * dt * self._a1[i, j]
            diag[i] = 1 - theta * dt * self._b1[i, j]
            upper[i] = -theta * dt * self._c1[i, j]

        # Boundary conditions (Dirichlet)
        diag[0] = 1.0
        diag[-1] = 1.0
        if n > 2:
            upper[0] = 0.0
            lower[-1] = 0.0

        return lower, diag, upper

    def get_v_tridiag_coeffs(
        self,
        i: int,
        dt: float,
        theta: float,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        Get tridiagonal coefficients for v-direction implicit solve.

        Returns coefficients for system: (I - θ*dt*L2) V = RHS

        Args:
            i: Log-spot index
            dt: Time step
            theta: Implicitness parameter

        Returns:
            (lower, diag, upper) tridiagonal coefficients
        """
        n = self.nv

        lower = np.zeros(n - 1)
        diag = np.ones(n)
        upper = np.zeros(n - 1)

        # Interior points
        for j in range(1, n - 1):
            lower[j - 1] = -theta * dt * self._a2[i, j]
            diag[j] = 1 - theta * dt * self._b2[i, j]  # No discount here (handled in L1)
            upper[j] = -theta * dt * self._c2[i, j]

        # Boundary conditions
        # v = 0: Use special BC (Feller condition)
        # v = v_max: Linear extrapolation
        diag[0] = 1.0
        diag[-1] = 1.0
        if n > 2:
            upper[0] = 0.0
            lower[-1] = 0.0

        return lower, diag, upper


def build_heston_operators(
    rate: float,
    dividend: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    grid: "HestonGrid",
) -> HestonOperators:
    """
    Factory function to create Heston operators from grid.

    Args:
        rate: Risk-free rate
        dividend: Dividend yield
        kappa: Mean reversion speed
        theta: Long-term variance
        sigma: Vol of vol
        rho: Correlation
        grid: Heston grid

    Returns:
        HestonOperators instance
    """
    return HestonOperators(
        rate=rate,
        dividend=dividend,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
        x=grid.x,
        v=grid.v,
        dx=grid.dx,
        dv=grid.dv,
    )
