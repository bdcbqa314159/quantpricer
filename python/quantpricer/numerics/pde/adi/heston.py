"""
Heston Stochastic Volatility PDE Solver
=======================================

ADI-based solver for the Heston model PDE.

The Heston model:
dS = (r - q) S dt + √v S dW_S
dv = κ(θ - v) dt + σ√v dW_v
dW_S dW_v = ρ dt

The pricing PDE in (x, v) where x = ln(S):

∂V/∂t + (r - q - v/2) ∂V/∂x + (v/2) ∂²V/∂x²
      + κ(θ - v) ∂V/∂v + (σ²v/2) ∂²V/∂v²
      + ρσv ∂²V/∂x∂v - rV = 0

Uses Craig-Sneyd ADI to handle the mixed derivative (correlation).
"""

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.adi.grids_2d import HestonGrid
from quantpricer.numerics.pde.adi.schemes import (
    CraigSneydScheme,
    ADISchemeType,
    create_adi_scheme,
)
from quantpricer.numerics.pde.adi.operators import HestonOperators, build_heston_operators
from quantpricer.numerics.pde.tridiagonal import ThomasAlgorithm
from quantpricer.numerics.pde.results import OptionPDEResult

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver


@dataclass
class HestonPDEResult:
    """
    Result from Heston PDE pricing.

    Extends OptionPDEResult with Heston-specific information.
    """

    # Price and Greeks
    price: float
    delta: float
    gamma: float
    theta: float
    vega: Optional[float] = None  # ∂V/∂v0

    # Grid solution
    solution: Optional[NDArray[np.float64]] = None
    grid: Optional[HestonGrid] = None

    # Convergence
    converged: bool = True
    n_x_points: int = 0
    n_v_points: int = 0
    n_time_steps: int = 0

    @property
    def npv(self) -> float:
        return self.price

    def to_dict(self) -> dict:
        return {
            "price": self.price,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "vega": self.vega,
            "converged": self.converged,
        }


@dataclass
class HestonPDESolver:
    """
    ADI-based PDE solver for Heston stochastic volatility model.

    Uses Craig-Sneyd scheme to handle the correlation (mixed derivative).

    Example:
        >>> solver = HestonPDESolver()
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     v0=0.04, kappa=2.0, theta=0.04,
        ...     sigma=0.3, rho=-0.7,
        ...     rate=0.05, dividend=0.0,
        ...     is_call=True,
        ... )
        >>> print(f"Heston Price: {result.price:.4f}")
    """

    # Grid parameters
    nx: int = 100  # Points in log-spot direction
    nv: int = 50  # Points in variance direction
    n_time: int = 100
    n_std_x: float = 5.0
    v_mult: float = 5.0

    # ADI scheme
    adi_scheme: ADISchemeType = field(default_factory=lambda: CraigSneydScheme(theta=0.5))

    # Tridiagonal solver
    tridiag_solver: ThomasAlgorithm = field(default_factory=ThomasAlgorithm)

    # Optional linear algebra backend
    linalg: Optional["LinearAlgebraSolver"] = None

    def __post_init__(self):
        if self.linalg is None:
            from quantpricer.numerics.linalg import get_default_linalg_backend
            self.linalg = get_default_linalg_backend()

    @property
    def solver_type(self) -> str:
        return "heston_adi"

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> HestonPDEResult:
        """
        Price European option under Heston model.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            v0: Initial variance
            kappa: Mean reversion speed
            theta: Long-term variance
            sigma: Vol of vol
            rho: Correlation between spot and vol
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            HestonPDEResult with price and Greeks

        Note:
            For numerical stability, recommend:

            - ``|rho|`` <= 0.8
            - sigma <= 0.5
            - Feller condition: 2*kappa*theta > sigma^2
        """
        # Check Feller condition (soft check, just warn)
        feller_lhs = 2 * kappa * theta
        feller_rhs = sigma ** 2
        if feller_lhs <= feller_rhs:
            import warnings
            warnings.warn(
                f"Feller condition violated: 2*kappa*theta={feller_lhs:.4f} <= sigma^2={feller_rhs:.4f}. "
                "Results may be inaccurate near v=0."
            )

        # Create grid
        grid = HestonGrid.create(
            spot=spot,
            v0=v0,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            maturity=maturity,
            nx=self.nx,
            nv=self.nv,
            n_std_x=self.n_std_x,
            v_mult=self.v_mult,
        )

        # Build operators
        ops = build_heston_operators(
            rate=rate,
            dividend=dividend,
            kappa=kappa,
            theta=theta,
            sigma=sigma,
            rho=rho,
            grid=grid,
        )

        # Time stepping
        dt = maturity / self.n_time

        # Terminal condition (payoff)
        X, V = grid.meshgrid()
        S = np.exp(X)  # Convert from log-spot

        if is_call:
            payoff = np.maximum(S - strike, 0.0)
        else:
            payoff = np.maximum(strike - S, 0.0)

        # Initialize solution
        U = payoff.copy()

        # Get ADI theta
        adi_theta = self.adi_scheme.theta

        # Time stepping (backward from maturity)
        for step in range(self.n_time):
            t = maturity - (step + 1) * dt
            U = self._adi_step(U, ops, grid, dt, adi_theta, is_call, strike, t)

        # Apply boundary conditions at final time
        U = self._apply_boundary_conditions(U, grid, is_call, strike, rate, 0.0)

        # Interpolate at (spot, v0)
        log_spot = np.log(spot)
        price = grid.interpolate(U, log_spot, v0)

        # Compute Greeks
        delta, gamma, vega = self._compute_greeks(U, grid, spot, v0)

        return HestonPDEResult(
            price=price,
            delta=delta,
            gamma=gamma,
            theta=0.0,  # Would need previous time step
            vega=vega,
            solution=U,
            grid=grid,
            converged=True,
            n_x_points=self.nx,
            n_v_points=self.nv,
            n_time_steps=self.n_time,
        )

    def _adi_step(
        self,
        U: NDArray[np.float64],
        ops: HestonOperators,
        grid: HestonGrid,
        dt: float,
        theta: float,
        is_call: bool,
        strike: float,
        t: float,
    ) -> NDArray[np.float64]:
        """
        Perform one Craig-Sneyd ADI time step.

        Craig-Sneyd scheme:
        Y0 = U^n + dt * F(U^n)                    [Explicit predictor]
        (I - θ*dt*L1) Y1 = Y0 - θ*dt*L1[U^n]     [X-sweep]
        (I - θ*dt*L2) Y2 = Y1 - θ*dt*L2[U^n]     [V-sweep]
        U^{n+1} = Y2 + θ*dt*(L0[Y2] - L0[U^n])   [Cross term correction]
        """
        nx, nv = U.shape

        # Step 0: Explicit evaluation of full operator
        L1_U = ops.apply_L1(U)
        L2_U = ops.apply_L2(U)
        L0_U = ops.apply_L0(U)
        rU = ops.apply_discount(U)

        # Full explicit: F(U) = L1 + L2 + L0 - rU
        F_U = L1_U + L2_U + L0_U - rU

        # Y0 = U + dt * F(U)
        Y0 = U + dt * F_U

        # Step 1: X-direction implicit sweep
        # Solve (I - θ*dt*L1) Y1 = Y0 - θ*dt*L1[U]
        # For each v-level, this is a tridiagonal system in x
        Y1 = np.zeros_like(U)

        for j in range(nv):
            lower, diag, upper = ops.get_x_tridiag_coeffs(j, dt, theta)
            rhs = Y0[:, j] - theta * dt * L1_U[:, j]

            # Apply boundary conditions to RHS
            rhs[0] = self._get_x_lower_bc(grid, j, is_call, strike, ops.rate, t)
            rhs[-1] = self._get_x_upper_bc(grid, j, is_call, strike, ops.rate, t)

            Y1[:, j] = self.tridiag_solver.solve(lower, diag, upper, rhs)

        # Step 2: V-direction implicit sweep
        # Solve (I - θ*dt*L2) Y2 = Y1 - θ*dt*L2[U]
        Y2 = np.zeros_like(U)

        for i in range(nx):
            lower, diag, upper = ops.get_v_tridiag_coeffs(i, dt, theta)
            rhs = Y1[i, :] - theta * dt * L2_U[i, :]

            # V boundary conditions
            rhs[0] = self._get_v_lower_bc(Y1, i, grid, ops)
            rhs[-1] = self._get_v_upper_bc(Y1, i, grid)

            Y2[i, :] = self.tridiag_solver.solve(lower, diag, upper, rhs)

        # Step 3: Cross-term correction
        L0_Y2 = ops.apply_L0(Y2)
        U_new = Y2 + theta * dt * (L0_Y2 - L0_U)

        # Clip extreme values for numerical stability
        # Option values should be bounded
        # Guard against exp overflow: cap exponent at 700 (exp(700) ≈ 1e304)
        safe_x_max = min(grid.x[-1], 700.0)
        max_val = np.exp(safe_x_max) * 10  # ~10x max spot
        U_new = np.clip(U_new, 0.0, max_val)

        return U_new

    def _apply_boundary_conditions(
        self,
        U: NDArray[np.float64],
        grid: HestonGrid,
        is_call: bool,
        strike: float,
        rate: float,
        t: float,
    ) -> NDArray[np.float64]:
        """Apply boundary conditions to solution."""
        U = U.copy()
        nx, nv = U.shape
        S = np.exp(grid.x)

        # X boundaries (for all v)
        for j in range(nv):
            if is_call:
                # Lower x (S→0): Call → 0
                U[0, j] = 0.0
                # Upper x (S→∞): Call → S - K*exp(-r*t)
                U[-1, j] = max(S[-1] - strike * np.exp(-rate * t), 0.0)
            else:
                # Lower x (S→0): Put → K*exp(-r*t)
                U[0, j] = strike * np.exp(-rate * t)
                # Upper x (S→∞): Put → 0
                U[-1, j] = 0.0

        # V boundaries (for all x)
        # v=0: Degenerate case, use linear extrapolation
        # v=v_max: Linear extrapolation
        for i in range(nx):
            # v = 0: extrapolate (guard against nv < 2)
            if nv > 2:
                U[i, 0] = 2 * U[i, 1] - U[i, 2]
            elif nv == 2:
                U[i, 0] = U[i, 1]
            # nv == 1: U[i, 0] stays as is (only one v point)

            # v = v_max: extrapolate (guard against nv < 3)
            if nv > 2:
                U[i, -1] = 2 * U[i, -2] - U[i, -3]
            elif nv == 2:
                U[i, -1] = U[i, -2]
            # nv == 1: U[i, -1] stays as is (only one v point)

        return U

    def _get_x_lower_bc(
        self,
        grid: HestonGrid,
        j: int,
        is_call: bool,
        strike: float,
        rate: float,
        t: float,
    ) -> float:
        """Get lower x boundary value."""
        if is_call:
            return 0.0
        else:
            return strike * np.exp(-rate * t)

    def _get_x_upper_bc(
        self,
        grid: HestonGrid,
        j: int,
        is_call: bool,
        strike: float,
        rate: float,
        t: float,
    ) -> float:
        """Get upper x boundary value."""
        S_max = np.exp(grid.x[-1])
        if is_call:
            return max(S_max - strike * np.exp(-rate * t), 0.0)
        else:
            return 0.0

    def _get_v_lower_bc(
        self,
        U: NDArray[np.float64],
        i: int,
        grid: HestonGrid,
        ops: HestonOperators,
    ) -> float:
        """
        Get lower v boundary value (v → 0).

        At v=0, the variance process becomes deterministic.
        Use linear extrapolation.
        """
        if U.shape[1] > 2:
            return 2 * U[i, 1] - U[i, 2]
        return U[i, 1]

    def _get_v_upper_bc(
        self,
        U: NDArray[np.float64],
        i: int,
        grid: HestonGrid,
    ) -> float:
        """
        Get upper v boundary value (v → v_max).

        Use linear extrapolation.
        """
        if U.shape[1] > 2:
            return 2 * U[i, -2] - U[i, -3]
        return U[i, -2]

    def _compute_greeks(
        self,
        U: NDArray[np.float64],
        grid: HestonGrid,
        spot: float,
        v0: float,
    ) -> tuple[float, float, float]:
        """
        Compute Greeks from the grid solution.

        Delta = ∂V/∂S = (1/S) ∂V/∂x
        Gamma = ∂²V/∂S²
        Vega = ∂V/∂v (sensitivity to initial variance)
        """
        log_spot = np.log(spot)
        ix, iv = grid.find_indices(log_spot, v0)

        # Ensure we have room for central differences
        ix = max(1, min(ix, grid.nx - 2))
        iv = max(1, min(iv, grid.nv - 2))

        dx = grid.dx

        # Delta: ∂V/∂S = (1/S) * ∂V/∂x
        dU_dx = (U[ix + 1, iv] - U[ix - 1, iv]) / (2 * dx)
        delta = dU_dx / spot

        # Gamma: ∂²V/∂S² = (1/S²)(∂²V/∂x² - ∂V/∂x)
        d2U_dx2 = (U[ix + 1, iv] - 2 * U[ix, iv] + U[ix - 1, iv]) / (dx * dx)
        gamma = (d2U_dx2 - dU_dx) / (spot * spot)

        # Vega: ∂V/∂v (sensitivity to variance)
        dv = grid.dv[min(iv, len(grid.dv) - 1)]
        if iv > 0 and iv < grid.nv - 1:
            dU_dv = (U[ix, iv + 1] - U[ix, iv - 1]) / (2 * dv)
        else:
            dU_dv = 0.0
        vega = dU_dv

        return delta, gamma, vega


def get_default_heston_solver() -> HestonPDESolver:
    """Get default Heston PDE solver."""
    return HestonPDESolver()
