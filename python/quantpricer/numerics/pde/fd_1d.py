"""
1D Finite Difference Solver
===========================

Finite difference PDE solver for 1D problems.

Solves the Black-Scholes PDE and variants:
∂V/∂t + (r-q-½σ²)∂V/∂x + ½σ²∂²V/∂x² - rV = 0

where x = ln(S).
"""

from dataclasses import dataclass, field
from typing import Optional, Union, TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.protocols import PayoffFunc, call_payoff, put_payoff
from quantpricer.numerics.pde.results import PDESolution, OptionPDEResult
from quantpricer.numerics.pde.grids import UniformGrid1D, SinhGrid1D, Grid1D, create_grid_for_option
from quantpricer.numerics.pde.time_stepping import (
    ThetaScheme,
    RannacherScheme,
    TimeStepperType,
    CRANK_NICOLSON,
)
from quantpricer.numerics.pde.tridiagonal import ThomasAlgorithm
from quantpricer.numerics.pde.protocols import TridiagonalSolver
from quantpricer.numerics.pde.boundary_conditions import (
    create_option_boundary_conditions,
    OptionBoundaryConditions,
)

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver


@dataclass
class FiniteDifferenceSolver1D:
    """
    1D Finite Difference PDE solver for option pricing.

    Solves the Black-Scholes PDE in log-space using
    theta-scheme time-stepping and Thomas algorithm.

    Example:
        >>> solver = FiniteDifferenceSolver1D()
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, dividend=0.0,
        ...     is_call=True,
        ... )
        >>> print(f"Price: {result.price:.4f}")
        >>> print(f"Delta: {result.delta:.4f}")
    """

    # Grid parameters
    n_spatial: int = 200
    n_time: int = 100
    n_std: float = 5.0
    grid_type: str = "uniform"  # 'uniform', 'sinh', 'tanh'

    # Time-stepping scheme
    time_stepper: TimeStepperType = field(default_factory=lambda: CRANK_NICOLSON)

    # Solvers
    tridiag_solver: TridiagonalSolver = field(default_factory=ThomasAlgorithm)
    linalg: Optional["LinearAlgebraSolver"] = None

    # Options
    store_history: bool = False  # Store full time evolution

    def __post_init__(self):
        if self.linalg is None:
            from quantpricer.numerics.linalg import get_default_linalg_backend
            self.linalg = get_default_linalg_backend()

    @property
    def solver_type(self) -> str:
        return "fd_1d"

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> OptionPDEResult:
        """
        Price European option using finite differences.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            OptionPDEResult with price and Greeks
        """
        return self._solve_option(
            spot=spot,
            strike=strike,
            maturity=maturity,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            is_american=False,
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
    ) -> OptionPDEResult:
        """
        Price American option with early exercise.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            OptionPDEResult with price, Greeks, and exercise boundary
        """
        return self._solve_option(
            spot=spot,
            strike=strike,
            maturity=maturity,
            volatility=volatility,
            rate=rate,
            dividend=dividend,
            is_call=is_call,
            is_american=True,
        )

    def _solve_option(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float,
        is_call: bool,
        is_american: bool,
    ) -> OptionPDEResult:
        """
        Core option pricing implementation.

        Uses the transformed Black-Scholes PDE in log-space:
        ∂V/∂t + μ ∂V/∂x + ½σ² ∂²V/∂x² - rV = 0

        where x = ln(S), μ = r - q - ½σ²
        """
        if spot <= 0:
            raise ValueError(f"spot must be positive, got {spot}")
        if strike <= 0:
            raise ValueError(f"strike must be positive, got {strike}")
        if maturity <= 0:
            raise ValueError(f"maturity must be positive, got {maturity}")
        if volatility < 0:
            raise ValueError(f"volatility must be non-negative, got {volatility}")

        # Create grid in log-space
        grid = create_grid_for_option(
            spot=spot,
            strike=strike,
            volatility=volatility,
            maturity=maturity,
            n_points=self.n_spatial,
            grid_type=self.grid_type,
            n_std=self.n_std,
        )

        x = grid.points
        n = grid.n_points
        dt = maturity / self.n_time

        # Get uniform spacing (for uniform grid) or compute average
        if isinstance(grid, UniformGrid1D):
            dx = grid.dx
            dx_array = None
        else:
            dx_array = grid.spacing()
            dx = np.mean(dx_array)  # Use average for stability check

        # PDE coefficients
        sigma2 = volatility**2
        mu = rate - dividend - 0.5 * sigma2  # Drift in log-space

        # Terminal condition (payoff at maturity)
        S = np.exp(x)  # Convert back to price space
        if is_call:
            payoff = call_payoff(strike)
        else:
            payoff = put_payoff(strike)
        V = payoff(S)

        # Boundary conditions
        bc = create_option_boundary_conditions(
            is_call=is_call,
            strike=strike,
            rate=rate,
            maturity=maturity,
            log_space=True,
        )

        # Build tridiagonal matrix coefficients for uniform grid
        # For non-uniform grid, we'd need to adjust these
        if dx_array is None:
            # Uniform grid coefficients
            alpha, beta, gamma = self._build_uniform_coefficients(
                dx=dx, dt=dt, sigma2=sigma2, mu=mu, rate=rate
            )
        else:
            # Non-uniform grid - use average spacing (simplified)
            alpha, beta, gamma = self._build_uniform_coefficients(
                dx=dx, dt=dt, sigma2=sigma2, mu=mu, rate=rate
            )

        # Time-stepping matrices depend on theta
        # Implicit: (I - θ*dt*L) V^{n+1} = (I + (1-θ)*dt*L) V^n
        # where L is the spatial operator

        # Exercise boundary tracking (American options)
        if is_american:
            exercise_boundary = np.zeros(self.n_time + 1)
            exercise_times = np.linspace(maturity, 0, self.n_time + 1)
            exercise_boundary[-1] = strike if is_call else strike
        else:
            exercise_boundary = None
            exercise_times = None

        # History storage
        if self.store_history:
            value_history = np.zeros((self.n_time + 1, n))
            value_history[-1, :] = V.copy()
        else:
            value_history = None

        # Time stepping (backward from maturity to t=0)
        for step in range(self.n_time):
            # Current time (going backward)
            t = maturity - (step + 1) * dt

            # Get theta for this step (may vary for Rannacher)
            if isinstance(self.time_stepper, RannacherScheme):
                theta = self.time_stepper.get_theta(step, self.n_time)
            else:
                theta = self.time_stepper.theta

            # Build implicit and explicit parts
            V = self._time_step(
                V=V,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                theta=theta,
                bc=bc,
                t=t,
                grid=grid,
            )

            # American exercise constraint
            if is_american:
                intrinsic = payoff(S)
                V = np.maximum(V, intrinsic)

                # Track exercise boundary
                exercise_idx = np.where(V > intrinsic + 1e-10)[0]
                if len(exercise_idx) > 0:
                    if is_call:
                        # Call: exercise boundary is upper
                        exercise_boundary[self.n_time - step - 1] = S[exercise_idx[-1]]
                    else:
                        # Put: exercise boundary is lower
                        exercise_boundary[self.n_time - step - 1] = S[exercise_idx[0]]

            # Store history
            if self.store_history:
                value_history[self.n_time - step - 1, :] = V.copy()

        # Interpolate price and Greeks at spot
        log_spot = np.log(spot)
        price = grid.interpolate(V, log_spot)

        # Compute Greeks
        delta, gamma_greek, theta_greek = self._compute_greeks(
            V=V, x=x, S=S, spot=spot, log_spot=log_spot, dx=dx, dt=dt, grid=grid
        )

        # Build solution object
        solution = PDESolution(
            values=V,
            grid_points=x,
            n_spatial_points=n,
            n_time_steps=self.n_time,
            final_time=0.0,
            dt=dt,
            value_history=value_history,
            converged=True,
        ) if self.store_history else None

        return OptionPDEResult(
            price=price,
            delta=delta,
            gamma=gamma_greek,
            theta=theta_greek,
            exercise_boundary=exercise_boundary,
            exercise_times=exercise_times,
            solution=solution,
            converged=True,
            n_spatial_points=n,
            n_time_steps=self.n_time,
        )

    def _build_uniform_coefficients(
        self,
        dx: float,
        dt: float,
        sigma2: float,
        mu: float,
        rate: float,
    ) -> tuple[float, float, float]:
        """
        Build FD coefficients for uniform grid.

        Using central differences:
        ∂V/∂x ≈ (V[i+1] - V[i-1]) / (2*dx)
        ∂²V/∂x² ≈ (V[i+1] - 2*V[i] + V[i-1]) / dx²

        Returns coefficients (alpha, beta, gamma) where:
        L[V]_i = alpha * V[i-1] + beta * V[i] + gamma * V[i+1]
        """
        # Diffusion term coefficient
        diffusion = 0.5 * sigma2 / (dx**2)

        # Convection term coefficient
        convection = mu / (2 * dx)

        # Coefficients for L operator (before multiplying by dt)
        alpha = diffusion - convection  # Coefficient of V[i-1]
        beta = -2 * diffusion - rate  # Coefficient of V[i]
        gamma = diffusion + convection  # Coefficient of V[i+1]

        return alpha * dt, beta * dt, gamma * dt

    def _time_step(
        self,
        V: NDArray[np.float64],
        alpha: float,
        beta: float,
        gamma: float,
        theta: float,
        bc: OptionBoundaryConditions,
        t: float,
        grid: Grid1D,
    ) -> NDArray[np.float64]:
        """
        Perform one time step using theta-scheme.

        Solves: (I - θ*L) V^{n+1} = (I + (1-θ)*L) V^n + BC corrections
        """
        n = len(V)

        # Implicit part: (I - θ*L)
        # Tridiagonal matrix coefficients
        lower_impl = -theta * alpha * np.ones(n - 1)
        diag_impl = (1 - theta * beta) * np.ones(n)
        upper_impl = -theta * gamma * np.ones(n - 1)

        # Explicit part: (I + (1-θ)*L)
        alpha_exp = (1 - theta) * alpha
        beta_exp = 1 + (1 - theta) * beta
        gamma_exp = (1 - theta) * gamma

        # Build RHS from explicit part
        rhs = np.zeros(n)
        rhs[1:-1] = (
            alpha_exp * V[:-2] + beta_exp * V[1:-1] + gamma_exp * V[2:]
        )

        # Apply boundary conditions
        rhs[0] = bc.lower_value(t, grid.x_min)
        rhs[-1] = bc.upper_value(t, grid.x_max)

        # Set boundary rows of matrix to identity
        diag_impl[0] = 1.0
        diag_impl[-1] = 1.0
        lower_impl[0] = 0.0  # Actually this is index 0 of lower, which is row 1
        upper_impl[-1] = 0.0  # This is last index of upper, which is row n-2

        # For proper BC handling, we need to adjust
        # Row 0: V[0] = bc_lower  -> diag[0]=1, upper[0]=0
        # Row n-1: V[n-1] = bc_upper -> diag[n-1]=1, lower[n-2]=0
        if n > 2:
            upper_impl[0] = 0.0
            lower_impl[-1] = 0.0

        # Solve tridiagonal system
        V_new = self.tridiag_solver.solve(lower_impl, diag_impl, upper_impl, rhs)

        return V_new

    def _compute_greeks(
        self,
        V: NDArray[np.float64],
        x: NDArray[np.float64],
        S: NDArray[np.float64],
        spot: float,
        log_spot: float,
        dx: float,
        dt: float,
        grid: Grid1D,
    ) -> tuple[float, float, float]:
        """
        Compute option Greeks from grid solution.

        Delta = ∂V/∂S = (1/S) * ∂V/∂x
        Gamma = ∂²V/∂S² = (1/S²) * (∂²V/∂x² - ∂V/∂x)
        Theta = -∂V/∂t (negative because time runs forward for Greeks)
        """
        # Find index nearest to spot
        idx = grid.find_index(log_spot)

        # Ensure we have room for central differences
        idx = max(1, min(idx, len(V) - 2))

        # First derivative ∂V/∂x using central difference
        dV_dx = (V[idx + 1] - V[idx - 1]) / (x[idx + 1] - x[idx - 1])

        # Second derivative ∂²V/∂x² using central difference
        dx_plus = x[idx + 1] - x[idx]
        dx_minus = x[idx] - x[idx - 1]
        d2V_dx2 = 2 * (
            (V[idx + 1] - V[idx]) / dx_plus - (V[idx] - V[idx - 1]) / dx_minus
        ) / (dx_plus + dx_minus)

        # Convert to S-derivatives
        # ∂V/∂S = (1/S) * ∂V/∂x
        # Guard against division by zero for spot near zero
        if spot < 1e-10:
            delta = 0.0
            gamma = 0.0
        else:
            delta = dV_dx / spot
            # ∂²V/∂S² = (1/S²) * (∂²V/∂x² - ∂V/∂x)
            gamma = (d2V_dx2 - dV_dx) / (spot**2)

        # Theta: approximate from the last time step change
        # This is a rough approximation; for better accuracy,
        # we'd need to store the previous time level
        theta = 0.0  # Placeholder - would need previous V

        return delta, gamma, theta


def get_default_fd_solver() -> FiniteDifferenceSolver1D:
    """Get default 1D finite difference solver."""
    return FiniteDifferenceSolver1D()
