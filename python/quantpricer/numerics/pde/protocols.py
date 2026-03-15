"""
PDE Solver Protocols
====================

Protocol definitions for PDE numerical methods.

Defines injectable interfaces for:
- PDESolver: Main solver interface
- PDEGrid: Spatial discretization
- TimeStepper: Time-stepping schemes
- BoundaryCondition: Boundary condition handling
- TridiagonalSolver: Efficient tridiagonal system solver
"""

from typing import Protocol, runtime_checkable, Optional, Union, Callable, TYPE_CHECKING
from enum import Enum
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from quantpricer.numerics.pde.results import PDESolution, OptionPDEResult


class BoundaryType(Enum):
    """Types of boundary conditions."""

    DIRICHLET = "dirichlet"  # Value specified
    NEUMANN = "neumann"  # Derivative specified
    FREE = "free"  # Free boundary (American exercise)
    ABSORBING = "absorbing"  # Zero value (knock-out)
    LINEARITY = "linearity"  # Linear extrapolation


class GridType(Enum):
    """Types of spatial grids."""

    UNIFORM = "uniform"
    SINH = "sinh"  # Sinh-stretched, concentrated near strike
    CHEBYSHEV = "chebyshev"  # Chebyshev points
    ADAPTIVE = "adaptive"  # Adaptive refinement


@runtime_checkable
class PDEGrid(Protocol):
    """
    Protocol for spatial discretization grids.

    Grids provide the spatial mesh for finite difference discretization.
    They support both uniform and non-uniform point distributions.
    """

    @property
    def dimension(self) -> int:
        """Grid dimension (1, 2, or 3)."""
        ...

    @property
    def points(self) -> NDArray[np.float64]:
        """Grid point coordinates."""
        ...

    @property
    def n_points(self) -> int:
        """Total number of grid points."""
        ...

    @property
    def x_min(self) -> float:
        """Minimum grid coordinate."""
        ...

    @property
    def x_max(self) -> float:
        """Maximum grid coordinate."""
        ...

    def spacing(self, index: Optional[int] = None) -> Union[float, NDArray[np.float64]]:
        """
        Grid spacing.

        Args:
            index: If provided, spacing at specific index.
                   If None, returns all spacings (n_points - 1 values).

        Returns:
            Spacing value(s)
        """
        ...

    def interpolate(
        self,
        values: NDArray[np.float64],
        target: float,
    ) -> float:
        """
        Interpolate solution at target point.

        Args:
            values: Solution values on grid
            target: Target coordinate

        Returns:
            Interpolated value
        """
        ...


@runtime_checkable
class TimeStepper(Protocol):
    """
    Protocol for time-stepping schemes.

    Time steppers advance the PDE solution from one time level to the next.
    They implement various schemes (explicit, implicit, Crank-Nicolson, etc.).
    """

    @property
    def scheme_name(self) -> str:
        """Scheme identifier (e.g., 'crank_nicolson', 'implicit')."""
        ...

    @property
    def theta(self) -> float:
        """
        Theta parameter for theta-scheme.

        - theta = 0: Explicit Euler
        - theta = 0.5: Crank-Nicolson
        - theta = 1: Implicit Euler
        """
        ...

    @property
    def is_unconditionally_stable(self) -> bool:
        """Whether scheme is unconditionally stable (theta >= 0.5)."""
        ...

    def stability_limit(
        self,
        dx: float,
        diffusion_coeff: float,
    ) -> float:
        """
        Maximum stable time step.

        Args:
            dx: Spatial grid spacing
            diffusion_coeff: Diffusion coefficient (0.5 * sigma^2)

        Returns:
            Maximum stable dt (inf if unconditionally stable)
        """
        ...


@runtime_checkable
class BoundaryCondition(Protocol):
    """
    Protocol for boundary conditions.

    Boundary conditions specify behavior at domain boundaries.
    """

    @property
    def bc_type(self) -> BoundaryType:
        """Type of boundary condition."""
        ...

    def value(
        self,
        t: float,
        S: float,
        grid: PDEGrid,
    ) -> float:
        """
        Boundary value at time t and boundary point S.

        Args:
            t: Current time
            S: Boundary point (in original coordinates)
            grid: Spatial grid

        Returns:
            Boundary value
        """
        ...


@runtime_checkable
class TridiagonalSolver(Protocol):
    """
    Protocol for tridiagonal matrix solvers.

    Solves systems of the form:
    [d0  u0   0   0  ...  0 ] [x0]   [b0]
    [l1  d1  u1   0  ...  0 ] [x1]   [b1]
    [ 0  l2  d2  u2  ...  0 ] [x2] = [b2]
    [... ... ... ... ... ...]  ...    ...
    [ 0   0  ...  ln dn    ] [xn]   [bn]

    Uses Thomas algorithm for O(n) complexity.
    """

    def solve(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve tridiagonal system Ax = b.

        Args:
            lower: Sub-diagonal (n-1 elements)
            diag: Main diagonal (n elements)
            upper: Super-diagonal (n-1 elements)
            rhs: Right-hand side (n elements)

        Returns:
            Solution vector x (n elements)
        """
        ...

    def solve_many(
        self,
        lower: NDArray[np.float64],
        diag: NDArray[np.float64],
        upper: NDArray[np.float64],
        rhs: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """
        Solve multiple systems with same matrix.

        Args:
            lower: Sub-diagonal (n-1 elements)
            diag: Main diagonal (n elements)
            upper: Super-diagonal (n-1 elements)
            rhs: Right-hand side matrix (n, m) for m systems

        Returns:
            Solution matrix (n, m)
        """
        ...


@runtime_checkable
class PDESolver(Protocol):
    """
    Protocol for PDE solvers.

    PDESolvers implement numerical methods for solving pricing PDEs.
    They combine grids, time-stepping, and boundary conditions.
    """

    @property
    def solver_type(self) -> str:
        """Solver identifier (e.g., 'fd_1d', 'fd_2d', 'adi')."""
        ...

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float,
        is_call: bool,
    ) -> "OptionPDEResult":
        """
        Price European option.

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
        ...

    def price_american(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float,
        is_call: bool,
    ) -> "OptionPDEResult":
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
        ...


# Type alias for payoff functions
PayoffFunc = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def call_payoff(strike: float) -> PayoffFunc:
    """Create call payoff function."""
    def payoff(S: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(S - strike, 0.0)
    return payoff


def put_payoff(strike: float) -> PayoffFunc:
    """Create put payoff function."""
    def payoff(S: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.maximum(strike - S, 0.0)
    return payoff
