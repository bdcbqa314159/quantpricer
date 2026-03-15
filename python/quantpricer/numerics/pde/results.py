"""
PDE Solver Results
==================

Result dataclasses for PDE numerical methods.
"""

from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PDESolution:
    """
    Result from general PDE solver.

    Contains the solution values on the grid along with
    convergence diagnostics and optional time evolution.
    """

    # Solution values at final time
    values: NDArray[np.float64]

    # Grid information
    grid_points: NDArray[np.float64]
    n_spatial_points: int
    n_time_steps: int

    # Time information
    final_time: float
    dt: float

    # Optional time evolution (for debugging/visualization)
    time_levels: Optional[NDArray[np.float64]] = None
    value_history: Optional[NDArray[np.float64]] = None

    # Convergence diagnostics
    max_change_final_step: float = 0.0
    converged: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def interpolate(self, target: float) -> float:
        """
        Interpolate solution at given point.

        Args:
            target: Target coordinate

        Returns:
            Interpolated value
        """
        return float(np.interp(target, self.grid_points, self.values))


@dataclass(frozen=True)
class OptionPDEResult:
    """
    Result from option PDE pricing.

    Contains price, Greeks, and optional exercise boundary
    for American options.
    """

    # Price
    price: float

    # Greeks
    delta: float
    gamma: float
    theta: float
    vega: Optional[float] = None
    rho: Optional[float] = None

    # Early exercise boundary (American options)
    exercise_boundary: Optional[NDArray[np.float64]] = None
    exercise_times: Optional[NDArray[np.float64]] = None

    # Full grid solution (optional, for analysis)
    solution: Optional[PDESolution] = None

    # Convergence info
    converged: bool = True
    n_spatial_points: int = 0
    n_time_steps: int = 0

    # Error estimate (from Richardson extrapolation)
    price_std_error: Optional[float] = None

    @property
    def npv(self) -> float:
        """Alias for price (compatibility with HasNPV protocol)."""
        return self.price

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "price": self.price,
            "delta": self.delta,
            "gamma": self.gamma,
            "theta": self.theta,
            "converged": self.converged,
        }
        if self.vega is not None:
            result["vega"] = self.vega
        if self.rho is not None:
            result["rho"] = self.rho
        if self.price_std_error is not None:
            result["price_std_error"] = self.price_std_error
        return result

    def __repr__(self) -> str:
        greeks = f"delta={self.delta:.4f}, gamma={self.gamma:.4f}, theta={self.theta:.4f}"
        return f"OptionPDEResult(price={self.price:.6f}, {greeks})"


@dataclass(frozen=True)
class ConvergenceResult:
    """
    Result from convergence analysis.

    Used to verify numerical scheme accuracy.
    """

    # Grid sizes tested
    grid_sizes: tuple[int, ...]

    # Prices at each grid size
    prices: tuple[float, ...]

    # Errors vs finest grid (or analytical if available)
    errors: tuple[float, ...]

    # Estimated convergence order
    convergence_order: float

    # Richardson extrapolated price
    extrapolated_price: float

    # Error estimate
    error_estimate: float

    def __repr__(self) -> str:
        return (
            f"ConvergenceResult(order={self.convergence_order:.2f}, "
            f"extrapolated={self.extrapolated_price:.6f}, "
            f"error_est={self.error_estimate:.2e})"
        )
