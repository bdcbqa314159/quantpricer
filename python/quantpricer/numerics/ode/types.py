"""
ODE solver types, result classes, and configuration.

Provides:
- ODEResult: Standardized result from ODE solvers
- ODEConfig: Configuration for solver tolerances and options
- ODEMethod: Enumeration of available methods
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any

import numpy as np


class ODEMethod(Enum):
    """Available ODE solver methods."""

    # Explicit methods (non-stiff)
    EULER = "euler"
    RK4 = "rk4"
    RK23 = "rk23"
    RK45 = "rk45"
    DOP853 = "dop853"

    # Implicit methods (stiff)
    BDF = "bdf"
    RADAU = "radau"
    LSODA = "lsoda"


@dataclass
class ODEResult:
    """
    Result from ODE solver.

    Attributes:
        t: Time points where solution was computed, shape (n_points,)
        y: Solution values at each time point, shape (n_points,) for scalar
           or (n_points, n_dims) for systems
        success: Whether integration was successful
        message: Solver status message
        n_evals: Number of function evaluations
        n_steps: Number of steps taken
        n_jacobian_evals: Number of Jacobian evaluations (implicit methods)
        info: Additional method-specific information
    """

    t: np.ndarray
    y: np.ndarray
    success: bool = True
    message: str = ""
    n_evals: Optional[int] = None
    n_steps: Optional[int] = None
    n_jacobian_evals: Optional[int] = None
    info: Optional[Dict[str, Any]] = None

    @property
    def y_final(self) -> np.ndarray:
        """Solution at final time."""
        if self.y.ndim == 1:
            return np.array([self.y[-1]])
        return self.y[-1, :]

    @property
    def t_final(self) -> float:
        """Final time."""
        return float(self.t[-1])

    @property
    def n_points(self) -> int:
        """Number of solution points."""
        return len(self.t)

    @property
    def n_dims(self) -> int:
        """Dimension of the ODE system."""
        if self.y.ndim == 1:
            return 1
        return self.y.shape[1]

    def __call__(self, t_query: float) -> np.ndarray:
        """
        Interpolate solution at arbitrary time.

        Uses linear interpolation. For higher accuracy, use dense_output
        option in solver configuration.

        Args:
            t_query: Time at which to interpolate

        Returns:
            Interpolated solution value(s)
        """
        if self.y.ndim == 1:
            return np.array([np.interp(t_query, self.t, self.y)])
        else:
            result = np.zeros(self.n_dims)
            for i in range(self.n_dims):
                result[i] = np.interp(t_query, self.t, self.y[:, i])
            return result

    def __repr__(self) -> str:
        status = "success" if self.success else "failed"
        parts = [f"t=[{self.t[0]:.3g}, {self.t[-1]:.3g}]", f"n_points={self.n_points}"]
        if self.n_dims > 1:
            parts.append(f"n_dims={self.n_dims}")
        if self.n_evals is not None:
            parts.append(f"n_evals={self.n_evals}")
        return f"ODEResult({status}, {', '.join(parts)})"


@dataclass
class ODEConfig:
    """
    Configuration for ODE solvers.

    Args:
        rtol: Relative tolerance for adaptive methods
        atol: Absolute tolerance for adaptive methods
        max_step: Maximum allowed step size (inf for no limit)
        first_step: Initial step size (None for automatic selection)
        dense_output: Whether to compute dense output for interpolation
        max_nfev: Maximum number of function evaluations (None for no limit)
    """

    rtol: float = 1e-6
    atol: float = 1e-9
    max_step: float = float("inf")
    first_step: Optional[float] = None
    dense_output: bool = False
    max_nfev: Optional[int] = None

    def __post_init__(self):
        if self.rtol <= 0:
            raise ValueError(f"rtol must be positive, got {self.rtol}")
        if self.atol <= 0:
            raise ValueError(f"atol must be positive, got {self.atol}")
        if self.max_step <= 0:
            raise ValueError(f"max_step must be positive, got {self.max_step}")
        if self.first_step is not None and self.first_step <= 0:
            raise ValueError(f"first_step must be positive, got {self.first_step}")

    @classmethod
    def high_accuracy(cls) -> "ODEConfig":
        """Configuration for high-accuracy computations."""
        return cls(rtol=1e-10, atol=1e-12)

    @classmethod
    def fast(cls) -> "ODEConfig":
        """Configuration for fast but lower accuracy computations."""
        return cls(rtol=1e-4, atol=1e-6)

    @classmethod
    def default(cls) -> "ODEConfig":
        """Default configuration (moderate accuracy)."""
        return cls()
