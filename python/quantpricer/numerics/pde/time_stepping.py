"""
Time-Stepping Schemes
=====================

Time discretization schemes for PDE solvers.

Provides:
- ThetaScheme: General theta-method (explicit, implicit, Crank-Nicolson)
- RannacherScheme: Rannacher smoothing for non-smooth payoffs
"""

from dataclasses import dataclass
from typing import Union
import numpy as np


@dataclass(frozen=True)
class ThetaScheme:
    """
    Theta time-stepping scheme.

    The theta-method interpolates between explicit and implicit:

    V^{n+1} = V^n + dt * [(1-θ) L[V^n] + θ L[V^{n+1}]]

    Special cases:
    - θ = 0.0: Explicit Euler (conditionally stable)
    - θ = 0.5: Crank-Nicolson (unconditionally stable, 2nd order)
    - θ = 1.0: Implicit Euler (unconditionally stable, 1st order)

    Example:
        >>> scheme = ThetaScheme(theta=0.5)  # Crank-Nicolson
        >>> scheme.scheme_name
        'crank_nicolson'
        >>> scheme.is_unconditionally_stable
        True
    """

    theta: float = 0.5

    def __post_init__(self):
        if not 0.0 <= self.theta <= 1.0:
            raise ValueError("theta must be in [0, 1]")

    @property
    def scheme_name(self) -> str:
        """Human-readable scheme name."""
        if self.theta == 0.0:
            return "explicit_euler"
        elif self.theta == 0.5:
            return "crank_nicolson"
        elif self.theta == 1.0:
            return "implicit_euler"
        else:
            return f"theta_{self.theta:.2f}"

    @property
    def is_unconditionally_stable(self) -> bool:
        """Whether scheme is unconditionally stable."""
        return self.theta >= 0.5

    @property
    def temporal_order(self) -> int:
        """Order of accuracy in time."""
        if self.theta == 0.5:
            return 2  # Crank-Nicolson is 2nd order
        return 1  # Euler methods are 1st order

    def stability_limit(
        self,
        dx: float,
        diffusion_coeff: float,
    ) -> float:
        """
        Maximum stable time step.

        For the diffusion equation ∂u/∂t = D ∂²u/∂x²,
        the explicit scheme requires dt ≤ dx²/(2D).

        Args:
            dx: Spatial grid spacing
            diffusion_coeff: Diffusion coefficient (0.5 * σ² for Black-Scholes)

        Returns:
            Maximum stable dt (inf if unconditionally stable)
        """
        if self.theta >= 0.5:
            return float("inf")

        # Validate diffusion coefficient
        if diffusion_coeff <= 0:
            raise ValueError(f"diffusion_coeff must be positive, got {diffusion_coeff}")

        # Stability condition for theta-scheme
        # dt ≤ dx² / (2 * D * (1 - 2θ))
        if self.theta == 0.0:
            return dx**2 / (2 * diffusion_coeff)
        else:
            # Guard against numerical instability when theta is close to 0.5
            denom = 1 - 2 * self.theta
            if denom < 1e-10:
                return float("inf")  # Effectively unconditionally stable
            return dx**2 / (2 * diffusion_coeff * denom)

    def implicit_weight(self) -> float:
        """Weight for implicit (n+1) term."""
        return self.theta

    def explicit_weight(self) -> float:
        """Weight for explicit (n) term."""
        return 1.0 - self.theta


@dataclass(frozen=True)
class RannacherScheme:
    """
    Rannacher time-stepping with initial smoothing.

    Near maturity, payoff discontinuities can cause oscillations
    in Crank-Nicolson. Rannacher smoothing uses a few fully implicit
    steps initially, then switches to Crank-Nicolson.

    This eliminates spurious oscillations while maintaining
    overall second-order accuracy.

    Reference:
        Rannacher, R. (1984). "Finite element solution of diffusion
        problems with irregular data"

    Example:
        >>> scheme = RannacherScheme(n_smoothing_steps=4)
        >>> scheme.get_theta(step=0, total_steps=100)  # First steps: implicit
        1.0
        >>> scheme.get_theta(step=10, total_steps=100)  # Later: Crank-Nicolson
        0.5
    """

    n_smoothing_steps: int = 4
    smoothing_theta: float = 1.0  # Fully implicit for smoothing
    main_theta: float = 0.5  # Crank-Nicolson for main stepping

    def __post_init__(self):
        if self.n_smoothing_steps < 0:
            raise ValueError("n_smoothing_steps must be non-negative")
        if not 0.0 <= self.smoothing_theta <= 1.0:
            raise ValueError("smoothing_theta must be in [0, 1]")
        if not 0.0 <= self.main_theta <= 1.0:
            raise ValueError("main_theta must be in [0, 1]")

    @property
    def scheme_name(self) -> str:
        return f"rannacher_{self.n_smoothing_steps}"

    @property
    def is_unconditionally_stable(self) -> bool:
        """Rannacher is unconditionally stable."""
        return True

    def stability_limit(
        self,
        dx: float,
        diffusion_coeff: float,
    ) -> float:
        """Rannacher is unconditionally stable."""
        return float("inf")

    def get_theta(self, step: int, total_steps: int) -> float:
        """
        Get theta value for given step.

        Uses fully implicit for first n_smoothing_steps (from maturity),
        then switches to Crank-Nicolson.

        Args:
            step: Current time step (0 = at maturity, going backward)
            total_steps: Total number of time steps

        Returns:
            Theta value for this step
        """
        # Steps are counted from maturity (backward in time)
        # First few steps use implicit, rest use CN
        if step < self.n_smoothing_steps:
            return self.smoothing_theta
        return self.main_theta

    def is_smoothing_step(self, step: int) -> bool:
        """Check if this is a smoothing step."""
        return step < self.n_smoothing_steps

    @property
    def temporal_order(self) -> int:
        """
        Order of accuracy in time.

        Rannacher achieves 2nd order despite initial smoothing.
        """
        return 2


# Type alias for time steppers
TimeStepperType = Union[ThetaScheme, RannacherScheme]


def create_time_stepper(
    scheme: str = "crank_nicolson",
    **kwargs,
) -> TimeStepperType:
    """
    Factory function to create time stepper.

    Args:
        scheme: Scheme name ('explicit', 'implicit', 'crank_nicolson', 'rannacher')
        **kwargs: Additional arguments passed to constructor

    Returns:
        TimeStepper instance
    """
    scheme_lower = scheme.lower().replace("-", "_").replace(" ", "_")

    if scheme_lower in ("explicit", "explicit_euler"):
        return ThetaScheme(theta=0.0)
    elif scheme_lower in ("implicit", "implicit_euler"):
        return ThetaScheme(theta=1.0)
    elif scheme_lower in ("crank_nicolson", "cn"):
        return ThetaScheme(theta=0.5)
    elif scheme_lower.startswith("theta"):
        # Parse theta value from name like "theta_0.7"
        parts = scheme_lower.split("_")
        if len(parts) > 1:
            theta = float(parts[1])
        else:
            theta = kwargs.get("theta", 0.5)
        return ThetaScheme(theta=theta)
    elif scheme_lower == "rannacher":
        return RannacherScheme(
            n_smoothing_steps=kwargs.get("n_smoothing_steps", 4),
        )
    else:
        raise ValueError(f"Unknown time-stepping scheme: {scheme}")


# Default schemes
EXPLICIT_EULER = ThetaScheme(theta=0.0)
IMPLICIT_EULER = ThetaScheme(theta=1.0)
CRANK_NICOLSON = ThetaScheme(theta=0.5)
RANNACHER = RannacherScheme(n_smoothing_steps=4)
