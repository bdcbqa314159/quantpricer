"""
Boundary Condition Handlers
===========================

Boundary condition implementations for PDE solvers.

Provides:
- DirichletBC: Fixed value at boundary
- NeumannBC: Fixed derivative at boundary
- LinearityBC: Linear extrapolation (asymptotic behavior)
- CallBC / PutBC: Option-specific boundary conditions
"""

from dataclasses import dataclass
from typing import Callable, Union
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.protocols import BoundaryType


@dataclass(frozen=True)
class DirichletBC:
    """
    Dirichlet boundary condition: V(boundary) = g(t).

    The value at the boundary is specified directly.

    Example:
        >>> bc = DirichletBC(value=0.0)  # V = 0 at boundary
        >>> bc.get_value(t=0.5, S=0.0, grid=None)
        0.0
    """

    value: Union[float, Callable[[float], float]]

    @property
    def bc_type(self) -> BoundaryType:
        return BoundaryType.DIRICHLET

    def get_value(
        self,
        t: float,
        S: float,
        grid: "PDEGrid" = None,
    ) -> float:
        """Get boundary value at time t."""
        if callable(self.value):
            return self.value(t)
        return self.value


@dataclass(frozen=True)
class NeumannBC:
    """
    Neumann boundary condition: ∂V/∂x(boundary) = h(t).

    The derivative at the boundary is specified.

    Example:
        >>> bc = NeumannBC(derivative=1.0)  # ∂V/∂x = 1 at boundary
    """

    derivative: Union[float, Callable[[float], float]] = 0.0

    @property
    def bc_type(self) -> BoundaryType:
        return BoundaryType.NEUMANN

    def get_derivative(self, t: float) -> float:
        """Get boundary derivative at time t."""
        if callable(self.derivative):
            return self.derivative(t)
        return self.derivative


@dataclass(frozen=True)
class LinearityBC:
    """
    Linearity boundary condition for far-field behavior.

    Assumes the second derivative vanishes at the boundary:
    ∂²V/∂x² = 0

    This is appropriate for option far-field boundaries where
    the option value becomes linear in the underlying.

    For a call as S → ∞: V → S - K*e^{-rT}  (linear in S)
    For a put as S → 0: V → K*e^{-rT}  (constant)
    """

    @property
    def bc_type(self) -> BoundaryType:
        return BoundaryType.LINEARITY


@dataclass
class CallBoundaryConditions:
    """
    Boundary conditions for European/American call options.

    Lower boundary (S → 0): Call value → 0
    Upper boundary (S → ∞): Call value → S - K*e^{-r(T-t)}

    In log-space (x = ln(S)):
    Lower boundary (x → -∞): V → 0
    Upper boundary (x → +∞): V → e^x - K*e^{-r(T-t)}
    """

    strike: float
    rate: float
    maturity: float
    log_space: bool = True

    def lower_value(self, t: float, x: float) -> float:
        """
        Lower boundary value at time t.

        For calls, value is 0 as S → 0.
        """
        return 0.0

    def upper_value(self, t: float, x: float) -> float:
        """
        Upper boundary value at time t.

        For calls, V → S - K*e^{-r(T-t)} as S → ∞.
        """
        time_to_maturity = self.maturity - t
        discount = np.exp(-self.rate * time_to_maturity)

        if self.log_space:
            S = np.exp(x)
        else:
            S = x

        return max(S - self.strike * discount, 0.0)

    def apply_lower(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply lower boundary condition."""
        V_new = V.copy()
        V_new[0] = self.lower_value(t, grid.x_min)
        return V_new

    def apply_upper(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply upper boundary condition."""
        V_new = V.copy()
        V_new[-1] = self.upper_value(t, grid.x_max)
        return V_new

    def apply(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply both boundary conditions."""
        V_new = V.copy()
        V_new[0] = self.lower_value(t, grid.x_min)
        V_new[-1] = self.upper_value(t, grid.x_max)
        return V_new


@dataclass
class PutBoundaryConditions:
    """
    Boundary conditions for European/American put options.

    Lower boundary (S → 0): Put value → K*e^{-r(T-t)}
    Upper boundary (S → ∞): Put value → 0

    In log-space (x = ln(S)):
    Lower boundary (x → -∞): V → K*e^{-r(T-t)}
    Upper boundary (x → +∞): V → 0
    """

    strike: float
    rate: float
    maturity: float
    log_space: bool = True

    def lower_value(self, t: float, x: float) -> float:
        """
        Lower boundary value at time t.

        For puts, V → K*e^{-r(T-t)} as S → 0.
        """
        time_to_maturity = self.maturity - t
        discount = np.exp(-self.rate * time_to_maturity)
        return self.strike * discount

    def upper_value(self, t: float, x: float) -> float:
        """
        Upper boundary value at time t.

        For puts, value is 0 as S → ∞.
        """
        return 0.0

    def apply_lower(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply lower boundary condition."""
        V_new = V.copy()
        V_new[0] = self.lower_value(t, grid.x_min)
        return V_new

    def apply_upper(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply upper boundary condition."""
        V_new = V.copy()
        V_new[-1] = self.upper_value(t, grid.x_max)
        return V_new

    def apply(
        self,
        V: NDArray[np.float64],
        t: float,
        grid: "PDEGrid",
    ) -> NDArray[np.float64]:
        """Apply both boundary conditions."""
        V_new = V.copy()
        V_new[0] = self.lower_value(t, grid.x_min)
        V_new[-1] = self.upper_value(t, grid.x_max)
        return V_new


# Type alias for boundary conditions
OptionBoundaryConditions = Union[CallBoundaryConditions, PutBoundaryConditions]


def create_option_boundary_conditions(
    is_call: bool,
    strike: float,
    rate: float,
    maturity: float,
    log_space: bool = True,
) -> OptionBoundaryConditions:
    """
    Factory function to create option boundary conditions.

    Args:
        is_call: True for call, False for put
        strike: Strike price
        rate: Risk-free rate
        maturity: Time to maturity
        log_space: Whether grid is in log(S) space

    Returns:
        Appropriate boundary condition handler
    """
    # Validate inputs
    if strike <= 0:
        raise ValueError(f"strike must be positive, got {strike}")
    if maturity <= 0:
        raise ValueError(f"maturity must be positive, got {maturity}")

    if is_call:
        return CallBoundaryConditions(
            strike=strike,
            rate=rate,
            maturity=maturity,
            log_space=log_space,
        )
    else:
        return PutBoundaryConditions(
            strike=strike,
            rate=rate,
            maturity=maturity,
            log_space=log_space,
        )
