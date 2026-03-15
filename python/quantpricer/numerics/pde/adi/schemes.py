"""
ADI Splitting Schemes
=====================

Alternating Direction Implicit (ADI) methods for 2D PDEs.

The general 2D PDE:
∂V/∂t = L[V] = L0[V] + L1[V] + L2[V]

where:
- L0: Mixed derivative terms (cross terms)
- L1: Derivatives in direction 1 (x)
- L2: Derivatives in direction 2 (y or v)

ADI splits this into separate 1D problems that can be solved
efficiently with Thomas algorithm.

Schemes implemented:
- Douglas-Rachford: Classic ADI, ignores cross terms
- Craig-Sneyd: Handles cross terms explicitly
- Modified Craig-Sneyd: Better stability for 3D
- Hundsdorfer-Verwer: Higher-order accurate
"""

from dataclasses import dataclass
from typing import Tuple, Callable
from enum import Enum
import numpy as np
from numpy.typing import NDArray


class ADIScheme(Enum):
    """Available ADI schemes."""

    DOUGLAS = "douglas"
    CRAIG_SNEYD = "craig_sneyd"
    MODIFIED_CRAIG_SNEYD = "mcs"
    HUNDSDORFER_VERWER = "hv"


@dataclass(frozen=True)
class DouglasScheme:
    """
    Douglas-Rachford ADI scheme.

    Classic ADI that splits the operator and solves each
    direction implicitly in sequence.

    For 2D: ∂V/∂t = L1[V] + L2[V]

    Step 1: (I - θ*dt*L1) Y = V^n + dt*L[V^n]
    Step 2: (I - θ*dt*L2) V^{n+1} = Y - θ*dt*L1[V^n]

    Note: Does not handle mixed derivatives (L0) well.
    Use Craig-Sneyd for problems with correlation.

    Args:
        theta: Implicitness parameter (0.5 for CN-like behavior)
    """

    theta: float = 0.5

    @property
    def scheme_name(self) -> str:
        return "douglas"

    @property
    def handles_mixed_derivatives(self) -> bool:
        return False

    def is_stable(self, dimension: int = 2) -> bool:
        """Douglas is unconditionally stable for theta >= 0.5."""
        return self.theta >= 0.5


@dataclass(frozen=True)
class CraigSneydScheme:
    """
    Craig-Sneyd ADI scheme.

    Extends Douglas to handle mixed derivative terms explicitly.

    For 2D with cross term: ∂V/∂t = L0[V] + L1[V] + L2[V]

    Step 0: Y0 = V^n + dt*L[V^n]  (explicit predictor)
    Step 1: (I - θ*dt*L1) Y1 = Y0 - θ*dt*L1[V^n]
    Step 2: (I - θ*dt*L2) Y2 = Y1 - θ*dt*L2[V^n]
    Step 3: V^{n+1} = Y2 + θ*dt*L0[Y2 - V^n]  (cross term correction)

    Stability: θ >= 0.5 for 2D
    """

    theta: float = 0.5

    @property
    def scheme_name(self) -> str:
        return "craig_sneyd"

    @property
    def handles_mixed_derivatives(self) -> bool:
        return True

    def is_stable(self, dimension: int = 2) -> bool:
        """Craig-Sneyd is stable for θ >= 0.5 in 2D."""
        if dimension == 2:
            return self.theta >= 0.5
        elif dimension == 3:
            return self.theta >= 1.0 / 3.0
        return self.theta >= 0.5


@dataclass(frozen=True)
class ModifiedCraigSneydScheme:
    """
    Modified Craig-Sneyd (MCS) ADI scheme.

    More stable than Craig-Sneyd, especially for 3D problems.

    Adds a damping step for the cross terms:
    - Extra parameter μ controls damping
    - For μ = 0, reduces to Craig-Sneyd

    Stability in 3D: θ > 6/13 ≈ 0.462

    Args:
        theta: Main implicitness parameter
        mu: Damping parameter for cross terms (typically θ - 0.5)
    """

    theta: float = 0.5
    mu: float = 0.0  # Default: same as Craig-Sneyd

    def __post_init__(self):
        if self.theta < 0 or self.theta > 1:
            raise ValueError("theta must be in [0, 1]")

    @property
    def scheme_name(self) -> str:
        return "modified_craig_sneyd"

    @property
    def handles_mixed_derivatives(self) -> bool:
        return True

    def is_stable(self, dimension: int = 2) -> bool:
        """MCS stability conditions."""
        if dimension == 2:
            return self.theta >= 0.5
        elif dimension == 3:
            # Stable if θ > 6/13
            return self.theta > 6.0 / 13.0
        return self.theta >= 0.5


@dataclass(frozen=True)
class HundsdorferVerwer:
    """
    Hundsdorfer-Verwer ADI scheme.

    Higher-order accurate ADI method.
    Second-order in time with good stability properties.

    Uses a predictor-corrector approach with two sweeps.

    Args:
        theta: Implicitness parameter (typically 0.5 + √3/6 ≈ 0.789)
    """

    theta: float = 0.5 + np.sqrt(3) / 6  # ≈ 0.789

    @property
    def scheme_name(self) -> str:
        return "hundsdorfer_verwer"

    @property
    def handles_mixed_derivatives(self) -> bool:
        return True

    def is_stable(self, dimension: int = 2) -> bool:
        """HV is A-stable for θ >= 0.5."""
        return self.theta >= 0.5


# Type for ADI schemes
ADISchemeType = DouglasScheme | CraigSneydScheme | ModifiedCraigSneydScheme | HundsdorferVerwer


def create_adi_scheme(
    scheme: str = "craig_sneyd",
    theta: float = 0.5,
    **kwargs,
) -> ADISchemeType:
    """
    Factory function to create ADI scheme.

    Args:
        scheme: Scheme name ('douglas', 'craig_sneyd', 'mcs', 'hv')
        theta: Implicitness parameter
        **kwargs: Additional scheme-specific parameters

    Returns:
        ADI scheme instance
    """
    scheme_lower = scheme.lower().replace("-", "_").replace(" ", "_")

    if scheme_lower == "douglas":
        return DouglasScheme(theta=theta)
    elif scheme_lower in ("craig_sneyd", "cs"):
        return CraigSneydScheme(theta=theta)
    elif scheme_lower in ("modified_craig_sneyd", "mcs"):
        mu = kwargs.get("mu", 0.0)
        return ModifiedCraigSneydScheme(theta=theta, mu=mu)
    elif scheme_lower in ("hundsdorfer_verwer", "hv"):
        return HundsdorferVerwer(theta=theta)
    else:
        raise ValueError(f"Unknown ADI scheme: {scheme}")


# Default schemes
DOUGLAS = DouglasScheme(theta=0.5)
CRAIG_SNEYD = CraigSneydScheme(theta=0.5)
MCS = ModifiedCraigSneydScheme(theta=0.5)
HV = HundsdorferVerwer()
