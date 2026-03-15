"""
PDE Grid Implementations
========================

Spatial discretization grids for finite difference methods.

Provides:
- UniformGrid1D: Equal spacing, simple and fast
- SinhGrid1D: Concentrated near a focus point (strike)
- TanhGrid1D: Alternative concentration method
"""

from dataclasses import dataclass, field
from typing import Optional, Union
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.protocols import GridType


@dataclass
class UniformGrid1D:
    """
    Uniform 1D grid for finite differences.

    Points are equally spaced between x_min and x_max.

    Example:
        >>> grid = UniformGrid1D(x_min=0.0, x_max=1.0, n_points=11)
        >>> grid.points
        array([0. , 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ])
    """

    _x_min: float
    _x_max: float
    _n_points: int
    _points: NDArray[np.float64] = field(init=False, repr=False)
    _dx: float = field(init=False, repr=False)

    def __post_init__(self):
        if self._n_points < 2:
            raise ValueError("n_points must be at least 2")
        if self._x_max <= self._x_min:
            raise ValueError("x_max must be greater than x_min")

        self._points = np.linspace(self._x_min, self._x_max, self._n_points)
        self._dx = (self._x_max - self._x_min) / (self._n_points - 1)

    @property
    def dimension(self) -> int:
        return 1

    @property
    def grid_type(self) -> GridType:
        return GridType.UNIFORM

    @property
    def points(self) -> NDArray[np.float64]:
        return self._points

    @property
    def n_points(self) -> int:
        return self._n_points

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    def spacing(self, index: Optional[int] = None) -> Union[float, NDArray[np.float64]]:
        """Grid spacing (constant for uniform grid)."""
        if index is not None:
            return self._dx
        return np.full(self._n_points - 1, self._dx)

    @property
    def dx(self) -> float:
        """Uniform grid spacing."""
        return self._dx

    def interpolate(
        self,
        values: NDArray[np.float64],
        target: float,
    ) -> float:
        """Linear interpolation at target point."""
        return float(np.interp(target, self._points, values))

    def find_index(self, target: float) -> int:
        """Find index of grid point closest to target."""
        return int(np.argmin(np.abs(self._points - target)))

    @classmethod
    def for_option(
        cls,
        spot: float,
        volatility: float,
        maturity: float,
        n_std: float = 5.0,
        n_points: int = 200,
        log_space: bool = True,
    ) -> "UniformGrid1D":
        """
        Create grid suitable for option pricing.

        Args:
            spot: Current spot price
            volatility: Annualized volatility
            maturity: Time to maturity
            n_std: Number of standard deviations to cover
            n_points: Number of grid points
            log_space: If True, grid is in log(S) space

        Returns:
            UniformGrid1D configured for option pricing
        """
        if spot <= 0:
            raise ValueError(f"spot must be positive, got {spot}")
        if maturity < 0:
            raise ValueError(f"maturity must be non-negative, got {maturity}")
        if volatility < 0:
            raise ValueError(f"volatility must be non-negative, got {volatility}")

        if log_space:
            log_spot = np.log(spot)
            half_width = n_std * volatility * np.sqrt(maturity)
            return cls(
                _x_min=log_spot - half_width,
                _x_max=log_spot + half_width,
                _n_points=n_points,
            )
        else:
            # Price space - asymmetric grid
            s_min = spot * np.exp(-n_std * volatility * np.sqrt(maturity))
            s_max = spot * np.exp(n_std * volatility * np.sqrt(maturity))
            return cls(_x_min=max(s_min, 1e-6), _x_max=s_max, _n_points=n_points)


@dataclass
class SinhGrid1D:
    """
    Sinh-stretched 1D grid with concentration near focus point.

    Uses hyperbolic sine transformation to cluster grid points
    near a specified focus (typically the strike price).

    The transformation is:
    x(ξ) = x_focus + (x_max - x_min)/2 * sinh(c * ξ) / sinh(c)

    where ξ ∈ [-1, 1] and c controls concentration.

    Example:
        >>> grid = SinhGrid1D.for_option(
        ...     spot=100, strike=100, volatility=0.3, maturity=1.0
        ... )
        >>> # Grid is concentrated near ln(100)
    """

    _x_min: float
    _x_max: float
    _x_focus: float
    _n_points: int
    _concentration: float = 0.1
    _points: NDArray[np.float64] = field(init=False, repr=False)
    _spacings: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self):
        if self._n_points < 2:
            raise ValueError("n_points must be at least 2")
        if self._x_max <= self._x_min:
            raise ValueError("x_max must be greater than x_min")
        if self._concentration <= 0:
            raise ValueError("concentration must be positive")
        # Cap concentration to avoid sinh overflow (sinh(710) ≈ inf for float64)
        if self._concentration > 500:
            raise ValueError(f"concentration must be <= 500 to avoid overflow, got {self._concentration}")

        # Uniform grid in transformed space
        xi = np.linspace(-1, 1, self._n_points)

        # Sinh transformation
        c = self._concentration
        half_width = (self._x_max - self._x_min) / 2
        self._points = self._x_focus + half_width * np.sinh(c * xi) / np.sinh(c)

        # Clip to bounds (numerical safety)
        self._points = np.clip(self._points, self._x_min, self._x_max)

        # Compute spacings
        self._spacings = np.diff(self._points)

    @property
    def dimension(self) -> int:
        return 1

    @property
    def grid_type(self) -> GridType:
        return GridType.SINH

    @property
    def points(self) -> NDArray[np.float64]:
        return self._points

    @property
    def n_points(self) -> int:
        return self._n_points

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    @property
    def x_focus(self) -> float:
        return self._x_focus

    def spacing(self, index: Optional[int] = None) -> Union[float, NDArray[np.float64]]:
        """Grid spacing (varies for non-uniform grid)."""
        if index is not None:
            if index < 0 or index >= len(self._spacings):
                raise IndexError(f"Index {index} out of range")
            return float(self._spacings[index])
        return self._spacings

    def interpolate(
        self,
        values: NDArray[np.float64],
        target: float,
    ) -> float:
        """Linear interpolation at target point."""
        return float(np.interp(target, self._points, values))

    def find_index(self, target: float) -> int:
        """Find index of grid point closest to target."""
        return int(np.argmin(np.abs(self._points - target)))

    @classmethod
    def for_option(
        cls,
        spot: float,
        strike: float,
        volatility: float,
        maturity: float,
        n_std: float = 5.0,
        n_points: int = 200,
        concentration: float = 0.1,
        log_space: bool = True,
    ) -> "SinhGrid1D":
        """
        Create sinh-stretched grid for option pricing.

        Grid is concentrated near the strike price for
        better accuracy in the important region.

        Args:
            spot: Current spot price
            strike: Strike price (focus point)
            volatility: Annualized volatility
            maturity: Time to maturity
            n_std: Number of standard deviations to cover
            n_points: Number of grid points
            concentration: Concentration parameter (smaller = more concentrated)
            log_space: If True, grid is in log(S) space

        Returns:
            SinhGrid1D configured for option pricing
        """
        if log_space:
            log_spot = np.log(spot)
            log_strike = np.log(strike)
            half_width = n_std * volatility * np.sqrt(maturity)
            return cls(
                _x_min=log_spot - half_width,
                _x_max=log_spot + half_width,
                _x_focus=log_strike,
                _n_points=n_points,
                _concentration=concentration,
            )
        else:
            s_min = spot * np.exp(-n_std * volatility * np.sqrt(maturity))
            s_max = spot * np.exp(n_std * volatility * np.sqrt(maturity))
            return cls(
                _x_min=max(s_min, 1e-6),
                _x_max=s_max,
                _x_focus=strike,
                _n_points=n_points,
                _concentration=concentration,
            )


@dataclass
class TanhGrid1D:
    """
    Tanh-stretched 1D grid with concentration near focus point.

    Alternative to sinh grid with different concentration profile.
    Uses hyperbolic tangent transformation.
    """

    _x_min: float
    _x_max: float
    _x_focus: float
    _n_points: int
    _concentration: float = 2.0
    _points: NDArray[np.float64] = field(init=False, repr=False)
    _spacings: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self):
        if self._n_points < 2:
            raise ValueError("n_points must be at least 2")
        if self._x_max <= self._x_min:
            raise ValueError("x_max must be greater than x_min")

        # Uniform grid in transformed space
        xi = np.linspace(-1, 1, self._n_points)

        # Tanh transformation centered at focus
        c = self._concentration
        # Map to [-1, 1] around focus, then stretch
        xi_stretched = np.tanh(c * xi) / np.tanh(c)

        # Scale to domain
        half_width = (self._x_max - self._x_min) / 2
        self._points = self._x_focus + half_width * xi_stretched

        # Clip to bounds
        self._points = np.clip(self._points, self._x_min, self._x_max)

        # Compute spacings
        self._spacings = np.diff(self._points)

    @property
    def dimension(self) -> int:
        return 1

    @property
    def grid_type(self) -> GridType:
        return GridType.ADAPTIVE

    @property
    def points(self) -> NDArray[np.float64]:
        return self._points

    @property
    def n_points(self) -> int:
        return self._n_points

    @property
    def x_min(self) -> float:
        return self._x_min

    @property
    def x_max(self) -> float:
        return self._x_max

    def spacing(self, index: Optional[int] = None) -> Union[float, NDArray[np.float64]]:
        if index is not None:
            return float(self._spacings[index])
        return self._spacings

    def interpolate(
        self,
        values: NDArray[np.float64],
        target: float,
    ) -> float:
        return float(np.interp(target, self._points, values))


# Type alias for any 1D grid
Grid1D = Union[UniformGrid1D, SinhGrid1D, TanhGrid1D]


def create_grid_for_option(
    spot: float,
    strike: float,
    volatility: float,
    maturity: float,
    n_points: int = 200,
    grid_type: str = "uniform",
    **kwargs,
) -> Grid1D:
    """
    Factory function to create appropriate grid for option pricing.

    Args:
        spot: Current spot price
        strike: Strike price
        volatility: Annualized volatility
        maturity: Time to maturity
        n_points: Number of grid points
        grid_type: 'uniform', 'sinh', or 'tanh'
        **kwargs: Additional arguments passed to grid constructor

    Returns:
        Grid1D instance
    """
    if grid_type == "uniform":
        return UniformGrid1D.for_option(
            spot=spot,
            volatility=volatility,
            maturity=maturity,
            n_points=n_points,
            **kwargs,
        )
    elif grid_type == "sinh":
        return SinhGrid1D.for_option(
            spot=spot,
            strike=strike,
            volatility=volatility,
            maturity=maturity,
            n_points=n_points,
            **kwargs,
        )
    elif grid_type == "tanh":
        log_spot = np.log(spot)
        log_strike = np.log(strike)
        half_width = kwargs.get("n_std", 5.0) * volatility * np.sqrt(maturity)
        return TanhGrid1D(
            _x_min=log_spot - half_width,
            _x_max=log_spot + half_width,
            _x_focus=log_strike,
            _n_points=n_points,
            _concentration=kwargs.get("concentration", 2.0),
        )
    else:
        raise ValueError(f"Unknown grid type: {grid_type}")
