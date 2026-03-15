"""
2D Grid Implementations
=======================

Spatial discretization grids for 2D PDE problems.

Used for:
- Heston stochastic volatility (S, v)
- Two-asset options (S1, S2)
- Interest rate models with stochastic vol
"""

from dataclasses import dataclass, field
from typing import Optional, Union, Tuple
import numpy as np
from numpy.typing import NDArray


@dataclass
class UniformGrid2D:
    """
    Uniform 2D grid for finite differences.

    Creates a tensor product grid from two 1D grids.

    Attributes:
        x_min, x_max: Bounds in x direction
        y_min, y_max: Bounds in y direction
        nx, ny: Number of points in each direction

    Example:
        >>> grid = UniformGrid2D(
        ...     x_min=0, x_max=1, nx=11,
        ...     y_min=0, y_max=1, ny=11,
        ... )
        >>> grid.shape
        (11, 11)
    """

    x_min: float
    x_max: float
    nx: int
    y_min: float
    y_max: float
    ny: int

    # Computed fields
    _x: NDArray[np.float64] = field(init=False, repr=False)
    _y: NDArray[np.float64] = field(init=False, repr=False)
    _dx: float = field(init=False, repr=False)
    _dy: float = field(init=False, repr=False)

    def __post_init__(self):
        if self.nx < 2 or self.ny < 2:
            raise ValueError("Grid must have at least 2 points in each direction")

        if self.x_min >= self.x_max:
            raise ValueError(
                f"x_min ({self.x_min}) must be less than x_max ({self.x_max})"
            )
        if self.y_min >= self.y_max:
            raise ValueError(
                f"y_min ({self.y_min}) must be less than y_max ({self.y_max})"
            )

        self._x = np.linspace(self.x_min, self.x_max, self.nx)
        self._y = np.linspace(self.y_min, self.y_max, self.ny)
        self._dx = (self.x_max - self.x_min) / (self.nx - 1)
        self._dy = (self.y_max - self.y_min) / (self.ny - 1)

    @property
    def dimension(self) -> int:
        return 2

    @property
    def shape(self) -> Tuple[int, int]:
        """Grid shape (nx, ny)."""
        return (self.nx, self.ny)

    @property
    def n_points(self) -> int:
        """Total number of grid points."""
        return self.nx * self.ny

    @property
    def x(self) -> NDArray[np.float64]:
        """1D array of x coordinates."""
        return self._x

    @property
    def y(self) -> NDArray[np.float64]:
        """1D array of y coordinates."""
        return self._y

    @property
    def dx(self) -> float:
        """Grid spacing in x direction."""
        return self._dx

    @property
    def dy(self) -> float:
        """Grid spacing in y direction."""
        return self._dy

    def meshgrid(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Create 2D meshgrid arrays.

        Returns:
            (X, Y) where X[i,j] = x[i], Y[i,j] = y[j]
        """
        return np.meshgrid(self._x, self._y, indexing='ij')

    def interpolate(
        self,
        values: NDArray[np.float64],
        x_target: float,
        y_target: float,
    ) -> float:
        """
        Bilinear interpolation at target point.

        Args:
            values: 2D array of values on grid (nx, ny)
            x_target: Target x coordinate
            y_target: Target y coordinate

        Returns:
            Interpolated value
        """
        from scipy.interpolate import RegularGridInterpolator

        interp = RegularGridInterpolator(
            (self._x, self._y), values, method='linear', bounds_error=False
        )
        return float(interp((x_target, y_target)))

    def find_indices(
        self,
        x_target: float,
        y_target: float,
    ) -> Tuple[int, int]:
        """Find indices of grid point closest to target."""
        ix = int(np.argmin(np.abs(self._x - x_target)))
        iy = int(np.argmin(np.abs(self._y - y_target)))
        return ix, iy


@dataclass
class HestonGrid:
    """
    Specialized 2D grid for Heston stochastic volatility model.

    Coordinates:
    - x = ln(S): Log spot price
    - v: Variance (not volatility)

    The grid uses:
    - Uniform spacing in x (log-spot)
    - Non-uniform spacing in v (concentrated near 0 and v0)

    Example:
        >>> grid = HestonGrid.create(
        ...     spot=100, v0=0.04, kappa=2.0, theta=0.04,
        ...     sigma=0.3, maturity=1.0,
        ... )
    """

    # Log-spot grid
    x_min: float
    x_max: float
    nx: int

    # Variance grid
    v_min: float
    v_max: float
    nv: int
    v_concentration: float = 0.1  # Concentration near v=0

    # Computed fields
    _x: NDArray[np.float64] = field(init=False, repr=False)
    _v: NDArray[np.float64] = field(init=False, repr=False)
    _dx: float = field(init=False, repr=False)
    _dv: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self):
        if self.nx < 2 or self.nv < 2:
            raise ValueError("Grid must have at least 2 points in each direction")

        # Uniform grid in log-spot
        self._x = np.linspace(self.x_min, self.x_max, self.nx)
        self._dx = (self.x_max - self.x_min) / (self.nx - 1)

        # Non-uniform grid in variance (sinh stretching near 0)
        # More points near v=0 where the Feller condition matters
        xi = np.linspace(0, 1, self.nv)
        c = self.v_concentration
        if c > 0:
            # Sinh stretching
            self._v = self.v_min + (self.v_max - self.v_min) * (
                np.sinh(c * xi) / np.sinh(c)
            )
        else:
            # Uniform
            self._v = np.linspace(self.v_min, self.v_max, self.nv)

        # Ensure v_min is included (important for boundary)
        self._v[0] = self.v_min
        self._v[-1] = self.v_max

        # Variable spacing in v
        self._dv = np.diff(self._v)

    @property
    def dimension(self) -> int:
        return 2

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.nx, self.nv)

    @property
    def n_points(self) -> int:
        return self.nx * self.nv

    @property
    def x(self) -> NDArray[np.float64]:
        """Log-spot coordinates."""
        return self._x

    @property
    def v(self) -> NDArray[np.float64]:
        """Variance coordinates."""
        return self._v

    @property
    def dx(self) -> float:
        """Uniform spacing in x."""
        return self._dx

    @property
    def dv(self) -> NDArray[np.float64]:
        """Variable spacing in v."""
        return self._dv

    def meshgrid(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Create 2D meshgrid (X, V)."""
        return np.meshgrid(self._x, self._v, indexing='ij')

    def interpolate(
        self,
        values: NDArray[np.float64],
        x_target: float,
        v_target: float,
    ) -> float:
        """Bilinear interpolation at (x, v)."""
        from scipy.interpolate import RegularGridInterpolator

        interp = RegularGridInterpolator(
            (self._x, self._v), values, method='linear', bounds_error=False
        )
        return float(interp((x_target, v_target)))

    def find_indices(
        self,
        x_target: float,
        v_target: float,
    ) -> Tuple[int, int]:
        """Find indices closest to target."""
        ix = int(np.argmin(np.abs(self._x - x_target)))
        iv = int(np.argmin(np.abs(self._v - v_target)))
        return ix, iv

    @classmethod
    def create(
        cls,
        spot: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        maturity: float,
        nx: int = 100,
        nv: int = 50,
        n_std_x: float = 5.0,
        v_mult: float = 5.0,
    ) -> "HestonGrid":
        """
        Create grid appropriate for Heston model parameters.

        Args:
            spot: Current spot price
            v0: Initial variance
            kappa: Mean reversion speed
            theta: Long-term variance
            sigma: Vol of vol
            maturity: Time to maturity
            nx: Points in log-spot direction
            nv: Points in variance direction
            n_std_x: Number of std devs for x range
            v_mult: Multiplier for variance upper bound

        Returns:
            HestonGrid configured for these parameters
        """
        # Log-spot range based on approximate Black-Scholes
        avg_vol = np.sqrt(theta)  # Use long-term vol as proxy
        log_spot = np.log(spot)
        x_half_width = n_std_x * avg_vol * np.sqrt(maturity)

        # Variance range
        v_min = 0.0001  # Small positive to avoid singularity
        v_max = max(v_mult * theta, v_mult * v0, 1.0)  # Cover high vol scenarios

        return cls(
            x_min=log_spot - x_half_width,
            x_max=log_spot + x_half_width,
            nx=nx,
            v_min=v_min,
            v_max=v_max,
            nv=nv,
            v_concentration=0.1,
        )


@dataclass
class TwoAssetGrid:
    """
    2D grid for two-asset options.

    Coordinates are log-prices: x1 = ln(S1), x2 = ln(S2).

    Example:
        >>> grid = TwoAssetGrid.create(
        ...     spot1=100, spot2=100,
        ...     vol1=0.2, vol2=0.3,
        ...     maturity=1.0,
        ... )
    """

    x1_min: float
    x1_max: float
    n1: int
    x2_min: float
    x2_max: float
    n2: int

    _x1: NDArray[np.float64] = field(init=False, repr=False)
    _x2: NDArray[np.float64] = field(init=False, repr=False)
    _dx1: float = field(init=False, repr=False)
    _dx2: float = field(init=False, repr=False)

    def __post_init__(self):
        self._x1 = np.linspace(self.x1_min, self.x1_max, self.n1)
        self._x2 = np.linspace(self.x2_min, self.x2_max, self.n2)
        self._dx1 = (self.x1_max - self.x1_min) / (self.n1 - 1)
        self._dx2 = (self.x2_max - self.x2_min) / (self.n2 - 1)

    @property
    def dimension(self) -> int:
        return 2

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.n1, self.n2)

    @property
    def x1(self) -> NDArray[np.float64]:
        return self._x1

    @property
    def x2(self) -> NDArray[np.float64]:
        return self._x2

    @property
    def dx1(self) -> float:
        return self._dx1

    @property
    def dx2(self) -> float:
        return self._dx2

    def meshgrid(self) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        return np.meshgrid(self._x1, self._x2, indexing='ij')

    def interpolate(
        self,
        values: NDArray[np.float64],
        x1_target: float,
        x2_target: float,
    ) -> float:
        from scipy.interpolate import RegularGridInterpolator

        interp = RegularGridInterpolator(
            (self._x1, self._x2), values, method='linear', bounds_error=False
        )
        return float(interp((x1_target, x2_target)))

    @classmethod
    def create(
        cls,
        spot1: float,
        spot2: float,
        vol1: float,
        vol2: float,
        maturity: float,
        n1: int = 100,
        n2: int = 100,
        n_std: float = 5.0,
    ) -> "TwoAssetGrid":
        """Create grid for two-asset option."""
        log_s1 = np.log(spot1)
        log_s2 = np.log(spot2)
        hw1 = n_std * vol1 * np.sqrt(maturity)
        hw2 = n_std * vol2 * np.sqrt(maturity)

        return cls(
            x1_min=log_s1 - hw1,
            x1_max=log_s1 + hw1,
            n1=n1,
            x2_min=log_s2 - hw2,
            x2_max=log_s2 + hw2,
            n2=n2,
        )


# Type alias
Grid2D = Union[UniformGrid2D, HestonGrid, TwoAssetGrid]
