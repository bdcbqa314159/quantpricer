"""
Higher-Order Finite Difference Schemes
======================================

Implements high-order finite difference stencils for derivatives
and compact (implicit) finite difference schemes.

Components:
- Standard finite difference stencils (2nd, 4th, 6th order)
- Compact finite difference schemes (Padé-type)
- Non-uniform grid finite differences
- Convection-diffusion operators
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, List
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve_banded


class StencilOrder(Enum):
    """Order of finite difference accuracy."""
    SECOND = 2
    FOURTH = 4
    SIXTH = 6


@dataclass
class FiniteDifferenceCoeffs:
    """
    Finite difference coefficients for a derivative.

    Attributes:
        derivative_order: Order of derivative (1, 2, 3, ...)
        accuracy_order: Order of accuracy (2, 4, 6, ...)
        offsets: Stencil offsets from center point
        coeffs: Corresponding coefficients
        h_power: Power of h in denominator
    """
    derivative_order: int
    accuracy_order: int
    offsets: List[int]
    coeffs: List[float]
    h_power: int


# Pre-computed finite difference coefficients
# Format: (derivative_order, accuracy_order) -> FiniteDifferenceCoeffs

FD_COEFFICIENTS = {
    # First derivative
    (1, 2): FiniteDifferenceCoeffs(1, 2, [-1, 0, 1], [-0.5, 0.0, 0.5], 1),
    (1, 4): FiniteDifferenceCoeffs(1, 4, [-2, -1, 0, 1, 2],
                                    [1/12, -2/3, 0.0, 2/3, -1/12], 1),
    (1, 6): FiniteDifferenceCoeffs(1, 6, [-3, -2, -1, 0, 1, 2, 3],
                                    [-1/60, 3/20, -3/4, 0.0, 3/4, -3/20, 1/60], 1),

    # Second derivative
    (2, 2): FiniteDifferenceCoeffs(2, 2, [-1, 0, 1], [1.0, -2.0, 1.0], 2),
    (2, 4): FiniteDifferenceCoeffs(2, 4, [-2, -1, 0, 1, 2],
                                    [-1/12, 4/3, -5/2, 4/3, -1/12], 2),
    (2, 6): FiniteDifferenceCoeffs(2, 6, [-3, -2, -1, 0, 1, 2, 3],
                                    [1/90, -3/20, 3/2, -49/18, 3/2, -3/20, 1/90], 2),

    # Third derivative
    (3, 2): FiniteDifferenceCoeffs(3, 2, [-2, -1, 0, 1, 2],
                                    [-0.5, 1.0, 0.0, -1.0, 0.5], 3),
    (3, 4): FiniteDifferenceCoeffs(3, 4, [-3, -2, -1, 0, 1, 2, 3],
                                    [1/8, -1.0, 13/8, 0.0, -13/8, 1.0, -1/8], 3),

    # Fourth derivative
    (4, 2): FiniteDifferenceCoeffs(4, 2, [-2, -1, 0, 1, 2],
                                    [1.0, -4.0, 6.0, -4.0, 1.0], 4),
    (4, 4): FiniteDifferenceCoeffs(4, 4, [-3, -2, -1, 0, 1, 2, 3],
                                    [-1/6, 2.0, -13/2, 28/3, -13/2, 2.0, -1/6], 4),
}


def get_fd_coeffs(
    derivative_order: int,
    accuracy_order: int,
) -> FiniteDifferenceCoeffs:
    """
    Get finite difference coefficients.

    Args:
        derivative_order: Order of derivative (1, 2, 3, 4)
        accuracy_order: Order of accuracy (2, 4, 6)

    Returns:
        FiniteDifferenceCoeffs object

    Raises:
        ValueError: If requested combination not available
    """
    key = (derivative_order, accuracy_order)
    if key not in FD_COEFFICIENTS:
        raise ValueError(
            f"No coefficients for derivative order {derivative_order}, "
            f"accuracy order {accuracy_order}"
        )
    return FD_COEFFICIENTS[key]


def apply_fd_stencil(
    u: NDArray[np.float64],
    h: float,
    derivative_order: int,
    accuracy_order: int = 2,
) -> NDArray[np.float64]:
    """
    Apply finite difference stencil to compute derivative.

    Args:
        u: Function values on uniform grid
        h: Grid spacing
        derivative_order: Order of derivative
        accuracy_order: Order of accuracy

    Returns:
        Derivative values (interior points only, boundaries are zero)
    """
    coeffs = get_fd_coeffs(derivative_order, accuracy_order)
    n = len(u)
    result = np.zeros(n)

    # Determine valid range based on stencil width
    left_offset = -min(coeffs.offsets)
    right_offset = max(coeffs.offsets)

    h_factor = 1.0 / (h ** coeffs.h_power)

    for i in range(left_offset, n - right_offset):
        val = 0.0
        for offset, coeff in zip(coeffs.offsets, coeffs.coeffs):
            val += coeff * u[i + offset]
        result[i] = val * h_factor

    return result


class CompactFiniteDifference:
    """
    Compact (Padé-type) finite difference schemes.

    Compact schemes achieve higher accuracy with smaller stencils
    by solving an implicit system. For first derivative:

    α f'_{i-1} + f'_i + α f'_{i+1} = a(f_{i+1} - f_{i-1})/(2h) + b(f_{i+2} - f_{i-2})/(4h)

    With α=1/4, a=3/2, b=0: 4th order accuracy
    With α=1/3, a=14/9, b=1/9: 6th order accuracy

    Example:
        >>> compact = CompactFiniteDifference(order=4)
        >>> f_prime = compact.first_derivative(f, h)
    """

    def __init__(self, order: int = 4):
        """
        Initialize compact scheme.

        Args:
            order: Accuracy order (4 or 6)
        """
        if order not in (4, 6):
            raise ValueError("Order must be 4 or 6")

        self.order = order

        if order == 4:
            self.alpha = 1/4
            self.a = 3/2
            self.b = 0.0
        else:  # order == 6
            self.alpha = 1/3
            self.a = 14/9
            self.b = 1/9

    def first_derivative(
        self,
        f: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Compute first derivative using compact scheme.

        Args:
            f: Function values
            h: Grid spacing

        Returns:
            First derivative values
        """
        n = len(f)
        if n < 5:
            # Fall back to standard finite difference
            return apply_fd_stencil(f, h, 1, 2)

        # Build tridiagonal system for f'
        # [1    α    0   ...] [f'_0  ]   [rhs_0  ]
        # [α    1    α   ...] [f'_1  ]   [rhs_1  ]
        # [0    α    1   ...] [f'_2  ] = [rhs_2  ]
        # [...            ...] [...]      [...]

        # Right-hand side
        rhs = np.zeros(n)

        # Interior points
        for i in range(2, n - 2):
            rhs[i] = (
                self.a * (f[i+1] - f[i-1]) / (2*h) +
                self.b * (f[i+2] - f[i-2]) / (4*h)
            )

        # Near-boundary points (use one-sided)
        # At i=0: use forward difference
        rhs[0] = (-3*f[0] + 4*f[1] - f[2]) / (2*h)
        # At i=1: use centered 2nd order
        rhs[1] = self.a * (f[2] - f[0]) / (2*h)
        # At i=n-2
        rhs[n-2] = self.a * (f[n-1] - f[n-3]) / (2*h)
        # At i=n-1: use backward difference
        rhs[n-1] = (f[n-3] - 4*f[n-2] + 3*f[n-1]) / (2*h)

        # Build banded matrix
        # Diagonals: sub, main, super
        ab = np.zeros((3, n))
        ab[0, 1:] = self.alpha      # super-diagonal
        ab[1, :] = 1.0              # main diagonal
        ab[2, :-1] = self.alpha     # sub-diagonal

        # Boundary modifications
        ab[0, 1] = 0.0   # No alpha at i=0
        ab[2, n-2] = 0.0  # No alpha at i=n-1

        # Solve tridiagonal system
        f_prime = solve_banded((1, 1), ab, rhs)

        return f_prime

    def second_derivative(
        self,
        f: NDArray[np.float64],
        h: float,
    ) -> NDArray[np.float64]:
        """
        Compute second derivative using compact scheme.

        For 4th order:
        α f''_{i-1} + f''_i + α f''_{i+1} = a(f_{i+1} - 2f_i + f_{i-1})/h²

        With α=1/10, a=6/5: 4th order accuracy

        Args:
            f: Function values
            h: Grid spacing

        Returns:
            Second derivative values
        """
        n = len(f)
        if n < 5:
            return apply_fd_stencil(f, h, 2, 2)

        # Coefficients for 4th order compact second derivative
        if self.order == 4:
            alpha = 1/10
            a = 6/5
        else:
            alpha = 2/11
            a = 12/11
            b = 3/11

        h2 = h * h

        # Right-hand side
        rhs = np.zeros(n)

        for i in range(1, n - 1):
            rhs[i] = a * (f[i+1] - 2*f[i] + f[i-1]) / h2

        # Boundary conditions (use standard 2nd order)
        rhs[0] = (f[0] - 2*f[1] + f[2]) / h2
        rhs[n-1] = (f[n-3] - 2*f[n-2] + f[n-1]) / h2

        # Build banded matrix
        ab = np.zeros((3, n))
        ab[0, 1:] = alpha
        ab[1, :] = 1.0
        ab[2, :-1] = alpha

        # Boundary modifications
        ab[0, 1] = 0.0
        ab[2, n-2] = 0.0

        f_double_prime = solve_banded((1, 1), ab, rhs)

        return f_double_prime


class NonUniformFD:
    """
    Finite differences on non-uniform grids.

    Uses Taylor series expansion to derive coefficients for
    arbitrary grid point locations.
    """

    @staticmethod
    def first_derivative_coeffs(
        x: NDArray[np.float64],
        i: int,
    ) -> Tuple[NDArray[np.float64], NDArray[np.int64]]:
        """
        Compute first derivative coefficients at point i on non-uniform grid.

        Uses 3-point stencil with second-order accuracy.

        Args:
            x: Grid points
            i: Index where derivative is computed

        Returns:
            (coefficients, indices) for the stencil
        """
        n = len(x)

        if i == 0:
            # Forward difference
            h1 = x[1] - x[0]
            h2 = x[2] - x[0]
            c0 = -(2*h1 + h2) / (h1 * (h1 + h2))
            c1 = (h1 + h2) / (h1 * h2)
            c2 = -h1 / (h2 * (h1 + h2))
            return np.array([c0, c1, c2]), np.array([0, 1, 2])

        elif i == n - 1:
            # Backward difference
            h1 = x[n-1] - x[n-2]
            h2 = x[n-1] - x[n-3]
            c0 = h1 / (h2 * (h2 - h1))
            c1 = -(h2) / (h1 * (h2 - h1))
            c2 = (2*h1 + h2 - h1) / (h1 * h2)
            return np.array([c0, c1, c2]), np.array([n-3, n-2, n-1])

        else:
            # Central difference
            h_minus = x[i] - x[i-1]
            h_plus = x[i+1] - x[i]

            c_minus = -h_plus / (h_minus * (h_minus + h_plus))
            c_center = (h_plus - h_minus) / (h_minus * h_plus)
            c_plus = h_minus / (h_plus * (h_minus + h_plus))

            return np.array([c_minus, c_center, c_plus]), np.array([i-1, i, i+1])

    @staticmethod
    def second_derivative_coeffs(
        x: NDArray[np.float64],
        i: int,
    ) -> Tuple[NDArray[np.float64], NDArray[np.int64]]:
        """
        Compute second derivative coefficients at point i on non-uniform grid.

        Uses 3-point stencil for interior points, 4-point one-sided stencil
        for boundary points.

        Args:
            x: Grid points
            i: Index where derivative is computed

        Returns:
            (coefficients, indices) for the stencil
        """
        n = len(x)

        if n < 4:
            # Not enough points for proper boundary treatment
            if i == 0 or i == n - 1:
                import warnings
                warnings.warn(
                    f"Cannot compute accurate second derivative at boundary "
                    f"with only {n} grid points",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return np.zeros(3), np.array([max(0, i-1), i, min(n-1, i+1)])

        if i == 0:
            # Forward one-sided 4-point stencil
            # f''(x0) ≈ (2*f0 - 5*f1 + 4*f2 - f3) / h^2 for uniform grid
            # For non-uniform, use Taylor expansion
            h1 = x[1] - x[0]
            h2 = x[2] - x[0]
            h3 = x[3] - x[0]

            # Solve for coefficients c0, c1, c2, c3 such that
            # c0*f0 + c1*f1 + c2*f2 + c3*f3 = f''(x0)
            # Using Taylor: f(x0+h) = f0 + h*f' + h^2/2*f'' + h^3/6*f''' + ...
            # System: c0 + c1 + c2 + c3 = 0 (constant)
            #         h1*c1 + h2*c2 + h3*c3 = 0 (first deriv)
            #         h1^2*c1 + h2^2*c2 + h3^2*c3 = 2 (second deriv)
            #         h1^3*c1 + h2^3*c2 + h3^3*c3 = 0 (third deriv, for accuracy)
            A = np.array([
                [1, 1, 1, 1],
                [0, h1, h2, h3],
                [0, h1**2, h2**2, h3**2],
                [0, h1**3, h2**3, h3**3],
            ])
            b = np.array([0, 0, 2, 0])
            try:
                coeffs = np.linalg.solve(A, b)
                return coeffs, np.array([0, 1, 2, 3])
            except np.linalg.LinAlgError:
                # Fall back to interior formula if singular
                return np.zeros(3), np.array([0, 1, 2])

        elif i == n - 1:
            # Backward one-sided 4-point stencil
            h1 = x[n-1] - x[n-2]
            h2 = x[n-1] - x[n-3]
            h3 = x[n-1] - x[n-4]

            A = np.array([
                [1, 1, 1, 1],
                [0, -h1, -h2, -h3],
                [0, h1**2, h2**2, h3**2],
                [0, -h1**3, -h2**3, -h3**3],
            ])
            b = np.array([0, 0, 2, 0])
            try:
                coeffs = np.linalg.solve(A, b)
                return coeffs, np.array([n-1, n-2, n-3, n-4])
            except np.linalg.LinAlgError:
                return np.zeros(3), np.array([n-3, n-2, n-1])

        else:
            # Interior: 3-point central stencil
            h_minus = x[i] - x[i-1]
            h_plus = x[i+1] - x[i]

            denom = 0.5 * h_minus * h_plus * (h_minus + h_plus)

            c_minus = h_plus / denom
            c_center = -(h_minus + h_plus) / denom
            c_plus = h_minus / denom

            return np.array([c_minus, c_center, c_plus]), np.array([i-1, i, i+1])

    @staticmethod
    def compute_derivative(
        f: NDArray[np.float64],
        x: NDArray[np.float64],
        order: int = 1,
    ) -> NDArray[np.float64]:
        """
        Compute derivative on non-uniform grid.

        Args:
            f: Function values
            x: Grid points
            order: Derivative order (1 or 2)

        Returns:
            Derivative values
        """
        n = len(f)
        result = np.zeros(n)

        if order == 1:
            coeff_func = NonUniformFD.first_derivative_coeffs
        elif order == 2:
            coeff_func = NonUniformFD.second_derivative_coeffs
        else:
            raise ValueError(f"Unsupported derivative order: {order}")

        for i in range(n):
            coeffs, indices = coeff_func(x, i)
            result[i] = np.sum(coeffs * f[indices])

        return result


class ConvectionDiffusionOperator:
    """
    Discretization operators for convection-diffusion equation.

    du/dt + a*du/dx = ν*d²u/dx²

    Provides various discretization schemes:
    - Central differences (2nd order, oscillation-prone)
    - Upwind differences (1st order, diffusive but stable)
    - QUICK scheme (3rd order upwind-biased)
    """

    def __init__(
        self,
        n: int,
        h: float,
        a: float,
        nu: float,
    ):
        """
        Initialize operator.

        Args:
            n: Number of grid points
            h: Grid spacing
            a: Convection velocity
            nu: Diffusion coefficient
        """
        self.n = n
        self.h = h
        self.a = a
        self.nu = nu
        self.peclet = abs(a) * h / (2 * nu) if nu > 0 else np.inf

    def central_matrix(self) -> NDArray[np.float64]:
        """
        Build matrix for central difference scheme.

        Returns:
            Operator matrix A such that du/dt = Au
        """
        n = self.n
        h = self.h
        a = self.a
        nu = self.nu

        A = np.zeros((n, n))

        # Convection: -a * (u_{i+1} - u_{i-1}) / (2h)
        # Diffusion: nu * (u_{i+1} - 2u_i + u_{i-1}) / h²

        conv_coeff = -a / (2 * h)
        diff_coeff = nu / (h * h)

        for i in range(1, n - 1):
            A[i, i-1] = -conv_coeff + diff_coeff
            A[i, i] = -2 * diff_coeff
            A[i, i+1] = conv_coeff + diff_coeff

        return A

    def upwind_matrix(self) -> NDArray[np.float64]:
        """
        Build matrix for upwind difference scheme.

        Upwind direction depends on sign of convection velocity.

        Returns:
            Operator matrix A
        """
        n = self.n
        h = self.h
        a = self.a
        nu = self.nu

        A = np.zeros((n, n))

        diff_coeff = nu / (h * h)

        for i in range(1, n - 1):
            if a >= 0:
                # Backward difference for convection
                # -a * (u_i - u_{i-1}) / h
                conv_coeff_im1 = a / h
                conv_coeff_i = -a / h
                conv_coeff_ip1 = 0.0
            else:
                # Forward difference for convection
                # -a * (u_{i+1} - u_i) / h
                conv_coeff_im1 = 0.0
                conv_coeff_i = a / h
                conv_coeff_ip1 = -a / h

            A[i, i-1] = conv_coeff_im1 + diff_coeff
            A[i, i] = conv_coeff_i - 2 * diff_coeff
            A[i, i+1] = conv_coeff_ip1 + diff_coeff

        return A

    def quick_matrix(self) -> NDArray[np.float64]:
        """
        Build matrix for QUICK (Quadratic Upwind) scheme.

        3rd order upwind-biased scheme for convection.

        Returns:
            Operator matrix A
        """
        n = self.n
        h = self.h
        a = self.a
        nu = self.nu

        A = np.zeros((n, n))

        diff_coeff = nu / (h * h)

        for i in range(2, n - 2):
            if a >= 0:
                # QUICK coefficients for positive velocity
                # u_{i+1/2} = 3/8 u_{i+1} + 6/8 u_i - 1/8 u_{i-1}
                conv_coeff = -a / h
                A[i, i-2] = conv_coeff * (1/8)
                A[i, i-1] = conv_coeff * (-7/8) + diff_coeff
                A[i, i] = conv_coeff * (3/8) - 2 * diff_coeff
                A[i, i+1] = conv_coeff * (3/8) + diff_coeff
            else:
                conv_coeff = -a / h
                A[i, i-1] = conv_coeff * (-3/8) + diff_coeff
                A[i, i] = conv_coeff * (-3/8) - 2 * diff_coeff
                A[i, i+1] = conv_coeff * (7/8) + diff_coeff
                A[i, i+2] = conv_coeff * (-1/8)

        # Use upwind near boundaries
        for i in [1, n - 2]:
            if 0 < i < n - 1:
                if a >= 0:
                    A[i, i-1] = a / h + diff_coeff
                    A[i, i] = -a / h - 2 * diff_coeff
                    A[i, i+1] = diff_coeff
                else:
                    A[i, i-1] = diff_coeff
                    A[i, i] = a / h - 2 * diff_coeff
                    A[i, i+1] = -a / h + diff_coeff

        return A


def laplacian_2d_fourth_order(
    u: NDArray[np.float64],
    h: float,
) -> NDArray[np.float64]:
    """
    Compute 2D Laplacian using 4th order finite differences.

    Uses 9-point stencil:
           [ 0  -1/12   0 ]       [ -1/12  4/3  -1/12]
    Δu ≈   [-1/12 4/3 -1/12] + h² [  4/3  -5   4/3  ] / h²
           [ 0  -1/12   0 ]       [ -1/12  4/3  -1/12]

    Combined 9-point stencil (for Δu, standard Poisson):
         1    [ 0   1   0  ]       1   [ 1  -2   1]
    Δu = -- * [ 1  -4   1  ]  (2nd order, 5-point stencil)
         h²   [ 0   1   0  ]

    For 4th order, add correction terms.

    Args:
        u: 2D array of function values
        h: Grid spacing

    Returns:
        Laplacian values
    """
    ny, nx = u.shape
    lap = np.zeros_like(u)
    h2 = h * h

    # Interior points using 4th order stencil
    for i in range(2, ny - 2):
        for j in range(2, nx - 2):
            # 4th order central difference for d²u/dx²
            d2u_dx2 = (
                -u[i, j-2]/12 + 4*u[i, j-1]/3 - 5*u[i, j]/2 +
                4*u[i, j+1]/3 - u[i, j+2]/12
            ) / h2

            # 4th order central difference for d²u/dy²
            d2u_dy2 = (
                -u[i-2, j]/12 + 4*u[i-1, j]/3 - 5*u[i, j]/2 +
                4*u[i+1, j]/3 - u[i+2, j]/12
            ) / h2

            lap[i, j] = d2u_dx2 + d2u_dy2

    # Near-boundary points: fall back to 2nd order
    for i in range(1, ny - 1):
        for j in range(1, nx - 1):
            if i < 2 or i >= ny - 2 or j < 2 or j >= nx - 2:
                lap[i, j] = (
                    u[i-1, j] + u[i+1, j] + u[i, j-1] + u[i, j+1] - 4*u[i, j]
                ) / h2

    return lap
