"""
Finite Element Basis Functions
==============================

Basis functions for 1D finite element methods.

Provides:
- Linear (P1) basis: Piecewise linear "hat" functions
- Quadratic (P2) basis: Piecewise quadratic functions

All computations use the reference element approach:
- Reference element: [0, 1] with local coordinate xi
- Physical element: [x_left, x_right] with coordinate x
- Mapping: x = x_left + xi * h, where h = x_right - x_left
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from abc import abstractmethod
import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class BasisFunction(Protocol):
    """Protocol for finite element basis functions."""

    @property
    def order(self) -> int:
        """Polynomial order of basis (1 for linear, 2 for quadratic)."""
        ...

    @property
    def nodes_per_element(self) -> int:
        """Number of nodes per element."""
        ...

    def reference_nodes(self) -> NDArray[np.float64]:
        """Local node positions on reference element [0, 1]."""
        ...

    def evaluate(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate all basis functions at points xi on reference element.

        Args:
            xi: Points in [0, 1] (shape: n_points,)

        Returns:
            Shape (n_points, nodes_per_element): phi_i(xi_j)
        """
        ...

    def evaluate_derivative(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate derivatives of all basis functions at points xi.

        Args:
            xi: Points in [0, 1] (shape: n_points,)

        Returns:
            Shape (n_points, nodes_per_element): dphi_i/dxi(xi_j)
        """
        ...

    def local_mass_matrix(self) -> NDArray[np.float64]:
        """
        Local mass matrix on reference element.

        M_ij = integral_0^1 phi_i(xi) * phi_j(xi) dxi

        Returns:
            Shape (nodes_per_element, nodes_per_element)
        """
        ...

    def local_stiffness_matrix(self) -> NDArray[np.float64]:
        """
        Local stiffness matrix on reference element.

        K_ij = integral_0^1 dphi_i/dxi * dphi_j/dxi dxi

        Returns:
            Shape (nodes_per_element, nodes_per_element)
        """
        ...

    def local_convection_matrix(self) -> NDArray[np.float64]:
        """
        Local convection matrix on reference element.

        C_ij = integral_0^1 phi_i(xi) * dphi_j/dxi dxi

        Returns:
            Shape (nodes_per_element, nodes_per_element)
        """
        ...


@dataclass(frozen=True)
class LinearBasis:
    """
    Linear (P1) basis functions.

    On reference element [0, 1]:
    - phi_0(xi) = 1 - xi  (left node)
    - phi_1(xi) = xi      (right node)

    These are the standard "hat" functions.
    """

    @property
    def order(self) -> int:
        return 1

    @property
    def nodes_per_element(self) -> int:
        return 2

    def reference_nodes(self) -> NDArray[np.float64]:
        """Nodes at endpoints: 0 and 1."""
        return np.array([0.0, 1.0])

    def evaluate(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate P1 basis at points xi.

        phi_0 = 1 - xi
        phi_1 = xi
        """
        xi = np.atleast_1d(xi)
        n_points = len(xi)
        result = np.zeros((n_points, 2))
        result[:, 0] = 1.0 - xi  # phi_0
        result[:, 1] = xi  # phi_1
        return result

    def evaluate_derivative(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate P1 basis derivatives.

        dphi_0/dxi = -1
        dphi_1/dxi = +1
        """
        xi = np.atleast_1d(xi)
        n_points = len(xi)
        result = np.zeros((n_points, 2))
        result[:, 0] = -1.0  # dphi_0/dxi
        result[:, 1] = +1.0  # dphi_1/dxi
        return result

    def local_mass_matrix(self) -> NDArray[np.float64]:
        """
        P1 local mass matrix.

        ::

            M = integral_0^1 [[phi_0*phi_0, phi_0*phi_1],
                              [phi_1*phi_0, phi_1*phi_1]] dxi

        Analytical result::

            M = [[1/3, 1/6],
                 [1/6, 1/3]]
        """
        return np.array([
            [1.0 / 3.0, 1.0 / 6.0],
            [1.0 / 6.0, 1.0 / 3.0],
        ])

    def local_stiffness_matrix(self) -> NDArray[np.float64]:
        """
        P1 local stiffness matrix.

        ::

            K = integral_0^1 [[dphi_0*dphi_0, dphi_0*dphi_1],
                              [dphi_1*dphi_0, dphi_1*dphi_1]] dxi

        With dphi_0 = -1, dphi_1 = +1::

            K = [[1, -1],
                 [-1, 1]]
        """
        return np.array([
            [1.0, -1.0],
            [-1.0, 1.0],
        ])

    def local_convection_matrix(self) -> NDArray[np.float64]:
        """
        P1 local convection matrix.

        C_ij = integral_0^1 phi_i * dphi_j/dxi dxi

        C = integral_0^1 [[phi_0*dphi_0, phi_0*dphi_1],
                          [phi_1*dphi_0, phi_1*dphi_1]] dxi

        With phi_0 = 1-xi, phi_1 = xi, dphi_0 = -1, dphi_1 = +1:
        C_00 = integral (1-xi)*(-1) = -1/2
        C_01 = integral (1-xi)*(+1) = +1/2
        C_10 = integral (xi)*(-1) = -1/2
        C_11 = integral (xi)*(+1) = +1/2

        C = [[-1/2, 1/2],
             [-1/2, 1/2]]
        """
        return np.array([
            [-0.5, 0.5],
            [-0.5, 0.5],
        ])


@dataclass(frozen=True)
class QuadraticBasis:
    """
    Quadratic (P2) basis functions.

    On reference element [0, 1] with nodes at 0, 0.5, 1:
    - phi_0(xi) = 2*(xi - 0.5)*(xi - 1) = 2*xi^2 - 3*xi + 1  (left)
    - phi_1(xi) = -4*xi*(xi - 1) = -4*xi^2 + 4*xi            (middle)
    - phi_2(xi) = 2*xi*(xi - 0.5) = 2*xi^2 - xi              (right)

    Higher order accuracy but requires mid-element nodes.
    """

    @property
    def order(self) -> int:
        return 2

    @property
    def nodes_per_element(self) -> int:
        return 3

    def reference_nodes(self) -> NDArray[np.float64]:
        """Nodes at 0, 0.5, and 1."""
        return np.array([0.0, 0.5, 1.0])

    def evaluate(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate P2 basis functions."""
        xi = np.atleast_1d(xi)
        n_points = len(xi)
        result = np.zeros((n_points, 3))
        result[:, 0] = 2.0 * xi**2 - 3.0 * xi + 1.0  # phi_0 (left)
        result[:, 1] = -4.0 * xi**2 + 4.0 * xi  # phi_1 (middle)
        result[:, 2] = 2.0 * xi**2 - xi  # phi_2 (right)
        return result

    def evaluate_derivative(self, xi: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate P2 basis derivatives."""
        xi = np.atleast_1d(xi)
        n_points = len(xi)
        result = np.zeros((n_points, 3))
        result[:, 0] = 4.0 * xi - 3.0  # dphi_0/dxi
        result[:, 1] = -8.0 * xi + 4.0  # dphi_1/dxi
        result[:, 2] = 4.0 * xi - 1.0  # dphi_2/dxi
        return result

    def local_mass_matrix(self) -> NDArray[np.float64]:
        """
        P2 local mass matrix (computed analytically).

        Using Gaussian quadrature or symbolic integration:
        M_ij = integral_0^1 phi_i * phi_j dxi
        """
        return np.array([
            [2.0 / 15.0, 1.0 / 15.0, -1.0 / 30.0],
            [1.0 / 15.0, 8.0 / 15.0, 1.0 / 15.0],
            [-1.0 / 30.0, 1.0 / 15.0, 2.0 / 15.0],
        ])

    def local_stiffness_matrix(self) -> NDArray[np.float64]:
        """
        P2 local stiffness matrix.

        K_ij = integral_0^1 dphi_i/dxi * dphi_j/dxi dxi
        """
        return np.array([
            [7.0 / 3.0, -8.0 / 3.0, 1.0 / 3.0],
            [-8.0 / 3.0, 16.0 / 3.0, -8.0 / 3.0],
            [1.0 / 3.0, -8.0 / 3.0, 7.0 / 3.0],
        ])

    def local_convection_matrix(self) -> NDArray[np.float64]:
        """
        P2 local convection matrix.

        C_ij = integral_0^1 phi_i * dphi_j/dxi dxi
        """
        return np.array([
            [-1.0 / 2.0, 2.0 / 3.0, -1.0 / 6.0],
            [-2.0 / 3.0, 0.0, 2.0 / 3.0],
            [1.0 / 6.0, -2.0 / 3.0, 1.0 / 2.0],
        ])


def get_basis(order: int = 1) -> BasisFunction:
    """
    Get basis functions by polynomial order.

    Args:
        order: 1 for linear (P1), 2 for quadratic (P2)

    Returns:
        BasisFunction instance.
    """
    if order == 1:
        return LinearBasis()
    elif order == 2:
        return QuadraticBasis()
    else:
        raise ValueError(f"Unsupported basis order: {order}. Use 1 or 2.")
