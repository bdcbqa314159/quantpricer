"""
Radial Basis Functions
======================

Radial basis functions for meshless interpolation and PDE solving.

A radial basis function φ(r) depends only on the distance ``r = ||x - x_j||``
from a center point x_j. This radial symmetry makes them natural building
blocks for scattered data interpolation.

Common RBFs:
- Gaussian: φ(r) = exp(-ε²r²)
- Multiquadric (MQ): φ(r) = √(1 + ε²r²)
- Inverse Multiquadric (IMQ): φ(r) = 1/√(1 + ε²r²)
- Polyharmonic splines: φ(r) = r^k (odd k) or r^k log(r) (even k)

The shape parameter ε controls the "flatness" of the RBF:
- Large ε: peaked, localized functions (more accurate but ill-conditioned)
- Small ε: flat, spread-out functions (stable but less accurate)
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class RadialBasisFunction(Protocol):
    """Protocol for radial basis functions."""

    @property
    def name(self) -> str:
        """Name of the RBF."""
        ...

    def __call__(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate RBF at distances r.

        Args:
            r: Array of distances (non-negative)

        Returns:
            φ(r) values
        """
        ...

    def derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate dφ/dr at distances r.

        Args:
            r: Array of distances

        Returns:
            dφ/dr values
        """
        ...

    def second_derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate d²φ/dr² at distances r.

        Args:
            r: Array of distances

        Returns:
            d²φ/dr² values
        """
        ...


def _validate_epsilon(epsilon: float, name: str) -> None:
    """Validate RBF shape parameter."""
    if epsilon <= 0:
        raise ValueError(
            f"{name} RBF shape parameter epsilon must be positive, got {epsilon}"
        )


@dataclass(frozen=True)
class GaussianRBF:
    """
    Gaussian radial basis function.

    φ(r) = exp(-ε²r²)

    Properties:
    - Infinitely smooth (C∞)
    - Exponential decay
    - Popular for interpolation
    - Can be ill-conditioned for small ε

    Args:
        epsilon: Shape parameter (default: 1.0)
    """

    epsilon: float = 1.0

    def __post_init__(self):
        _validate_epsilon(self.epsilon, "Gaussian")

    @property
    def name(self) -> str:
        return "gaussian"

    def __call__(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """φ(r) = exp(-ε²r²)"""
        return np.exp(-(self.epsilon**2) * r**2)

    def derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """dφ/dr = -2ε²r exp(-ε²r²)"""
        return -2 * self.epsilon**2 * r * np.exp(-(self.epsilon**2) * r**2)

    def second_derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """d²φ/dr² = 2ε²(2ε²r² - 1) exp(-ε²r²)"""
        eps2 = self.epsilon**2
        return 2 * eps2 * (2 * eps2 * r**2 - 1) * np.exp(-eps2 * r**2)


@dataclass(frozen=True)
class MultiquadricRBF:
    """
    Multiquadric (MQ) radial basis function.

    φ(r) = √(1 + ε²r²)

    Properties:
    - Infinitely smooth (C∞)
    - Global support (doesn't decay to zero)
    - Generally more stable than Gaussian
    - Good for scattered data interpolation

    Args:
        epsilon: Shape parameter (default: 1.0)
    """

    epsilon: float = 1.0

    def __post_init__(self):
        _validate_epsilon(self.epsilon, "Multiquadric")

    @property
    def name(self) -> str:
        return "multiquadric"

    def __call__(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """φ(r) = √(1 + ε²r²)"""
        return np.sqrt(1 + (self.epsilon**2) * r**2)

    def derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """dφ/dr = ε²r / √(1 + ε²r²)"""
        eps2 = self.epsilon**2
        return eps2 * r / np.sqrt(1 + eps2 * r**2)

    def second_derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """d²φ/dr² = ε² / (1 + ε²r²)^(3/2)"""
        eps2 = self.epsilon**2
        return eps2 / (1 + eps2 * r**2) ** 1.5


@dataclass(frozen=True)
class InverseMultiquadricRBF:
    """
    Inverse Multiquadric (IMQ) radial basis function.

    φ(r) = 1 / √(1 + ε²r²)

    Properties:
    - Infinitely smooth (C∞)
    - Decays to zero as r → ∞
    - More stable than MQ for some problems
    - Strictly positive definite

    Args:
        epsilon: Shape parameter (default: 1.0)
    """

    epsilon: float = 1.0

    def __post_init__(self):
        _validate_epsilon(self.epsilon, "Inverse Multiquadric")

    @property
    def name(self) -> str:
        return "inverse_multiquadric"

    def __call__(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """φ(r) = 1 / √(1 + ε²r²)"""
        return 1.0 / np.sqrt(1 + (self.epsilon**2) * r**2)

    def derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """dφ/dr = -ε²r / (1 + ε²r²)^(3/2)"""
        eps2 = self.epsilon**2
        return -eps2 * r / (1 + eps2 * r**2) ** 1.5

    def second_derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """d²φ/dr² = ε²(2ε²r² - 1) / (1 + ε²r²)^(5/2)"""
        eps2 = self.epsilon**2
        denom = (1 + eps2 * r**2) ** 2.5
        return eps2 * (2 * eps2 * r**2 - 1) / denom


@dataclass(frozen=True)
class PolyharmonicRBF:
    """
    Polyharmonic spline radial basis function.

    φ(r) = r^k           for odd k
    φ(r) = r^k log(r)    for even k

    Properties:
    - No shape parameter to tune
    - Conditionally positive definite (requires polynomial augmentation)
    - k=1: linear, k=3: cubic, k=5: quintic
    - Good for large stencils

    Args:
        k: Order (default: 3 for cubic)
    """

    k: int = 3

    @property
    def name(self) -> str:
        return f"polyharmonic_{self.k}"

    def __call__(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """φ(r) = r^k or r^k log(r)"""
        # Avoid log(0) issues
        r_safe = np.maximum(r, 1e-15)

        if self.k % 2 == 1:  # Odd k
            return r**self.k
        else:  # Even k
            result = r**self.k * np.log(r_safe)
            # Set to 0 where r = 0 (limit of r^k log(r) as r → 0)
            result = np.where(r < 1e-14, 0.0, result)
            return result

    def derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """Derivative dφ/dr."""
        r_safe = np.maximum(r, 1e-15)
        k = self.k

        if k % 2 == 1:  # Odd k
            return k * r ** (k - 1)
        else:  # Even k: d/dr[r^k log(r)] = k*r^{k-1}*log(r) + r^{k-1}
            result = k * r ** (k - 1) * np.log(r_safe) + r ** (k - 1)
            result = np.where(r < 1e-14, 0.0, result)
            return result

    def second_derivative(self, r: NDArray[np.float64]) -> NDArray[np.float64]:
        """Second derivative d²φ/dr²."""
        r_safe = np.maximum(r, 1e-15)
        k = self.k

        if k % 2 == 1:  # Odd k
            if k == 1:
                return np.zeros_like(r)
            return k * (k - 1) * r ** (k - 2)
        else:  # Even k
            if k == 0:
                return np.zeros_like(r)
            # d²/dr²[r^k log(r)] = k(k-1)r^{k-2}log(r) + (2k-1)r^{k-2}
            result = k * (k - 1) * r ** (k - 2) * np.log(r_safe) + (2 * k - 1) * r ** (k - 2)
            result = np.where(r < 1e-14, 0.0, result)
            return result


def get_rbf(
    name: str = "gaussian",
    epsilon: float = 1.0,
    k: int = 3,
) -> RadialBasisFunction:
    """
    Factory function to create RBF by name.

    Args:
        name: RBF type ('gaussian', 'mq', 'imq', 'polyharmonic')
        epsilon: Shape parameter (for Gaussian, MQ, IMQ)
        k: Order (for polyharmonic)

    Returns:
        RadialBasisFunction instance
    """
    name_lower = name.lower().replace("-", "_").replace(" ", "_")

    if name_lower in ("gaussian", "ga", "rbf"):
        return GaussianRBF(epsilon=epsilon)
    elif name_lower in ("multiquadric", "mq"):
        return MultiquadricRBF(epsilon=epsilon)
    elif name_lower in ("inverse_multiquadric", "imq"):
        return InverseMultiquadricRBF(epsilon=epsilon)
    elif name_lower in ("polyharmonic", "phs"):
        return PolyharmonicRBF(k=k)
    else:
        raise ValueError(f"Unknown RBF: {name}")


def estimate_shape_parameter(
    nodes: NDArray[np.float64],
    method: str = "average_distance",
) -> float:
    """
    Estimate a suitable shape parameter ε for given nodes.

    Common heuristics:
    - average_distance: ε = 1 / (c * average_neighbor_distance)
    - fill_distance: Based on maximum hole in node distribution

    Args:
        nodes: Node coordinates (shape: n_nodes x dim)
        method: Estimation method

    Returns:
        Estimated shape parameter ε
    """
    nodes = np.atleast_2d(nodes)
    n_nodes = nodes.shape[0]

    if n_nodes < 2:
        return 1.0

    if method == "average_distance":
        # Compute average distance to nearest neighbor
        from scipy.spatial import KDTree

        tree = KDTree(nodes)
        # Query 2 nearest (first is self)
        distances, _ = tree.query(nodes, k=min(2, n_nodes))
        if n_nodes > 1:
            avg_dist = np.mean(distances[:, 1])
        else:
            avg_dist = 1.0

        # Rule of thumb: ε ≈ 0.8 / avg_distance
        return 0.8 / max(avg_dist, 1e-10)

    elif method == "fill_distance":
        # Estimate fill distance (maximum distance to nearest node)
        from scipy.spatial import KDTree

        tree = KDTree(nodes)
        # Use grid sampling to estimate fill distance
        dim = nodes.shape[1]
        mins = nodes.min(axis=0)
        maxs = nodes.max(axis=0)

        # Sample random points
        n_samples = min(1000, 10 * n_nodes)
        samples = np.random.uniform(mins, maxs, size=(n_samples, dim))
        distances, _ = tree.query(samples, k=1)
        fill_dist = np.max(distances)

        return 1.0 / max(fill_dist, 1e-10)

    else:
        raise ValueError(f"Unknown method: {method}")
