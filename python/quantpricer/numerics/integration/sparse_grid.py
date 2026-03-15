"""
Sparse grid quadrature (Smolyak algorithm).

Provides efficient high-dimensional integration using sparse grids,
which avoid the curse of dimensionality by using a clever combination
of tensor products.

Complexity: O(n * log(n)^(d-1)) vs O(n^d) for full tensor product

Use Cases:
- Multi-asset option pricing
- High-dimensional calibration
- Expected shortfall with many risk factors

Example:
    >>> from quantpricer.numerics.integration import sparse_grid_integrate
    >>> import numpy as np
    >>>
    >>> # 5-dimensional integral
    >>> def f(x):
    ...     return np.exp(-np.sum(x**2))
    >>>
    >>> result = sparse_grid_integrate(f, dim=5, level=4)
    >>> print(f"Integral: {result.value:.6f}")
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple
from itertools import combinations_with_replacement, product
import numpy as np
from numpy.typing import NDArray


@dataclass
class SparseGridResult:
    """Result of sparse grid integration.

    Attributes:
        value: Estimated integral value
        n_points: Number of grid points used
        level: Sparse grid level
        dim: Dimension
    """
    value: float
    n_points: int
    level: int
    dim: int


def sparse_grid_integrate(
    f: Callable[[NDArray[np.float64]], float],
    dim: int,
    level: int,
    rule: str = "clenshaw_curtis",
    domain: Optional[Tuple[NDArray[np.float64], NDArray[np.float64]]] = None,
) -> SparseGridResult:
    """
    Integrate using Smolyak sparse grid quadrature.

    Computes the integral of f over [a, b]^d using a sparse combination
    of tensor products of 1D quadrature rules.

    Args:
        f: Function to integrate, takes array of shape (d,) and returns float
        dim: Dimension d
        level: Sparse grid level (higher = more accurate)
        rule: 1D quadrature rule ("clenshaw_curtis" or "gauss_legendre")
        domain: (lower_bounds, upper_bounds) arrays, default [-1,1]^d

    Returns:
        SparseGridResult with integral value and point count

    References:
        - Smolyak, S.A. (1963) "Quadrature and interpolation formulas
          for tensor products of certain classes of functions"
        - Gerstner, T. and Griebel, M. (1998) "Numerical integration
          using sparse grids"
    """
    if domain is None:
        lower = -np.ones(dim)
        upper = np.ones(dim)
    else:
        lower, upper = np.asarray(domain[0]), np.asarray(domain[1])

    # Get 1D quadrature rules
    if rule == "clenshaw_curtis":
        get_rule = _clenshaw_curtis_rule
    elif rule == "gauss_legendre":
        get_rule = _gauss_legendre_rule
    else:
        raise ValueError(f"Unknown rule: {rule}. Use 'clenshaw_curtis' or 'gauss_legendre'")

    # Generate sparse grid points and weights
    points, weights = _smolyak_grid(dim, level, get_rule)

    # Transform points from [-1, 1]^d to [lower, upper]^d
    scale = (upper - lower) / 2
    shift = (upper + lower) / 2
    points_transformed = points * scale + shift

    # Compute integral
    value = 0.0
    for i, (pt, w) in enumerate(zip(points_transformed, weights)):
        value += w * f(pt)

    # Scale for domain transformation
    value *= np.prod(scale)

    return SparseGridResult(
        value=value,
        n_points=len(points),
        level=level,
        dim=dim,
    )


def _smolyak_grid(
    dim: int,
    level: int,
    get_rule: Callable[[int], Tuple[NDArray, NDArray]],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Generate Smolyak sparse grid points and weights.

    Uses the combination technique::

        Q^{d,l} = sum_{|i|=l}^{l+d-1} (-1)^{l+d-1-|i|} * C(d-1, l+d-1-|i|) * (Q^1_{i1} x ... x Q^1_{id})
    """
    all_points = []
    all_weights = []

    # Level indices: sum of levels must be in [level, level + dim - 1]
    for total in range(max(0, level), level + dim):
        # Find all d-tuples (i1, ..., id) with i_j >= 1 and sum = total
        for level_tuple in _level_tuples(dim, total):
            # Combination coefficient
            coeff = _smolyak_coefficient(dim, level, total)
            if coeff == 0:
                continue

            # Get tensor product of 1D rules
            rules_1d = [get_rule(l) for l in level_tuple]
            points, weights = _tensor_product(rules_1d)

            all_points.append(points)
            all_weights.append(weights * coeff)

    # Combine all points (with possible duplicates)
    if not all_points:
        return np.array([]).reshape(0, dim), np.array([])

    points = np.vstack(all_points)
    weights = np.concatenate(all_weights)

    # Merge duplicate points
    points, weights = _merge_duplicates(points, weights)

    return points, weights


def _level_tuples(dim: int, total: int) -> List[Tuple[int, ...]]:
    """Generate all d-tuples with elements >= 1 summing to total."""
    if dim == 1:
        if total >= 1:
            return [(total,)]
        return []

    tuples = []
    for first in range(1, total - dim + 2):
        for rest in _level_tuples(dim - 1, total - first):
            tuples.append((first,) + rest)

    return tuples


def _smolyak_coefficient(dim: int, level: int, total: int) -> int:
    """Compute Smolyak combination coefficient."""
    from math import comb
    k = level + dim - 1 - total
    if k < 0 or k >= dim:
        return 0
    return (-1) ** k * comb(dim - 1, k)


def _tensor_product(
    rules_1d: List[Tuple[NDArray, NDArray]],
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute tensor product of 1D quadrature rules."""
    nodes_list = [r[0] for r in rules_1d]
    weights_list = [r[1] for r in rules_1d]

    # Generate all combinations
    mesh = np.meshgrid(*nodes_list, indexing='ij')
    points = np.column_stack([m.ravel() for m in mesh])

    # Weights are products
    weight_mesh = np.meshgrid(*weights_list, indexing='ij')
    weights = np.prod(np.column_stack([w.ravel() for w in weight_mesh]), axis=1)

    return points, weights


def _merge_duplicates(
    points: NDArray[np.float64],
    weights: NDArray[np.float64],
    tol: float = 1e-12,
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Merge duplicate points by summing their weights."""
    n = len(points)
    if n == 0:
        return points, weights

    # Round to detect duplicates
    rounded = np.round(points / tol) * tol

    # Use lexicographic sorting to group duplicates
    order = np.lexsort(rounded.T)
    points_sorted = rounded[order]
    weights_sorted = weights[order]

    # Find unique points
    unique_mask = np.ones(n, dtype=bool)
    unique_weights = weights_sorted.copy()

    for i in range(1, n):
        if np.allclose(points_sorted[i], points_sorted[i - 1], atol=tol):
            unique_mask[i] = False
            # Find the last unique point to add weight to
            j = i - 1
            while j >= 0 and not unique_mask[j]:
                j -= 1
            if j < 0:
                # This should not happen with proper sorting, but guard against it
                raise RuntimeError("Sparse grid merge logic error: no unique point found")
            unique_weights[j] += weights_sorted[i]

    return points_sorted[unique_mask], unique_weights[unique_mask]


def _clenshaw_curtis_rule(level: int) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get Clenshaw-Curtis nodes and weights for given level.

    Uses the explicit formula for Clenshaw-Curtis weights on [-1, 1].
    """
    if level <= 0:
        level = 1

    if level == 1:
        return np.array([0.0]), np.array([2.0])

    n = 2 ** (level - 1)

    # Chebyshev extrema: x_k = cos(k*pi/n), k = 0, ..., n
    theta = np.pi * np.arange(n + 1) / n
    nodes = -np.cos(theta)  # Ascending order: -1 to 1

    # Compute weights using the standard formula
    weights = np.zeros(n + 1)

    for k in range(n + 1):
        c_k = 1.0 if k == 0 or k == n else 2.0
        s = 0.0
        for j in range(n // 2 + 1):
            if j == 0:
                b_j = 1.0
            elif 2 * j == n:
                b_j = 1.0 / (1 - n ** 2)
            else:
                b_j = 2.0 / (1 - 4 * j ** 2)
            s += b_j * np.cos(2 * j * k * np.pi / n)
        weights[k] = c_k * s / n

    return nodes, weights


def _gauss_legendre_rule(level: int) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Get Gauss-Legendre nodes and weights for given level."""
    if level <= 0:
        level = 1

    # Number of points: 2^(level-1) + 1 for nested rule, or just level for standard
    n = level

    nodes, weights = np.polynomial.legendre.leggauss(n)
    return nodes, weights


def sparse_grid_points(
    dim: int,
    level: int,
    rule: str = "clenshaw_curtis",
) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Get sparse grid points and weights without evaluating a function.

    Useful for caching or vectorized function evaluation.

    Args:
        dim: Dimension
        level: Sparse grid level
        rule: 1D quadrature rule

    Returns:
        (points, weights) arrays
    """
    if rule == "clenshaw_curtis":
        get_rule = _clenshaw_curtis_rule
    elif rule == "gauss_legendre":
        get_rule = _gauss_legendre_rule
    else:
        raise ValueError(f"Unknown rule: {rule}")

    return _smolyak_grid(dim, level, get_rule)


def sparse_grid_point_count(dim: int, level: int) -> int:
    """
    Estimate the number of points in a sparse grid.

    Args:
        dim: Dimension
        level: Sparse grid level

    Returns:
        Approximate number of grid points
    """
    # Asymptotic formula: O(n * log(n)^(d-1)) where n ~ 2^level
    # Exact count depends on the rule
    points, _ = sparse_grid_points(dim, level)
    return len(points)
