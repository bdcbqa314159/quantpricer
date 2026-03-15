"""
Tests for sparse grid quadrature.
"""

import pytest
import numpy as np

from quantpricer.numerics.integration import (
    sparse_grid_integrate,
    sparse_grid_points,
    sparse_grid_point_count,
)


class TestSparseGridIntegration:
    """Tests for Smolyak sparse grid integration."""

    def test_1d_polynomial(self):
        """Test 1D integration (should match standard quadrature)."""
        f = lambda x: x[0] ** 2
        result = sparse_grid_integrate(f, dim=1, level=3)

        # x^2 from -1 to 1 = 2/3
        np.testing.assert_allclose(result.value, 2/3, rtol=1e-10)

    def test_2d_polynomial(self):
        """Test 2D integration with polynomial."""
        f = lambda x: x[0] ** 2 + x[1] ** 2

        result = sparse_grid_integrate(f, dim=2, level=3)

        # Each integral of x^2 from -1 to 1 = 2/3
        # Integral of (x^2 + y^2) over [-1,1]^2 = 2 * (2/3) * 2 = 8/3
        np.testing.assert_allclose(result.value, 8/3, rtol=1e-8)

    def test_exponential_product(self):
        """Test with separable exponential function."""
        f = lambda x: np.exp(-np.sum(x ** 2))

        # Low dimension first
        result_2d = sparse_grid_integrate(f, dim=2, level=5)

        # Compare to known value: (sqrt(pi) * erf(1))^2 for [-1,1]^2
        from scipy.special import erf
        expected_1d = np.sqrt(np.pi) * erf(1)
        expected_2d = expected_1d ** 2

        np.testing.assert_allclose(result_2d.value, expected_2d, rtol=1e-3)

    def test_higher_dimension(self):
        """Test in higher dimensions."""
        # Sum of squares function
        f = lambda x: np.sum(x ** 2)

        result = sparse_grid_integrate(f, dim=5, level=4)

        # Each x_i^2 integrates to 2/3 over [-1,1]
        # The other d-1 dimensions contribute 2^(d-1) each
        # Total: 5 * (2/3) * 2^4 = 160/3
        expected = 5 * (2/3) * (2 ** 4)
        np.testing.assert_allclose(result.value, expected, rtol=0.05)

    def test_custom_domain(self):
        """Test with custom integration domain."""
        f = lambda x: x[0] + x[1]

        # Integral of (x+y) over [0,1]^2 = 1
        result = sparse_grid_integrate(
            f, dim=2, level=3,
            domain=(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
        )

        np.testing.assert_allclose(result.value, 1.0, rtol=1e-10)

    def test_gauss_legendre_rule(self):
        """Test with Gauss-Legendre 1D rule."""
        f = lambda x: np.prod(x ** 2)

        result = sparse_grid_integrate(f, dim=2, level=4, rule="gauss_legendre")

        # Product of (2/3) for each dimension
        # Integral of x^2*y^2 over [-1,1]^2 = (2/3)^2 = 4/9
        expected = (2/3) ** 2
        np.testing.assert_allclose(result.value, expected, rtol=0.1)


class TestSparseGridPoints:
    """Tests for sparse grid point generation."""

    def test_point_count_1d(self):
        """Test point count in 1D."""
        points, weights = sparse_grid_points(dim=1, level=3)

        # Level 3 Clenshaw-Curtis has 2^2 + 1 = 5 points
        assert len(points) == 5
        assert len(weights) == 5

    def test_points_in_domain(self):
        """Test that points are in [-1, 1]^d."""
        points, _ = sparse_grid_points(dim=3, level=4)

        assert np.all(points >= -1)
        assert np.all(points <= 1)

    def test_weights_sum(self):
        """Test that weights sum to domain volume."""
        points, weights = sparse_grid_points(dim=2, level=4)

        # Volume of [-1, 1]^2 = 4
        np.testing.assert_allclose(np.sum(weights), 4.0, rtol=1e-10)

    def test_symmetry(self):
        """Test symmetry of points."""
        points, weights = sparse_grid_points(dim=2, level=3)

        # For each point, its negation should also be a point
        for pt in points:
            neg_pt = -pt
            # Find matching point
            distances = np.linalg.norm(points - neg_pt, axis=1)
            assert np.min(distances) < 1e-10


class TestSparseGridEfficiency:
    """Tests for sparse grid efficiency (point counts)."""

    def test_fewer_points_than_tensor(self):
        """Test that sparse grid uses fewer points than tensor product."""
        dim = 4
        level = 4

        # Sparse grid
        n_sparse = sparse_grid_point_count(dim, level)

        # Tensor product would use (2^level + 1)^dim
        n_tensor = (2 ** level + 1) ** dim

        assert n_sparse < n_tensor

    def test_point_count_growth(self):
        """Test that point count grows slowly with dimension."""
        level = 4
        counts = []

        for dim in [2, 3, 4, 5]:
            n = sparse_grid_point_count(dim, level)
            counts.append(n)

        # Growth should be polynomial in dim, not exponential
        # Check that growth factor decreases
        ratios = [counts[i+1] / counts[i] for i in range(len(counts)-1)]

        # Ratios should be reasonable (not exploding)
        assert all(r < 10 for r in ratios)
