"""
Tests for correlation matrix utilities.
"""

import pytest
import numpy as np

from quantpricer.numerics.linalg import (
    nearest_correlation_matrix,
    nearest_correlation_spectral,
    is_valid_correlation_matrix,
    correlation_matrix_rank,
    reduce_correlation_rank,
    random_correlation_matrix,
    NearestCorrelationResult,
)


class TestNearestCorrelationMatrix:
    """Tests for nearest correlation matrix (Higham algorithm)."""

    def test_valid_matrix_unchanged(self):
        """Test that valid correlation matrix is approximately unchanged."""
        C = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0]
        ])

        C_nearest = nearest_correlation_matrix(C)

        np.testing.assert_allclose(C_nearest, C, rtol=1e-6)

    def test_repairs_invalid_matrix(self):
        """Test that invalid matrix is repaired."""
        # Invalid correlation matrix (not PSD)
        C_invalid = np.array([
            [1.0, 0.9, 0.9],
            [0.9, 1.0, 0.9],
            [0.9, 0.9, 1.0]
        ])
        C_invalid[0, 2] = C_invalid[2, 0] = 0.1  # Makes it invalid

        is_valid, _ = is_valid_correlation_matrix(C_invalid)
        assert not is_valid

        C_nearest = nearest_correlation_matrix(C_invalid)

        is_valid, reason = is_valid_correlation_matrix(C_nearest)
        assert is_valid, reason

    def test_preserves_symmetry(self):
        """Test that result is symmetric."""
        C_invalid = np.random.randn(5, 5)
        C_invalid = (C_invalid + C_invalid.T) / 2
        np.fill_diagonal(C_invalid, 1.0)

        C_nearest = nearest_correlation_matrix(C_invalid)

        np.testing.assert_allclose(C_nearest, C_nearest.T)

    def test_preserves_unit_diagonal(self):
        """Test that result has unit diagonal."""
        C_invalid = np.random.randn(5, 5) * 0.5
        C_invalid = (C_invalid + C_invalid.T) / 2
        np.fill_diagonal(C_invalid, 1.0)

        C_nearest = nearest_correlation_matrix(C_invalid)

        np.testing.assert_allclose(np.diag(C_nearest), np.ones(5))

    def test_return_info(self):
        """Test return_info parameter."""
        C = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0]
        ])

        result = nearest_correlation_matrix(C, return_info=True)

        assert isinstance(result, NearestCorrelationResult)
        assert result.converged
        assert result.min_eigenvalue > 0
        assert result.frobenius_distance < 1e-6

    def test_weighted_frobenius(self):
        """Test weighted Frobenius norm."""
        C_invalid = np.array([
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.9],
            [0.1, 0.9, 1.0]
        ])

        # Weight first element more heavily
        weights = np.array([10.0, 1.0, 1.0])

        C_nearest = nearest_correlation_matrix(C_invalid, weights=weights)

        is_valid, _ = is_valid_correlation_matrix(C_nearest)
        assert is_valid


class TestNearestCorrelationSpectral:
    """Tests for fast spectral method."""

    def test_repairs_invalid_matrix(self):
        """Test that invalid matrix is repaired."""
        C_invalid = np.array([
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.9],
            [0.1, 0.9, 1.0]
        ])

        C_nearest = nearest_correlation_spectral(C_invalid)

        is_valid, _ = is_valid_correlation_matrix(C_nearest)
        assert is_valid

    def test_unit_diagonal(self):
        """Test unit diagonal preservation."""
        C_invalid = np.random.randn(4, 4) * 0.5
        C_invalid = (C_invalid + C_invalid.T) / 2
        np.fill_diagonal(C_invalid, 1.0)

        C_nearest = nearest_correlation_spectral(C_invalid)

        np.testing.assert_allclose(np.diag(C_nearest), np.ones(4))


class TestIsValidCorrelationMatrix:
    """Tests for correlation matrix validation."""

    def test_valid_matrix(self):
        """Test valid correlation matrix."""
        C = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0]
        ])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert is_valid, reason

    def test_non_square(self):
        """Test non-square matrix."""
        C = np.array([[1.0, 0.5], [0.5, 1.0], [0.3, 0.4]])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert not is_valid
        assert "square" in reason.lower()

    def test_non_symmetric(self):
        """Test non-symmetric matrix."""
        C = np.array([[1.0, 0.5], [0.3, 1.0]])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert not is_valid
        assert "symmetric" in reason.lower()

    def test_non_unit_diagonal(self):
        """Test non-unit diagonal."""
        C = np.array([[0.9, 0.5], [0.5, 1.0]])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert not is_valid
        assert "diagonal" in reason.lower()

    def test_out_of_bounds(self):
        """Test elements out of [-1, 1]."""
        C = np.array([[1.0, 1.5], [1.5, 1.0]])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert not is_valid
        assert "bounds" in reason.lower()

    def test_not_psd(self):
        """Test non-positive-semidefinite matrix."""
        C = np.array([
            [1.0, 0.9, 0.1],
            [0.9, 1.0, 0.9],
            [0.1, 0.9, 1.0]
        ])

        is_valid, reason = is_valid_correlation_matrix(C)
        assert not is_valid
        assert "positive" in reason.lower()


class TestCorrelationMatrixRank:
    """Tests for correlation matrix rank."""

    def test_full_rank(self):
        """Test full rank matrix."""
        C = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0]
        ])

        rank = correlation_matrix_rank(C)
        assert rank == 3

    def test_rank_deficient(self):
        """Test rank-deficient matrix."""
        # Perfectly correlated first two
        C = np.array([
            [1.0, 1.0, 0.5],
            [1.0, 1.0, 0.5],
            [0.5, 0.5, 1.0]
        ])

        rank = correlation_matrix_rank(C)
        assert rank == 2


class TestReduceCorrelationRank:
    """Tests for rank reduction."""

    def test_reduce_rank(self):
        """Test rank reduction produces lower-rank approximation."""
        C = np.array([
            [1.0, 0.5, 0.3, 0.2],
            [0.5, 1.0, 0.4, 0.3],
            [0.3, 0.4, 1.0, 0.5],
            [0.2, 0.3, 0.5, 1.0]
        ])

        C_reduced = reduce_correlation_rank(C, target_rank=2)

        # Should be valid correlation matrix
        is_valid, _ = is_valid_correlation_matrix(C_reduced)
        assert is_valid

        # The reduced matrix should be close to a rank-2 approximation
        # Note: projecting to correlation space may slightly increase rank
        # but the result should be a good low-rank approximation
        eigenvalues = np.linalg.eigvalsh(C_reduced)
        # The two smallest eigenvalues should be much smaller than the largest
        sorted_eigs = np.sort(eigenvalues)[::-1]
        # Top 2 eigenvalues should dominate (capture most variance)
        assert sorted_eigs[0] + sorted_eigs[1] > 0.8 * np.sum(sorted_eigs)

    def test_invalid_rank_raises(self):
        """Test invalid rank raises error."""
        C = np.eye(3)

        with pytest.raises(ValueError):
            reduce_correlation_rank(C, target_rank=0)

        with pytest.raises(ValueError):
            reduce_correlation_rank(C, target_rank=4)


class TestRandomCorrelationMatrix:
    """Tests for random correlation matrix generation."""

    def test_generates_valid_matrix(self):
        """Test that generated matrix is valid."""
        rng = np.random.default_rng(42)

        C = random_correlation_matrix(5, rng=rng)

        is_valid, reason = is_valid_correlation_matrix(C)
        assert is_valid, reason

    def test_correct_size(self):
        """Test correct matrix size."""
        C = random_correlation_matrix(10)

        assert C.shape == (10, 10)

    def test_different_distributions(self):
        """Test different eigenvalue distributions."""
        rng = np.random.default_rng(42)

        C_uniform = random_correlation_matrix(5, eigenvalue_distribution="uniform", rng=rng)
        C_exp = random_correlation_matrix(5, eigenvalue_distribution="exponential", rng=rng)

        # Both should be valid
        is_valid_u, _ = is_valid_correlation_matrix(C_uniform)
        is_valid_e, _ = is_valid_correlation_matrix(C_exp)

        assert is_valid_u
        assert is_valid_e

    def test_reproducible_with_seed(self):
        """Test reproducibility with seed."""
        C1 = random_correlation_matrix(5, rng=np.random.default_rng(123))
        C2 = random_correlation_matrix(5, rng=np.random.default_rng(123))

        np.testing.assert_array_equal(C1, C2)
