"""
Tests for Cholesky decomposition utilities.
"""

import pytest
import numpy as np

from quantpricer.numerics.linalg import (
    cholesky_rank1_update,
    cholesky_rank1_downdate,
    cholesky_insert_row,
    cholesky_delete_row,
    is_positive_definite,
    make_positive_definite,
)


class TestCholeskyRank1Update:
    """Tests for Cholesky rank-1 update."""

    def test_simple_update(self):
        """Test basic rank-1 update."""
        # Original PD matrix
        A = np.array([[4.0, 2.0], [2.0, 5.0]])
        L = np.linalg.cholesky(A)

        # Update vector
        x = np.array([1.0, 0.5])

        # Compute updated Cholesky
        L_new = cholesky_rank1_update(L, x)

        # Verify: L_new @ L_new.T == A + x @ x.T
        A_new_expected = A + np.outer(x, x)
        A_new_actual = L_new @ L_new.T

        np.testing.assert_allclose(A_new_actual, A_new_expected, rtol=1e-10)

    def test_larger_matrix(self):
        """Test with larger matrix."""
        n = 10
        A = np.eye(n) + 0.5 * np.ones((n, n))  # PD matrix
        L = np.linalg.cholesky(A)

        x = np.random.randn(n)
        L_new = cholesky_rank1_update(L, x)

        A_new_expected = A + np.outer(x, x)
        A_new_actual = L_new @ L_new.T

        np.testing.assert_allclose(A_new_actual, A_new_expected, rtol=1e-9)

    def test_preserves_lower_triangular(self):
        """Test that result is lower triangular."""
        A = np.array([[4.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 6.0]])
        L = np.linalg.cholesky(A)
        x = np.array([0.5, 0.3, 0.2])

        L_new = cholesky_rank1_update(L, x)

        # Check lower triangular
        assert np.allclose(L_new, np.tril(L_new))

    def test_inplace_modification(self):
        """Test inplace vs copy behavior."""
        A = np.array([[4.0, 2.0], [2.0, 5.0]])
        L = np.linalg.cholesky(A)
        L_copy = L.copy()
        x = np.array([1.0, 0.5])

        # With copy=True (default), original should not change
        L_new = cholesky_rank1_update(L, x, copy=True)
        np.testing.assert_array_equal(L, L_copy)

        # With copy=False, original may change
        L_new = cholesky_rank1_update(L, x, copy=False)
        # L_new should be the same array as L
        assert L_new is L


class TestCholeskyRank1Downdate:
    """Tests for Cholesky rank-1 downdate."""

    def test_simple_downdate(self):
        """Test basic rank-1 downdate."""
        # Start with A + x @ x.T
        x = np.array([0.3, 0.2])
        A_base = np.array([[4.0, 2.0], [2.0, 5.0]])
        A = A_base + np.outer(x, x)
        L = np.linalg.cholesky(A)

        # Downdate should give back A_base
        L_new = cholesky_rank1_downdate(L, x)
        A_new = L_new @ L_new.T

        np.testing.assert_allclose(A_new, A_base, rtol=1e-9)

    def test_invalid_downdate_raises(self):
        """Test that invalid downdate raises error."""
        A = np.array([[4.0, 2.0], [2.0, 5.0]])
        L = np.linalg.cholesky(A)

        # x too large - would make result non-PD
        x = np.array([10.0, 10.0])

        with pytest.raises(ValueError, match="non-positive-definite"):
            cholesky_rank1_downdate(L, x)

    def test_roundtrip(self):
        """Test update followed by downdate gives original."""
        A = np.array([[4.0, 2.0, 1.0], [2.0, 5.0, 2.0], [1.0, 2.0, 6.0]])
        L = np.linalg.cholesky(A)
        x = np.array([0.3, 0.2, 0.1])

        # Update then downdate
        L_updated = cholesky_rank1_update(L, x)
        L_restored = cholesky_rank1_downdate(L_updated, x)

        np.testing.assert_allclose(L_restored, L, rtol=1e-9)


class TestCholeskyInsertDelete:
    """Tests for Cholesky row/column insertion and deletion."""

    def test_insert_row(self):
        """Test row insertion."""
        # 2x2 matrix
        A = np.array([[4.0, 2.0], [2.0, 5.0]])
        L = np.linalg.cholesky(A)

        # Insert new row/column at end: [4, 2, a], [2, 5, b], [a, b, c]
        # New covariances with existing
        new_row = np.array([1.0, 1.5, 3.0])  # cov with asset 0, 1, and variance

        L_new = cholesky_insert_row(L, new_row, index=2)

        # Verify it's valid
        A_new = L_new @ L_new.T
        assert A_new.shape == (3, 3)
        np.testing.assert_allclose(A_new[:2, :2], A)
        np.testing.assert_allclose(A_new[2, :2], new_row[:2])
        np.testing.assert_allclose(A_new[2, 2], new_row[2])

    def test_delete_row(self):
        """Test row deletion."""
        # 3x3 matrix
        A = np.array([
            [4.0, 2.0, 1.0],
            [2.0, 5.0, 1.5],
            [1.0, 1.5, 3.0]
        ])
        L = np.linalg.cholesky(A)

        # Delete middle row/column
        L_new = cholesky_delete_row(L, index=1)

        # Result should be 2x2
        assert L_new.shape == (2, 2)

        # Verify it corresponds to submatrix
        A_expected = np.array([[4.0, 1.0], [1.0, 3.0]])
        A_new = L_new @ L_new.T

        np.testing.assert_allclose(A_new, A_expected, rtol=1e-9)

    def test_delete_first_row(self):
        """Test deleting first row."""
        A = np.array([
            [4.0, 2.0, 1.0],
            [2.0, 5.0, 1.5],
            [1.0, 1.5, 3.0]
        ])
        L = np.linalg.cholesky(A)

        L_new = cholesky_delete_row(L, index=0)

        A_expected = np.array([[5.0, 1.5], [1.5, 3.0]])
        A_new = L_new @ L_new.T

        np.testing.assert_allclose(A_new, A_expected, rtol=1e-9)


class TestPositiveDefiniteUtilities:
    """Tests for PD checking and repair utilities."""

    def test_is_positive_definite_true(self):
        """Test detection of PD matrix."""
        A = np.array([[4.0, 2.0], [2.0, 5.0]])
        assert is_positive_definite(A) is True

    def test_is_positive_definite_false(self):
        """Test detection of non-PD matrix."""
        A = np.array([[1.0, 2.0], [2.0, 1.0]])  # Negative eigenvalue
        assert is_positive_definite(A) is False

    def test_make_positive_definite(self):
        """Test making matrix PD."""
        # Matrix with negative eigenvalue
        A = np.array([[1.0, 2.0], [2.0, 1.0]])
        assert not is_positive_definite(A)

        A_pd = make_positive_definite(A, min_eigenvalue=0.01)

        assert is_positive_definite(A_pd)
        # Should be close to original
        assert np.allclose(A_pd, A_pd.T)  # Still symmetric
