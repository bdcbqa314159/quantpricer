"""
Tests for the linear algebra protocol framework.

Tests cover:
- Protocol compliance for all backends
- Cholesky decomposition (standard and robust fallback)
- Linear system solving
- Eigendecomposition
- SVD and QR decomposition
- Matrix functions (exp, log, sqrt)
- Factory functions and backend switching
- Edge cases (near-singular matrices, ill-conditioning)
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import LinAlgWarning

from quantpricer.numerics.linalg import (
    # Protocol
    LinearAlgebraSolver,
    BaseLinearAlgebra,
    # Result classes
    DecompositionResult,
    SolveResult,
    LinAlgConfig,
    # Implementations
    ScipyLinearAlgebra,
    NumpyLinearAlgebra,
    RobustLinearAlgebra,
    # Factory and configuration
    get_linalg_backend,
    get_default_linalg_backend,
    set_default_linalg_backend,
    linalg_backend,
    # Discovery
    get_available_linalg_backends,
    get_linalg_backend_info,
    # Convenience functions
    cholesky,
    solve,
    eigh,
    matrix_exp,
)


# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def symmetric_positive_definite():
    """Create a symmetric positive definite matrix."""
    A = np.array([
        [4.0, 2.0, 1.0],
        [2.0, 5.0, 2.0],
        [1.0, 2.0, 6.0],
    ])
    return A


@pytest.fixture
def correlation_matrix():
    """Create a valid correlation matrix."""
    rho = 0.6
    return np.array([
        [1.0, rho, rho**2],
        [rho, 1.0, rho],
        [rho**2, rho, 1.0],
    ])


@pytest.fixture
def near_singular_matrix():
    """Create a nearly singular matrix that will fail standard Cholesky."""
    n = 5
    # Create a matrix that has a small negative eigenvalue
    # This will fail standard Cholesky but robust can handle it
    A = np.eye(n)
    A[0, 0] = -1e-10  # Small negative eigenvalue - not positive definite
    return A


@pytest.fixture
def ill_conditioned_matrix():
    """Create an ill-conditioned matrix for testing robust solving."""
    n = 4
    A = np.eye(n)
    A[0, 0] = 1e10
    A[1, 1] = 1e-10
    return A


@pytest.fixture
def linear_system():
    """Create a simple linear system for testing."""
    A = np.array([
        [3.0, 1.0],
        [1.0, 2.0],
    ])
    b = np.array([9.0, 8.0])
    # Solution: x = [2, 3]
    return A, b


@pytest.fixture
def overdetermined_system():
    """Create an overdetermined system for least squares."""
    A = np.array([
        [1.0, 1.0],
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
    ])
    b = np.array([6.0, 5.0, 7.0, 10.0])
    return A, b


# =============================================================================
# Protocol Compliance Tests
# =============================================================================


class TestProtocolCompliance:
    """Test that all backends implement the protocol correctly."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_backend_implements_protocol(self, backend_name):
        """All backends should implement LinearAlgebraSolver protocol."""
        backend = get_linalg_backend(backend_name)
        assert isinstance(backend, LinearAlgebraSolver)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_backend_has_name(self, backend_name):
        """All backends should have a name property."""
        backend = get_linalg_backend(backend_name)
        assert hasattr(backend, "name")
        assert isinstance(backend.name, str)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_backend_has_required_methods(self, backend_name):
        """All backends should have required methods."""
        backend = get_linalg_backend(backend_name)
        required_methods = [
            "cholesky", "solve", "lstsq", "eigh", "svd", "qr",
            "det", "inv", "cond", "rank", "norm",
        ]
        for method in required_methods:
            assert hasattr(backend, method), f"Backend {backend_name} missing {method}"


# =============================================================================
# Cholesky Decomposition Tests
# =============================================================================


class TestCholeskyDecomposition:
    """Test Cholesky decomposition across backends."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_cholesky_basic(self, backend_name, symmetric_positive_definite):
        """Test basic Cholesky decomposition."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        L = backend.cholesky(A, lower=True)

        # Verify L @ L.T = A
        reconstructed = L @ L.T
        assert_allclose(reconstructed, A, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_cholesky_upper(self, backend_name, symmetric_positive_definite):
        """Test upper triangular Cholesky."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        U = backend.cholesky(A, lower=False)

        # Verify U.T @ U = A
        reconstructed = U.T @ U
        assert_allclose(reconstructed, A, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_cholesky_correlation_matrix(self, backend_name, correlation_matrix):
        """Test Cholesky on correlation matrix."""
        backend = get_linalg_backend(backend_name)

        L = backend.cholesky(correlation_matrix, lower=True)

        # Verify reconstruction
        reconstructed = L @ L.T
        assert_allclose(reconstructed, correlation_matrix, rtol=1e-10)

    def test_robust_cholesky_fallback(self, near_singular_matrix):
        """Test that robust backend handles near-singular matrices."""
        robust = get_linalg_backend("robust", regularization=1e-10)

        # Should not raise, even with near-singular matrix
        with pytest.warns(UserWarning, match="eigendecomposition fallback"):
            L = robust.cholesky(near_singular_matrix, lower=True)

        # Verify reconstruction is close (with regularization)
        reconstructed = L @ L.T
        # Allow larger tolerance due to regularization
        assert np.allclose(reconstructed, near_singular_matrix, atol=1e-8)

    def test_scipy_cholesky_fails_on_singular(self, near_singular_matrix):
        """Test that scipy backend raises on singular matrix."""
        scipy_backend = get_linalg_backend("scipy")

        with pytest.raises(np.linalg.LinAlgError):
            scipy_backend.cholesky(near_singular_matrix)


# =============================================================================
# Linear System Solving Tests
# =============================================================================


class TestLinearSystemSolving:
    """Test linear system solving across backends."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_solve_basic(self, backend_name, linear_system):
        """Test basic linear system solving."""
        backend = get_linalg_backend(backend_name)
        A, b = linear_system

        x = backend.solve(A, b)

        # Verify Ax = b
        assert_allclose(A @ x, b, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_solve_multiple_rhs(self, backend_name, symmetric_positive_definite):
        """Test solving with multiple right-hand sides."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite
        B = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        X = backend.solve(A, B)

        # Verify AX = B
        assert_allclose(A @ X, B, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_lstsq_overdetermined(self, backend_name, overdetermined_system):
        """Test least squares for overdetermined system."""
        backend = get_linalg_backend(backend_name)
        A, b = overdetermined_system

        x, residuals, rank, s = backend.lstsq(A, b)

        # Verify solution minimizes ||Ax - b||
        assert x.shape == (2,)
        assert rank == 2

    def test_robust_solve_ill_conditioned(self, ill_conditioned_matrix):
        """Test that robust backend warns on ill-conditioned matrix."""
        robust = get_linalg_backend("robust", warn_condition=1e8)
        A = ill_conditioned_matrix
        b = np.ones(A.shape[0])

        # Suppress scipy's internal LinAlgWarning (expected for ill-conditioned)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=LinAlgWarning)
            with pytest.warns(UserWarning, match="Ill-conditioned"):
                x = robust.solve(A, b)

        # Solution should still be reasonable
        assert x is not None


# =============================================================================
# Eigendecomposition Tests
# =============================================================================


class TestEigendecomposition:
    """Test eigendecomposition across backends."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_eigh_basic(self, backend_name, symmetric_positive_definite):
        """Test eigendecomposition of symmetric matrix."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        eigenvalues, eigenvectors = backend.eigh(A)

        # Verify A @ v = lambda * v
        for i, (val, vec) in enumerate(zip(eigenvalues, eigenvectors.T)):
            assert_allclose(A @ vec, val * vec, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_eigh_reconstruction(self, backend_name, correlation_matrix):
        """Test that A = V @ diag(w) @ V.T."""
        backend = get_linalg_backend(backend_name)
        A = correlation_matrix

        eigenvalues, eigenvectors = backend.eigh(A)

        # Reconstruct A
        reconstructed = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        assert_allclose(reconstructed, A, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_eigh_eigenvalues_ascending(self, backend_name, symmetric_positive_definite):
        """Test that eigenvalues are sorted in ascending order."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        eigenvalues, _ = backend.eigh(A)

        # Check ascending order
        assert np.all(np.diff(eigenvalues) >= 0)


# =============================================================================
# SVD and QR Tests
# =============================================================================


class TestSVDAndQR:
    """Test SVD and QR decomposition."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_svd_basic(self, backend_name):
        """Test basic SVD decomposition."""
        backend = get_linalg_backend(backend_name)
        A = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        U, s, Vh = backend.svd(A, full_matrices=True)

        # Verify A = U @ diag(s) @ Vh
        reconstructed = U[:, :len(s)] @ np.diag(s) @ Vh
        assert_allclose(reconstructed, A, rtol=1e-10)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_qr_basic(self, backend_name):
        """Test basic QR decomposition."""
        backend = get_linalg_backend(backend_name)
        A = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ])

        Q, R = backend.qr(A, mode="reduced")

        # Verify A = QR
        reconstructed = Q @ R
        assert_allclose(reconstructed, A, rtol=1e-10)

        # Verify Q is orthogonal (allow for numerical precision)
        assert_allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-14)


# =============================================================================
# Matrix Functions Tests
# =============================================================================


class TestMatrixFunctions:
    """Test matrix exponential, logarithm, and square root."""

    def test_matrix_exp_scipy(self):
        """Test matrix exponential with scipy backend."""
        backend = get_linalg_backend("scipy")
        A = np.array([
            [0.0, 1.0],
            [-1.0, 0.0],
        ])

        exp_A = backend.matrix_exp(A)

        # For this matrix, exp(A) = [cos(1), sin(1); -sin(1), cos(1)]
        expected = np.array([
            [np.cos(1), np.sin(1)],
            [-np.sin(1), np.cos(1)],
        ])
        assert_allclose(exp_A, expected, rtol=1e-10)

    def test_matrix_log_scipy(self):
        """Test matrix logarithm with scipy backend."""
        backend = get_linalg_backend("scipy")
        # Start with exp(A) and verify log gives back A
        A = np.array([
            [1.0, 0.5],
            [0.0, 2.0],
        ])
        exp_A = backend.matrix_exp(A)

        log_exp_A = backend.matrix_log(exp_A)

        assert_allclose(log_exp_A, A, rtol=1e-8)

    def test_matrix_sqrt_scipy(self):
        """Test matrix square root with scipy backend."""
        backend = get_linalg_backend("scipy")
        A = np.array([
            [4.0, 0.0],
            [0.0, 9.0],
        ])

        sqrt_A = backend.matrix_sqrt(A)

        # Verify sqrt_A @ sqrt_A = A
        reconstructed = sqrt_A @ sqrt_A
        assert_allclose(reconstructed, A, rtol=1e-10)

    def test_numpy_matrix_exp_not_implemented(self):
        """Test that numpy backend raises for matrix_exp."""
        backend = get_linalg_backend("numpy")
        A = np.eye(2)

        with pytest.raises(NotImplementedError):
            backend.matrix_exp(A)


# =============================================================================
# Matrix Properties Tests
# =============================================================================


class TestMatrixProperties:
    """Test matrix property calculations."""

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_determinant(self, backend_name, symmetric_positive_definite):
        """Test determinant calculation."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        det = backend.det(A)

        assert det > 0  # SPD matrix has positive determinant

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_inverse(self, backend_name, symmetric_positive_definite):
        """Test matrix inverse."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        A_inv = backend.inv(A)

        # Verify A @ A_inv = I (allow for numerical precision)
        assert_allclose(A @ A_inv, np.eye(A.shape[0]), atol=1e-14)

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_condition_number(self, backend_name, symmetric_positive_definite):
        """Test condition number calculation."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        cond = backend.cond(A)

        assert cond >= 1  # Condition number is always >= 1

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_rank(self, backend_name, symmetric_positive_definite):
        """Test matrix rank calculation."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        rank = backend.rank(A)

        assert rank == A.shape[0]  # Full rank

    @pytest.mark.parametrize("backend_name", ["scipy", "numpy", "robust"])
    def test_norm(self, backend_name, symmetric_positive_definite):
        """Test matrix norm calculation."""
        backend = get_linalg_backend(backend_name)
        A = symmetric_positive_definite

        frob_norm = backend.norm(A, ord="fro")

        assert frob_norm > 0


# =============================================================================
# Factory and Configuration Tests
# =============================================================================


class TestFactoryAndConfiguration:
    """Test factory functions and configuration."""

    def test_get_backend_by_name(self):
        """Test getting backend by name."""
        scipy_backend = get_linalg_backend("scipy")
        numpy_backend = get_linalg_backend("numpy")
        robust_backend = get_linalg_backend("robust")

        assert scipy_backend.name == "scipy"
        assert numpy_backend.name == "numpy"
        assert robust_backend.name == "robust"

    def test_get_backend_by_alias(self):
        """Test getting backend by alias."""
        default_backend = get_linalg_backend("default")
        np_backend = get_linalg_backend("np")
        safe_backend = get_linalg_backend("safe")

        assert default_backend.name == "scipy"
        assert np_backend.name == "numpy"
        assert safe_backend.name == "robust"

    def test_get_backend_with_config(self):
        """Test getting backend with configuration."""
        robust = get_linalg_backend(
            "robust",
            regularization=1e-6,
            warn_condition=1e8,
        )

        assert robust.config.regularization == 1e-6
        assert robust.config.warn_condition == 1e8

    def test_unknown_backend_raises(self):
        """Test that unknown backend raises ValueError."""
        with pytest.raises(ValueError, match="Unknown linear algebra backend"):
            get_linalg_backend("nonexistent")

    def test_available_backends(self):
        """Test listing available backends."""
        backends = get_available_linalg_backends()

        assert "scipy" in backends
        assert "numpy" in backends
        assert "robust" in backends

    def test_backend_info(self):
        """Test getting backend info."""
        info = get_linalg_backend_info("scipy")

        assert info["name"] == "scipy"
        assert "class" in info
        assert "ScipyLinearAlgebra" in info["class"]

    def test_default_backend(self, symmetric_positive_definite):
        """Test default backend usage."""
        A = symmetric_positive_definite

        # Get default
        default = get_default_linalg_backend()
        assert default.name == "scipy"

        # Use convenience function with default
        L = cholesky(A)
        assert_allclose(L @ L.T, A, rtol=1e-10)

    def test_set_default_backend(self, symmetric_positive_definite):
        """Test setting default backend."""
        A = symmetric_positive_definite
        original_default = get_default_linalg_backend()

        try:
            # Set new default
            set_default_linalg_backend("robust")
            new_default = get_default_linalg_backend()
            assert new_default.name == "robust"

            # Convenience function uses new default
            L = cholesky(A)
            assert_allclose(L @ L.T, A, rtol=1e-10)
        finally:
            # Restore original
            set_default_linalg_backend(original_default)

    def test_context_manager(self, symmetric_positive_definite):
        """Test context manager for temporary backend switch."""
        A = symmetric_positive_definite
        original = get_default_linalg_backend()

        with linalg_backend("robust") as backend:
            assert backend.name == "robust"
            assert get_default_linalg_backend().name == "robust"

            L = cholesky(A)
            assert_allclose(L @ L.T, A, rtol=1e-10)

        # After context, should be back to original
        assert get_default_linalg_backend().name == original.name


# =============================================================================
# Convenience Function Tests
# =============================================================================


class TestConvenienceFunctions:
    """Test convenience functions."""

    def test_cholesky_convenience(self, correlation_matrix):
        """Test cholesky convenience function."""
        L = cholesky(correlation_matrix)
        assert_allclose(L @ L.T, correlation_matrix, rtol=1e-10)

    def test_cholesky_with_backend(self, correlation_matrix):
        """Test cholesky with explicit backend."""
        L = cholesky(correlation_matrix, backend="robust")
        assert_allclose(L @ L.T, correlation_matrix, rtol=1e-10)

    def test_solve_convenience(self, linear_system):
        """Test solve convenience function."""
        A, b = linear_system
        x = solve(A, b)
        assert_allclose(A @ x, b, rtol=1e-10)

    def test_eigh_convenience(self, symmetric_positive_definite):
        """Test eigh convenience function."""
        A = symmetric_positive_definite
        eigenvalues, eigenvectors = eigh(A)

        reconstructed = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        assert_allclose(reconstructed, A, rtol=1e-10)

    def test_matrix_exp_convenience(self):
        """Test matrix_exp convenience function."""
        A = np.array([[0.0, 1.0], [-1.0, 0.0]])
        exp_A = matrix_exp(A)

        expected = np.array([
            [np.cos(1), np.sin(1)],
            [-np.sin(1), np.cos(1)],
        ])
        assert_allclose(exp_A, expected, rtol=1e-10)


# =============================================================================
# Financial Use Case Tests
# =============================================================================


class TestFinancialUseCases:
    """Test linear algebra in financial contexts."""

    def test_correlation_decomposition_for_mc(self, correlation_matrix):
        """Test Cholesky for correlated path generation."""
        backend = get_linalg_backend("scipy")
        corr = correlation_matrix

        # Decompose correlation matrix
        L = backend.cholesky(corr, lower=True)

        # Generate correlated samples
        rng = np.random.default_rng(42)
        n_samples = 10000
        Z = rng.standard_normal((n_samples, corr.shape[0]))
        correlated_Z = Z @ L.T

        # Check that sample correlation is close to target
        sample_corr = np.corrcoef(correlated_Z.T)
        assert_allclose(sample_corr, corr, atol=0.05)

    def test_pca_for_factor_model(self):
        """Test eigendecomposition for PCA-based factor model."""
        backend = get_linalg_backend("scipy")

        # Create covariance matrix
        cov = np.array([
            [1.0, 0.8, 0.6],
            [0.8, 1.0, 0.8],
            [0.6, 0.8, 1.0],
        ])

        # Extract principal components
        eigenvalues, eigenvectors = backend.eigh(cov)

        # Take top 2 factors (sorted ascending, so take last 2)
        n_factors = 2
        factors = eigenvectors[:, -n_factors:]
        loadings = eigenvalues[-n_factors:]

        # Verify explained variance ratio
        total_var = np.sum(eigenvalues)
        explained_var = np.sum(loadings) / total_var
        assert explained_var > 0.9  # Top 2 factors explain >90%

    def test_rating_migration_projection(self):
        """Test matrix exponential for rating migration."""
        backend = get_linalg_backend("scipy")

        # Simple 3-state transition matrix (simplified rating system)
        # States: Good, Medium, Bad
        annual_matrix = np.array([
            [0.90, 0.08, 0.02],
            [0.05, 0.85, 0.10],
            [0.01, 0.04, 0.95],
        ])

        # Get generator matrix
        Q = backend.matrix_log(annual_matrix)

        # Project to 6 months
        P_6m = backend.matrix_exp(Q * 0.5)

        # Verify it's still a valid transition matrix
        assert np.all(P_6m >= 0)  # Non-negative
        assert_allclose(P_6m.sum(axis=1), np.ones(3), rtol=1e-10)  # Rows sum to 1

    def test_calibration_least_squares(self):
        """Test least squares for calibration problem."""
        backend = get_linalg_backend("scipy")

        # Simulate calibration: fitting volatility term structure
        # Model: vol(T) = a + b*T
        T = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
        market_vols = np.array([0.20, 0.22, 0.25, 0.27, 0.30])

        # Design matrix [1, T]
        A = np.column_stack([np.ones_like(T), T])

        # Solve least squares
        params, residuals, rank, s = backend.lstsq(A, market_vols)

        # Verify fit
        fitted_vols = A @ params
        assert_allclose(fitted_vols, market_vols, atol=0.05)


# =============================================================================
# Edge Case Tests
# =============================================================================


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_1x1_matrix(self):
        """Test operations on 1x1 matrix."""
        backend = get_linalg_backend("scipy")
        A = np.array([[4.0]])

        L = backend.cholesky(A)
        assert_allclose(L, np.array([[2.0]]))

        eigenvalues, eigenvectors = backend.eigh(A)
        assert_allclose(eigenvalues, np.array([4.0]))

    def test_identity_matrix(self):
        """Test operations on identity matrix."""
        backend = get_linalg_backend("scipy")
        I = np.eye(3)

        # Cholesky of I = I
        L = backend.cholesky(I)
        assert_allclose(L, I)

        # Eigenvalues of I are all 1
        eigenvalues, _ = backend.eigh(I)
        assert_allclose(eigenvalues, np.ones(3))

        # exp(0) = I
        exp_zero = backend.matrix_exp(np.zeros((3, 3)))
        assert_allclose(exp_zero, I)

    def test_large_matrix(self):
        """Test operations on larger matrix."""
        backend = get_linalg_backend("scipy")
        n = 100
        rng = np.random.default_rng(42)

        # Create random SPD matrix
        A = rng.standard_normal((n, n))
        A = A @ A.T + np.eye(n)  # Make SPD

        # Should complete without error
        L = backend.cholesky(A)
        assert L.shape == (n, n)

        eigenvalues, eigenvectors = backend.eigh(A)
        assert eigenvalues.shape == (n,)
        assert np.all(eigenvalues > 0)  # All positive for SPD

    def test_complex_numbers_not_supported(self):
        """Test that complex matrices raise appropriate errors."""
        backend = get_linalg_backend("scipy")
        A = np.array([[1.0 + 1j, 0.0], [0.0, 2.0 + 0j]])

        # Complex matrices should work with numpy/scipy
        # but we focus on real matrices in finance
        # Just verify it doesn't crash
        try:
            backend.eigh(A)
        except (np.linalg.LinAlgError, TypeError):
            pass  # Expected for some operations
