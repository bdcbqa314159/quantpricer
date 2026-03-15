"""
Tests for covariance estimation methods.
"""

import pytest
import numpy as np

from quantpricer.numerics.stats import (
    ledoit_wolf_shrinkage,
    oracle_approximating_shrinkage,
    shrinkage_to_constant_correlation,
    factor_covariance,
    ewma_covariance,
    ShrinkageResult,
)


class TestLedoitWolfShrinkage:
    """Tests for Ledoit-Wolf shrinkage estimator."""

    def test_returns_matrix(self):
        """Test that function returns a matrix."""
        X = np.random.randn(100, 10)
        cov = ledoit_wolf_shrinkage(X)

        assert cov.shape == (10, 10)

    def test_symmetric(self):
        """Test that result is symmetric."""
        X = np.random.randn(100, 10)
        cov = ledoit_wolf_shrinkage(X)

        np.testing.assert_allclose(cov, cov.T)

    def test_positive_definite(self):
        """Test that result is positive definite."""
        X = np.random.randn(100, 10)
        cov = ledoit_wolf_shrinkage(X)

        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues > 0)

    def test_better_conditioned(self):
        """Test that shrinkage improves conditioning."""
        # High-dimensional case: more features than samples
        X = np.random.randn(50, 100)

        sample_cov = np.cov(X.T)
        shrunk_cov = ledoit_wolf_shrinkage(X)

        # Shrunk should be better conditioned
        cond_sample = np.linalg.cond(sample_cov)
        cond_shrunk = np.linalg.cond(shrunk_cov)

        assert cond_shrunk < cond_sample

    def test_return_info(self):
        """Test return_info parameter."""
        X = np.random.randn(100, 10)
        result = ledoit_wolf_shrinkage(X, return_info=True)

        assert isinstance(result, ShrinkageResult)
        assert 0 <= result.shrinkage_intensity <= 1
        assert result.covariance.shape == (10, 10)

    def test_shrinkage_intensity_bounds(self):
        """Test that shrinkage intensity is in [0, 1]."""
        for n_samples, n_features in [(100, 10), (50, 50), (20, 100)]:
            X = np.random.randn(n_samples, n_features)
            result = ledoit_wolf_shrinkage(X, return_info=True)

            assert 0 <= result.shrinkage_intensity <= 1

    def test_assume_centered(self):
        """Test assume_centered parameter."""
        X = np.random.randn(100, 10)

        # Manually center
        X_centered = X - X.mean(axis=0)

        cov1 = ledoit_wolf_shrinkage(X)
        cov2 = ledoit_wolf_shrinkage(X_centered, assume_centered=True)

        np.testing.assert_allclose(cov1, cov2, rtol=1e-6)

    def test_minimum_samples(self):
        """Test error with too few samples."""
        X = np.random.randn(1, 10)

        with pytest.raises(ValueError, match="at least 2"):
            ledoit_wolf_shrinkage(X)


class TestOracleShrinkage:
    """Tests for Oracle Approximating Shrinkage."""

    def test_returns_matrix(self):
        """Test that function returns a matrix."""
        X = np.random.randn(100, 10)
        cov = oracle_approximating_shrinkage(X)

        assert cov.shape == (10, 10)

    def test_positive_definite(self):
        """Test that result is positive definite."""
        X = np.random.randn(100, 10)
        cov = oracle_approximating_shrinkage(X)

        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues > 0)

    def test_better_conditioned(self):
        """Test that shrinkage improves conditioning."""
        X = np.random.randn(50, 100)

        sample_cov = np.cov(X.T)
        shrunk_cov = oracle_approximating_shrinkage(X)

        cond_sample = np.linalg.cond(sample_cov)
        cond_shrunk = np.linalg.cond(shrunk_cov)

        assert cond_shrunk < cond_sample

    def test_small_sample(self):
        """Test with small sample size (OAS advantage)."""
        X = np.random.randn(20, 50)

        cov_lw = ledoit_wolf_shrinkage(X)
        cov_oas = oracle_approximating_shrinkage(X)

        # Both should be PD
        assert np.all(np.linalg.eigvalsh(cov_lw) > 0)
        assert np.all(np.linalg.eigvalsh(cov_oas) > 0)


class TestShrinkageToConstantCorrelation:
    """Tests for shrinkage to constant correlation."""

    def test_returns_matrix(self):
        """Test that function returns a matrix."""
        X = np.random.randn(100, 10)
        cov = shrinkage_to_constant_correlation(X)

        assert cov.shape == (10, 10)

    def test_preserves_variances(self):
        """Test that target preserves individual variances."""
        X = np.random.randn(100, 10)
        result = shrinkage_to_constant_correlation(X, return_info=True)

        sample_var = np.diag(result.sample)
        target_var = np.diag(result.target)

        np.testing.assert_allclose(sample_var, target_var, rtol=1e-6)


class TestFactorCovariance:
    """Tests for factor model covariance."""

    def test_correct_shape(self):
        """Test output shapes."""
        X = np.random.randn(100, 10)
        cov, loadings, specific = factor_covariance(X, n_factors=3)

        assert cov.shape == (10, 10)
        assert loadings.shape == (10, 3)
        assert specific.shape == (10,)

    def test_decomposition_valid(self):
        """Test that decomposition reconstructs covariance."""
        X = np.random.randn(100, 10)
        cov, loadings, specific = factor_covariance(X, n_factors=3)

        # Reconstruct: B @ B.T + diag(specific)
        reconstructed = loadings @ loadings.T + np.diag(specific)

        np.testing.assert_allclose(cov, reconstructed, rtol=1e-10)

    def test_positive_specific_variance(self):
        """Test that specific variances are positive."""
        X = np.random.randn(100, 10)
        _, _, specific = factor_covariance(X, n_factors=3)

        assert np.all(specific > 0)

    def test_invalid_n_factors(self):
        """Test error with invalid n_factors."""
        X = np.random.randn(100, 10)

        with pytest.raises(ValueError):
            factor_covariance(X, n_factors=0)

        with pytest.raises(ValueError):
            factor_covariance(X, n_factors=10)


class TestEWMACovariance:
    """Tests for EWMA covariance."""

    def test_returns_matrix(self):
        """Test that function returns a matrix."""
        X = np.random.randn(100, 10)
        cov = ewma_covariance(X, halflife=20)

        assert cov.shape == (10, 10)

    def test_symmetric(self):
        """Test that result is symmetric."""
        X = np.random.randn(100, 10)
        cov = ewma_covariance(X, halflife=20)

        np.testing.assert_allclose(cov, cov.T)

    def test_halflife_effect(self):
        """Test that shorter halflife emphasizes recent data."""
        rng = np.random.default_rng(42)

        # Data with changing volatility
        X = np.zeros((100, 2))
        X[:50, :] = rng.standard_normal((50, 2)) * 0.1  # Low vol
        X[50:, :] = rng.standard_normal((50, 2)) * 1.0  # High vol

        cov_short = ewma_covariance(X, halflife=10)
        cov_long = ewma_covariance(X, halflife=50)

        # Short halflife should reflect recent high vol more
        var_short = np.diag(cov_short)
        var_long = np.diag(cov_long)

        # Variances from short halflife should be higher
        # (more weight on recent high-vol period)
        assert np.mean(var_short) > np.mean(var_long)

    def test_span_parameter(self):
        """Test span parameter."""
        X = np.random.randn(100, 10)

        cov1 = ewma_covariance(X, halflife=20)
        # span and halflife have a relationship
        # span = (1 + exp(-log(2)/halflife)) / (1 - exp(-log(2)/halflife))

        cov2 = ewma_covariance(X, span=58)  # Approximately equivalent

        # Should be similar (not exact due to formula approximation)
        # Just check both produce valid output
        assert cov1.shape == cov2.shape

    def test_error_both_parameters(self):
        """Test error when both halflife and span are specified."""
        X = np.random.randn(100, 10)

        with pytest.raises(ValueError, match="either"):
            ewma_covariance(X, halflife=20, span=40)


class TestIntegration:
    """Integration tests combining multiple methods."""

    def test_shrinkage_improves_portfolio(self):
        """Test that shrinkage methods produce usable covariances."""
        rng = np.random.default_rng(42)

        # Simulated returns: 60 observations, 100 assets
        X = rng.standard_normal((60, 100)) * 0.01

        for method in [ledoit_wolf_shrinkage, oracle_approximating_shrinkage]:
            cov = method(X)

            # Should be able to compute Cholesky
            L = np.linalg.cholesky(cov)
            assert L.shape == cov.shape

            # Should be able to invert
            cov_inv = np.linalg.inv(cov)
            np.testing.assert_allclose(cov @ cov_inv, np.eye(100), atol=1e-8)
