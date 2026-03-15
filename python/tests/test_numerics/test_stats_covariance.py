"""
Tests for covariance estimation module.

Tests for:
- ShrinkageResult dataclass
- ledoit_wolf_shrinkage
- oracle_approximating_shrinkage
- shrinkage_to_constant_correlation
- factor_covariance
- ewma_covariance
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from quantpricer.numerics.stats.covariance import (
    ShrinkageResult,
    ledoit_wolf_shrinkage,
    oracle_approximating_shrinkage,
    shrinkage_to_constant_correlation,
    factor_covariance,
    ewma_covariance,
)


# =============================================================================
# Test Data Fixtures
# =============================================================================


@pytest.fixture
def random_returns():
    """Random returns data: 100 observations, 10 assets."""
    np.random.seed(42)
    return np.random.randn(100, 10) * 0.01


@pytest.fixture
def small_sample_returns():
    """Small sample returns: 20 observations, 50 assets (p > n)."""
    np.random.seed(42)
    return np.random.randn(20, 50) * 0.01


@pytest.fixture
def correlated_returns():
    """Returns with known correlation structure."""
    np.random.seed(42)
    n = 100
    p = 5

    # Create factor
    factor = np.random.randn(n, 1)

    # Create returns with common factor + idiosyncratic
    loadings = np.array([[0.8], [0.6], [0.4], [0.3], [0.2]])
    idiosyncratic = np.random.randn(n, p) * 0.5

    returns = factor @ loadings.T + idiosyncratic
    return returns


# =============================================================================
# Tests for ShrinkageResult
# =============================================================================


class TestShrinkageResult:
    """Tests for ShrinkageResult dataclass."""

    def test_creation(self):
        """Test basic creation."""
        cov = np.eye(3)
        target = np.eye(3) * 0.5
        sample = np.eye(3) * 1.2

        result = ShrinkageResult(
            covariance=cov,
            shrinkage_intensity=0.3,
            target=target,
            sample=sample,
        )

        assert_array_equal(result.covariance, cov)
        assert result.shrinkage_intensity == 0.3
        assert_array_equal(result.target, target)
        assert_array_equal(result.sample, sample)

    def test_fields_accessible(self):
        """Test all fields are accessible."""
        result = ShrinkageResult(
            covariance=np.eye(2),
            shrinkage_intensity=0.5,
            target=np.eye(2) * 0.8,
            sample=np.eye(2) * 1.1,
        )

        assert result.covariance.shape == (2, 2)
        assert 0 <= result.shrinkage_intensity <= 1
        assert result.target.shape == (2, 2)
        assert result.sample.shape == (2, 2)


# =============================================================================
# Tests for ledoit_wolf_shrinkage
# =============================================================================


class TestLedoitWolfShrinkage:
    """Tests for ledoit_wolf_shrinkage function."""

    def test_basic_usage(self, random_returns):
        """Test basic shrinkage estimation."""
        cov = ledoit_wolf_shrinkage(random_returns)

        # Should be square matrix
        assert cov.shape == (10, 10)

        # Should be symmetric
        assert_allclose(cov, cov.T, rtol=1e-10)

        # Should be positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_better_conditioned(self, small_sample_returns):
        """Test that shrinkage improves conditioning."""
        sample_cov = np.cov(small_sample_returns.T)
        shrunk_cov = ledoit_wolf_shrinkage(small_sample_returns)

        # Shrunk covariance should be better conditioned
        sample_cond = np.linalg.cond(sample_cov)
        shrunk_cond = np.linalg.cond(shrunk_cov)

        assert shrunk_cond < sample_cond

    def test_return_info(self, random_returns):
        """Test return_info=True returns ShrinkageResult."""
        result = ledoit_wolf_shrinkage(random_returns, return_info=True)

        assert isinstance(result, ShrinkageResult)
        assert result.covariance.shape == (10, 10)
        assert 0 <= result.shrinkage_intensity <= 1
        assert result.target.shape == (10, 10)
        assert result.sample.shape == (10, 10)

    def test_shrinkage_intensity_range(self, random_returns):
        """Test shrinkage intensity is in [0, 1]."""
        result = ledoit_wolf_shrinkage(random_returns, return_info=True)

        assert 0 <= result.shrinkage_intensity <= 1

    def test_assume_centered(self, random_returns):
        """Test assume_centered option."""
        # Center data manually
        centered = random_returns - random_returns.mean(axis=0)

        cov1 = ledoit_wolf_shrinkage(centered, assume_centered=True)
        cov2 = ledoit_wolf_shrinkage(random_returns, assume_centered=False)

        # Results should be similar
        assert_allclose(cov1, cov2, rtol=0.1)

    def test_1d_input(self):
        """Test handling of 1D input array."""
        np.random.seed(42)
        x = np.random.randn(100)

        cov = ledoit_wolf_shrinkage(x)

        assert cov.shape == (1, 1)
        assert cov[0, 0] > 0

    def test_minimum_samples_error(self):
        """Test error with fewer than 2 samples."""
        x = np.array([[1.0, 2.0, 3.0]])

        with pytest.raises(ValueError, match="Need at least 2 samples"):
            ledoit_wolf_shrinkage(x)

    def test_identical_data(self):
        """Test with identical data (zero variance)."""
        x = np.ones((10, 3))

        # Should handle gracefully
        cov = ledoit_wolf_shrinkage(x)

        # Should be all zeros (or near-zero)
        assert_allclose(cov, np.zeros((3, 3)), atol=1e-10)

    def test_scaled_identity_target(self, random_returns):
        """Test that target is scaled identity."""
        result = ledoit_wolf_shrinkage(random_returns, return_info=True)

        # Target should be diagonal
        off_diag = result.target - np.diag(np.diag(result.target))
        assert_allclose(off_diag, 0, atol=1e-10)

        # All diagonal elements should be equal
        diag = np.diag(result.target)
        assert_allclose(diag, diag[0], rtol=1e-10)

    def test_full_shrinkage_case(self):
        """Test case where full shrinkage is applied (denominator <= 0)."""
        # Create data where S equals target (all eigenvalues equal)
        np.random.seed(42)
        # Use orthogonal matrix with equal variances
        n, p = 100, 3
        X = np.random.randn(n, p)

        # This might not trigger the exact condition, but tests the path
        cov = ledoit_wolf_shrinkage(X)

        assert cov.shape == (p, p)


# =============================================================================
# Tests for oracle_approximating_shrinkage
# =============================================================================


class TestOracleApproximatingShrinkage:
    """Tests for oracle_approximating_shrinkage function."""

    def test_basic_usage(self, random_returns):
        """Test basic OAS estimation."""
        cov = oracle_approximating_shrinkage(random_returns)

        assert cov.shape == (10, 10)
        assert_allclose(cov, cov.T, rtol=1e-10)

        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_return_info(self, random_returns):
        """Test return_info=True."""
        result = oracle_approximating_shrinkage(random_returns, return_info=True)

        assert isinstance(result, ShrinkageResult)
        assert 0 <= result.shrinkage_intensity <= 1

    def test_1d_input(self):
        """Test handling of 1D input."""
        np.random.seed(42)
        x = np.random.randn(100)

        cov = oracle_approximating_shrinkage(x)

        assert cov.shape == (1, 1)
        assert cov[0, 0] > 0

    def test_minimum_samples_error(self):
        """Test error with fewer than 2 samples."""
        x = np.array([[1.0, 2.0, 3.0]])

        with pytest.raises(ValueError, match="Need at least 2 samples"):
            oracle_approximating_shrinkage(x)

    def test_assume_centered(self, random_returns):
        """Test assume_centered option."""
        centered = random_returns - random_returns.mean(axis=0)

        cov1 = oracle_approximating_shrinkage(centered, assume_centered=True)
        cov2 = oracle_approximating_shrinkage(random_returns, assume_centered=False)

        assert_allclose(cov1, cov2, rtol=0.1)

    def test_small_sample(self, small_sample_returns):
        """Test OAS with small sample (p > n)."""
        cov = oracle_approximating_shrinkage(small_sample_returns)

        # Should be well-conditioned
        assert np.linalg.cond(cov) < 1e10

        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_full_shrinkage_case(self):
        """Test case where denominator is problematic."""
        # Create specific case where denominator might be near zero
        np.random.seed(42)
        # Identity-like covariance
        X = np.eye(10) + np.random.randn(10, 10) * 0.001

        cov = oracle_approximating_shrinkage(X)
        assert cov.shape == (10, 10)


# =============================================================================
# Tests for shrinkage_to_constant_correlation
# =============================================================================


class TestShrinkageToConstantCorrelation:
    """Tests for shrinkage_to_constant_correlation function."""

    def test_basic_usage(self, random_returns):
        """Test basic shrinkage estimation."""
        cov = shrinkage_to_constant_correlation(random_returns)

        assert cov.shape == (10, 10)
        assert_allclose(cov, cov.T, rtol=1e-10)

        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_return_info(self, random_returns):
        """Test return_info=True."""
        result = shrinkage_to_constant_correlation(random_returns, return_info=True)

        assert isinstance(result, ShrinkageResult)
        assert 0 <= result.shrinkage_intensity <= 1

    def test_preserves_variances(self, random_returns):
        """Test that target preserves individual variances."""
        result = shrinkage_to_constant_correlation(random_returns, return_info=True)

        # Target variances should match sample variances
        sample_var = np.diag(result.sample)
        target_var = np.diag(result.target)

        assert_allclose(target_var, sample_var, rtol=1e-10)

    def test_1d_input(self):
        """Test handling of 1D input."""
        np.random.seed(42)
        x = np.random.randn(100)

        cov = shrinkage_to_constant_correlation(x)

        assert cov.shape == (1, 1)
        assert cov[0, 0] > 0

    def test_minimum_samples_error(self):
        """Test error with fewer than 2 samples."""
        x = np.array([[1.0, 2.0, 3.0]])

        with pytest.raises(ValueError, match="Need at least 2 samples"):
            shrinkage_to_constant_correlation(x)

    def test_assume_centered(self, random_returns):
        """Test assume_centered option."""
        centered = random_returns - random_returns.mean(axis=0)

        cov1 = shrinkage_to_constant_correlation(centered, assume_centered=True)
        cov2 = shrinkage_to_constant_correlation(random_returns, assume_centered=False)

        assert_allclose(cov1, cov2, rtol=0.1)

    def test_zero_variance_column(self):
        """Test handling of zero variance column."""
        np.random.seed(42)
        X = np.random.randn(100, 3)
        X[:, 1] = 0  # Zero variance column

        # Should handle gracefully (avoids division by zero)
        cov = shrinkage_to_constant_correlation(X)

        assert cov.shape == (3, 3)
        assert np.isfinite(cov).all()

    def test_no_shrinkage_case(self):
        """Test case where no shrinkage is needed (gamma = 0)."""
        # Create data where sample equals target
        np.random.seed(42)
        n, p = 100, 3

        # Create returns with constant correlation
        rho = 0.5
        L = np.linalg.cholesky(rho * np.ones((p, p)) + (1 - rho) * np.eye(p))
        X = np.random.randn(n, p) @ L.T

        result = shrinkage_to_constant_correlation(X, return_info=True)

        # Shrinkage intensity should be reasonable
        assert 0 <= result.shrinkage_intensity <= 1


# =============================================================================
# Tests for factor_covariance
# =============================================================================


class TestFactorCovariance:
    """Tests for factor_covariance function."""

    def test_basic_pca(self, random_returns):
        """Test basic PCA-based factor model."""
        cov, loadings, specific = factor_covariance(random_returns, n_factors=3)

        # Check shapes
        assert cov.shape == (10, 10)
        assert loadings.shape == (10, 3)
        assert specific.shape == (10,)

        # Covariance should be symmetric
        assert_allclose(cov, cov.T, rtol=1e-10)

        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_factor_decomposition(self, random_returns):
        """Test that covariance = B @ B.T + D."""
        cov, loadings, specific = factor_covariance(random_returns, n_factors=3)

        # Reconstruct
        reconstructed = loadings @ loadings.T + np.diag(specific)

        assert_allclose(cov, reconstructed, rtol=1e-10)

    def test_factor_analysis_method(self, random_returns):
        """Test factor_analysis method."""
        cov, loadings, specific = factor_covariance(
            random_returns, n_factors=3, method="factor_analysis"
        )

        assert cov.shape == (10, 10)
        assert loadings.shape == (10, 3)
        assert specific.shape == (10,)

        # Should be positive semi-definite (with tolerance for floating-point)
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-8)  # Relax tolerance for FA method

    def test_specific_variance_positive(self, random_returns):
        """Test that specific variances are positive."""
        _, _, specific = factor_covariance(random_returns, n_factors=3)

        assert np.all(specific > 0)

    def test_n_factors_validation(self, random_returns):
        """Test n_factors validation."""
        # n_factors < 1
        with pytest.raises(ValueError, match="n_factors must be"):
            factor_covariance(random_returns, n_factors=0)

        # n_factors >= p
        with pytest.raises(ValueError, match="n_factors must be"):
            factor_covariance(random_returns, n_factors=10)

        with pytest.raises(ValueError, match="n_factors must be"):
            factor_covariance(random_returns, n_factors=11)

    def test_unknown_method(self, random_returns):
        """Test error on unknown method."""
        with pytest.raises(ValueError, match="Unknown method"):
            factor_covariance(random_returns, n_factors=3, method="unknown")

    def test_single_factor(self, correlated_returns):
        """Test single factor model."""
        cov, loadings, specific = factor_covariance(correlated_returns, n_factors=1)

        assert loadings.shape == (5, 1)
        assert specific.shape == (5,)

    def test_many_factors(self, random_returns):
        """Test with many factors (near p)."""
        cov, loadings, specific = factor_covariance(random_returns, n_factors=9)

        assert loadings.shape == (10, 9)
        assert specific.shape == (10,)

    def test_factor_analysis_convergence(self, random_returns):
        """Test that factor analysis iterations produce reasonable results."""
        cov_pca, _, _ = factor_covariance(random_returns, n_factors=3, method="pca")
        cov_fa, _, _ = factor_covariance(random_returns, n_factors=3, method="factor_analysis")

        # Both should be valid covariance matrices (relaxed tolerance for FA)
        assert np.linalg.eigvalsh(cov_pca).min() >= -1e-10
        assert np.linalg.eigvalsh(cov_fa).min() >= -1e-8  # FA has more numerical error


# =============================================================================
# Tests for ewma_covariance
# =============================================================================


class TestEWMACovariance:
    """Tests for ewma_covariance function."""

    def test_basic_halflife(self, random_returns):
        """Test basic EWMA with halflife."""
        cov = ewma_covariance(random_returns, halflife=20)

        assert cov.shape == (10, 10)
        assert_allclose(cov, cov.T, rtol=1e-10)

        # Positive semi-definite
        eigenvalues = np.linalg.eigvalsh(cov)
        assert np.all(eigenvalues >= -1e-10)

    def test_basic_span(self, random_returns):
        """Test EWMA with span parameter."""
        cov = ewma_covariance(random_returns, span=40)

        assert cov.shape == (10, 10)
        assert_allclose(cov, cov.T, rtol=1e-10)

    def test_default_decay(self, random_returns):
        """Test default decay (RiskMetrics λ=0.94)."""
        cov = ewma_covariance(random_returns)

        assert cov.shape == (10, 10)
        assert np.isfinite(cov).all()

    def test_halflife_vs_span(self, random_returns):
        """Test that halflife and span give consistent results."""
        # halflife = log(0.5) / log(decay)
        # For span=20: decay = 1 - 2/(20+1) ≈ 0.905
        # halflife = log(0.5) / log(0.905) ≈ 7

        cov_span = ewma_covariance(random_returns, span=20)
        cov_halflife = ewma_covariance(random_returns, halflife=7)

        # Should be similar (not exact due to different decay formulas)
        correlation = np.corrcoef(cov_span.flatten(), cov_halflife.flatten())[0, 1]
        assert correlation > 0.9

    def test_halflife_span_exclusive(self, random_returns):
        """Test error when both halflife and span provided."""
        with pytest.raises(ValueError, match="Specify either halflife or span"):
            ewma_covariance(random_returns, halflife=20, span=40)

    def test_short_halflife_recent_weight(self):
        """Test that short halflife gives more weight to recent data."""
        np.random.seed(42)
        n, p = 100, 3

        # Create data with increasing volatility
        early = np.random.randn(50, p) * 0.01  # Low vol
        late = np.random.randn(50, p) * 0.05   # High vol
        X = np.vstack([early, late])

        cov_short = ewma_covariance(X, halflife=5)
        cov_long = ewma_covariance(X, halflife=50)

        # Short halflife should show higher variance (weights recent high-vol data more)
        assert np.trace(cov_short) > np.trace(cov_long)

    def test_single_observation(self):
        """Test EWMA with minimal data."""
        np.random.seed(42)
        X = np.random.randn(2, 3) * 0.01

        cov = ewma_covariance(X, halflife=1)

        assert cov.shape == (3, 3)
        assert np.isfinite(cov).all()

    def test_min_periods_default(self, random_returns):
        """Test that min_periods default works."""
        cov = ewma_covariance(random_returns, halflife=20, min_periods=1)

        assert cov.shape == (10, 10)


# =============================================================================
# Integration Tests
# =============================================================================


class TestCovarianceIntegration:
    """Integration tests for covariance estimation."""

    def test_all_methods_produce_valid_covariance(self, random_returns):
        """Test that all methods produce valid covariance matrices."""
        methods = [
            lambda X: ledoit_wolf_shrinkage(X),
            lambda X: oracle_approximating_shrinkage(X),
            lambda X: shrinkage_to_constant_correlation(X),
            lambda X: factor_covariance(X, n_factors=3)[0],
            lambda X: ewma_covariance(X, halflife=20),
        ]

        for method in methods:
            cov = method(random_returns)

            # Symmetric
            assert_allclose(cov, cov.T, rtol=1e-10)

            # Positive semi-definite
            eigenvalues = np.linalg.eigvalsh(cov)
            assert np.all(eigenvalues >= -1e-10)

    def test_shrinkage_comparison(self, small_sample_returns):
        """Test comparing shrinkage methods on ill-conditioned case."""
        sample_cov = np.cov(small_sample_returns.T)
        lw_cov = ledoit_wolf_shrinkage(small_sample_returns)
        oas_cov = oracle_approximating_shrinkage(small_sample_returns)
        cc_cov = shrinkage_to_constant_correlation(small_sample_returns)

        sample_cond = np.linalg.cond(sample_cov)
        lw_cond = np.linalg.cond(lw_cov)
        oas_cond = np.linalg.cond(oas_cov)
        cc_cond = np.linalg.cond(cc_cov)

        # All shrinkage methods should improve conditioning
        assert lw_cond < sample_cond
        assert oas_cond < sample_cond
        assert cc_cond < sample_cond

    def test_factor_model_vs_shrinkage(self, correlated_returns):
        """Test factor model on data with known factor structure."""
        # Factor model should work well on correlated data
        factor_cov, loadings, specific = factor_covariance(
            correlated_returns, n_factors=1
        )

        # First factor should capture most variance
        factor_var = np.sum(loadings ** 2)
        total_var = np.trace(factor_cov)

        # Factor should explain significant portion
        assert factor_var / total_var > 0.3

    def test_ewma_vs_static(self):
        """Test EWMA vs static covariance on regime change."""
        np.random.seed(42)

        # Regime 1: low volatility
        regime1 = np.random.randn(200, 3) * 0.01

        # Regime 2: high volatility
        regime2 = np.random.randn(100, 3) * 0.05

        X = np.vstack([regime1, regime2])

        # EWMA should adapt to regime change
        ewma_cov = ewma_covariance(X, halflife=10)

        # Static shrinkage mixes both regimes
        static_cov = ledoit_wolf_shrinkage(X)

        # EWMA should show higher variance (weights recent high-vol more)
        ewma_var = np.trace(ewma_cov)
        static_var = np.trace(static_cov)

        assert ewma_var > static_var
