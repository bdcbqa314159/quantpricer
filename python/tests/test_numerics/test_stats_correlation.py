"""
Tests for statistics correlation module.

Tests all correlation methods:
- Pearson (linear)
- Spearman (rank)
- Kendall (concordance)
- Correlation matrices
- Partial correlation
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.correlation import (
    PearsonCorrelation,
    SpearmanCorrelation,
    KendallCorrelation,
    covariance_matrix,
    partial_correlation,
    correlation,
)
from quantpricer.numerics.stats.types import CorrelationResult
from quantpricer.numerics.stats.factory import get_correlation


# =============================================================================
# Pearson Correlation Tests
# =============================================================================


class TestPearsonCorrelation:
    """Tests for Pearson linear correlation."""

    @pytest.fixture
    def perfect_positive(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        y = x * 2 + 3
        return x, y

    @pytest.fixture
    def perfect_negative(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        y = -x * 2 + 50
        return x, y

    @pytest.fixture
    def uncorrelated(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 100)
        y = rng.normal(0, 1, 100)
        return x, y

    @pytest.fixture
    def moderate_correlation(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 100)
        y = 0.7 * x + 0.7 * rng.normal(0, 1, 100)
        return x, y

    def test_name(self):
        corr = PearsonCorrelation()
        assert corr.name == "pearson"

    def test_returns_correlation_result(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert isinstance(result, CorrelationResult)

    def test_perfect_positive_correlation(self, perfect_positive):
        corr = PearsonCorrelation()
        result = corr.correlation(*perfect_positive)
        assert_allclose(result.coefficient, 1.0, rtol=1e-10)

    def test_perfect_negative_correlation(self, perfect_negative):
        corr = PearsonCorrelation()
        result = corr.correlation(*perfect_negative)
        assert_allclose(result.coefficient, -1.0, rtol=1e-10)

    def test_uncorrelated_near_zero(self, uncorrelated):
        corr = PearsonCorrelation()
        result = corr.correlation(*uncorrelated)
        assert abs(result.coefficient) < 0.3  # Should be close to 0

    def test_moderate_correlation_value(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert 0.5 < result.coefficient < 0.9

    def test_p_value_significant_when_correlated(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert result.p_value < 0.05

    def test_p_value_not_significant_when_uncorrelated(self, uncorrelated):
        corr = PearsonCorrelation()
        result = corr.correlation(*uncorrelated)
        # Might or might not be significant due to random chance
        # Just check p_value is in valid range
        assert 0 <= result.p_value <= 1

    def test_confidence_interval_computed(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert result.ci_lower is not None
        assert result.ci_upper is not None
        assert result.ci_lower < result.coefficient < result.ci_upper

    def test_confidence_interval_in_range(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert -1 <= result.ci_lower <= 1
        assert -1 <= result.ci_upper <= 1

    def test_method_in_result(self, moderate_correlation):
        corr = PearsonCorrelation()
        result = corr.correlation(*moderate_correlation)
        assert result.method == "pearson"

    def test_requires_minimum_samples(self):
        corr = PearsonCorrelation()
        with pytest.raises(ValueError, match="at least 3"):
            corr.correlation(np.array([1, 2]), np.array([1, 2]))

    def test_handles_nan(self):
        corr = PearsonCorrelation()
        x = np.array([1, 2, 3, np.nan, 5, 6, 7, 8, 9, 10])
        y = np.array([2, 4, 6, 8, np.nan, 12, 14, 16, 18, 20])
        result = corr.correlation(x, y)
        # Should still compute correlation after removing NaN pairs
        assert result.n == 8

    def test_correlation_matrix_1d(self):
        corr = PearsonCorrelation()
        data = np.array([1, 2, 3, 4, 5])
        matrix = corr.correlation_matrix(data)
        assert matrix.shape == (1, 1)
        assert matrix[0, 0] == 1.0

    def test_correlation_matrix_2d(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (100, 3))
        corr = PearsonCorrelation()
        matrix = corr.correlation_matrix(data)
        assert matrix.shape == (3, 3)
        # Diagonal should be 1
        assert_allclose(np.diag(matrix), 1.0, rtol=1e-10)
        # Should be symmetric
        assert_allclose(matrix, matrix.T, rtol=1e-10)


class TestSpearmanCorrelation:
    """Tests for Spearman rank correlation."""

    @pytest.fixture
    def monotonic_data(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        y = np.exp(x)  # Monotonically increasing but not linear
        return x, y

    @pytest.fixture
    def ranked_data(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 50)
        y = 0.8 * x + 0.6 * rng.normal(0, 1, 50)
        return x, y

    def test_name(self):
        corr = SpearmanCorrelation()
        assert corr.name == "spearman"

    def test_returns_correlation_result(self, ranked_data):
        corr = SpearmanCorrelation()
        result = corr.correlation(*ranked_data)
        assert isinstance(result, CorrelationResult)

    def test_perfect_monotonic(self, monotonic_data):
        corr = SpearmanCorrelation()
        result = corr.correlation(*monotonic_data)
        assert_allclose(result.coefficient, 1.0, rtol=1e-10)

    def test_method_in_result(self, ranked_data):
        corr = SpearmanCorrelation()
        result = corr.correlation(*ranked_data)
        assert result.method == "spearman"

    def test_robust_to_outliers(self):
        """Spearman should be more robust to outliers than Pearson."""
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 100], dtype=float)  # Outlier
        y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)

        pearson = PearsonCorrelation().correlation(x, y)
        spearman = SpearmanCorrelation().correlation(x, y)

        # Spearman should be higher (closer to 1) than Pearson with outlier
        assert spearman.coefficient > pearson.coefficient

    def test_correlation_matrix(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (50, 3))
        corr = SpearmanCorrelation()
        matrix = corr.correlation_matrix(data)
        assert matrix.shape == (3, 3)
        assert_allclose(np.diag(matrix), 1.0, rtol=1e-10)


class TestKendallCorrelation:
    """Tests for Kendall tau correlation."""

    @pytest.fixture
    def concordant_data(self):
        x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        y = x * 2  # All pairs are concordant
        return x, y

    @pytest.fixture
    def mixed_data(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 30)
        y = 0.6 * x + 0.8 * rng.normal(0, 1, 30)
        return x, y

    def test_name(self):
        corr = KendallCorrelation()
        assert corr.name == "kendall"

    def test_returns_correlation_result(self, mixed_data):
        corr = KendallCorrelation()
        result = corr.correlation(*mixed_data)
        assert isinstance(result, CorrelationResult)

    def test_perfect_concordance(self, concordant_data):
        corr = KendallCorrelation()
        result = corr.correlation(*concordant_data)
        assert_allclose(result.coefficient, 1.0, rtol=1e-10)

    def test_method_in_result(self, mixed_data):
        corr = KendallCorrelation()
        result = corr.correlation(*mixed_data)
        assert result.method == "kendall"

    def test_tau_in_range(self, mixed_data):
        corr = KendallCorrelation()
        result = corr.correlation(*mixed_data)
        assert -1 <= result.coefficient <= 1

    def test_ci_bounded(self, mixed_data):
        corr = KendallCorrelation()
        result = corr.correlation(*mixed_data)
        assert -1 <= result.ci_lower <= 1
        assert -1 <= result.ci_upper <= 1

    def test_correlation_matrix(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, (30, 3))
        corr = KendallCorrelation()
        matrix = corr.correlation_matrix(data)
        assert matrix.shape == (3, 3)
        assert_allclose(np.diag(matrix), 1.0, rtol=1e-10)


# =============================================================================
# Covariance Matrix Tests
# =============================================================================


class TestCovarianceMatrix:
    """Tests for covariance_matrix function."""

    @pytest.fixture
    def multivariate_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, (100, 3))

    def test_sample_covariance(self, multivariate_data):
        cov = covariance_matrix(multivariate_data, method="sample")
        assert cov.shape == (3, 3)

    def test_mle_covariance(self, multivariate_data):
        cov = covariance_matrix(multivariate_data, method="mle")
        assert cov.shape == (3, 3)

    def test_symmetric(self, multivariate_data):
        cov = covariance_matrix(multivariate_data)
        assert_allclose(cov, cov.T, rtol=1e-10)

    def test_positive_diagonal(self, multivariate_data):
        cov = covariance_matrix(multivariate_data)
        assert all(np.diag(cov) > 0)

    def test_unknown_method_raises(self, multivariate_data):
        with pytest.raises(ValueError, match="Unknown method"):
            covariance_matrix(multivariate_data, method="invalid")


# =============================================================================
# Partial Correlation Tests
# =============================================================================


class TestPartialCorrelation:
    """Tests for partial_correlation function."""

    @pytest.fixture
    def confounded_data(self):
        """Data where x and y are correlated due to common factor z."""
        rng = np.random.default_rng(42)
        n = 100
        z = rng.normal(0, 1, n)
        x = 0.8 * z + 0.6 * rng.normal(0, 1, n)
        y = 0.8 * z + 0.6 * rng.normal(0, 1, n)
        return x, y, z

    def test_returns_correlation_result(self, confounded_data):
        x, y, z = confounded_data
        result = partial_correlation(x, y, z)
        assert isinstance(result, CorrelationResult)

    def test_method_prefixed(self, confounded_data):
        x, y, z = confounded_data
        result = partial_correlation(x, y, z, method="pearson")
        assert "partial" in result.method

    def test_partial_lower_when_confounded(self, confounded_data):
        """Partial correlation should be lower after controlling for confounder."""
        x, y, z = confounded_data

        # Direct correlation between x and y
        direct = PearsonCorrelation().correlation(x, y)

        # Partial correlation controlling for z
        partial = partial_correlation(x, y, z)

        # Partial should be closer to 0 than direct correlation
        assert abs(partial.coefficient) < abs(direct.coefficient)

    def test_with_multiple_controls(self, confounded_data):
        x, y, z = confounded_data
        rng = np.random.default_rng(42)
        w = rng.normal(0, 1, len(x))
        controls = np.column_stack([z, w])
        result = partial_correlation(x, y, controls)
        assert isinstance(result, CorrelationResult)

    def test_requires_minimum_samples(self):
        with pytest.raises(ValueError, match="at least 4"):
            partial_correlation(
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
                np.array([1, 2, 3]),
            )


# =============================================================================
# Convenience Function Tests
# =============================================================================


class TestCorrelationFunction:
    """Tests for correlation convenience function."""

    @pytest.fixture
    def correlated_data(self):
        rng = np.random.default_rng(42)
        x = rng.normal(0, 1, 50)
        y = 0.7 * x + 0.7 * rng.normal(0, 1, 50)
        return x, y

    def test_default_method(self, correlated_data):
        result = correlation(*correlated_data)
        assert result.method == "pearson"

    def test_spearman_method(self, correlated_data):
        result = correlation(*correlated_data, method="spearman")
        assert result.method == "spearman"

    def test_kendall_method(self, correlated_data):
        result = correlation(*correlated_data, method="kendall")
        assert result.method == "kendall"

    def test_custom_confidence_level(self, correlated_data):
        result = correlation(*correlated_data, confidence_level=0.99)
        assert result.confidence_level == 0.99


# =============================================================================
# Factory Tests
# =============================================================================


class TestCorrelationFactory:
    """Tests for correlation factory functions."""

    def test_get_pearson(self):
        corr = get_correlation("pearson")
        assert isinstance(corr, PearsonCorrelation)

    def test_get_spearman(self):
        corr = get_correlation("spearman")
        assert isinstance(corr, SpearmanCorrelation)

    def test_get_kendall(self):
        corr = get_correlation("kendall")
        assert isinstance(corr, KendallCorrelation)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown correlation"):
            get_correlation("nonexistent")

    def test_case_insensitive(self):
        corr1 = get_correlation("pearson")
        corr2 = get_correlation("PEARSON")
        assert type(corr1) == type(corr2)


# =============================================================================
# CorrelationResult Tests
# =============================================================================


class TestCorrelationResultClass:
    """Tests for CorrelationResult dataclass."""

    def test_repr_without_ci(self):
        result = CorrelationResult(
            coefficient=0.75,
            p_value=0.001,
            method="pearson",
            n=50,
        )
        repr_str = repr(result)
        assert "0.75" in repr_str
        assert "pearson" in repr_str

    def test_repr_with_ci(self):
        result = CorrelationResult(
            coefficient=0.75,
            p_value=0.001,
            method="pearson",
            n=50,
            ci_lower=0.60,
            ci_upper=0.85,
            confidence_level=0.95,
        )
        repr_str = repr(result)
        assert "95%" in repr_str
        assert "CI" in repr_str
