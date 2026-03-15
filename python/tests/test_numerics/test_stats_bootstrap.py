"""
Tests for statistics bootstrap module.

Tests all bootstrap methods:
- Percentile bootstrap
- BCa (Bias-corrected and accelerated)
- Basic bootstrap
- Block bootstrap
- Stationary bootstrap
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.bootstrap import (
    PercentileBootstrap,
    BCABootstrap,
    BasicBootstrap,
    BlockBootstrap,
    StationaryBootstrap,
    bootstrap,
)
from quantpricer.numerics.stats.types import BootstrapResult
from quantpricer.numerics.stats.factory import get_bootstrap


# =============================================================================
# Percentile Bootstrap Tests
# =============================================================================


class TestPercentileBootstrap:
    """Tests for Percentile bootstrap."""

    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5.0, 2.0, 100)

    def test_name(self):
        boot = PercentileBootstrap()
        assert boot.name == "percentile"

    def test_returns_bootstrap_result(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_estimate_near_true_mean(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=1000)
        assert_allclose(result.estimate, 5.0, rtol=0.2)

    def test_ci_contains_true_value(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=1000)
        # True mean should be in CI most of the time
        assert result.ci_lower < 5.0 < result.ci_upper

    def test_ci_bounds_ordered(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_lower < result.ci_upper

    def test_std_error_positive(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.std_error > 0

    def test_bias_computed(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.bias is not None

    def test_bootstrap_distribution_stored(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.bootstrap_distribution is not None
        assert len(result.bootstrap_distribution) == 100

    def test_custom_confidence_level(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(
            sample_data, np.mean, n_bootstrap=100, confidence_level=0.90
        )
        assert result.confidence_level == 0.90

    def test_reproducible_with_rng(self, sample_data):
        boot = PercentileBootstrap()
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        result1 = boot.estimate(sample_data, np.mean, n_bootstrap=100, rng=rng1)
        result2 = boot.estimate(sample_data, np.mean, n_bootstrap=100, rng=rng2)
        assert result1.estimate == result2.estimate
        assert result1.ci_lower == result2.ci_lower

    def test_works_with_median(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.median, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_ci_method_in_result(self, sample_data):
        boot = PercentileBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_method == "percentile"


class TestBCABootstrap:
    """Tests for BCa bootstrap."""

    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5.0, 2.0, 50)

    def test_name(self):
        boot = BCABootstrap()
        assert boot.name == "bca"

    def test_returns_bootstrap_result(self, sample_data):
        boot = BCABootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_ci_method(self, sample_data):
        boot = BCABootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_method == "bca"

    def test_ci_contains_true_value(self, sample_data):
        boot = BCABootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=1000)
        assert result.ci_lower < 5.0 < result.ci_upper

    def test_bias_computed(self, sample_data):
        boot = BCABootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.bias is not None

    def test_works_with_ratio_statistic(self, sample_data):
        """BCa should handle skewed statistics like ratios."""
        boot = BCABootstrap()

        def sharpe_like(x):
            return np.mean(x) / np.std(x)

        result = boot.estimate(sample_data, sharpe_like, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)


class TestBasicBootstrap:
    """Tests for Basic (reverse percentile) bootstrap."""

    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5.0, 2.0, 100)

    def test_name(self):
        boot = BasicBootstrap()
        assert boot.name == "basic"

    def test_returns_bootstrap_result(self, sample_data):
        boot = BasicBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_ci_method(self, sample_data):
        boot = BasicBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_method == "basic"

    def test_ci_contains_true_value(self, sample_data):
        boot = BasicBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=1000)
        assert result.ci_lower < 5.0 < result.ci_upper

    def test_ci_bounds_ordered(self, sample_data):
        boot = BasicBootstrap()
        result = boot.estimate(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_lower < result.ci_upper


class TestBlockBootstrap:
    """Tests for Block bootstrap (time series)."""

    @pytest.fixture
    def time_series(self):
        """Autocorrelated time series."""
        rng = np.random.default_rng(42)
        n = 200
        data = np.zeros(n)
        data[0] = rng.normal()
        for i in range(1, n):
            data[i] = 0.8 * data[i - 1] + rng.normal() * 0.6
        return data

    def test_name(self):
        boot = BlockBootstrap()
        assert boot.name == "block"

    def test_default_block_size(self):
        boot = BlockBootstrap()
        assert boot.block_size == 10

    def test_custom_block_size(self):
        boot = BlockBootstrap(block_size=20)
        assert boot.block_size == 20

    def test_returns_bootstrap_result(self, time_series):
        boot = BlockBootstrap(block_size=10)
        result = boot.estimate(time_series, np.mean, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_ci_method_includes_block_size(self, time_series):
        boot = BlockBootstrap(block_size=10)
        result = boot.estimate(time_series, np.mean, n_bootstrap=100)
        assert "block" in result.ci_method
        assert "10" in result.ci_method

    def test_override_block_size(self, time_series):
        boot = BlockBootstrap(block_size=10)
        result = boot.estimate(time_series, np.mean, n_bootstrap=100, block_size=15)
        assert "15" in result.ci_method

    def test_block_size_too_large_raises(self, time_series):
        boot = BlockBootstrap(block_size=10)
        with pytest.raises(ValueError, match="cannot exceed"):
            boot.estimate(time_series, np.mean, n_bootstrap=100, block_size=300)

    def test_works_with_sharpe_ratio(self, time_series):
        boot = BlockBootstrap(block_size=10)

        def sharpe(x):
            return np.mean(x) / np.std(x) if np.std(x) > 0 else 0

        result = boot.estimate(time_series, sharpe, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)


class TestStationaryBootstrap:
    """Tests for Stationary bootstrap."""

    @pytest.fixture
    def time_series(self):
        rng = np.random.default_rng(42)
        n = 200
        data = np.zeros(n)
        data[0] = rng.normal()
        for i in range(1, n):
            data[i] = 0.7 * data[i - 1] + rng.normal() * 0.7
        return data

    def test_name(self):
        boot = StationaryBootstrap()
        assert boot.name == "stationary"

    def test_default_expected_block_length(self):
        boot = StationaryBootstrap()
        assert boot.expected_block_length == 10.0

    def test_custom_expected_block_length(self):
        boot = StationaryBootstrap(expected_block_length=20.0)
        assert boot.expected_block_length == 20.0

    def test_returns_bootstrap_result(self, time_series):
        boot = StationaryBootstrap(expected_block_length=10.0)
        result = boot.estimate(time_series, np.mean, n_bootstrap=100)
        assert isinstance(result, BootstrapResult)

    def test_ci_method_includes_expected_length(self, time_series):
        boot = StationaryBootstrap(expected_block_length=15.0)
        result = boot.estimate(time_series, np.mean, n_bootstrap=100)
        assert "stationary" in result.ci_method
        assert "15" in result.ci_method


# =============================================================================
# Convenience Function Tests
# =============================================================================


class TestBootstrapFunction:
    """Tests for bootstrap convenience function."""

    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5.0, 2.0, 100)

    def test_default_method(self, sample_data):
        result = bootstrap(sample_data, np.mean, n_bootstrap=100)
        assert result.ci_method == "percentile"

    def test_bca_method(self, sample_data):
        result = bootstrap(sample_data, np.mean, method="bca", n_bootstrap=100)
        assert result.ci_method == "bca"

    def test_basic_method(self, sample_data):
        result = bootstrap(sample_data, np.mean, method="basic", n_bootstrap=100)
        assert result.ci_method == "basic"

    def test_block_method(self, sample_data):
        result = bootstrap(
            sample_data, np.mean, method="block", n_bootstrap=100, block_size=10
        )
        assert "block" in result.ci_method

    def test_custom_confidence_level(self, sample_data):
        result = bootstrap(
            sample_data, np.mean, n_bootstrap=100, confidence_level=0.99
        )
        assert result.confidence_level == 0.99

    def test_with_rng(self, sample_data):
        rng = np.random.default_rng(123)
        result = bootstrap(sample_data, np.mean, n_bootstrap=100, rng=rng)
        assert isinstance(result, BootstrapResult)


# =============================================================================
# Factory Tests
# =============================================================================


class TestBootstrapFactory:
    """Tests for bootstrap factory functions."""

    def test_get_percentile(self):
        boot = get_bootstrap("percentile")
        assert isinstance(boot, PercentileBootstrap)

    def test_get_bca(self):
        boot = get_bootstrap("bca")
        assert isinstance(boot, BCABootstrap)

    def test_get_basic(self):
        boot = get_bootstrap("basic")
        assert isinstance(boot, BasicBootstrap)

    def test_get_block(self):
        boot = get_bootstrap("block")
        assert isinstance(boot, BlockBootstrap)

    def test_get_stationary(self):
        boot = get_bootstrap("stationary")
        assert isinstance(boot, StationaryBootstrap)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown bootstrap"):
            get_bootstrap("nonexistent")

    def test_case_insensitive(self):
        boot1 = get_bootstrap("percentile")
        boot2 = get_bootstrap("PERCENTILE")
        assert type(boot1) == type(boot2)


# =============================================================================
# BootstrapResult Tests
# =============================================================================


class TestBootstrapResultClass:
    """Tests for BootstrapResult dataclass."""

    def test_ci_width_property(self):
        result = BootstrapResult(
            estimate=5.0,
            std_error=0.5,
            ci_lower=4.0,
            ci_upper=6.0,
            ci_method="percentile",
            confidence_level=0.95,
            n_bootstrap=1000,
        )
        assert result.ci_width == 2.0

    def test_repr(self):
        result = BootstrapResult(
            estimate=5.0,
            std_error=0.5,
            ci_lower=4.0,
            ci_upper=6.0,
            ci_method="percentile",
            confidence_level=0.95,
            n_bootstrap=1000,
        )
        repr_str = repr(result)
        assert "5.0" in repr_str
        assert "95%" in repr_str
        assert "percentile" in repr_str
