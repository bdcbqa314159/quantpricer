"""
Tests for statistics descriptive module.

Tests DescriptiveStatsCalculator and related functions.
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.descriptive import (
    DescriptiveStatsCalculator,
    describe,
)
from quantpricer.numerics.stats.types import DescriptiveStats


# =============================================================================
# DescriptiveStatsCalculator Tests
# =============================================================================


class TestDescriptiveStatsCalculator:
    """Tests for DescriptiveStatsCalculator class."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(100, 15, 1000)

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    def test_compute_returns_descriptive_stats(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert isinstance(result, DescriptiveStats)

    def test_n_correct(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert result.n == 1000

    def test_mean_close_to_true(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert_allclose(result.mean, 100, rtol=0.05)

    def test_std_close_to_true(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert_allclose(result.std, 15, rtol=0.1)

    def test_variance_is_std_squared(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert_allclose(result.variance, result.std**2, rtol=1e-10)

    def test_skewness_near_zero_for_normal(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert abs(result.skewness) < 0.3  # Normal has skew ≈ 0

    def test_kurtosis_near_zero_for_normal(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert abs(result.kurtosis) < 0.5  # Normal has excess kurtosis ≈ 0

    def test_min_max_correct(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert result.min == np.min(normal_data)
        assert result.max == np.max(normal_data)

    def test_median_correct(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert result.median == np.median(normal_data)

    def test_quartiles_correct(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        q1, q3 = np.percentile(normal_data, [25, 75])
        assert_allclose(result.q1, q1, rtol=1e-10)
        assert_allclose(result.q3, q3, rtol=1e-10)

    def test_iqr_is_q3_minus_q1(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert_allclose(result.iqr, result.q3 - result.q1, rtol=1e-10)

    def test_mad_computed(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        expected_mad = np.median(np.abs(normal_data - np.median(normal_data)))
        assert_allclose(result.mad, expected_mad, rtol=1e-10)

    def test_sem_computed(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        expected_sem = result.std / np.sqrt(result.n)
        assert_allclose(result.sem, expected_sem, rtol=1e-10)

    def test_range_property(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        assert result.range == result.max - result.min

    def test_cv_property(self, calculator, normal_data):
        result = calculator.compute(normal_data)
        expected_cv = result.std / abs(result.mean)
        assert_allclose(result.cv, expected_cv, rtol=1e-10)

    def test_cv_zero_mean(self):
        calc = DescriptiveStatsCalculator()
        data = np.array([-2, -1, 1, 2])
        result = calc.compute(data)
        # Mean is 0, CV should be inf
        assert result.cv == float("inf")

    # NaN handling tests
    def test_nan_policy_omit(self, normal_data):
        calc = DescriptiveStatsCalculator(nan_policy="omit")
        data_with_nan = normal_data.copy()
        data_with_nan[:10] = np.nan
        result = calc.compute(data_with_nan)
        assert result.n == 990

    def test_nan_policy_raise(self, normal_data):
        calc = DescriptiveStatsCalculator(nan_policy="raise")
        data_with_nan = normal_data.copy()
        data_with_nan[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            calc.compute(data_with_nan)

    # Empty data tests
    def test_empty_data(self, calculator):
        result = calculator.compute(np.array([]))
        assert result.n == 0
        assert np.isnan(result.mean)
        assert np.isnan(result.std)

    def test_single_element(self, calculator):
        result = calculator.compute(np.array([5.0]))
        assert result.n == 1
        assert result.mean == 5.0
        assert np.isnan(result.std)  # Need ddof=1


class TestPercentiles:
    """Tests for percentile computation."""

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    @pytest.fixture
    def uniform_data(self):
        return np.arange(1, 101, dtype=float)  # 1 to 100

    def test_percentiles_returns_dict(self, calculator, uniform_data):
        result = calculator.percentiles(uniform_data, [25, 50, 75])
        assert isinstance(result, dict)

    def test_percentiles_values(self, calculator, uniform_data):
        result = calculator.percentiles(uniform_data, [50])
        assert_allclose(result[50.0], 50.5, rtol=0.01)

    def test_multiple_percentiles(self, calculator, uniform_data):
        result = calculator.percentiles(uniform_data, [10, 25, 50, 75, 90])
        assert len(result) == 5
        # Values should be increasing
        values = list(result.values())
        assert values == sorted(values)


class TestQuantiles:
    """Tests for quantile computation."""

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    @pytest.fixture
    def uniform_data(self):
        return np.arange(1, 101, dtype=float)

    def test_quantiles_returns_dict(self, calculator, uniform_data):
        result = calculator.quantiles(uniform_data, [0.25, 0.50, 0.75])
        assert isinstance(result, dict)

    def test_quantiles_values(self, calculator, uniform_data):
        result = calculator.quantiles(uniform_data, [0.5])
        assert_allclose(result[0.5], 50.5, rtol=0.01)


class TestMoments:
    """Tests for moment computation."""

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 1000)

    def test_moments_returns_dict(self, calculator, normal_data):
        result = calculator.moments(normal_data, order=4)
        assert isinstance(result, dict)

    def test_moments_order(self, calculator, normal_data):
        result = calculator.moments(normal_data, order=4)
        assert set(result.keys()) == {1, 2, 3, 4}

    def test_central_moment_1_is_zero(self, calculator, normal_data):
        result = calculator.moments(normal_data, order=4, central=True)
        assert_allclose(result[1], 0.0, atol=1e-10)

    def test_standardized_moments(self, calculator, normal_data):
        result = calculator.moments(
            normal_data, order=4, central=True, standardized=True
        )
        # Standardized 3rd moment ≈ skewness
        # Standardized 4th moment ≈ kurtosis + 3
        assert abs(result[3]) < 0.3  # Near 0 for normal
        assert_allclose(result[4], 3.0, rtol=0.3)  # Near 3 for normal


class TestWeightedStats:
    """Tests for weighted statistics."""

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    def test_uniform_weights_equal_unweighted(self, calculator):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)
        weights = np.ones(100)

        weighted = calculator.weighted_stats(data, weights)
        unweighted = calculator.compute(data)

        assert_allclose(weighted.mean, unweighted.mean, rtol=1e-10)

    def test_weighted_mean_shifts(self, calculator):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        uniform_weights = np.ones(5)
        high_weight_on_high = np.array([1, 1, 1, 1, 10])

        uniform_result = calculator.weighted_stats(data, uniform_weights)
        weighted_result = calculator.weighted_stats(data, high_weight_on_high)

        # Weighted mean should be higher when we weight high values more
        assert weighted_result.mean > uniform_result.mean

    def test_requires_equal_length(self, calculator):
        data = np.array([1, 2, 3, 4, 5])
        weights = np.array([1, 1, 1])
        with pytest.raises(ValueError, match="same length"):
            calculator.weighted_stats(data, weights)

    def test_ignores_nonpositive_weights(self, calculator):
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = np.array([1, 1, 0, -1, 1])  # 0 and -1 should be ignored
        result = calculator.weighted_stats(data, weights)
        # Only data[0], data[1], data[4] should be used
        assert result.n == 3


class TestRollingStats:
    """Tests for rolling statistics."""

    @pytest.fixture
    def calculator(self):
        return DescriptiveStatsCalculator()

    @pytest.fixture
    def time_series(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 100)

    def test_rolling_returns_dict(self, calculator, time_series):
        result = calculator.rolling_stats(time_series, window=20)
        assert isinstance(result, dict)

    def test_rolling_keys(self, calculator, time_series):
        result = calculator.rolling_stats(time_series, window=20)
        assert "mean" in result
        assert "std" in result
        assert "min" in result
        assert "max" in result
        assert "median" in result

    def test_rolling_shapes(self, calculator, time_series):
        result = calculator.rolling_stats(time_series, window=20)
        for key in result:
            assert len(result[key]) == len(time_series)

    def test_rolling_nan_at_start(self, calculator, time_series):
        result = calculator.rolling_stats(time_series, window=20)
        # First window-1 values should be NaN
        assert all(np.isnan(result["mean"][:19]))
        assert not np.isnan(result["mean"][19])

    def test_rolling_min_periods(self, calculator, time_series):
        result = calculator.rolling_stats(time_series, window=20, min_periods=10)
        # Should have values starting from index 9
        assert np.isnan(result["mean"][8])
        assert not np.isnan(result["mean"][9])


# =============================================================================
# Convenience Function Tests
# =============================================================================


class TestDescribeFunction:
    """Tests for describe convenience function."""

    def test_returns_descriptive_stats(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)
        result = describe(data)
        assert isinstance(result, DescriptiveStats)

    def test_nan_policy_argument(self):
        data = np.array([1, 2, np.nan, 4, 5])
        result = describe(data, nan_policy="omit")
        assert result.n == 4


# =============================================================================
# DescriptiveStats Tests
# =============================================================================


class TestDescriptiveStatsClass:
    """Tests for DescriptiveStats dataclass."""

    def test_repr(self):
        stats = DescriptiveStats(
            n=100,
            mean=5.0,
            std=2.0,
            variance=4.0,
            skewness=0.1,
            kurtosis=0.2,
            min=0.0,
            max=10.0,
            median=5.0,
            q1=3.0,
            q3=7.0,
            iqr=4.0,
            mad=1.5,
            sem=0.2,
        )
        repr_str = repr(stats)
        assert "n=100" in repr_str
        assert "mean=5.0" in repr_str
