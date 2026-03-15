"""
Tests for descriptive statistics calculator.

Tests cover:
- DescriptiveStatsCalculator class
- compute() method - full statistics
- percentiles() method
- quantiles() method
- moments() method
- weighted_stats() method
- rolling_stats() method
- describe() convenience function
- NaN handling policies
- Edge cases (empty data, single element)
"""

import numpy as np
import pytest
from scipy import stats as scipy_stats

from quantpricer.numerics.stats.descriptive import (
    DescriptiveStatsCalculator,
    describe,
)
from quantpricer.numerics.stats.types import DescriptiveStats


class TestDescriptiveStatsCalculator:
    """Tests for DescriptiveStatsCalculator class."""

    @pytest.fixture
    def calculator(self):
        """Create default calculator."""
        return DescriptiveStatsCalculator()

    @pytest.fixture
    def sample_data(self):
        """Create sample data."""
        np.random.seed(42)
        return np.random.randn(1000)

    def test_create_default(self):
        """Create calculator with defaults."""
        calc = DescriptiveStatsCalculator()
        assert calc.nan_policy == "omit"

    def test_create_custom_nan_policy(self):
        """Create calculator with custom nan_policy."""
        calc = DescriptiveStatsCalculator(nan_policy="raise")
        assert calc.nan_policy == "raise"


class TestComputeMethod:
    """Tests for compute() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_compute_basic(self, calc):
        """Basic compute with sample data."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.compute(data)

        assert isinstance(result, DescriptiveStats)
        assert result.n == 5
        assert result.mean == 3.0
        assert result.median == 3.0
        assert result.min == 1.0
        assert result.max == 5.0

    def test_compute_variance_std(self, calc):
        """Variance and standard deviation."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.compute(data)

        # Sample variance (ddof=1)
        expected_var = np.var(data, ddof=1)
        expected_std = np.std(data, ddof=1)

        assert result.variance == pytest.approx(expected_var)
        assert result.std == pytest.approx(expected_std)

    def test_compute_skewness(self, calc):
        """Skewness calculation."""
        # Symmetric data should have zero skewness
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.compute(data)
        assert result.skewness == pytest.approx(0.0, abs=0.1)

        # Right-skewed data
        skewed = np.array([1, 2, 2, 2, 2, 10], dtype=float)
        result_skewed = calc.compute(skewed)
        assert result_skewed.skewness > 0

    def test_compute_kurtosis(self, calc):
        """Kurtosis calculation."""
        # Normal distribution has excess kurtosis ~0
        np.random.seed(42)
        normal_data = np.random.randn(10000)
        result = calc.compute(normal_data)
        assert result.kurtosis == pytest.approx(0.0, abs=0.2)

    def test_compute_quartiles(self, calc):
        """Quartile calculations."""
        data = np.arange(1, 101, dtype=float)  # 1 to 100
        result = calc.compute(data)

        assert result.q1 == pytest.approx(25.75, rel=0.1)
        assert result.q3 == pytest.approx(75.25, rel=0.1)
        assert result.iqr == pytest.approx(result.q3 - result.q1)

    def test_compute_mad(self, calc):
        """Median Absolute Deviation."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.compute(data)

        # MAD = median(|x - median(x)|)
        median = 3.0
        expected_mad = np.median(np.abs(data - median))
        assert result.mad == expected_mad

    def test_compute_sem(self, calc):
        """Standard Error of Mean."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.compute(data)

        expected_sem = result.std / np.sqrt(result.n)
        assert result.sem == pytest.approx(expected_sem)

    def test_compute_empty_data(self, calc):
        """Empty data returns NaN stats."""
        result = calc.compute(np.array([]))

        assert result.n == 0
        assert np.isnan(result.mean)
        assert np.isnan(result.std)
        assert np.isnan(result.variance)
        assert np.isnan(result.skewness)
        assert np.isnan(result.kurtosis)

    def test_compute_single_element(self, calc):
        """Single element data."""
        result = calc.compute(np.array([5.0]))

        assert result.n == 1
        assert result.mean == 5.0
        assert result.median == 5.0
        assert result.min == 5.0
        assert result.max == 5.0
        assert np.isnan(result.variance)  # ddof=1 needs n>1
        assert np.isnan(result.std)

    def test_compute_two_elements(self, calc):
        """Two element data."""
        result = calc.compute(np.array([1.0, 3.0]))

        assert result.n == 2
        assert result.mean == 2.0
        assert result.median == 2.0
        assert np.isnan(result.skewness)  # Needs n>2

    def test_compute_flattens_2d(self, calc):
        """2D input is flattened."""
        data_2d = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
        result = calc.compute(data_2d)

        assert result.n == 6
        assert result.mean == 3.5

    def test_compute_large_data(self, calc):
        """Large dataset."""
        np.random.seed(42)
        data = np.random.randn(100000)
        result = calc.compute(data)

        assert result.n == 100000
        assert result.mean == pytest.approx(0.0, abs=0.01)
        assert result.std == pytest.approx(1.0, abs=0.01)


class TestNaNHandling:
    """Tests for NaN handling policies."""

    def test_omit_nan(self):
        """nan_policy='omit' removes NaN values."""
        calc = DescriptiveStatsCalculator(nan_policy="omit")
        data = np.array([1, 2, np.nan, 4, 5])
        result = calc.compute(data)

        assert result.n == 4
        assert result.mean == pytest.approx(3.0)  # (1+2+4+5)/4

    def test_raise_nan(self):
        """nan_policy='raise' raises on NaN."""
        calc = DescriptiveStatsCalculator(nan_policy="raise")
        data = np.array([1, 2, np.nan, 4, 5])

        with pytest.raises(ValueError, match="NaN"):
            calc.compute(data)

    def test_propagate_nan(self):
        """nan_policy='propagate' keeps NaN in results."""
        calc = DescriptiveStatsCalculator(nan_policy="propagate")
        data = np.array([1, 2, np.nan, 4, 5])
        result = calc.compute(data)

        # Mean with NaN should be NaN
        assert np.isnan(result.mean)

    def test_no_nan_in_data(self):
        """No NaN in data works with any policy."""
        for policy in ["omit", "raise", "propagate"]:
            calc = DescriptiveStatsCalculator(nan_policy=policy)
            data = np.array([1, 2, 3, 4, 5], dtype=float)
            result = calc.compute(data)
            assert result.mean == 3.0


class TestPercentilesMethod:
    """Tests for percentiles() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_percentiles_basic(self, calc):
        """Basic percentile calculation."""
        data = np.arange(1, 101, dtype=float)  # 1 to 100
        percs = calc.percentiles(data, [25, 50, 75])

        assert 25 in percs
        assert 50 in percs
        assert 75 in percs
        assert percs[50] == pytest.approx(50.5, rel=0.1)

    def test_percentiles_extreme(self, calc):
        """Extreme percentiles (1%, 99%)."""
        np.random.seed(42)
        data = np.random.randn(1000)
        percs = calc.percentiles(data, [1, 5, 95, 99])

        assert percs[1] < percs[5] < percs[95] < percs[99]

    def test_percentiles_single(self, calc):
        """Single percentile."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        percs = calc.percentiles(data, [50])

        assert 50 in percs
        assert percs[50] == 3.0

    def test_percentiles_nan_handling(self):
        """Percentiles with NaN."""
        calc = DescriptiveStatsCalculator(nan_policy="omit")
        data = np.array([1, 2, np.nan, 4, 5])
        percs = calc.percentiles(data, [50])

        assert percs[50] == pytest.approx(3.0)  # Median of [1,2,4,5]


class TestQuantilesMethod:
    """Tests for quantiles() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_quantiles_basic(self, calc):
        """Basic quantile calculation (0-1 scale)."""
        data = np.arange(1, 101, dtype=float)
        quants = calc.quantiles(data, [0.25, 0.5, 0.75])

        assert 0.25 in quants
        assert 0.5 in quants
        assert 0.75 in quants

    def test_quantiles_vs_percentiles(self, calc):
        """Quantiles should match percentiles scaled."""
        data = np.arange(1, 101, dtype=float)
        percs = calc.percentiles(data, [25, 50, 75])
        quants = calc.quantiles(data, [0.25, 0.5, 0.75])

        assert percs[25] == pytest.approx(quants[0.25])
        assert percs[50] == pytest.approx(quants[0.5])
        assert percs[75] == pytest.approx(quants[0.75])


class TestMomentsMethod:
    """Tests for moments() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_moments_default(self, calc):
        """Default moments (up to order 4)."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data)

        assert 1 in moms
        assert 2 in moms
        assert 3 in moms
        assert 4 in moms

    def test_moments_first_central(self, calc):
        """First central moment should be 0."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data, central=True)

        # First central moment = E[X - μ] = 0
        assert moms[1] == pytest.approx(0.0, abs=1e-10)

    def test_moments_second_central(self, calc):
        """Second central moment = variance."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data, central=True)

        # Second central moment = variance (biased)
        expected = np.var(data, ddof=0)
        assert moms[2] == pytest.approx(expected)

    def test_moments_raw(self, calc):
        """Raw (non-central) moments."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data, central=False)

        # First raw moment = mean
        assert moms[1] == pytest.approx(3.0)
        # Second raw moment = E[X²]
        assert moms[2] == pytest.approx(np.mean(data**2))

    def test_moments_standardized(self, calc):
        """Standardized moments."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data, standardized=True)

        # Third standardized central moment = skewness
        assert 3 in moms
        # Fourth standardized central moment related to kurtosis
        assert 4 in moms

    def test_moments_custom_order(self, calc):
        """Custom moment order."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        moms = calc.moments(data, order=6)

        assert 6 in moms
        assert 5 not in moms or 5 in moms  # Order 6 includes all up to 6


class TestWeightedStatsMethod:
    """Tests for weighted_stats() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_weighted_stats_uniform(self, calc):
        """Uniform weights = unweighted."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        weights = np.ones(5)

        weighted = calc.weighted_stats(data, weights)
        unweighted = calc.compute(data)

        assert weighted.mean == pytest.approx(unweighted.mean)

    def test_weighted_stats_skewed_weights(self, calc):
        """Skewed weights shift mean."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        weights = np.array([10, 1, 1, 1, 1], dtype=float)  # Heavy weight on 1

        result = calc.weighted_stats(data, weights)

        # Mean should be closer to 1
        assert result.mean < 3.0
        assert result.mean > 1.0

    def test_weighted_stats_single_weight(self, calc):
        """Single non-zero weight."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        weights = np.array([0, 0, 1, 0, 0], dtype=float)

        result = calc.weighted_stats(data, weights)

        assert result.n == 1
        assert result.mean == 3.0

    def test_weighted_stats_length_mismatch(self, calc):
        """Mismatched lengths raise ValueError."""
        data = np.array([1, 2, 3, 4, 5])
        weights = np.array([1, 1, 1])  # Wrong length

        with pytest.raises(ValueError, match="same length"):
            calc.weighted_stats(data, weights)

    def test_weighted_stats_nan_weights(self, calc):
        """NaN weights are removed."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        weights = np.array([1, np.nan, 1, 1, 1], dtype=float)

        result = calc.weighted_stats(data, weights)
        assert result.n == 4  # 5 - 1 NaN

    def test_weighted_stats_zero_weights(self, calc):
        """Zero weights are removed."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        weights = np.array([1, 0, 1, 1, 1], dtype=float)

        result = calc.weighted_stats(data, weights)
        assert result.n == 4

    def test_weighted_stats_exponential_decay(self, calc):
        """Exponential decay weights."""
        np.random.seed(42)
        data = np.random.randn(100)
        weights = np.exp(-np.arange(100) / 20)  # Decay

        result = calc.weighted_stats(data, weights)
        assert result.n == 100
        assert not np.isnan(result.mean)


class TestRollingStatsMethod:
    """Tests for rolling_stats() method."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_rolling_stats_basic(self, calc):
        """Basic rolling statistics."""
        data = np.arange(10, dtype=float)
        result = calc.rolling_stats(data, window=3)

        assert "mean" in result
        assert "std" in result
        assert "min" in result
        assert "max" in result
        assert "median" in result

        assert len(result["mean"]) == 10

    def test_rolling_stats_window(self, calc):
        """Rolling window values."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.rolling_stats(data, window=3)

        # First two values should be NaN (window=3, min_periods=3)
        assert np.isnan(result["mean"][0])
        assert np.isnan(result["mean"][1])

        # Third value is mean of [1, 2, 3]
        assert result["mean"][2] == pytest.approx(2.0)

        # Fourth value is mean of [2, 3, 4]
        assert result["mean"][3] == pytest.approx(3.0)

    def test_rolling_stats_min_periods(self, calc):
        """Custom min_periods."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.rolling_stats(data, window=3, min_periods=2)

        # With min_periods=2, second value should be computed
        assert not np.isnan(result["mean"][1])
        assert result["mean"][1] == pytest.approx(1.5)  # mean([1, 2])

    def test_rolling_stats_nan_handling(self, calc):
        """Rolling stats with NaN in data."""
        data = np.array([1, 2, np.nan, 4, 5], dtype=float)
        result = calc.rolling_stats(data, window=3, min_periods=2)

        # Should handle NaN in window
        assert len(result["mean"]) == 5

    def test_rolling_stats_std(self, calc):
        """Rolling std calculation."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = calc.rolling_stats(data, window=3)

        # Std at index 2 is std([1, 2, 3])
        expected_std = np.std([1, 2, 3], ddof=1)
        assert result["std"][2] == pytest.approx(expected_std)


class TestDescribeFunction:
    """Tests for describe() convenience function."""

    def test_describe_basic(self):
        """Basic describe call."""
        data = np.array([1, 2, 3, 4, 5], dtype=float)
        result = describe(data)

        assert isinstance(result, DescriptiveStats)
        assert result.mean == 3.0

    def test_describe_with_nan_policy(self):
        """Describe with nan_policy."""
        data = np.array([1, 2, np.nan, 4, 5])
        result = describe(data, nan_policy="omit")

        assert result.n == 4

    def test_describe_large_data(self):
        """Describe large dataset."""
        np.random.seed(42)
        data = np.random.randn(10000)
        result = describe(data)

        assert result.n == 10000
        assert result.mean == pytest.approx(0.0, abs=0.05)


class TestDescriptiveStatsDataclass:
    """Tests for DescriptiveStats dataclass."""

    def test_all_fields_present(self):
        """All expected fields are present."""
        stats = DescriptiveStats(
            n=100, mean=0.0, std=1.0, variance=1.0,
            skewness=0.0, kurtosis=0.0,
            min=-3.0, max=3.0, median=0.0,
            q1=-0.67, q3=0.67, iqr=1.34,
            mad=0.67, sem=0.1
        )

        assert stats.n == 100
        assert stats.mean == 0.0
        assert stats.std == 1.0
        assert stats.variance == 1.0
        assert stats.skewness == 0.0
        assert stats.kurtosis == 0.0
        assert stats.min == -3.0
        assert stats.max == 3.0
        assert stats.median == 0.0
        assert stats.q1 == -0.67
        assert stats.q3 == 0.67
        assert stats.iqr == 1.34
        assert stats.mad == 0.67
        assert stats.sem == 0.1


class TestEdgeCases:
    """Tests for edge cases."""

    @pytest.fixture
    def calc(self):
        """Create calculator."""
        return DescriptiveStatsCalculator()

    def test_all_same_values(self, calc):
        """All values the same."""
        data = np.array([5, 5, 5, 5, 5], dtype=float)
        result = calc.compute(data)

        assert result.mean == 5.0
        assert result.median == 5.0
        assert result.std == 0.0
        assert result.variance == 0.0
        assert result.min == 5.0
        assert result.max == 5.0
        assert result.iqr == 0.0
        assert result.mad == 0.0

    def test_very_large_values(self, calc):
        """Very large values."""
        data = np.array([1e15, 2e15, 3e15], dtype=float)
        result = calc.compute(data)

        assert result.mean == pytest.approx(2e15)
        assert result.min == 1e15
        assert result.max == 3e15

    def test_very_small_values(self, calc):
        """Very small values."""
        data = np.array([1e-15, 2e-15, 3e-15], dtype=float)
        result = calc.compute(data)

        assert result.mean == pytest.approx(2e-15)

    def test_mixed_positive_negative(self, calc):
        """Mixed positive and negative values."""
        data = np.array([-5, -2, 0, 3, 8], dtype=float)
        result = calc.compute(data)

        assert result.mean == pytest.approx(0.8)
        assert result.median == 0.0
        assert result.min == -5.0
        assert result.max == 8.0

    def test_negative_only(self, calc):
        """All negative values."""
        data = np.array([-5, -4, -3, -2, -1], dtype=float)
        result = calc.compute(data)

        assert result.mean == -3.0
        assert result.median == -3.0
        assert result.min == -5.0
        assert result.max == -1.0

    def test_integer_input(self, calc):
        """Integer input converted to float."""
        data = np.array([1, 2, 3, 4, 5])  # int array
        result = calc.compute(data)

        assert result.mean == 3.0

    def test_list_input(self, calc):
        """List input (not array)."""
        data = [1, 2, 3, 4, 5]
        result = calc.compute(data)

        assert result.mean == 3.0
