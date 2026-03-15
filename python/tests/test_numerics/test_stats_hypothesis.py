"""
Tests for statistics hypothesis testing module.

Tests all hypothesis test classes:
- Normality tests: Shapiro-Wilk, Jarque-Bera, Anderson-Darling, KS
- Location tests: OneSampleTTest, TwoSampleTTest, PairedTTest, Wilcoxon, Mann-Whitney
- Variance tests: Levene, Bartlett, F-test
- Independence tests: Chi-square
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.hypothesis import (
    ShapiroWilkTest,
    JarqueBeraTest,
    AndersonDarlingTest,
    KSNormalTest,
    OneSampleTTest,
    TwoSampleTTest,
    PairedTTest,
    WilcoxonTest,
    MannWhitneyTest,
    LeveneTest,
    BartlettTest,
    FTest,
    ChiSquareTest,
)
from quantpricer.numerics.stats.types import TestResult
from quantpricer.numerics.stats.factory import get_test


# =============================================================================
# Normality Tests
# =============================================================================


class TestShapiroWilkTest:
    """Tests for Shapiro-Wilk normality test."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 100)

    @pytest.fixture
    def nonnormal_data(self):
        rng = np.random.default_rng(42)
        return rng.exponential(1, 100)

    def test_name(self):
        test = ShapiroWilkTest()
        assert test.name == "shapiro_wilk"

    def test_null_hypothesis(self):
        test = ShapiroWilkTest()
        assert "normal" in test.null_hypothesis.lower()

    def test_returns_test_result(self, normal_data):
        test = ShapiroWilkTest()
        result = test.test(normal_data)
        assert isinstance(result, TestResult)

    def test_normal_data_not_rejected(self, normal_data):
        """Normal data should not reject H0."""
        test = ShapiroWilkTest()
        result = test.test(normal_data, alpha=0.05)
        assert result.p_value > 0.05
        assert not result.reject_null

    def test_nonnormal_data_rejected(self, nonnormal_data):
        """Non-normal data should reject H0."""
        test = ShapiroWilkTest()
        result = test.test(nonnormal_data, alpha=0.05)
        assert result.p_value < 0.05
        assert result.reject_null

    def test_statistic_in_range(self, normal_data):
        """W statistic should be in [0, 1]."""
        test = ShapiroWilkTest()
        result = test.test(normal_data)
        assert 0 <= result.statistic <= 1

    def test_requires_minimum_samples(self):
        """Should raise for n < 3."""
        test = ShapiroWilkTest()
        with pytest.raises(ValueError, match="at least 3"):
            test.test(np.array([1.0, 2.0]))

    def test_handles_nan(self, normal_data):
        """Should handle NaN values."""
        data_with_nan = normal_data.copy()
        data_with_nan[0] = np.nan
        test = ShapiroWilkTest()
        result = test.test(data_with_nan)
        assert result.info["n"] == len(normal_data) - 1

    def test_truncates_large_samples(self):
        """Should truncate samples > 5000."""
        rng = np.random.default_rng(42)
        large_data = rng.normal(0, 1, 6000)
        test = ShapiroWilkTest()
        result = test.test(large_data)
        assert result.info["n"] == 5000
        assert result.info["truncated"]

    def test_test_name_in_result(self, normal_data):
        test = ShapiroWilkTest()
        result = test.test(normal_data)
        assert "Shapiro" in result.test_name

    def test_factory_creation(self, normal_data):
        """Test factory creation."""
        test = get_test("shapiro_wilk")
        result = test.test(normal_data)
        assert isinstance(result, TestResult)

    def test_factory_alias(self, normal_data):
        """Test factory with alias."""
        test = get_test("shapiro")
        result = test.test(normal_data)
        assert isinstance(result, TestResult)


class TestJarqueBeraTest:
    """Tests for Jarque-Bera normality test."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 500)

    @pytest.fixture
    def skewed_data(self):
        rng = np.random.default_rng(42)
        return rng.exponential(1, 500)

    def test_name(self):
        test = JarqueBeraTest()
        assert test.name == "jarque_bera"

    def test_returns_test_result(self, normal_data):
        test = JarqueBeraTest()
        result = test.test(normal_data)
        assert isinstance(result, TestResult)

    def test_normal_data_not_rejected(self, normal_data):
        test = JarqueBeraTest()
        result = test.test(normal_data, alpha=0.05)
        # With enough samples, normal should pass
        assert result.p_value > 0.01  # Allow some tolerance

    def test_skewed_data_rejected(self, skewed_data):
        test = JarqueBeraTest()
        result = test.test(skewed_data, alpha=0.05)
        assert result.reject_null

    def test_provides_skewness_kurtosis(self, normal_data):
        test = JarqueBeraTest()
        result = test.test(normal_data)
        assert "skewness" in result.info
        assert "kurtosis" in result.info

    def test_jb_statistic_nonnegative(self, normal_data):
        test = JarqueBeraTest()
        result = test.test(normal_data)
        assert result.statistic >= 0

    def test_requires_minimum_samples(self):
        test = JarqueBeraTest()
        with pytest.raises(ValueError, match="at least 3"):
            test.test(np.array([1.0, 2.0]))

    def test_factory_alias(self, normal_data):
        test = get_test("jb")
        result = test.test(normal_data)
        assert isinstance(result, TestResult)


class TestAndersonDarlingTest:
    """Tests for Anderson-Darling normality test."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 100)

    @pytest.fixture
    def nonnormal_data(self):
        rng = np.random.default_rng(42)
        return rng.uniform(0, 1, 100)

    def test_name(self):
        test = AndersonDarlingTest()
        assert test.name == "anderson_darling"

    def test_returns_test_result(self, normal_data):
        test = AndersonDarlingTest()
        result = test.test(normal_data)
        assert isinstance(result, TestResult)

    def test_normal_data_not_rejected(self, normal_data):
        test = AndersonDarlingTest()
        result = test.test(normal_data, alpha=0.05)
        assert not result.reject_null

    def test_nonnormal_data_rejected(self, nonnormal_data):
        test = AndersonDarlingTest()
        result = test.test(nonnormal_data, alpha=0.05)
        assert result.reject_null

    def test_provides_critical_values(self, normal_data):
        test = AndersonDarlingTest()
        result = test.test(normal_data)
        assert "critical_values" in result.info

    def test_statistic_nonnegative(self, normal_data):
        test = AndersonDarlingTest()
        result = test.test(normal_data)
        assert result.statistic >= 0

    def test_requires_minimum_samples(self):
        test = AndersonDarlingTest()
        with pytest.raises(ValueError, match="at least 4"):
            test.test(np.array([1.0, 2.0, 3.0]))

    def test_factory_aliases(self, normal_data):
        for alias in ["anderson", "ad"]:
            test = get_test(alias)
            result = test.test(normal_data)
            assert isinstance(result, TestResult)


class TestKSNormalTest:
    """Tests for KS normality test."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5, 2, 100)

    def test_name(self):
        test = KSNormalTest()
        assert test.name == "ks_normal"

    def test_returns_test_result(self, normal_data):
        test = KSNormalTest()
        result = test.test(normal_data)
        assert isinstance(result, TestResult)

    def test_normal_data_not_rejected(self, normal_data):
        test = KSNormalTest()
        result = test.test(normal_data, alpha=0.05)
        # KS is conservative when params are estimated
        assert result.p_value > 0.01

    def test_provides_fitted_params(self, normal_data):
        test = KSNormalTest()
        result = test.test(normal_data)
        assert "fitted_mean" in result.info
        assert "fitted_std" in result.info

    def test_d_statistic_in_range(self, normal_data):
        """D statistic should be in [0, 1]."""
        test = KSNormalTest()
        result = test.test(normal_data)
        assert 0 <= result.statistic <= 1

    def test_factory_alias(self, normal_data):
        test = get_test("ks")
        result = test.test(normal_data)
        assert isinstance(result, TestResult)


# =============================================================================
# Location Tests
# =============================================================================


class TestOneSampleTTest:
    """Tests for one-sample t-test."""

    @pytest.fixture
    def data_mean_zero(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 100)

    @pytest.fixture
    def data_mean_five(self):
        rng = np.random.default_rng(42)
        return rng.normal(5, 1, 100)

    def test_name(self):
        test = OneSampleTTest()
        assert test.name == "t_test_one"

    def test_returns_test_result(self, data_mean_zero):
        test = OneSampleTTest()
        result = test.test(data_mean_zero)
        assert isinstance(result, TestResult)

    def test_not_reject_at_true_mean(self, data_mean_zero):
        test = OneSampleTTest()
        result = test.test(data_mean_zero, popmean=0.0, alpha=0.05)
        assert not result.reject_null

    def test_reject_at_wrong_mean(self, data_mean_five):
        test = OneSampleTTest()
        result = test.test(data_mean_five, popmean=0.0, alpha=0.05)
        assert result.reject_null

    def test_provides_effect_size(self, data_mean_zero):
        test = OneSampleTTest()
        result = test.test(data_mean_zero)
        assert result.effect_size is not None

    def test_provides_confidence_interval(self, data_mean_zero):
        test = OneSampleTTest()
        result = test.test(data_mean_zero)
        assert result.confidence_interval is not None
        ci_lower, ci_upper = result.confidence_interval
        assert ci_lower < ci_upper

    def test_one_sided_greater(self, data_mean_five):
        test = OneSampleTTest()
        result = test.test(data_mean_five, popmean=0.0, alternative="greater")
        assert result.reject_null
        assert result.info["alternative"] == "greater"

    def test_one_sided_less(self, data_mean_five):
        test = OneSampleTTest()
        result = test.test(data_mean_five, popmean=10.0, alternative="less")
        assert result.reject_null
        assert result.info["alternative"] == "less"

    def test_requires_minimum_samples(self):
        test = OneSampleTTest()
        with pytest.raises(ValueError, match="at least 2"):
            test.test(np.array([1.0]))

    def test_factory_aliases(self, data_mean_zero):
        for alias in ["t1", "ttest_1samp"]:
            test = get_test(alias)
            result = test.test(data_mean_zero)
            assert isinstance(result, TestResult)


class TestTwoSampleTTest:
    """Tests for two-sample t-test."""

    @pytest.fixture
    def same_mean_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 100), rng.normal(0, 1, 100)

    @pytest.fixture
    def different_mean_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 50), rng.normal(3, 1, 50)

    def test_name(self):
        test = TwoSampleTTest()
        assert test.name == "t_test_two"

    def test_returns_test_result(self, same_mean_samples):
        test = TwoSampleTTest()
        result = test.test(*same_mean_samples)
        assert isinstance(result, TestResult)

    def test_not_reject_same_mean(self, same_mean_samples):
        test = TwoSampleTTest()
        result = test.test(*same_mean_samples, equal_var=False)
        assert not result.reject_null

    def test_reject_different_mean(self, different_mean_samples):
        test = TwoSampleTTest()
        result = test.test(*different_mean_samples)
        assert result.reject_null

    def test_equal_var_flag(self, same_mean_samples):
        test = TwoSampleTTest(equal_var=False)
        result = test.test(*same_mean_samples)
        assert "Welch" in result.test_name

    def test_provides_effect_size(self, same_mean_samples):
        test = TwoSampleTTest()
        result = test.test(*same_mean_samples)
        assert result.effect_size is not None

    def test_provides_confidence_interval(self, same_mean_samples):
        test = TwoSampleTTest()
        result = test.test(*same_mean_samples)
        assert result.confidence_interval is not None

    def test_requires_minimum_samples(self):
        test = TwoSampleTTest()
        with pytest.raises(ValueError, match="at least 2"):
            test.test(np.array([1.0]), np.array([1.0, 2.0, 3.0]))

    def test_factory_aliases(self, same_mean_samples):
        for alias in ["t2", "ttest_ind"]:
            test = get_test(alias)
            result = test.test(*same_mean_samples)
            assert isinstance(result, TestResult)


class TestPairedTTest:
    """Tests for paired t-test."""

    @pytest.fixture
    def paired_no_effect(self):
        rng = np.random.default_rng(42)
        before = rng.normal(100, 10, 30)
        after = before + rng.normal(0, 2, 30)  # No systematic change
        return before, after

    @pytest.fixture
    def paired_with_effect(self):
        rng = np.random.default_rng(42)
        before = rng.normal(100, 10, 30)
        after = before + 5 + rng.normal(0, 2, 30)  # +5 effect
        return before, after

    def test_name(self):
        test = PairedTTest()
        assert test.name == "t_test_paired"

    def test_returns_test_result(self, paired_no_effect):
        test = PairedTTest()
        result = test.test(*paired_no_effect)
        assert isinstance(result, TestResult)

    def test_not_reject_no_effect(self, paired_no_effect):
        test = PairedTTest()
        result = test.test(*paired_no_effect)
        assert not result.reject_null

    def test_reject_with_effect(self, paired_with_effect):
        test = PairedTTest()
        result = test.test(*paired_with_effect)
        assert result.reject_null

    def test_requires_equal_length(self):
        test = PairedTTest()
        with pytest.raises(ValueError, match="equal length"):
            test.test(np.array([1, 2, 3]), np.array([1, 2]))

    def test_provides_mean_diff(self, paired_with_effect):
        test = PairedTTest()
        result = test.test(*paired_with_effect)
        assert "mean_diff" in result.info

    def test_factory_aliases(self, paired_no_effect):
        for alias in ["t_paired", "ttest_rel"]:
            test = get_test(alias)
            result = test.test(*paired_no_effect)
            assert isinstance(result, TestResult)


class TestWilcoxonTest:
    """Tests for Wilcoxon signed-rank test."""

    @pytest.fixture
    def symmetric_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 30)

    @pytest.fixture
    def shifted_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(2, 1, 30)

    def test_name(self):
        test = WilcoxonTest()
        assert test.name == "wilcoxon"

    def test_returns_test_result(self, symmetric_data):
        test = WilcoxonTest()
        result = test.test(symmetric_data)
        assert isinstance(result, TestResult)

    def test_not_reject_symmetric(self, symmetric_data):
        test = WilcoxonTest()
        result = test.test(symmetric_data)
        assert not result.reject_null

    def test_reject_shifted(self, shifted_data):
        test = WilcoxonTest()
        result = test.test(shifted_data)
        assert result.reject_null

    def test_paired_mode(self):
        rng = np.random.default_rng(42)
        before = rng.normal(100, 10, 30)
        after = before + 5 + rng.normal(0, 2, 30)
        test = WilcoxonTest()
        result = test.test(before, after)
        assert result.reject_null
        assert result.info["paired"]

    def test_requires_minimum_samples(self):
        test = WilcoxonTest()
        with pytest.raises(ValueError, match="at least 10"):
            test.test(np.array([1, 2, 3, 4, 5]))


class TestMannWhitneyTest:
    """Tests for Mann-Whitney U test."""

    @pytest.fixture
    def same_distribution(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 30), rng.normal(0, 1, 30)

    @pytest.fixture
    def different_distribution(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 30), rng.normal(3, 1, 30)

    def test_name(self):
        test = MannWhitneyTest()
        assert test.name == "mann_whitney"

    def test_returns_test_result(self, same_distribution):
        test = MannWhitneyTest()
        result = test.test(*same_distribution)
        assert isinstance(result, TestResult)

    def test_not_reject_same_distribution(self, same_distribution):
        test = MannWhitneyTest()
        result = test.test(*same_distribution)
        assert not result.reject_null

    def test_reject_different_distribution(self, different_distribution):
        test = MannWhitneyTest()
        result = test.test(*different_distribution)
        assert result.reject_null

    def test_provides_effect_size(self, same_distribution):
        """Should provide rank-biserial correlation."""
        test = MannWhitneyTest()
        result = test.test(*same_distribution)
        assert result.effect_size is not None
        assert -1 <= result.effect_size <= 1

    def test_requires_minimum_samples(self):
        test = MannWhitneyTest()
        with pytest.raises(ValueError, match="at least 3"):
            test.test(np.array([1, 2]), np.array([3, 4, 5]))

    def test_factory_aliases(self, same_distribution):
        for alias in ["mann_whitney_u", "mwu"]:
            test = get_test(alias)
            result = test.test(*same_distribution)
            assert isinstance(result, TestResult)


# =============================================================================
# Variance Tests
# =============================================================================


class TestLeveneTest:
    """Tests for Levene's test."""

    @pytest.fixture
    def equal_variance_samples(self):
        rng = np.random.default_rng(42)
        return (
            rng.normal(0, 1, 30),
            rng.normal(5, 1, 30),
            rng.normal(10, 1, 30),
        )

    @pytest.fixture
    def unequal_variance_samples(self):
        rng = np.random.default_rng(42)
        return (
            rng.normal(0, 1, 30),
            rng.normal(5, 3, 30),
        )

    def test_name(self):
        test = LeveneTest()
        assert test.name == "levene"

    def test_returns_test_result(self, equal_variance_samples):
        test = LeveneTest()
        result = test.test(*equal_variance_samples)
        assert isinstance(result, TestResult)

    def test_not_reject_equal_variance(self, equal_variance_samples):
        test = LeveneTest()
        result = test.test(*equal_variance_samples)
        assert not result.reject_null

    def test_reject_unequal_variance(self, unequal_variance_samples):
        test = LeveneTest()
        result = test.test(*unequal_variance_samples)
        assert result.reject_null

    def test_center_option(self, equal_variance_samples):
        test = LeveneTest(center="mean")
        result = test.test(*equal_variance_samples, center="median")
        assert result.info["center"] == "median"

    def test_provides_variances(self, equal_variance_samples):
        test = LeveneTest()
        result = test.test(*equal_variance_samples)
        assert "variances" in result.info
        assert len(result.info["variances"]) == 3

    def test_requires_at_least_two_samples(self):
        test = LeveneTest()
        with pytest.raises(ValueError, match="at least 2 samples"):
            test.test(np.array([1, 2, 3]))


class TestBartlettTest:
    """Tests for Bartlett's test."""

    @pytest.fixture
    def equal_variance_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 50), rng.normal(5, 1, 50)

    @pytest.fixture
    def unequal_variance_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 50), rng.normal(5, 3, 50)

    def test_name(self):
        test = BartlettTest()
        assert test.name == "bartlett"

    def test_returns_test_result(self, equal_variance_samples):
        test = BartlettTest()
        result = test.test(*equal_variance_samples)
        assert isinstance(result, TestResult)

    def test_not_reject_equal_variance(self, equal_variance_samples):
        test = BartlettTest()
        result = test.test(*equal_variance_samples)
        assert not result.reject_null

    def test_reject_unequal_variance(self, unequal_variance_samples):
        test = BartlettTest()
        result = test.test(*unequal_variance_samples)
        assert result.reject_null


class TestFTest:
    """Tests for F-test."""

    @pytest.fixture
    def equal_variance_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 50), rng.normal(5, 1, 50)

    @pytest.fixture
    def unequal_variance_samples(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 50), rng.normal(5, 3, 50)

    def test_name(self):
        test = FTest()
        assert test.name == "f_test"

    def test_returns_test_result(self, equal_variance_samples):
        test = FTest()
        result = test.test(*equal_variance_samples)
        assert isinstance(result, TestResult)

    def test_not_reject_equal_variance(self, equal_variance_samples):
        test = FTest()
        result = test.test(*equal_variance_samples)
        assert not result.reject_null

    def test_reject_unequal_variance(self, unequal_variance_samples):
        test = FTest()
        result = test.test(*unequal_variance_samples)
        assert result.reject_null

    def test_f_statistic_positive(self, equal_variance_samples):
        test = FTest()
        result = test.test(*equal_variance_samples)
        assert result.statistic >= 1  # Always ratio of larger/smaller

    def test_provides_degrees_of_freedom(self, equal_variance_samples):
        test = FTest()
        result = test.test(*equal_variance_samples)
        assert "df1" in result.info
        assert "df2" in result.info


# =============================================================================
# Independence Tests
# =============================================================================


class TestChiSquareTest:
    """Tests for chi-square test of independence."""

    @pytest.fixture
    def independent_table(self):
        # Table with approximately independent rows/columns
        return np.array([[50, 50], [50, 50]])

    @pytest.fixture
    def dependent_table(self):
        # Table with clear dependence
        return np.array([[90, 10], [10, 90]])

    def test_name(self):
        test = ChiSquareTest()
        assert test.name == "chi_square"

    def test_returns_test_result(self, independent_table):
        test = ChiSquareTest()
        result = test.test(independent_table)
        assert isinstance(result, TestResult)

    def test_not_reject_independent(self, independent_table):
        test = ChiSquareTest()
        result = test.test(independent_table)
        assert not result.reject_null

    def test_reject_dependent(self, dependent_table):
        test = ChiSquareTest()
        result = test.test(dependent_table)
        assert result.reject_null

    def test_provides_expected_values(self, dependent_table):
        test = ChiSquareTest()
        result = test.test(dependent_table)
        assert "expected" in result.info

    def test_provides_cramers_v(self, dependent_table):
        test = ChiSquareTest()
        result = test.test(dependent_table)
        assert result.effect_size is not None
        assert 0 <= result.effect_size <= 1

    def test_requires_2d_input(self):
        test = ChiSquareTest()
        with pytest.raises(ValueError, match="2D"):
            test.test(np.array([1, 2, 3]))

    def test_factory_alias(self, dependent_table):
        test = get_test("chi2")
        result = test.test(dependent_table)
        assert isinstance(result, TestResult)


# =============================================================================
# Factory Tests
# =============================================================================


class TestFactory:
    """Tests for factory functions."""

    def test_unknown_test_raises(self):
        with pytest.raises(ValueError, match="Unknown test"):
            get_test("nonexistent_test")

    def test_case_insensitive(self):
        test1 = get_test("shapiro_wilk")
        test2 = get_test("SHAPIRO_WILK")
        assert type(test1) == type(test2)


# =============================================================================
# TestResult Tests
# =============================================================================


class TestTestResultClass:
    """Tests for TestResult dataclass."""

    def test_repr(self):
        result = TestResult(
            statistic=1.5,
            p_value=0.03,
            reject_null=True,
            alpha=0.05,
            test_name="Test",
        )
        repr_str = repr(result)
        assert "1.5" in repr_str
        assert "0.03" in repr_str
        assert "reject H0" in repr_str

    def test_fail_to_reject_repr(self):
        result = TestResult(
            statistic=1.5,
            p_value=0.10,
            reject_null=False,
            alpha=0.05,
            test_name="Test",
        )
        repr_str = repr(result)
        assert "fail to reject H0" in repr_str
