"""
Hypothesis testing framework.

Provides statistical hypothesis tests including:
- Normality tests: Shapiro-Wilk, Jarque-Bera, Anderson-Darling, KS
- Location tests: t-tests (one-sample, two-sample, paired), Wilcoxon, Mann-Whitney
- Variance tests: Levene, Bartlett, F-test
- Independence tests: Chi-square

All tests implement the StatisticalTest protocol and return TestResult.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.stats

from quantpricer.numerics.stats.types import TestResult
from quantpricer.numerics.stats.factory import register_test


# =============================================================================
# Normality Tests
# =============================================================================


@register_test("shapiro_wilk", "Shapiro-Wilk normality test", aliases=["shapiro"])
@dataclass
class ShapiroWilkTest:
    """
    Shapiro-Wilk test for normality.

    H0: Data comes from a normal distribution
    H1: Data does not come from a normal distribution

    Note: Limited to n <= 5000 samples. For larger samples, use
    Jarque-Bera or Anderson-Darling tests.

    Example:
        >>> test = ShapiroWilkTest()
        >>> result = test.test(data)
        >>> if result.reject_null:
        ...     print("Data is not normally distributed")
    """

    @property
    def name(self) -> str:
        return "shapiro_wilk"

    @property
    def null_hypothesis(self) -> str:
        return "Data is normally distributed"

    def test(
        self,
        data: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Shapiro-Wilk test.

        Args:
            data: Sample data
            alpha: Significance level

        Returns:
            TestResult with W statistic and p-value
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        n = len(data)
        if n < 3:
            raise ValueError(f"Shapiro-Wilk test requires at least 3 samples, got {n}")

        # Shapiro-Wilk is limited to 5000 samples
        if n > 5000:
            data = data[:5000]
            n = 5000

        statistic, p_value = scipy.stats.shapiro(data)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Shapiro-Wilk",
            null_hypothesis=self.null_hypothesis,
            info={"n": n, "truncated": n == 5000},
        )


@register_test("jarque_bera", "Jarque-Bera normality test", aliases=["jb"])
@dataclass
class JarqueBeraTest:
    """
    Jarque-Bera test for normality.

    Tests whether sample skewness and kurtosis match those of a
    normal distribution. Uses the test statistic::

        JB = n/6 * (S² + K²/4)

    where S is skewness and K is excess kurtosis.

    H0: Data comes from a normal distribution (skewness=0, kurtosis=0)

    H1: Data does not come from a normal distribution

    Best for large samples (n > 30). More powerful than Shapiro-Wilk
    for detecting departures in skewness/kurtosis.

    Example::

        >>> test = JarqueBeraTest()
        >>> result = test.test(returns)
        >>> print(f"JB statistic: {result.statistic:.2f}, p-value: {result.p_value:.4f}")
    """

    @property
    def name(self) -> str:
        return "jarque_bera"

    @property
    def null_hypothesis(self) -> str:
        return "Data is normally distributed (skewness=0, kurtosis=0)"

    def test(
        self,
        data: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Jarque-Bera test.

        Args:
            data: Sample data
            alpha: Significance level

        Returns:
            TestResult with JB statistic and p-value
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        n = len(data)
        if n < 3:
            raise ValueError(f"Jarque-Bera test requires at least 3 samples, got {n}")

        statistic, p_value = scipy.stats.jarque_bera(data)

        # Compute skewness and kurtosis for info
        skewness = scipy.stats.skew(data)
        kurtosis = scipy.stats.kurtosis(data)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Jarque-Bera",
            null_hypothesis=self.null_hypothesis,
            info={"n": n, "skewness": float(skewness), "kurtosis": float(kurtosis)},
        )


@register_test(
    "anderson_darling", "Anderson-Darling normality test", aliases=["anderson", "ad"]
)
@dataclass
class AndersonDarlingTest:
    """
    Anderson-Darling test for normality.

    A modification of the KS test that gives more weight to the tails
    of the distribution. More powerful for detecting departures from
    normality in the tails.

    H0: Data comes from a normal distribution
    H1: Data does not come from a normal distribution

    Note: The Anderson-Darling test provides critical values at specific
    significance levels (15%, 10%, 5%, 2.5%, 1%) rather than a continuous p-value.

    Example:
        >>> test = AndersonDarlingTest()
        >>> result = test.test(data)
        >>> print(f"Reject H0 at 5% level: {result.reject_null}")
    """

    @property
    def name(self) -> str:
        return "anderson_darling"

    @property
    def null_hypothesis(self) -> str:
        return "Data is normally distributed"

    def test(
        self,
        data: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Anderson-Darling test.

        Args:
            data: Sample data
            alpha: Significance level (will use closest critical value)

        Returns:
            TestResult with A² statistic
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        n = len(data)
        if n < 4:
            raise ValueError(
                f"Anderson-Darling test requires at least 4 samples, got {n}"
            )

        result = scipy.stats.anderson(data, dist="norm")

        # Find appropriate critical value based on alpha
        # Significance levels: 15%, 10%, 5%, 2.5%, 1%
        sig_levels = [0.15, 0.10, 0.05, 0.025, 0.01]
        critical_values = result.critical_values

        # Interpolate approximate p-value
        statistic = result.statistic
        if statistic < critical_values[0]:
            p_value = 0.15  # > 15%
        elif statistic > critical_values[-1]:
            p_value = 0.01  # < 1%
        else:
            # Linear interpolation between critical values
            for i in range(len(critical_values) - 1):
                if critical_values[i] <= statistic <= critical_values[i + 1]:
                    frac = (statistic - critical_values[i]) / (
                        critical_values[i + 1] - critical_values[i]
                    )
                    p_value = sig_levels[i] - frac * (sig_levels[i] - sig_levels[i + 1])
                    break
            else:
                p_value = 0.05

        # Find the reject decision at the given alpha
        reject = False
        for sig, crit in zip(sig_levels, critical_values):
            if sig <= alpha and statistic > crit:
                reject = True
                break

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=reject,
            alpha=alpha,
            test_name="Anderson-Darling",
            null_hypothesis=self.null_hypothesis,
            info={
                "n": n,
                "critical_values": dict(zip(sig_levels, critical_values.tolist())),
            },
        )


@register_test("ks_normal", "Kolmogorov-Smirnov test vs normal", aliases=["ks"])
@dataclass
class KSNormalTest:
    """
    Kolmogorov-Smirnov test against normal distribution.

    Compares the empirical CDF to the theoretical normal CDF
    with estimated parameters.

    H0: Data comes from a normal distribution
    H1: Data does not come from a normal distribution

    Note: When parameters are estimated from data, standard KS
    critical values are conservative. Use Lilliefors test for
    corrected critical values.

    Example:
        >>> test = KSNormalTest()
        >>> result = test.test(data)
        >>> print(f"D statistic: {result.statistic:.4f}, p-value: {result.p_value:.4f}")
    """

    @property
    def name(self) -> str:
        return "ks_normal"

    @property
    def null_hypothesis(self) -> str:
        return "Data comes from a normal distribution"

    def test(
        self,
        data: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform KS test against normal distribution.

        Args:
            data: Sample data
            alpha: Significance level

        Returns:
            TestResult with D statistic and p-value
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        n = len(data)
        if n < 4:
            raise ValueError(f"KS test requires at least 4 samples, got {n}")

        # Estimate parameters
        loc, scale = scipy.stats.norm.fit(data)

        # Perform KS test
        statistic, p_value = scipy.stats.kstest(data, "norm", args=(loc, scale))

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Kolmogorov-Smirnov",
            null_hypothesis=self.null_hypothesis,
            info={"n": n, "fitted_mean": float(loc), "fitted_std": float(scale)},
        )


# =============================================================================
# Location Tests (t-tests and non-parametric)
# =============================================================================


@register_test("t_test_one", "One-sample t-test", aliases=["t1", "ttest_1samp"])
@dataclass
class OneSampleTTest:
    """
    One-sample t-test for mean.

    Tests whether the population mean equals a specified value.

    H0: μ = μ₀
    H1: μ ≠ μ₀ (two-sided) or μ > μ₀ or μ < μ₀ (one-sided)

    Assumptions:
    - Data is continuous
    - Data is approximately normally distributed (or n > 30)
    - Observations are independent

    Example:
        >>> test = OneSampleTTest()
        >>> result = test.test(returns, popmean=0.0)
        >>> print(f"Mean significantly different from 0: {result.reject_null}")
    """

    @property
    def name(self) -> str:
        return "t_test_one"

    @property
    def null_hypothesis(self) -> str:
        return "Population mean equals the hypothesized value"

    def test(
        self,
        data: np.ndarray,
        popmean: float = 0.0,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform one-sample t-test.

        Args:
            data: Sample data
            popmean: Hypothesized population mean (default 0)
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level

        Returns:
            TestResult with t-statistic, p-value, effect size, and CI
        """
        data = np.asarray(data).flatten()
        data = data[~np.isnan(data)]

        n = len(data)
        if n < 2:
            raise ValueError(f"One-sample t-test requires at least 2 samples, got {n}")

        statistic, p_value = scipy.stats.ttest_1samp(
            data, popmean, alternative=alternative
        )

        # Effect size (Cohen's d)
        sample_mean = np.mean(data)
        sample_std = np.std(data, ddof=1)
        effect_size = (sample_mean - popmean) / sample_std if sample_std > 0 else 0.0

        # Confidence interval for mean
        se = sample_std / np.sqrt(n)
        t_crit = scipy.stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci = (sample_mean - t_crit * se, sample_mean + t_crit * se)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="One-sample t-test",
            null_hypothesis=f"μ = {popmean}",
            effect_size=float(effect_size),
            confidence_interval=ci,
            info={
                "n": n,
                "df": n - 1,
                "sample_mean": float(sample_mean),
                "sample_std": float(sample_std),
                "alternative": alternative,
                "popmean": popmean,
            },
        )


@register_test("t_test_two", "Two-sample t-test", aliases=["t2", "ttest_ind"])
@dataclass
class TwoSampleTTest:
    """
    Two-sample t-test for comparing means.

    Tests whether two independent samples have the same population mean.

    H0: μ₁ = μ₂
    H1: μ₁ ≠ μ₂ (two-sided) or μ₁ > μ₂ or μ₁ < μ₂ (one-sided)

    Supports both equal variance (Student's t) and unequal variance
    (Welch's t) assumptions.

    Example:
        >>> test = TwoSampleTTest()
        >>> result = test.test(sample1, sample2, equal_var=False)
        >>> print(f"Means differ: {result.reject_null}")
    """

    equal_var: bool = True  # If False, uses Welch's t-test

    @property
    def name(self) -> str:
        return "t_test_two"

    @property
    def null_hypothesis(self) -> str:
        return "Population means are equal"

    def test(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        equal_var: Optional[bool] = None,
        **kwargs,
    ) -> TestResult:
        """
        Perform two-sample t-test.

        Args:
            data1: First sample
            data2: Second sample
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level
            equal_var: Assume equal variances (default from init)

        Returns:
            TestResult with t-statistic, p-value, effect size
        """
        data1 = np.asarray(data1).flatten()
        data2 = np.asarray(data2).flatten()
        data1 = data1[~np.isnan(data1)]
        data2 = data2[~np.isnan(data2)]

        n1, n2 = len(data1), len(data2)
        if n1 < 2 or n2 < 2:
            raise ValueError(
                f"Two-sample t-test requires at least 2 samples per group, "
                f"got {n1} and {n2}"
            )

        if equal_var is None:
            equal_var = self.equal_var

        statistic, p_value = scipy.stats.ttest_ind(
            data1, data2, equal_var=equal_var, alternative=alternative
        )

        # Effect size (Cohen's d)
        mean1, mean2 = np.mean(data1), np.mean(data2)
        var1, var2 = np.var(data1, ddof=1), np.var(data2, ddof=1)

        # Pooled standard deviation for Cohen's d
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        effect_size = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0.0

        # Degrees of freedom (Welch-Satterthwaite for unequal variance)
        if equal_var:
            df = n1 + n2 - 2
        else:
            s1sq_n1 = var1 / n1
            s2sq_n2 = var2 / n2
            df = (s1sq_n1 + s2sq_n2) ** 2 / (
                s1sq_n1**2 / (n1 - 1) + s2sq_n2**2 / (n2 - 1)
            )

        # CI for difference in means
        se_diff = np.sqrt(var1 / n1 + var2 / n2)
        t_crit = scipy.stats.t.ppf(1 - alpha / 2, df=df)
        mean_diff = mean1 - mean2
        ci = (mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Two-sample t-test" + ("" if equal_var else " (Welch)"),
            null_hypothesis=self.null_hypothesis,
            effect_size=float(effect_size),
            confidence_interval=ci,
            info={
                "n1": n1,
                "n2": n2,
                "df": float(df),
                "mean1": float(mean1),
                "mean2": float(mean2),
                "equal_var": equal_var,
                "alternative": alternative,
            },
        )


@register_test("t_test_paired", "Paired t-test", aliases=["t_paired", "ttest_rel"])
@dataclass
class PairedTTest:
    """
    Paired samples t-test.

    Tests whether the mean difference between paired observations is zero.
    Suitable for before/after comparisons or matched samples.

    H0: μ_diff = 0
    H1: μ_diff ≠ 0 (two-sided) or μ_diff > 0 or μ_diff < 0 (one-sided)

    Example:
        >>> test = PairedTTest()
        >>> result = test.test(before, after)
        >>> print(f"Significant difference: {result.reject_null}")
    """

    @property
    def name(self) -> str:
        return "t_test_paired"

    @property
    def null_hypothesis(self) -> str:
        return "Mean difference is zero"

    def test(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform paired t-test.

        Args:
            data1: First measurements
            data2: Second measurements (same length as data1)
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level

        Returns:
            TestResult with t-statistic, p-value, effect size
        """
        data1 = np.asarray(data1).flatten()
        data2 = np.asarray(data2).flatten()

        if len(data1) != len(data2):
            raise ValueError(
                f"Paired t-test requires equal length arrays, "
                f"got {len(data1)} and {len(data2)}"
            )

        # Remove pairs with NaN
        mask = ~(np.isnan(data1) | np.isnan(data2))
        data1, data2 = data1[mask], data2[mask]

        n = len(data1)
        if n < 2:
            raise ValueError(f"Paired t-test requires at least 2 pairs, got {n}")

        statistic, p_value = scipy.stats.ttest_rel(
            data1, data2, alternative=alternative
        )

        # Effect size (Cohen's d for paired data)
        diff = data1 - data2
        mean_diff = np.mean(diff)
        std_diff = np.std(diff, ddof=1)
        effect_size = mean_diff / std_diff if std_diff > 0 else 0.0

        # CI for mean difference
        se = std_diff / np.sqrt(n)
        t_crit = scipy.stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci = (mean_diff - t_crit * se, mean_diff + t_crit * se)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Paired t-test",
            null_hypothesis=self.null_hypothesis,
            effect_size=float(effect_size),
            confidence_interval=ci,
            info={
                "n_pairs": n,
                "df": n - 1,
                "mean_diff": float(mean_diff),
                "std_diff": float(std_diff),
                "alternative": alternative,
            },
        )


@register_test("wilcoxon", "Wilcoxon signed-rank test")
@dataclass
class WilcoxonTest:
    """
    Wilcoxon signed-rank test.

    Non-parametric test for paired samples or one-sample median test.
    Alternative to paired t-test when normality cannot be assumed.

    H0: Median of differences is zero
    H1: Median of differences is not zero

    Example:
        >>> test = WilcoxonTest()
        >>> result = test.test(before, after)
    """

    @property
    def name(self) -> str:
        return "wilcoxon"

    @property
    def null_hypothesis(self) -> str:
        return "Median of differences is zero"

    def test(
        self,
        data1: np.ndarray,
        data2: Optional[np.ndarray] = None,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Wilcoxon signed-rank test.

        Args:
            data1: First sample (or differences if data2 is None)
            data2: Second sample (optional, for paired test)
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level

        Returns:
            TestResult with W statistic and p-value
        """
        data1 = np.asarray(data1).flatten()
        data1 = data1[~np.isnan(data1)]

        if data2 is not None:
            data2 = np.asarray(data2).flatten()
            data2 = data2[~np.isnan(data2)]
            if len(data1) != len(data2):
                raise ValueError(
                    f"Samples must have equal length, got {len(data1)} and {len(data2)}"
                )
            # Test on differences
            diff = data1 - data2
        else:
            diff = data1

        n = len(diff)
        if n < 10:
            raise ValueError(f"Wilcoxon test requires at least 10 samples, got {n}")

        statistic, p_value = scipy.stats.wilcoxon(diff, alternative=alternative)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Wilcoxon signed-rank",
            null_hypothesis=self.null_hypothesis,
            info={"n": n, "alternative": alternative, "paired": data2 is not None},
        )


@register_test("mann_whitney", "Mann-Whitney U test", aliases=["mann_whitney_u", "mwu"])
@dataclass
class MannWhitneyTest:
    """
    Mann-Whitney U test (Wilcoxon rank-sum test).

    Non-parametric test for comparing two independent samples.
    Alternative to two-sample t-test when normality cannot be assumed.

    H0: The distributions of both groups are equal
    H1: The distributions differ in location

    Example:
        >>> test = MannWhitneyTest()
        >>> result = test.test(group1, group2)
    """

    @property
    def name(self) -> str:
        return "mann_whitney"

    @property
    def null_hypothesis(self) -> str:
        return "The distributions of both groups are equal"

    def test(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Mann-Whitney U test.

        Args:
            data1: First sample
            data2: Second sample
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level

        Returns:
            TestResult with U statistic and p-value
        """
        data1 = np.asarray(data1).flatten()
        data2 = np.asarray(data2).flatten()
        data1 = data1[~np.isnan(data1)]
        data2 = data2[~np.isnan(data2)]

        n1, n2 = len(data1), len(data2)
        if n1 < 3 or n2 < 3:
            raise ValueError(
                f"Mann-Whitney test requires at least 3 samples per group, "
                f"got {n1} and {n2}"
            )

        statistic, p_value = scipy.stats.mannwhitneyu(
            data1, data2, alternative=alternative
        )

        # Effect size: rank-biserial correlation
        # r = 1 - (2U) / (n1 * n2)
        r_biserial = 1 - (2 * statistic) / (n1 * n2)

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Mann-Whitney U",
            null_hypothesis=self.null_hypothesis,
            effect_size=float(r_biserial),
            info={
                "n1": n1,
                "n2": n2,
                "alternative": alternative,
            },
        )


# =============================================================================
# Variance Tests
# =============================================================================


@register_test("levene", "Levene's test for equality of variances")
@dataclass
class LeveneTest:
    """
    Levene's test for equality of variances.

    Tests whether k samples have equal variances. More robust than
    Bartlett's test when data is non-normal.

    H0: All group variances are equal
    H1: At least one group variance differs

    Example:
        >>> test = LeveneTest()
        >>> result = test.test(group1, group2, group3)
    """

    center: str = "median"  # 'mean', 'median', or 'trimmed'

    @property
    def name(self) -> str:
        return "levene"

    @property
    def null_hypothesis(self) -> str:
        return "All group variances are equal"

    def test(
        self,
        *samples: np.ndarray,
        alpha: float = 0.05,
        center: Optional[str] = None,
        **kwargs,
    ) -> TestResult:
        """
        Perform Levene's test.

        Args:
            *samples: Two or more sample arrays
            alpha: Significance level
            center: Measure of central tendency ('mean', 'median', 'trimmed')

        Returns:
            TestResult with W statistic and p-value
        """
        if len(samples) < 2:
            raise ValueError("Levene's test requires at least 2 samples")

        # Clean samples
        clean_samples = []
        for s in samples:
            s = np.asarray(s).flatten()
            s = s[~np.isnan(s)]
            if len(s) < 2:
                raise ValueError("Each sample must have at least 2 observations")
            clean_samples.append(s)

        center = center or self.center

        statistic, p_value = scipy.stats.levene(*clean_samples, center=center)

        # Compute variances for info
        variances = [float(np.var(s, ddof=1)) for s in clean_samples]

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Levene",
            null_hypothesis=self.null_hypothesis,
            info={
                "k_groups": len(clean_samples),
                "sample_sizes": [len(s) for s in clean_samples],
                "variances": variances,
                "center": center,
            },
        )


@register_test("bartlett", "Bartlett's test for equality of variances")
@dataclass
class BartlettTest:
    """
    Bartlett's test for equality of variances.

    Tests whether k samples have equal variances. Assumes samples
    are from normal distributions.

    H0: All group variances are equal
    H1: At least one group variance differs

    Note: Use Levene's test if normality is in question.

    Example:
        >>> test = BartlettTest()
        >>> result = test.test(group1, group2)
    """

    @property
    def name(self) -> str:
        return "bartlett"

    @property
    def null_hypothesis(self) -> str:
        return "All group variances are equal"

    def test(
        self,
        *samples: np.ndarray,
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform Bartlett's test.

        Args:
            *samples: Two or more sample arrays
            alpha: Significance level

        Returns:
            TestResult with chi-square statistic and p-value
        """
        if len(samples) < 2:
            raise ValueError("Bartlett's test requires at least 2 samples")

        # Clean samples
        clean_samples = []
        for s in samples:
            s = np.asarray(s).flatten()
            s = s[~np.isnan(s)]
            if len(s) < 2:
                raise ValueError("Each sample must have at least 2 observations")
            clean_samples.append(s)

        statistic, p_value = scipy.stats.bartlett(*clean_samples)

        # Compute variances for info
        variances = [float(np.var(s, ddof=1)) for s in clean_samples]

        return TestResult(
            statistic=float(statistic),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Bartlett",
            null_hypothesis=self.null_hypothesis,
            info={
                "k_groups": len(clean_samples),
                "sample_sizes": [len(s) for s in clean_samples],
                "variances": variances,
            },
        )


@register_test("f_test", "F-test for equality of two variances")
@dataclass
class FTest:
    """
    F-test for equality of two variances.

    Tests whether two samples have equal variances. Assumes samples
    are from normal distributions.

    H0: σ₁² = σ₂²
    H1: σ₁² ≠ σ₂² (or one-sided)

    Example:
        >>> test = FTest()
        >>> result = test.test(sample1, sample2)
    """

    @property
    def name(self) -> str:
        return "f_test"

    @property
    def null_hypothesis(self) -> str:
        return "The two variances are equal"

    def test(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        alternative: str = "two-sided",
        alpha: float = 0.05,
        **kwargs,
    ) -> TestResult:
        """
        Perform F-test for variance ratio.

        Args:
            data1: First sample
            data2: Second sample
            alternative: 'two-sided', 'greater', or 'less'
            alpha: Significance level

        Returns:
            TestResult with F statistic and p-value
        """
        data1 = np.asarray(data1).flatten()
        data2 = np.asarray(data2).flatten()
        data1 = data1[~np.isnan(data1)]
        data2 = data2[~np.isnan(data2)]

        n1, n2 = len(data1), len(data2)
        if n1 < 2 or n2 < 2:
            raise ValueError(
                f"F-test requires at least 2 samples per group, got {n1} and {n2}"
            )

        var1 = np.var(data1, ddof=1)
        var2 = np.var(data2, ddof=1)

        # Handle zero variance case
        if var1 == 0 and var2 == 0:
            # Both have zero variance - variances are equal
            f_stat = 1.0
            df1, df2 = n1 - 1, n2 - 1
            p_value = 1.0  # No evidence of difference
        elif var2 == 0:
            # var1 > 0, var2 = 0 - infinite F ratio
            f_stat = float("inf")
            df1, df2 = n1 - 1, n2 - 1
            p_value = 0.0  # Definitively different
        elif var1 == 0:
            # var1 = 0, var2 > 0 - infinite F ratio (swapped)
            f_stat = float("inf")
            df1, df2 = n2 - 1, n1 - 1
            p_value = 0.0  # Definitively different
        else:
            # F = larger variance / smaller variance
            if var1 >= var2:
                f_stat = var1 / var2
                df1, df2 = n1 - 1, n2 - 1
            else:
                f_stat = var2 / var1
                df1, df2 = n2 - 1, n1 - 1

            # Compute p-value
            if alternative == "two-sided":
                p_value = 2 * min(
                    scipy.stats.f.cdf(f_stat, df1, df2),
                    1 - scipy.stats.f.cdf(f_stat, df1, df2),
                )
            elif alternative == "greater":
                p_value = 1 - scipy.stats.f.cdf(f_stat, df1, df2)
            else:  # less
                p_value = scipy.stats.f.cdf(f_stat, df1, df2)

        return TestResult(
            statistic=float(f_stat),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="F-test",
            null_hypothesis=self.null_hypothesis,
            info={
                "n1": n1,
                "n2": n2,
                "df1": df1,
                "df2": df2,
                "var1": float(var1),
                "var2": float(var2),
                "alternative": alternative,
            },
        )


# =============================================================================
# Independence Tests
# =============================================================================


@register_test("chi_square", "Chi-square test of independence", aliases=["chi2"])
@dataclass
class ChiSquareTest:
    """
    Chi-square test of independence.

    Tests whether two categorical variables are independent.

    H0: The variables are independent
    H1: The variables are not independent

    Example:
        >>> contingency = np.array([[10, 20], [30, 40]])
        >>> test = ChiSquareTest()
        >>> result = test.test(contingency)
    """

    @property
    def name(self) -> str:
        return "chi_square"

    @property
    def null_hypothesis(self) -> str:
        return "The variables are independent"

    def test(
        self,
        data: np.ndarray,
        alpha: float = 0.05,
        correction: bool = True,
        **kwargs,
    ) -> TestResult:
        """
        Perform chi-square test of independence.

        Args:
            data: Contingency table (2D array)
            alpha: Significance level
            correction: Apply Yates' correction for 2x2 tables

        Returns:
            TestResult with chi-square statistic and p-value
        """
        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(f"Expected 2D contingency table, got {data.ndim}D array")
        if data.shape[0] < 2 or data.shape[1] < 2:
            raise ValueError(
                f"Contingency table must be at least 2x2, got shape {data.shape}"
            )

        chi2, p_value, dof, expected = scipy.stats.chi2_contingency(
            data, correction=correction
        )

        # Effect size: Cramér's V
        n = data.sum()
        min_dim = min(data.shape[0] - 1, data.shape[1] - 1)
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0

        return TestResult(
            statistic=float(chi2),
            p_value=float(p_value),
            reject_null=p_value < alpha,
            alpha=alpha,
            test_name="Chi-square test of independence",
            null_hypothesis=self.null_hypothesis,
            effect_size=float(cramers_v),
            info={
                "dof": int(dof),
                "expected": expected.tolist(),
                "observed": data.tolist(),
                "table_shape": data.shape,
                "correction": correction,
            },
        )
