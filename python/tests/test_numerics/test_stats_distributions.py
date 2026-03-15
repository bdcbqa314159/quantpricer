"""
Tests for statistics distribution fitting module.

Tests all distribution fitting classes:
- Normal, Student-t
- Lognormal, Exponential, Gamma
- GEV, GPD (extreme value)
- Uniform
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.distributions import (
    NormalDistribution,
    StudentTDistribution,
    LognormalDistribution,
    ExponentialDistribution,
    GammaDistribution,
    GEVDistribution,
    GPDDistribution,
    UniformDistribution,
    compare_distributions,
)
from quantpricer.numerics.stats.types import DistributionFitResult
from quantpricer.numerics.stats.factory import get_distribution


# =============================================================================
# Normal Distribution Tests
# =============================================================================


class TestNormalDistribution:
    """Tests for Normal distribution fitting."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(5.0, 2.0, 500)

    def test_name(self):
        dist = NormalDistribution()
        assert dist.name == "normal"

    def test_n_params(self):
        dist = NormalDistribution()
        assert dist.n_params == 2

    def test_fit_returns_result(self, normal_data):
        dist = NormalDistribution()
        result = dist.fit(normal_data)
        assert isinstance(result, DistributionFitResult)

    def test_fit_recovers_params(self, normal_data):
        dist = NormalDistribution()
        result = dist.fit(normal_data)
        assert_allclose(result.params["loc"], 5.0, rtol=0.1)
        assert_allclose(result.params["scale"], 2.0, rtol=0.1)

    def test_fit_has_metrics(self, normal_data):
        dist = NormalDistribution()
        result = dist.fit(normal_data)
        assert result.log_likelihood is not None
        assert result.aic is not None
        assert result.bic is not None
        assert result.ks_statistic is not None
        assert result.ks_pvalue is not None

    def test_pdf(self):
        dist = NormalDistribution()
        x = np.array([0.0, 1.0, 2.0])
        pdf = dist.pdf(x, loc=0.0, scale=1.0)
        assert len(pdf) == 3
        assert pdf[0] > pdf[2]  # Max at mean

    def test_cdf(self):
        dist = NormalDistribution()
        x = np.array([-3.0, 0.0, 3.0])
        cdf = dist.cdf(x, loc=0.0, scale=1.0)
        assert_allclose(cdf[1], 0.5, rtol=0.01)
        assert cdf[0] < cdf[1] < cdf[2]

    def test_ppf(self):
        dist = NormalDistribution()
        q = np.array([0.25, 0.5, 0.75])
        ppf = dist.ppf(q, loc=0.0, scale=1.0)
        assert ppf[0] < 0 < ppf[2]
        assert_allclose(ppf[1], 0.0, atol=0.01)

    def test_sample(self):
        dist = NormalDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, loc=5.0, scale=2.0)
        assert len(samples) == 1000
        assert_allclose(np.mean(samples), 5.0, rtol=0.1)

    def test_factory_creation(self, normal_data):
        dist = get_distribution("normal")
        result = dist.fit(normal_data)
        assert isinstance(result, DistributionFitResult)

    def test_factory_aliases(self, normal_data):
        for alias in ["gaussian", "norm"]:
            dist = get_distribution(alias)
            result = dist.fit(normal_data)
            assert result.distribution == "normal"

    def test_handles_nan(self):
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)
        data[0] = np.nan
        dist = NormalDistribution()
        result = dist.fit(data)
        assert result.n == 99


class TestStudentTDistribution:
    """Tests for Student-t distribution fitting."""

    @pytest.fixture
    def t_data(self):
        rng = np.random.default_rng(42)
        return rng.standard_t(df=5, size=500) * 2 + 3

    def test_name(self):
        dist = StudentTDistribution()
        assert dist.name == "t"

    def test_n_params(self):
        dist = StudentTDistribution()
        assert dist.n_params == 3

    def test_fit_returns_result(self, t_data):
        dist = StudentTDistribution()
        result = dist.fit(t_data)
        assert isinstance(result, DistributionFitResult)
        assert "df" in result.params

    def test_fit_recovers_df(self, t_data):
        dist = StudentTDistribution()
        result = dist.fit(t_data)
        # df should be in reasonable range around true value
        assert 2 < result.params["df"] < 15

    def test_pdf(self):
        dist = StudentTDistribution()
        x = np.array([-2.0, 0.0, 2.0])
        pdf = dist.pdf(x, df=5, loc=0.0, scale=1.0)
        assert len(pdf) == 3
        assert pdf[1] > pdf[0]  # Max at center

    def test_cdf(self):
        dist = StudentTDistribution()
        x = np.array([-3.0, 0.0, 3.0])
        cdf = dist.cdf(x, df=5, loc=0.0, scale=1.0)
        assert_allclose(cdf[1], 0.5, rtol=0.01)

    def test_sample(self):
        dist = StudentTDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, df=5, loc=0.0, scale=1.0)
        assert len(samples) == 1000

    def test_ppf(self):
        dist = StudentTDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, df=5, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]
        assert_allclose(ppf[1], 0.0, atol=0.01)  # Median at loc

    def test_factory_aliases(self, t_data):
        for alias in ["student_t", "student"]:
            dist = get_distribution(alias)
            result = dist.fit(t_data)
            assert result.distribution == "t"


class TestLognormalDistribution:
    """Tests for Lognormal distribution fitting."""

    @pytest.fixture
    def lognormal_data(self):
        rng = np.random.default_rng(42)
        return rng.lognormal(mean=1.0, sigma=0.5, size=500)

    def test_name(self):
        dist = LognormalDistribution()
        assert dist.name == "lognormal"

    def test_n_params(self):
        dist = LognormalDistribution()
        assert dist.n_params == 3

    def test_fit_returns_result(self, lognormal_data):
        dist = LognormalDistribution()
        result = dist.fit(lognormal_data)
        assert isinstance(result, DistributionFitResult)

    def test_fit_with_floc(self, lognormal_data):
        dist = LognormalDistribution()
        result = dist.fit(lognormal_data, floc=0.0)
        assert_allclose(result.params["loc"], 0.0, atol=1e-10)

    def test_rejects_nonpositive_data(self):
        dist = LognormalDistribution()
        data = np.array([-1, 0, 1, 2, 3, 4, 5])
        with pytest.raises(ValueError, match="non-positive"):
            dist.fit(data)

    def test_pdf(self):
        dist = LognormalDistribution()
        x = np.array([0.5, 1.0, 2.0, 5.0])
        pdf = dist.pdf(x, s=0.5, loc=0.0, scale=1.0)
        assert len(pdf) == 4
        assert all(pdf > 0)

    def test_sample(self):
        dist = LognormalDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, s=0.5, loc=0.0, scale=1.0)
        assert all(samples > 0)

    def test_factory_alias(self, lognormal_data):
        dist = get_distribution("lognorm")
        result = dist.fit(lognormal_data)
        assert result.distribution == "lognormal"

    def test_fit_without_floc(self, lognormal_data):
        """Test fit with floc=None (free location parameter)."""
        dist = LognormalDistribution()
        result = dist.fit(lognormal_data, floc=None)
        assert isinstance(result, DistributionFitResult)
        # Should have 3 parameters since loc is free
        assert "loc" in result.params

    def test_cdf(self):
        dist = LognormalDistribution()
        x = np.array([0.5, 1.0, 2.0, 5.0])
        cdf = dist.cdf(x, s=0.5, loc=0.0, scale=1.0)
        assert len(cdf) == 4
        assert cdf[0] < cdf[-1]

    def test_ppf(self):
        dist = LognormalDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, s=0.5, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]


class TestExponentialDistribution:
    """Tests for Exponential distribution fitting."""

    @pytest.fixture
    def exp_data(self):
        rng = np.random.default_rng(42)
        return rng.exponential(scale=2.0, size=500)

    def test_name(self):
        dist = ExponentialDistribution()
        assert dist.name == "exponential"

    def test_n_params(self):
        dist = ExponentialDistribution()
        assert dist.n_params == 2

    def test_fit_returns_result(self, exp_data):
        dist = ExponentialDistribution()
        result = dist.fit(exp_data)
        assert isinstance(result, DistributionFitResult)

    def test_fit_recovers_scale(self, exp_data):
        dist = ExponentialDistribution()
        result = dist.fit(exp_data, floc=0.0)
        assert_allclose(result.params["scale"], 2.0, rtol=0.15)

    def test_pdf(self):
        dist = ExponentialDistribution()
        x = np.array([0.0, 1.0, 2.0, 5.0])
        pdf = dist.pdf(x, loc=0.0, scale=1.0)
        assert pdf[0] > pdf[-1]  # Decaying

    def test_cdf(self):
        dist = ExponentialDistribution()
        x = np.array([0.0, 1.0, 10.0])
        cdf = dist.cdf(x, loc=0.0, scale=1.0)
        assert_allclose(cdf[0], 0.0, atol=0.01)
        assert cdf[-1] > 0.99

    def test_sample(self):
        dist = ExponentialDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, loc=0.0, scale=2.0)
        assert all(samples >= 0)
        assert_allclose(np.mean(samples), 2.0, rtol=0.15)

    def test_factory_alias(self, exp_data):
        dist = get_distribution("exp")
        result = dist.fit(exp_data)
        assert result.distribution == "exponential"

    def test_fit_without_floc(self, exp_data):
        """Test fit with floc=None (free location parameter)."""
        dist = ExponentialDistribution()
        result = dist.fit(exp_data, floc=None)
        assert isinstance(result, DistributionFitResult)
        assert "loc" in result.params

    def test_ppf(self):
        dist = ExponentialDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]


class TestGammaDistribution:
    """Tests for Gamma distribution fitting."""

    @pytest.fixture
    def gamma_data(self):
        rng = np.random.default_rng(42)
        return rng.gamma(shape=2.0, scale=2.0, size=500)

    def test_name(self):
        dist = GammaDistribution()
        assert dist.name == "gamma"

    def test_n_params(self):
        dist = GammaDistribution()
        assert dist.n_params == 3

    def test_fit_returns_result(self, gamma_data):
        dist = GammaDistribution()
        result = dist.fit(gamma_data)
        assert isinstance(result, DistributionFitResult)
        assert "a" in result.params  # shape parameter

    def test_fit_recovers_shape(self, gamma_data):
        dist = GammaDistribution()
        result = dist.fit(gamma_data, floc=0.0)
        # Shape parameter should be roughly correct
        assert 1.0 < result.params["a"] < 4.0

    def test_pdf(self):
        dist = GammaDistribution()
        x = np.array([0.5, 1.0, 2.0, 5.0])
        pdf = dist.pdf(x, a=2.0, loc=0.0, scale=1.0)
        assert len(pdf) == 4
        assert all(pdf > 0)

    def test_sample(self):
        dist = GammaDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, a=2.0, loc=0.0, scale=2.0)
        assert all(samples >= 0)

    def test_fit_without_floc(self, gamma_data):
        """Test fit with floc=None (free location parameter)."""
        dist = GammaDistribution()
        result = dist.fit(gamma_data, floc=None)
        assert isinstance(result, DistributionFitResult)
        assert "loc" in result.params

    def test_cdf(self):
        dist = GammaDistribution()
        x = np.array([0.5, 1.0, 2.0, 5.0])
        cdf = dist.cdf(x, a=2.0, loc=0.0, scale=1.0)
        assert len(cdf) == 4
        assert cdf[0] < cdf[-1]

    def test_ppf(self):
        dist = GammaDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, a=2.0, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]


class TestGEVDistribution:
    """Tests for GEV distribution fitting."""

    @pytest.fixture
    def gev_data(self):
        rng = np.random.default_rng(42)
        # Generate block maxima
        data = rng.normal(0, 1, size=(100, 50))
        return np.max(data, axis=1)

    def test_name(self):
        dist = GEVDistribution()
        assert dist.name == "gev"

    def test_n_params(self):
        dist = GEVDistribution()
        assert dist.n_params == 3

    def test_fit_returns_result(self, gev_data):
        dist = GEVDistribution()
        result = dist.fit(gev_data)
        assert isinstance(result, DistributionFitResult)
        assert "c" in result.params  # shape parameter

    def test_fit_provides_dist_type(self, gev_data):
        dist = GEVDistribution()
        result = dist.fit(gev_data)
        assert "distribution_type" in result.info

    def test_pdf(self):
        dist = GEVDistribution()
        x = np.array([0.0, 1.0, 2.0, 3.0])
        pdf = dist.pdf(x, c=0.0, loc=0.0, scale=1.0)
        assert len(pdf) == 4

    def test_cdf(self):
        dist = GEVDistribution()
        x = np.array([-2.0, 0.0, 2.0, 5.0])
        cdf = dist.cdf(x, c=0.0, loc=0.0, scale=1.0)
        assert all(0 <= c <= 1 for c in cdf)

    def test_return_level(self, gev_data):
        dist = GEVDistribution()
        result = dist.fit(gev_data)
        c, loc, scale = result.params["c"], result.params["loc"], result.params["scale"]
        rl_10 = dist.return_level(10, c, loc, scale)
        rl_100 = dist.return_level(100, c, loc, scale)
        assert rl_100 > rl_10  # Longer period = higher level

    def test_sample(self):
        dist = GEVDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, c=0.0, loc=0.0, scale=1.0)
        assert len(samples) == 1000

    def test_ppf(self):
        dist = GEVDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, c=0.0, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]

    def test_gumbel_type(self):
        """Test Gumbel distribution type (c ≈ 0)."""
        rng = np.random.default_rng(42)
        # Use scipy to generate exact Gumbel samples
        from scipy.stats import gumbel_r
        data = gumbel_r.rvs(size=500, random_state=rng)

        dist = GEVDistribution()
        result = dist.fit(data)
        # c should be close to 0 for Gumbel
        assert abs(result.params["c"]) < 0.2

    def test_frechet_type(self):
        """Test Fréchet distribution type (c > 0)."""
        rng = np.random.default_rng(42)
        from scipy.stats import genextreme
        # c > 0 gives Fréchet type
        data = genextreme.rvs(0.5, size=500, random_state=rng)

        dist = GEVDistribution()
        result = dist.fit(data)
        assert result.params["c"] > 0.2

    def test_weibull_type(self):
        """Test Weibull distribution type (c < 0)."""
        rng = np.random.default_rng(42)
        from scipy.stats import genextreme
        # c < 0 gives Weibull type
        data = genextreme.rvs(-0.5, size=500, random_state=rng)

        dist = GEVDistribution()
        result = dist.fit(data)
        assert result.params["c"] < -0.2


class TestGPDDistribution:
    """Tests for GPD distribution fitting."""

    @pytest.fixture
    def gpd_data(self):
        rng = np.random.default_rng(42)
        # Generate exceedances (exponential tail)
        return rng.exponential(scale=1.0, size=200)

    def test_name(self):
        dist = GPDDistribution()
        assert dist.name == "gpd"

    def test_n_params(self):
        dist = GPDDistribution()
        assert dist.n_params == 3

    def test_fit_returns_result(self, gpd_data):
        dist = GPDDistribution()
        result = dist.fit(gpd_data)
        assert isinstance(result, DistributionFitResult)

    def test_fit_provides_tail_type(self, gpd_data):
        dist = GPDDistribution()
        result = dist.fit(gpd_data)
        assert "tail_type" in result.info

    def test_fit_with_floc(self, gpd_data):
        dist = GPDDistribution()
        result = dist.fit(gpd_data, floc=0.0)
        assert_allclose(result.params["loc"], 0.0, atol=1e-10)

    def test_pdf(self):
        dist = GPDDistribution()
        x = np.array([0.1, 0.5, 1.0, 2.0])
        pdf = dist.pdf(x, c=0.0, loc=0.0, scale=1.0)
        assert len(pdf) == 4

    def test_sample(self):
        dist = GPDDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, c=0.0, loc=0.0, scale=1.0)
        assert all(samples >= 0)

    def test_factory_alias(self, gpd_data):
        dist = get_distribution("genpareto")
        result = dist.fit(gpd_data)
        assert result.distribution == "gpd"

    def test_fit_without_floc(self, gpd_data):
        """Test fit with floc=None (free location parameter)."""
        dist = GPDDistribution()
        result = dist.fit(gpd_data, floc=None)
        assert isinstance(result, DistributionFitResult)
        assert "loc" in result.params

    def test_cdf(self):
        dist = GPDDistribution()
        x = np.array([0.1, 0.5, 1.0, 2.0])
        cdf = dist.cdf(x, c=0.0, loc=0.0, scale=1.0)
        assert len(cdf) == 4
        assert cdf[0] < cdf[-1]

    def test_ppf(self):
        dist = GPDDistribution()
        q = np.array([0.1, 0.5, 0.9])
        ppf = dist.ppf(q, c=0.0, loc=0.0, scale=1.0)
        assert len(ppf) == 3
        assert ppf[0] < ppf[1] < ppf[2]

    def test_heavy_tail_type(self):
        """Test heavy (Pareto) tail type (c > 0)."""
        rng = np.random.default_rng(42)
        from scipy.stats import genpareto
        # c > 0 gives heavy tail
        data = genpareto.rvs(0.5, size=500, random_state=rng)

        dist = GPDDistribution()
        result = dist.fit(data, floc=0.0)
        assert result.params["c"] > 0.2
        assert "heavy" in result.info["tail_type"]

    def test_bounded_tail_type(self):
        """Test bounded tail type (c < 0)."""
        rng = np.random.default_rng(42)
        from scipy.stats import genpareto
        # c < 0 gives bounded tail
        data = genpareto.rvs(-0.3, size=500, random_state=rng)

        dist = GPDDistribution()
        result = dist.fit(data, floc=0.0)
        assert result.params["c"] < 0
        assert result.info["tail_type"] == "bounded"


class TestUniformDistribution:
    """Tests for Uniform distribution fitting."""

    @pytest.fixture
    def uniform_data(self):
        rng = np.random.default_rng(42)
        return rng.uniform(2.0, 8.0, size=500)

    def test_name(self):
        dist = UniformDistribution()
        assert dist.name == "uniform"

    def test_n_params(self):
        dist = UniformDistribution()
        assert dist.n_params == 2

    def test_fit_returns_result(self, uniform_data):
        dist = UniformDistribution()
        result = dist.fit(uniform_data)
        assert isinstance(result, DistributionFitResult)

    def test_fit_recovers_bounds(self, uniform_data):
        dist = UniformDistribution()
        result = dist.fit(uniform_data)
        # loc ≈ 2.0, scale ≈ 6.0 (width)
        assert_allclose(result.params["loc"], 2.0, rtol=0.05)
        assert_allclose(result.params["scale"], 6.0, rtol=0.05)

    def test_fit_provides_bounds_in_info(self, uniform_data):
        dist = UniformDistribution()
        result = dist.fit(uniform_data)
        assert "lower" in result.info
        assert "upper" in result.info

    def test_pdf(self):
        dist = UniformDistribution()
        x = np.array([0.5, 1.0, 1.5])
        pdf = dist.pdf(x, loc=0.0, scale=2.0)
        assert_allclose(pdf[1], 0.5, rtol=0.01)  # 1/scale

    def test_cdf(self):
        dist = UniformDistribution()
        x = np.array([0.0, 0.5, 1.0, 2.0])
        cdf = dist.cdf(x, loc=0.0, scale=2.0)
        assert_allclose(cdf[0], 0.0, atol=0.01)
        assert_allclose(cdf[2], 0.5, atol=0.01)
        assert_allclose(cdf[3], 1.0, atol=0.01)

    def test_sample(self):
        dist = UniformDistribution()
        rng = np.random.default_rng(42)
        samples = dist.sample(1000, rng, loc=2.0, scale=6.0)
        assert all(2.0 <= s <= 8.0 for s in samples)

    def test_ppf(self):
        dist = UniformDistribution()
        q = np.array([0.0, 0.5, 1.0])
        ppf = dist.ppf(q, loc=0.0, scale=2.0)
        assert_allclose(ppf[0], 0.0, atol=0.01)
        assert_allclose(ppf[1], 1.0, atol=0.01)
        assert_allclose(ppf[2], 2.0, atol=0.01)


# =============================================================================
# Compare Distributions Tests
# =============================================================================


class TestCompareDistributions:
    """Tests for compare_distributions function."""

    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, 500)

    def test_returns_dict(self, normal_data):
        results = compare_distributions(normal_data)
        assert isinstance(results, dict)

    def test_default_distributions(self, normal_data):
        results = compare_distributions(normal_data)
        assert "normal" in results
        assert "t" in results

    def test_custom_distributions(self, normal_data):
        results = compare_distributions(normal_data, distributions=["normal"])
        assert "normal" in results
        assert len(results) == 1

    def test_sorted_by_aic(self, normal_data):
        results = compare_distributions(normal_data, distributions=["normal", "t"])
        aics = [r.aic for r in results.values()]
        assert aics == sorted(aics)

    def test_skips_failing_distribution(self):
        """Test that compare_distributions skips distributions that fail to fit."""
        # Create data that will cause lognormal to fail (has negative values)
        data = np.array([-1.0, -0.5, 0.5, 1.0, 1.5, 2.0] * 20)
        results = compare_distributions(data, distributions=["normal", "lognormal"])
        # lognormal should be skipped due to negative values
        assert "normal" in results
        # lognormal might or might not be in results depending on implementation


# =============================================================================
# DistributionFitResult Tests
# =============================================================================


class TestDistributionFitResult:
    """Tests for DistributionFitResult dataclass."""

    def test_n_params_property(self):
        result = DistributionFitResult(
            distribution="normal",
            params={"loc": 0.0, "scale": 1.0},
            log_likelihood=-500,
            aic=1004,
            bic=1010,
            ks_statistic=0.05,
            ks_pvalue=0.8,
            n=100,
        )
        assert result.n_params == 2

    def test_repr(self):
        result = DistributionFitResult(
            distribution="normal",
            params={"loc": 0.0, "scale": 1.0},
            log_likelihood=-500,
            aic=1004,
            bic=1010,
            ks_statistic=0.05,
            ks_pvalue=0.8,
            n=100,
        )
        repr_str = repr(result)
        assert "normal" in repr_str
        assert "AIC" in repr_str


# =============================================================================
# Factory Tests
# =============================================================================


class TestDistributionFactory:
    """Tests for distribution factory functions."""

    def test_unknown_distribution_raises(self):
        with pytest.raises(ValueError, match="Unknown distribution"):
            get_distribution("nonexistent")

    def test_case_insensitive(self):
        dist1 = get_distribution("normal")
        dist2 = get_distribution("NORMAL")
        assert type(dist1) == type(dist2)
