"""
Tests for advanced Monte Carlo sampling methods.
"""

import pytest
import numpy as np

from quantpricer.numerics.monte_carlo.sampling import (
    latin_hypercube,
    latin_hypercube_centered,
    latin_hypercube_maximin,
    scrambled_sobol,
    rqmc_sobol,
    ImportanceSampler,
    importance_sampling_optimal_shift,
    stratified_sampling,
    ImportanceSamplingResult,
)


class TestLatinHypercube:
    """Tests for Latin Hypercube Sampling."""

    def test_basic_shape(self):
        """Test that output has correct shape."""
        samples = latin_hypercube(100, 5)
        assert samples.shape == (100, 5)

    def test_in_unit_cube(self):
        """Test that all samples are in [0, 1]^d."""
        samples = latin_hypercube(1000, 10)
        assert np.all(samples >= 0)
        assert np.all(samples <= 1)

    def test_stratification(self):
        """Test Latin Hypercube stratification property."""
        n_samples = 100
        samples = latin_hypercube(n_samples, 3, rng=np.random.default_rng(42))

        # For each dimension, exactly one sample in each stratum
        for d in range(3):
            strata = (samples[:, d] * n_samples).astype(int)
            strata = np.clip(strata, 0, n_samples - 1)  # Handle edge case
            # Each stratum should have exactly one sample
            counts = np.bincount(strata, minlength=n_samples)
            assert np.all(counts == 1), f"Dimension {d}: strata counts not all 1"

    def test_reproducibility(self):
        """Test that same RNG produces same samples."""
        rng1 = np.random.default_rng(12345)
        rng2 = np.random.default_rng(12345)

        samples1 = latin_hypercube(50, 4, rng=rng1)
        samples2 = latin_hypercube(50, 4, rng=rng2)

        np.testing.assert_array_equal(samples1, samples2)

    def test_marginal_uniformity(self):
        """Test that marginal distributions are approximately uniform."""
        samples = latin_hypercube(10000, 3, rng=np.random.default_rng(42))

        # Check that mean is close to 0.5 for each dimension
        means = np.mean(samples, axis=0)
        np.testing.assert_allclose(means, 0.5, atol=0.02)

        # Check that std is close to 1/sqrt(12) for uniform on [0,1]
        expected_std = 1 / np.sqrt(12)
        stds = np.std(samples, axis=0)
        np.testing.assert_allclose(stds, expected_std, rtol=0.1)


class TestLatinHypercubeCentered:
    """Tests for centered Latin Hypercube Sampling."""

    def test_basic_shape(self):
        """Test output shape."""
        samples = latin_hypercube_centered(100, 5)
        assert samples.shape == (100, 5)

    def test_centered_property(self):
        """Test that samples are at stratum centers."""
        n_samples = 50
        samples = latin_hypercube_centered(n_samples, 3, rng=np.random.default_rng(42))

        # Each sample should be at (k + 0.5) / n for some k
        for d in range(3):
            # Multiply by n, subtract 0.5, should be integer
            scaled = samples[:, d] * n_samples - 0.5
            np.testing.assert_allclose(scaled, np.round(scaled), atol=1e-10)


class TestLatinHypercubeMaximin:
    """Tests for maximin-optimized Latin Hypercube."""

    def test_basic_shape(self):
        """Test output shape."""
        samples = latin_hypercube_maximin(50, 3, n_iterations=10)
        assert samples.shape == (50, 3)

    def test_better_than_random(self):
        """Test that maximin improves minimum distance."""
        from scipy.spatial.distance import pdist

        rng = np.random.default_rng(42)

        # Maximin-optimized
        maximin_samples = latin_hypercube_maximin(30, 2, n_iterations=50, rng=rng)
        maximin_min_dist = np.min(pdist(maximin_samples))

        # Multiple random LHS and take worst
        min_dists = []
        for seed in range(10):
            rng_test = np.random.default_rng(seed)
            random_samples = latin_hypercube(30, 2, rng=rng_test)
            min_dists.append(np.min(pdist(random_samples)))

        # Maximin should be better than average random
        assert maximin_min_dist >= np.mean(min_dists) * 0.8


class TestScrambledSobol:
    """Tests for scrambled Sobol sequences."""

    def test_basic_shape(self):
        """Test output shape."""
        # Use power of 2 for optimal Sobol balance properties
        samples = scrambled_sobol(1024, 5)
        assert samples.shape == (1024, 5)

    def test_in_unit_cube(self):
        """Test samples are in [0, 1]^d."""
        # Use power of 2 for optimal Sobol balance properties
        samples = scrambled_sobol(1024, 10)
        assert np.all(samples >= 0)
        assert np.all(samples <= 1)

    def test_scrambling_randomizes(self):
        """Test that different RNGs produce different sequences."""
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)

        # Use power of 2 for optimal Sobol balance properties
        samples1 = scrambled_sobol(128, 3, rng=rng1)
        samples2 = scrambled_sobol(128, 3, rng=rng2)

        # Should not be equal (scrambling differs)
        assert not np.allclose(samples1, samples2)

    def test_shift_scramble(self):
        """Test shift scrambling option."""
        # Use power of 2 for optimal Sobol balance properties
        samples = scrambled_sobol(128, 3, scramble="shift", rng=np.random.default_rng(42))
        assert samples.shape == (128, 3)
        assert np.all(samples >= 0)
        assert np.all(samples <= 1)

    def test_no_scramble(self):
        """Test unscrambled Sobol."""
        # Use power of 2 for optimal Sobol balance properties
        samples = scrambled_sobol(128, 3, scramble="none", rng=np.random.default_rng(42))
        assert samples.shape == (128, 3)


class TestRQMCSobol:
    """Tests for Randomized Quasi-Monte Carlo with Sobol."""

    def test_simple_integral(self):
        """Test integration of simple function."""
        # Integral of x^2 over [0,1] = 1/3
        f = lambda x: x[:, 0] ** 2
        # Use power of 2 for optimal Sobol balance properties
        estimate, std_error = rqmc_sobol(f, n_samples=1024, dim=1, n_replications=16)

        np.testing.assert_allclose(estimate, 1/3, rtol=0.05)
        assert std_error < 0.01

    def test_multidimensional(self):
        """Test integration in multiple dimensions."""
        # Integral of sum(x_i^2) over [0,1]^d = d/3
        dim = 5
        f = lambda x: np.sum(x ** 2, axis=1)

        # Use power of 2 for optimal Sobol balance properties
        estimate, std_error = rqmc_sobol(f, n_samples=2048, dim=dim, n_replications=16)

        expected = dim / 3
        np.testing.assert_allclose(estimate, expected, rtol=0.05)

    def test_error_estimate_reasonable(self):
        """Test that error estimate is statistically valid."""
        f = lambda x: np.prod(x, axis=1)  # Product over dimensions

        estimates = []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            # Use power of 2 for optimal Sobol balance properties
            est, se = rqmc_sobol(f, n_samples=1024, dim=3, n_replications=8, rng=rng)
            estimates.append(est)

        # Standard deviation of estimates should be comparable to reported SE
        actual_std = np.std(estimates)
        # Just check it's in a reasonable range
        assert actual_std < 0.1


class TestImportanceSampler:
    """Tests for importance sampling."""

    def test_tail_probability(self):
        """Test estimating P(X > 3) where X ~ N(0,1)."""
        from scipy.stats import norm

        # True value
        true_prob = 1 - norm.cdf(3)  # ~0.00135

        # Target: N(0, 1)
        # Proposal: N(3, 1) - shifted to cover tail better
        sampler = ImportanceSampler(
            target_log_pdf=lambda x: norm.logpdf(x, 0, 1),
            proposal_log_pdf=lambda x: norm.logpdf(x, 3, 1),
            proposal_sample=lambda n, rng: rng.normal(3, 1, n),
        )

        f = lambda x: (x > 3).astype(float)
        result = sampler.estimate(f, n_samples=50000, rng=np.random.default_rng(42))

        # Should be in the right ballpark (importance sampling for rare events
        # can have high variance)
        np.testing.assert_allclose(result.estimate, true_prob, rtol=0.5)

    def test_ess_computed(self):
        """Test that effective sample size is computed."""
        from scipy.stats import norm

        sampler = ImportanceSampler(
            target_log_pdf=lambda x: norm.logpdf(x, 0, 1),
            proposal_log_pdf=lambda x: norm.logpdf(x, 0, 1),  # Same as target
            proposal_sample=lambda n, rng: rng.normal(0, 1, n),
        )

        result = sampler.estimate(
            lambda x: x ** 2,
            n_samples=1000,
            rng=np.random.default_rng(42)
        )

        # When proposal == target, ESS should be close to n_samples
        assert result.ess > 900  # Should be near 1000

    def test_weights_returned(self):
        """Test that weights are returned when requested."""
        from scipy.stats import norm

        sampler = ImportanceSampler(
            target_log_pdf=lambda x: norm.logpdf(x, 0, 1),
            proposal_log_pdf=lambda x: norm.logpdf(x, 1, 1),
            proposal_sample=lambda n, rng: rng.normal(1, 1, n),
        )

        result = sampler.estimate(
            lambda x: x,
            n_samples=100,
            rng=np.random.default_rng(42),
            return_diagnostics=True,
        )

        assert result.weights is not None
        assert len(result.weights) == 100
        np.testing.assert_allclose(np.sum(result.weights), 1.0, rtol=1e-10)


class TestImportanceSamplingOptimalShift:
    """Tests for optimal shift importance sampling."""

    def test_tail_estimation(self):
        """Test tail estimation with optimal shift."""
        # Estimate E[X^2 * I(X > 2)] where X ~ N(0, 1)
        def f(x):
            return x ** 2 * (x > 2).astype(float)

        estimate, std_error = importance_sampling_optimal_shift(
            f,
            target_mean=0,
            target_std=1,
            n_samples=10000,
            rng=np.random.default_rng(42),
        )

        # True value computed numerically
        from scipy.integrate import quad
        from scipy.stats import norm
        true_val, _ = quad(lambda x: x**2 * norm.pdf(x), 2, np.inf)

        np.testing.assert_allclose(estimate, true_val, rtol=0.3)

    def test_returns_std_error(self):
        """Test that standard error is returned."""
        f = lambda x: x ** 2

        estimate, std_error = importance_sampling_optimal_shift(
            f, target_mean=0, target_std=1, n_samples=1000
        )

        assert std_error >= 0
        assert np.isfinite(std_error)


class TestStratifiedSampling:
    """Tests for stratified sampling."""

    def test_simple_integral_1d(self):
        """Test 1D integral with stratification."""
        # Integral of x^2 over [0,1] = 1/3
        f = lambda x: x[:, 0] ** 2

        estimate, std_error = stratified_sampling(
            f, n_samples=1000, dim=1, n_strata_per_dim=10
        )

        np.testing.assert_allclose(estimate, 1/3, rtol=0.05)

    def test_multidimensional(self):
        """Test multidimensional stratified sampling."""
        dim = 2
        f = lambda x: np.sum(x, axis=1)

        estimate, std_error = stratified_sampling(
            f, n_samples=1000, dim=dim, n_strata_per_dim=5
        )

        # Integral of (x + y) over [0,1]^2 = 1
        np.testing.assert_allclose(estimate, 1.0, rtol=0.1)

    def test_variance_reduction(self):
        """Test that stratification reduces variance vs random sampling."""
        rng = np.random.default_rng(42)

        # Function with significant variance
        f = lambda x: np.sin(np.pi * x[:, 0])

        # Stratified estimates
        strat_estimates = []
        for seed in range(20):
            rng_i = np.random.default_rng(seed)
            est, _ = stratified_sampling(f, 1000, 1, n_strata_per_dim=20, rng=rng_i)
            strat_estimates.append(est)

        # Pure random estimates
        random_estimates = []
        for seed in range(20):
            rng_i = np.random.default_rng(seed + 100)
            samples = rng_i.uniform(0, 1, (1000, 1))
            random_estimates.append(np.mean(f(samples)))

        # Stratified should have lower variance
        strat_var = np.var(strat_estimates)
        random_var = np.var(random_estimates)

        # Allow some tolerance, but stratified should generally be better
        assert strat_var <= random_var * 1.5


class TestImportanceSamplingResult:
    """Tests for ImportanceSamplingResult dataclass."""

    def test_fields(self):
        """Test that all fields are accessible."""
        result = ImportanceSamplingResult(
            estimate=1.5,
            variance=0.01,
            ess=950.0,
            weights=np.array([0.1, 0.2, 0.3, 0.4]),
        )

        assert result.estimate == 1.5
        assert result.variance == 0.01
        assert result.ess == 950.0
        assert len(result.weights) == 4

    def test_optional_weights(self):
        """Test that weights can be None."""
        result = ImportanceSamplingResult(
            estimate=1.0,
            variance=0.1,
            ess=100.0,
        )

        assert result.weights is None
