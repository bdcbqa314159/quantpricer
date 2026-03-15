"""
Tests for Monte Carlo path generators.

Covers: GBMPathGenerator, HestonPathGenerator, MultiAssetGBMPathGenerator,
SABRPathGenerator from quantpricer.numerics.monte_carlo.generators.
"""

import pytest
import numpy as np

from quantpricer.numerics.monte_carlo.generators import (
    GBMPathGenerator,
    HestonPathGenerator,
    MultiAssetGBMPathGenerator,
    SABRPathGenerator,
)
from quantpricer.numerics.monte_carlo.factory import (
    get_path_generator,
    get_available_path_generators,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def rng():
    """Fixed-seed random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def gbm_gen():
    """Standard GBM generator."""
    return GBMPathGenerator(spot=100.0, r=0.05, sigma=0.2, q=0.02)


@pytest.fixture
def heston_gen():
    """Standard Heston generator (Feller satisfied)."""
    return HestonPathGenerator(
        spot=100.0, r=0.05, q=0.0, v0=0.04, kappa=2.0, theta=0.04,
        xi=0.3, rho=-0.7,
    )


@pytest.fixture
def sabr_gen():
    """Standard SABR generator."""
    return SABRPathGenerator(
        forward=0.05, sigma0=0.30, alpha=0.40, beta=0.5, rho=-0.30,
    )


# =============================================================================
# GBMPathGenerator Tests
# =============================================================================


class TestGBMPathGenerator:
    """Tests for Geometric Brownian Motion path generator."""

    def test_properties(self, gbm_gen):
        assert gbm_gen.dynamics_type == "gbm"
        assert gbm_gen.spot == 100.0

    def test_generate_shape(self, gbm_gen, rng):
        paths = gbm_gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)
        assert paths.paths.shape == (1000, 51)
        assert len(paths.times) == 51
        np.testing.assert_allclose(paths.times[0], 0.0)
        np.testing.assert_allclose(paths.times[-1], 1.0)

    def test_generate_starts_at_spot(self, gbm_gen, rng):
        paths = gbm_gen.generate(T=1.0, n_paths=500, n_steps=10, rng=rng)
        np.testing.assert_allclose(paths.paths[:, 0], 100.0)

    def test_generate_positive_paths(self, gbm_gen, rng):
        paths = gbm_gen.generate(T=1.0, n_paths=10000, n_steps=100, rng=rng)
        assert np.all(paths.paths > 0)

    def test_generate_mean_convergence(self, rng):
        """E[S(T)] = S(0)*exp((r-q)*T) under risk-neutral measure."""
        gen = GBMPathGenerator(spot=100.0, r=0.05, sigma=0.2, q=0.02)
        paths = gen.generate(T=1.0, n_paths=50000, n_steps=100, rng=rng)
        terminal = paths.paths[:, -1]
        expected_mean = 100.0 * np.exp((0.05 - 0.02) * 1.0)
        np.testing.assert_allclose(np.mean(terminal), expected_mean, rtol=0.02)

    def test_generate_antithetic(self, gbm_gen, rng):
        paths = gbm_gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng, antithetic=True)
        assert paths.paths.shape == (1000, 51)
        assert paths.config.antithetic is True

    def test_generate_antithetic_odd_paths(self, gbm_gen, rng):
        """Antithetic with odd number of paths should still work."""
        paths = gbm_gen.generate(T=1.0, n_paths=101, n_steps=50, rng=rng, antithetic=True)
        assert paths.paths.shape == (101, 51)

    def test_generate_antithetic_variance_reduction(self, rng):
        """Antithetic variates should reduce variance."""
        gen = GBMPathGenerator(spot=100.0, r=0.05, sigma=0.2)
        n_paths = 20000
        n_steps = 100

        rng1 = np.random.default_rng(42)
        paths_std = gen.generate(T=1.0, n_paths=n_paths, n_steps=n_steps, rng=rng1)
        var_std = np.var(paths_std.paths[:, -1])

        rng2 = np.random.default_rng(42)
        paths_anti = gen.generate(T=1.0, n_paths=n_paths, n_steps=n_steps, rng=rng2, antithetic=True)
        var_anti = np.var(paths_anti.paths[:, -1])

        # Antithetic should generally reduce variance
        assert var_anti < var_std * 1.1  # Allow small margin

    def test_generate_terminal_shape(self, gbm_gen, rng):
        terminal = gbm_gen.generate_terminal(T=1.0, n_paths=5000, rng=rng)
        assert terminal.shape == (5000,)

    def test_generate_terminal_positive(self, gbm_gen, rng):
        terminal = gbm_gen.generate_terminal(T=1.0, n_paths=5000, rng=rng)
        assert np.all(terminal > 0)

    def test_generate_terminal_mean_convergence(self, rng):
        gen = GBMPathGenerator(spot=100.0, r=0.05, sigma=0.2, q=0.0)
        terminal = gen.generate_terminal(T=1.0, n_paths=100000, rng=rng)
        expected = 100.0 * np.exp(0.05 * 1.0)
        np.testing.assert_allclose(np.mean(terminal), expected, rtol=0.01)

    def test_generate_terminal_antithetic(self, gbm_gen, rng):
        terminal = gbm_gen.generate_terminal(T=1.0, n_paths=1000, rng=rng, antithetic=True)
        assert terminal.shape == (1000,)

    def test_generate_terminal_antithetic_odd(self, gbm_gen, rng):
        terminal = gbm_gen.generate_terminal(T=1.0, n_paths=101, rng=rng, antithetic=True)
        assert terminal.shape == (101,)

    def test_reproducibility(self, gbm_gen):
        """Same seed should give same paths."""
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        paths1 = gbm_gen.generate(T=1.0, n_paths=100, n_steps=20, rng=rng1)
        paths2 = gbm_gen.generate(T=1.0, n_paths=100, n_steps=20, rng=rng2)
        np.testing.assert_array_equal(paths1.paths, paths2.paths)

    def test_simulation_config(self, gbm_gen, rng):
        paths = gbm_gen.generate(T=1.0, n_paths=500, n_steps=25, rng=rng)
        assert paths.config.n_paths == 500
        assert paths.config.n_steps == 25
        assert paths.model_name == "GBM"
        assert paths.spot == 100.0

    def test_zero_volatility(self, rng):
        """With sigma=0, paths should follow deterministic drift."""
        gen = GBMPathGenerator(spot=100.0, r=0.05, sigma=0.0, q=0.0)
        paths = gen.generate(T=1.0, n_paths=10, n_steps=100, rng=rng)
        expected_terminal = 100.0 * np.exp(0.05)
        np.testing.assert_allclose(paths.paths[:, -1], expected_terminal, rtol=1e-10)

    def test_high_volatility(self, rng):
        """High vol should still produce valid positive paths."""
        gen = GBMPathGenerator(spot=100.0, r=0.0, sigma=1.0)
        paths = gen.generate(T=1.0, n_paths=1000, n_steps=252, rng=rng)
        assert np.all(paths.paths > 0)


# =============================================================================
# HestonPathGenerator Tests
# =============================================================================


class TestHestonPathGenerator:
    """Tests for Heston stochastic volatility path generator."""

    def test_properties(self, heston_gen):
        assert heston_gen.dynamics_type == "heston"
        assert heston_gen.spot == 100.0

    def test_feller_condition_satisfied(self, heston_gen):
        """2*kappa*theta = 0.16 > xi^2 = 0.09."""
        assert heston_gen.feller_satisfied is True

    def test_feller_condition_violated(self):
        gen = HestonPathGenerator(
            spot=100.0, r=0.05, v0=0.04, kappa=0.5, theta=0.04,
            xi=0.5, rho=-0.7,
        )
        # 2*0.5*0.04 = 0.04 < 0.5^2 = 0.25
        assert gen.feller_satisfied is False

    def test_generate_shape(self, heston_gen, rng):
        paths = heston_gen.generate(T=1.0, n_paths=500, n_steps=50, rng=rng)
        assert paths.paths.shape == (500, 51)
        assert len(paths.times) == 51

    def test_generate_starts_at_spot(self, heston_gen, rng):
        paths = heston_gen.generate(T=1.0, n_paths=100, n_steps=10, rng=rng)
        np.testing.assert_allclose(paths.paths[:, 0], 100.0)

    def test_generate_positive_paths(self, heston_gen, rng):
        paths = heston_gen.generate(T=1.0, n_paths=5000, n_steps=100, rng=rng)
        assert np.all(paths.paths > 0)

    def test_variance_paths_in_metadata(self, heston_gen, rng):
        result = heston_gen.generate(T=1.0, n_paths=500, n_steps=50, rng=rng)
        assert "variance_paths" in result.metadata
        var_paths = result.metadata["variance_paths"]
        assert var_paths.shape == (500, 51)

    def test_variance_starts_at_v0(self, heston_gen, rng):
        result = heston_gen.generate(T=1.0, n_paths=100, n_steps=10, rng=rng)
        np.testing.assert_allclose(result.metadata["variance_paths"][:, 0], 0.04)

    def test_variance_non_negative(self, heston_gen, rng):
        result = heston_gen.generate(T=1.0, n_paths=2000, n_steps=100, rng=rng)
        assert np.all(result.metadata["variance_paths"] >= 0)

    def test_mean_convergence(self, rng):
        """Under risk-neutral measure, E[S(T)] = S(0)*exp(r*T)."""
        gen = HestonPathGenerator(
            spot=100.0, r=0.05, q=0.0, v0=0.04, kappa=2.0, theta=0.04,
            xi=0.3, rho=-0.7,
        )
        paths = gen.generate(T=1.0, n_paths=30000, n_steps=200, rng=rng)
        expected = 100.0 * np.exp(0.05)
        actual = np.mean(paths.paths[:, -1])
        np.testing.assert_allclose(actual, expected, rtol=0.05)

    def test_generate_terminal(self, heston_gen, rng):
        terminal = heston_gen.generate_terminal(T=1.0, n_paths=500, rng=rng)
        assert terminal.shape == (500,)
        assert np.all(terminal > 0)

    def test_simulation_config(self, heston_gen, rng):
        paths = heston_gen.generate(T=1.0, n_paths=100, n_steps=25, rng=rng)
        assert paths.model_name == "Heston"
        assert paths.config.n_paths == 100
        assert paths.config.n_steps == 25

    def test_negative_correlation(self, rng):
        """Negative rho produces leverage effect (vol increases when price drops)."""
        gen = HestonPathGenerator(
            spot=100.0, r=0.0, v0=0.04, kappa=2.0, theta=0.04,
            xi=0.3, rho=-0.9,
        )
        paths = gen.generate(T=0.5, n_paths=10000, n_steps=100, rng=rng)
        # Paths should still be valid
        assert np.all(paths.paths > 0)

    def test_zero_correlation(self, rng):
        gen = HestonPathGenerator(
            spot=100.0, r=0.05, v0=0.04, kappa=2.0, theta=0.04,
            xi=0.3, rho=0.0,
        )
        paths = gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)
        assert paths.paths.shape == (1000, 51)

    def test_mean_reversion_of_variance(self, rng):
        """Variance should mean-revert toward theta."""
        gen = HestonPathGenerator(
            spot=100.0, r=0.0, v0=0.10, kappa=5.0, theta=0.04,
            xi=0.2, rho=-0.5,
        )
        paths = gen.generate(T=2.0, n_paths=5000, n_steps=400, rng=rng)
        var_terminal = paths.metadata["variance_paths"][:, -1]
        # Mean of terminal variance should be close to theta=0.04
        np.testing.assert_allclose(np.mean(var_terminal), 0.04, atol=0.015)


# =============================================================================
# MultiAssetGBMPathGenerator Tests
# =============================================================================


class TestMultiAssetGBMPathGenerator:
    """Tests for correlated multi-asset GBM path generator."""

    @pytest.fixture
    def two_asset_gen(self):
        spots = np.array([100.0, 200.0])
        sigmas = np.array([0.2, 0.3])
        corr = np.array([[1.0, 0.5], [0.5, 1.0]])
        return MultiAssetGBMPathGenerator(
            spots=spots, r=0.05, sigmas=sigmas, correlation=corr,
        )

    @pytest.fixture
    def three_asset_gen(self):
        spots = np.array([100.0, 150.0, 200.0])
        sigmas = np.array([0.2, 0.25, 0.3])
        corr = np.array([
            [1.0, 0.5, 0.3],
            [0.5, 1.0, 0.4],
            [0.3, 0.4, 1.0],
        ])
        return MultiAssetGBMPathGenerator(
            spots=spots, r=0.05, sigmas=sigmas, correlation=corr,
        )

    def test_properties(self, two_asset_gen):
        assert two_asset_gen.dynamics_type == "multi_asset_gbm"
        np.testing.assert_array_equal(two_asset_gen.spot, [100.0, 200.0])

    def test_generate_shape_2d(self, two_asset_gen, rng):
        paths = two_asset_gen.generate(T=1.0, n_paths=500, n_steps=50, rng=rng)
        assert paths.paths.shape == (500, 51, 2)

    def test_generate_shape_3d(self, three_asset_gen, rng):
        paths = three_asset_gen.generate(T=1.0, n_paths=300, n_steps=25, rng=rng)
        assert paths.paths.shape == (300, 26, 3)

    def test_generate_starts_at_spots(self, two_asset_gen, rng):
        paths = two_asset_gen.generate(T=1.0, n_paths=100, n_steps=10, rng=rng)
        np.testing.assert_allclose(paths.paths[:, 0, 0], 100.0)
        np.testing.assert_allclose(paths.paths[:, 0, 1], 200.0)

    def test_generate_positive_paths(self, two_asset_gen, rng):
        paths = two_asset_gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)
        assert np.all(paths.paths > 0)

    def test_mean_convergence_per_asset(self, rng):
        """Each asset mean should converge to S_i * exp((r-q_i)*T)."""
        spots = np.array([100.0, 200.0])
        q = np.array([0.01, 0.02])
        gen = MultiAssetGBMPathGenerator(
            spots=spots, r=0.05, sigmas=np.array([0.2, 0.3]),
            correlation=np.eye(2), q=q,
        )
        paths = gen.generate(T=1.0, n_paths=50000, n_steps=100, rng=rng)
        for i in range(2):
            expected = spots[i] * np.exp((0.05 - q[i]) * 1.0)
            actual = np.mean(paths.paths[:, -1, i])
            np.testing.assert_allclose(actual, expected, rtol=0.02)

    def test_correlation_preserved(self, rng):
        """Terminal log-returns should reflect input correlation."""
        rho_target = 0.8
        spots = np.array([100.0, 100.0])
        corr = np.array([[1.0, rho_target], [rho_target, 1.0]])
        gen = MultiAssetGBMPathGenerator(
            spots=spots, r=0.0, sigmas=np.array([0.2, 0.2]),
            correlation=corr,
        )
        paths = gen.generate(T=1.0, n_paths=50000, n_steps=1, rng=rng)
        log_ret1 = np.log(paths.paths[:, -1, 0] / paths.paths[:, 0, 0])
        log_ret2 = np.log(paths.paths[:, -1, 1] / paths.paths[:, 0, 1])
        empirical_corr = np.corrcoef(log_ret1, log_ret2)[0, 1]
        np.testing.assert_allclose(empirical_corr, rho_target, atol=0.05)

    def test_uncorrelated_assets(self, rng):
        spots = np.array([100.0, 100.0])
        gen = MultiAssetGBMPathGenerator(
            spots=spots, r=0.0, sigmas=np.array([0.2, 0.3]),
            correlation=np.eye(2),
        )
        paths = gen.generate(T=1.0, n_paths=50000, n_steps=1, rng=rng)
        log_ret1 = np.log(paths.paths[:, -1, 0] / paths.paths[:, 0, 0])
        log_ret2 = np.log(paths.paths[:, -1, 1] / paths.paths[:, 0, 1])
        empirical_corr = np.corrcoef(log_ret1, log_ret2)[0, 1]
        np.testing.assert_allclose(empirical_corr, 0.0, atol=0.03)

    def test_generate_terminal_shape(self, two_asset_gen, rng):
        terminal = two_asset_gen.generate_terminal(T=1.0, n_paths=1000, rng=rng)
        assert terminal.shape == (1000, 2)

    def test_generate_terminal_positive(self, two_asset_gen, rng):
        terminal = two_asset_gen.generate_terminal(T=1.0, n_paths=1000, rng=rng)
        assert np.all(terminal > 0)

    def test_dividend_yields(self, rng):
        """Dividend yields should reduce expected growth."""
        spots = np.array([100.0])
        q = np.array([0.05])
        gen = MultiAssetGBMPathGenerator(
            spots=spots, r=0.05, sigmas=np.array([0.2]),
            correlation=np.array([[1.0]]), q=q,
        )
        terminal = gen.generate_terminal(T=1.0, n_paths=50000, rng=rng)
        # r - q = 0 => E[S(T)] ≈ S(0) = 100
        np.testing.assert_allclose(np.mean(terminal[:, 0]), 100.0, rtol=0.02)

    def test_simulation_config(self, two_asset_gen, rng):
        paths = two_asset_gen.generate(T=1.0, n_paths=100, n_steps=10, rng=rng)
        assert paths.model_name == "MultiAssetGBM"
        assert paths.config.n_paths == 100


# =============================================================================
# SABRPathGenerator Tests
# =============================================================================


class TestSABRPathGenerator:
    """Tests for SABR stochastic volatility path generator."""

    def test_properties(self, sabr_gen):
        assert sabr_gen.spot == 0.05
        assert sabr_gen.forward == 0.05

    def test_generate_shape(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=1000, n_steps=100, rng=rng)
        assert paths.paths.shape == (1000, 101)
        assert len(paths.times) == 101

    def test_generate_starts_at_forward(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=500, n_steps=50, rng=rng)
        np.testing.assert_allclose(paths.paths[:, 0], 0.05)

    def test_generate_non_negative_paths(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=5000, n_steps=200, rng=rng)
        assert np.all(paths.paths >= 0)

    def test_mean_close_to_forward(self, rng):
        """Under SABR martingale dynamics, E[F(T)] = F(0)."""
        gen = SABRPathGenerator(
            forward=0.05, sigma0=0.3, alpha=0.2, beta=0.5, rho=0.0,
        )
        paths = gen.generate(T=0.5, n_paths=30000, n_steps=200, rng=rng)
        actual_mean = np.mean(paths.paths[:, -1])
        np.testing.assert_allclose(actual_mean, 0.05, rtol=0.1)

    def test_antithetic(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng, antithetic=True)
        assert paths.paths.shape == (1000, 51)
        assert paths.config.antithetic is True

    def test_antithetic_odd_paths(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=101, n_steps=50, rng=rng, antithetic=True)
        assert paths.paths.shape == (101, 51)

    def test_generate_terminal(self, sabr_gen, rng):
        terminal = sabr_gen.generate_terminal(T=1.0, n_paths=1000, rng=rng)
        assert terminal.shape == (1000,)
        assert np.all(terminal >= 0)

    def test_beta_zero_normal_dynamics(self, rng):
        """Beta=0 gives normal SABR dynamics."""
        gen = SABRPathGenerator(
            forward=0.05, sigma0=0.005, alpha=0.2, beta=0.0, rho=0.0,
        )
        paths = gen.generate(T=0.5, n_paths=1000, n_steps=100, rng=rng)
        assert paths.paths.shape[0] == 1000

    def test_beta_one_lognormal_dynamics(self, rng):
        """Beta=1 gives lognormal SABR dynamics."""
        gen = SABRPathGenerator(
            forward=0.05, sigma0=0.3, alpha=0.3, beta=1.0, rho=-0.3,
        )
        paths = gen.generate(T=0.5, n_paths=1000, n_steps=100, rng=rng)
        assert paths.paths.shape[0] == 1000

    def test_simulation_config(self, sabr_gen, rng):
        paths = sabr_gen.generate(T=1.0, n_paths=100, n_steps=50, rng=rng)
        assert paths.model_name == "SABR"
        assert paths.config.n_paths == 100
        assert paths.config.n_steps == 50

    def test_negative_correlation(self, rng):
        gen = SABRPathGenerator(
            forward=0.05, sigma0=0.3, alpha=0.4, beta=0.5, rho=-0.7,
        )
        paths = gen.generate(T=1.0, n_paths=2000, n_steps=100, rng=rng)
        assert np.all(paths.paths >= 0)

    def test_positive_correlation(self, rng):
        gen = SABRPathGenerator(
            forward=0.05, sigma0=0.3, alpha=0.4, beta=0.5, rho=0.7,
        )
        paths = gen.generate(T=1.0, n_paths=2000, n_steps=100, rng=rng)
        assert np.all(paths.paths >= 0)


# =============================================================================
# Factory Function Tests
# =============================================================================


class TestPathGeneratorFactory:
    """Tests for the factory get_path_generator function."""

    def test_get_gbm(self):
        gen = get_path_generator("gbm", spot=100.0, r=0.05, sigma=0.2)
        assert isinstance(gen, GBMPathGenerator)
        assert gen.spot == 100.0

    def test_get_gbm_alias_black_scholes(self):
        gen = get_path_generator("black_scholes", spot=100.0, r=0.05, sigma=0.2)
        assert isinstance(gen, GBMPathGenerator)

    def test_get_heston(self):
        gen = get_path_generator(
            "heston", spot=100.0, r=0.05, v0=0.04,
            kappa=2.0, theta=0.04, xi=0.3, rho=-0.7,
        )
        assert isinstance(gen, HestonPathGenerator)

    def test_get_sabr(self):
        gen = get_path_generator(
            "sabr", forward=0.05, sigma0=0.3, alpha=0.4, beta=0.5, rho=-0.3,
        )
        assert isinstance(gen, SABRPathGenerator)

    def test_get_multi_asset_gbm(self):
        gen = get_path_generator(
            "multi_asset_gbm",
            spots=np.array([100.0, 200.0]),
            r=0.05,
            sigmas=np.array([0.2, 0.3]),
            correlation=np.eye(2),
        )
        assert isinstance(gen, MultiAssetGBMPathGenerator)

    def test_unknown_dynamics_raises(self):
        with pytest.raises(ValueError, match="Unknown dynamics"):
            get_path_generator("nonexistent", spot=100.0)

    def test_available_generators(self):
        available = get_available_path_generators()
        assert "gbm" in available
        assert "heston" in available
        assert "sabr" in available
        assert "multi_asset_gbm" in available
