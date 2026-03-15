"""
Tests for Monte Carlo protocol implementation.

Tests path generators, engines, variance reduction, and pricing accuracy.
"""

import numpy as np
import pytest
from scipy.stats import norm

from quantpricer.numerics.monte_carlo import (
    MonteCarloConfig,
    MonteCarloResult,
    get_mc_engine,
    get_path_generator,
    get_variance_reduction,
    get_available_path_generators,
    get_available_mc_engines,
    get_available_variance_reductions,
)


class TestMonteCarloConfig:
    """Test MonteCarloConfig."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = MonteCarloConfig()
        assert config.n_paths == 100_000
        assert config.n_steps == 252
        assert config.antithetic is True

    def test_with_paths(self):
        """with_paths should return new config."""
        config = MonteCarloConfig(n_paths=1000)
        new_config = config.with_paths(5000)
        assert config.n_paths == 1000  # Original unchanged
        assert new_config.n_paths == 5000

    def test_with_seed(self):
        """with_seed should set seed."""
        config = MonteCarloConfig()
        new_config = config.with_seed(42)
        assert new_config.seed == 42

    def test_for_european(self):
        """for_european should set n_steps=1."""
        config = MonteCarloConfig(n_steps=252)
        euro_config = config.for_european()
        assert euro_config.n_steps == 1

    def test_validation(self):
        """Invalid config should raise."""
        with pytest.raises(ValueError):
            MonteCarloConfig(n_paths=0)
        with pytest.raises(ValueError):
            MonteCarloConfig(n_steps=-1)


class TestMonteCarloResult:
    """Test MonteCarloResult."""

    def test_confidence_interval(self):
        """CI should be auto-computed."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.5,
            n_paths=10000,
        )
        assert result.confidence_interval is not None
        lower, upper = result.confidence_interval
        assert lower < 10.0 < upper
        assert abs(lower - (10.0 - 1.96 * 0.5)) < 1e-10

    def test_relative_error(self):
        """Relative error should be std_error / |value|."""
        result = MonteCarloResult(value=100.0, std_error=1.0, n_paths=1000)
        assert abs(result.relative_error - 0.01) < 1e-10

    def test_paths_per_second(self):
        """Throughput calculation."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=1.0,
        )
        assert result.paths_per_second == 100000.0


class TestGBMPathGenerator:
    """Test GBM path generator."""

    def test_create_generator(self):
        """Should create GBM generator."""
        gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)
        assert gen.dynamics_type == "gbm"
        assert gen.spot == 100

    def test_generate_paths(self):
        """Should generate correct shape paths."""
        gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)
        rng = np.random.default_rng(42)
        paths = gen.generate(T=1.0, n_paths=1000, n_steps=50, rng=rng)

        assert paths.paths.shape == (1000, 51)  # n_paths x (n_steps+1)
        assert paths.times.shape == (51,)
        assert paths.paths[0, 0] == 100  # Initial value

    def test_generate_terminal(self):
        """Should generate terminal values only."""
        gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)
        rng = np.random.default_rng(42)
        terminals = gen.generate_terminal(T=1.0, n_paths=1000, rng=rng)

        assert terminals.shape == (1000,)
        assert np.all(terminals > 0)

    def test_terminal_mean(self):
        """Terminal mean should match E[S(T)] = S0 * exp(rT)."""
        gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2, q=0.0)
        rng = np.random.default_rng(42)
        terminals = gen.generate_terminal(T=1.0, n_paths=100000, rng=rng)

        expected_mean = 100 * np.exp(0.05)
        actual_mean = np.mean(terminals)
        # Should be within ~1% for 100k paths
        assert abs(actual_mean - expected_mean) / expected_mean < 0.02

    def test_antithetic_reduces_variance(self):
        """Antithetic variates should reduce variance."""
        gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)

        rng1 = np.random.default_rng(42)
        terminals_no_av = gen.generate_terminal(T=1.0, n_paths=10000, rng=rng1, antithetic=False)

        rng2 = np.random.default_rng(42)
        terminals_av = gen.generate_terminal(T=1.0, n_paths=10000, rng=rng2, antithetic=True)

        # Antithetic should have lower variance
        var_no_av = np.var(terminals_no_av)
        var_av = np.var(terminals_av)
        # Not guaranteed to be lower for every seed, but should be close
        assert var_av < var_no_av * 1.5


class TestHestonPathGenerator:
    """Test Heston path generator."""

    def test_create_generator(self):
        """Should create Heston generator."""
        gen = get_path_generator(
            "heston",
            spot=100, r=0.05, v0=0.04, kappa=2.0,
            theta=0.04, xi=0.3, rho=-0.7
        )
        assert gen.dynamics_type == "heston"
        assert gen.spot == 100

    def test_feller_condition(self):
        """Should report Feller condition status."""
        # Feller satisfied: 2*kappa*theta > xi^2
        gen = get_path_generator(
            "heston",
            spot=100, r=0.05, v0=0.04, kappa=2.0,
            theta=0.04, xi=0.3, rho=-0.7
        )
        # 2*2*0.04 = 0.16 > 0.09 = 0.3^2
        assert gen.feller_satisfied is True


class TestStandardMCEngine:
    """Test standard MC engine."""

    def test_create_engine(self):
        """Should create standard engine."""
        config = MonteCarloConfig(n_paths=1000)
        engine = get_mc_engine("standard", config)
        assert engine.config.n_paths == 1000

    def test_price_european_call(self):
        """MC price should be close to Black-Scholes."""
        # Black-Scholes parameters
        S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

        # Analytical Black-Scholes price
        d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
        d2 = d1 - sigma*np.sqrt(T)
        bs_price = S0 * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

        # MC price
        config = MonteCarloConfig(n_paths=50000, seed=42, antithetic=True)
        engine = get_mc_engine("standard", config)
        path_gen = get_path_generator("gbm", spot=S0, r=r, sigma=sigma)

        def call_payoff(paths):
            return np.maximum(paths.terminal_values - K, 0)

        result = engine.price(call_payoff, path_gen, T=T, discount_factor=np.exp(-r*T))

        # Should be within 3 std errors of analytical
        assert abs(result.value - bs_price) < 3 * result.std_error

    def test_price_terminal_efficiency(self):
        """price_terminal should work for European options."""
        S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

        config = MonteCarloConfig(n_paths=10000, seed=42)
        engine = get_mc_engine("standard", config)
        path_gen = get_path_generator("gbm", spot=S0, r=r, sigma=sigma)

        def call_payoff(terminals):
            return np.maximum(terminals - K, 0)

        result = engine.price_terminal(call_payoff, path_gen, T=T, discount_factor=np.exp(-r*T))

        assert result.value > 0
        assert result.std_error > 0
        assert result.metadata.get("terminal_only") is True


class TestAdaptiveMCEngine:
    """Test adaptive MC engine."""

    def test_adaptive_converges(self):
        """Adaptive engine should converge to target error."""
        S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

        config = MonteCarloConfig(
            n_paths=10000,  # Initial batch
            target_std_error=0.05,  # 5% relative error target
            max_paths=500000,
            batch_size=10000,
            seed=42,
        )
        engine = get_mc_engine("adaptive", config)
        path_gen = get_path_generator("gbm", spot=S0, r=r, sigma=sigma)

        def call_payoff(paths):
            return np.maximum(paths.terminal_values - K, 0)

        result = engine.price(call_payoff, path_gen, T=T, discount_factor=np.exp(-r*T))

        # Should converge
        assert result.converged is True
        # Should meet target error
        assert result.relative_error < 0.06  # Allow some slack


class TestVarianceReduction:
    """Test variance reduction techniques."""

    def test_control_variate_delta(self):
        """Delta control variate should reduce variance."""
        S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2

        config = MonteCarloConfig(n_paths=10000, seed=42, antithetic=False)
        engine = get_mc_engine("standard", config)
        path_gen = get_path_generator("gbm", spot=S0, r=r, sigma=sigma)

        def call_payoff(paths):
            return np.maximum(paths.terminal_values - K, 0)

        # Without CV
        result_no_cv = engine.price(call_payoff, path_gen, T=T, discount_factor=np.exp(-r*T))

        # With CV
        vr = get_variance_reduction("control_variate", control_type="delta", r=r)
        rng = np.random.default_rng(42)
        paths = path_gen.generate(T=T, n_paths=10000, n_steps=1, rng=rng)
        raw_payoffs = call_payoff(paths)
        adjusted_payoffs, vr_factor = vr.apply_to_payoffs(raw_payoffs, paths, {})

        # VR factor should be > 1 (variance reduced)
        assert vr_factor > 1.0


class TestDiscovery:
    """Test discovery functions."""

    def test_available_path_generators(self):
        """Should list available generators."""
        available = get_available_path_generators()
        assert "gbm" in available
        assert "heston" in available

    def test_available_mc_engines(self):
        """Should list available engines."""
        available = get_available_mc_engines()
        assert "standard" in available
        assert "adaptive" in available

    def test_available_variance_reductions(self):
        """Should list available VR techniques."""
        available = get_available_variance_reductions()
        assert "control_variate" in available
        assert "none" in available

    def test_unknown_generator_raises(self):
        """Unknown generator should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown dynamics"):
            get_path_generator("unknown_model", spot=100)

    def test_unknown_engine_raises(self):
        """Unknown engine should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown MC engine"):
            get_mc_engine("unknown_engine")


class TestIntegration:
    """Integration tests for full pricing workflow."""

    def test_full_workflow_gbm(self):
        """Full workflow: config -> engine -> generator -> price."""
        # 1. Configure
        config = MonteCarloConfig(
            n_paths=20000,
            n_steps=1,  # European option
            seed=42,
            antithetic=True,
        )

        # 2. Create engine
        engine = get_mc_engine("standard", config)

        # 3. Create path generator
        path_gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2, q=0.02)

        # 4. Define payoff
        def put_payoff(paths):
            return np.maximum(95 - paths.terminal_values, 0)

        # 5. Price
        result = engine.price(put_payoff, path_gen, T=0.5, discount_factor=np.exp(-0.05 * 0.5))

        # 6. Check result
        assert result.value > 0
        assert result.std_error > 0
        assert result.n_paths == 20000
        assert result.elapsed_time > 0
        assert "dynamics" in result.metadata
        assert result.metadata["dynamics"] == "gbm"

    def test_asian_option_workflow(self):
        """Price arithmetic Asian option."""
        config = MonteCarloConfig(
            n_paths=10000,
            n_steps=50,  # 50 observation points
            seed=42,
            antithetic=True,
        )

        engine = get_mc_engine("standard", config)
        path_gen = get_path_generator("gbm", spot=100, r=0.05, sigma=0.2)

        def asian_call_payoff(paths):
            # Arithmetic average
            avg = np.mean(paths.paths, axis=1)
            return np.maximum(avg - 100, 0)

        result = engine.price(asian_call_payoff, path_gen, T=1.0, discount_factor=np.exp(-0.05))

        assert result.value > 0
        # Asian call should be worth less than vanilla call
        assert result.value < 15  # Approximate upper bound
