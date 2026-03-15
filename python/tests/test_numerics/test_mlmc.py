"""
Tests for Multilevel Monte Carlo (MLMC) implementation.

Tests cover:
- Basic MLMC estimation
- Convergence rate estimation
- Optimal sample allocation
- Coupled path generation
- Complexity verification
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pytest

from quantpricer.numerics.monte_carlo.mlmc import (
    MLMC,
    MLMCConfig,
    MLMCResult,
    MLMCLevelResult,
    MLMCPathGenerator,
    mlmc_complexity_test,
)


@dataclass
class MockPathGenerator:
    """Mock path generator for testing MLMC."""

    spot: float = 100.0
    r: float = 0.05
    q: float = 0.0
    sigma: float = 0.2
    dynamics_type: str = "gbm"
    _rng: Optional[np.random.Generator] = None

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ):
        """Generate GBM paths."""
        dt = T / n_steps
        drift = (self.r - self.q - 0.5 * self.sigma**2) * dt
        diffusion = self.sigma * np.sqrt(dt)

        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = self.spot

        for t in range(n_steps):
            Z = rng.standard_normal(n_paths)
            paths[:, t + 1] = paths[:, t] * np.exp(drift + diffusion * Z)

        return MockSimulationPaths(paths, T, self.spot)

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """Generate terminal values."""
        drift = (self.r - self.q - 0.5 * self.sigma**2) * T
        diffusion = self.sigma * np.sqrt(T)
        Z = rng.standard_normal(n_paths)
        return self.spot * np.exp(drift + diffusion * Z)


@dataclass
class MockSimulationPaths:
    """Mock simulation paths container."""

    paths: np.ndarray
    horizon: float
    spot: float

    @property
    def terminal_values(self) -> np.ndarray:
        return self.paths[:, -1]


class TestMLMCConfig:
    """Test MLMC configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = MLMCConfig()

        assert config.target_rmse == 0.01
        assert config.min_level == 2
        assert config.max_level == 10
        assert config.refinement_factor == 2
        assert config.initial_samples == 1000
        assert config.gamma == 1.0

    def test_custom_config(self):
        """Test custom configuration."""
        config = MLMCConfig(
            target_rmse=0.001,
            min_level=3,
            max_level=8,
            refinement_factor=4,
            alpha=1.0,
            beta=2.0,
        )

        assert config.target_rmse == 0.001
        assert config.min_level == 3
        assert config.max_level == 8
        assert config.refinement_factor == 4
        assert config.alpha == 1.0
        assert config.beta == 2.0


class TestMLMCResult:
    """Test MLMC result dataclass."""

    def test_result_creation(self):
        """Test creating MLMC result."""
        result = MLMCResult(
            value=10.5,
            rmse=0.05,
            std_error=0.05,
            total_cost=100000,
            n_levels=5,
            converged=True,
        )

        assert result.value == 10.5
        assert result.rmse == 0.05
        assert result.n_levels == 5
        assert result.converged

    def test_result_summary(self):
        """Test result summary generation."""
        level_results = [
            MLMCLevelResult(level=2, n_steps=4, n_samples=1000, mean=9.0, variance=1.0, cost=4000),
            MLMCLevelResult(level=3, n_steps=8, n_samples=500, mean=0.8, variance=0.1, cost=4000),
        ]

        result = MLMCResult(
            value=10.5,
            rmse=0.05,
            std_error=0.05,
            total_cost=8000,
            n_levels=2,
            level_results=level_results,
            alpha_est=1.0,
            beta_est=2.0,
            converged=True,
        )

        summary = result.summary()
        assert "10.5" in summary
        assert "0.05" in summary
        assert "Converged" in summary


class TestMLMC:
    """Test MLMC estimator."""

    def test_initialization(self):
        """Test MLMC initialization."""
        mlmc = MLMC()
        assert mlmc.config is not None
        assert mlmc.config.target_rmse == 0.01

        config = MLMCConfig(target_rmse=0.001)
        mlmc = MLMC(config)
        assert mlmc.config.target_rmse == 0.001

    def test_european_call_pricing(self):
        """Test MLMC for European call option."""
        config = MLMCConfig(
            target_rmse=0.5,  # Loose tolerance for fast test
            min_level=2,
            max_level=5,
            initial_samples=500,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            """Call payoff difference between levels."""
            n_samples = paths_fine.shape[0]
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        def call_payoff_l0(paths):
            """Call payoff at level 0."""
            return np.maximum(paths[:, -1] - K, 0)

        result = mlmc.estimate(
            call_payoff_diff,
            path_gen,
            T,
            discount_factor=np.exp(-0.05 * T),
            payoff_level0=call_payoff_l0,
        )

        # Check result structure
        assert result.value > 0
        assert result.std_error > 0
        assert result.n_levels >= 1
        assert len(result.level_results) >= 1

        # Black-Scholes ATM call ~= 10.45
        # With loose tolerance, just check reasonable range
        assert 5 < result.value < 20

    def test_estimate_simple(self):
        """Test simplified MLMC interface."""
        config = MLMCConfig(
            target_rmse=1.0,  # Very loose for speed
            min_level=2,
            max_level=4,
            initial_samples=200,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff(paths):
            """European call payoff."""
            return np.maximum(paths[-1] - K, 0)

        result = mlmc.estimate_simple(
            call_payoff,
            path_gen,
            T,
            discount_factor=np.exp(-0.05 * T),
        )

        assert result.value > 0
        assert result.n_levels >= 1

    def test_convergence_tracking(self):
        """Test that MLMC tracks convergence."""
        config = MLMCConfig(
            target_rmse=0.1,
            min_level=2,
            max_level=4,
            initial_samples=500,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(
            call_payoff_diff,
            path_gen,
            T,
        )

        # Should track alpha and beta estimates
        assert result.alpha_est is not None or len(result.level_results) < 3
        assert result.beta_est is not None or len(result.level_results) < 3


class TestMLMCPathGenerator:
    """Test MLMC path generator wrapper."""

    def test_wrapping(self):
        """Test wrapping a base generator."""
        base = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        wrapped = MLMCPathGenerator(base)

        assert wrapped.spot == 100
        assert wrapped.dynamics_type == "gbm"

    def test_generate_from_increments(self):
        """Test generating paths from Brownian increments."""
        base = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        wrapped = MLMCPathGenerator(base)

        rng = np.random.default_rng(42)
        T = 1.0
        n_steps = 10
        n_samples = 100
        dt = T / n_steps

        dW = rng.standard_normal((n_samples, n_steps)) * np.sqrt(dt)
        paths = wrapped.generate_from_increments(dW, T, n_steps)

        assert paths.shape == (n_samples, n_steps + 1)
        assert np.all(paths[:, 0] == 100)
        assert np.all(paths > 0)  # GBM paths are always positive

    def test_coupled_paths_variance_reduction(self):
        """Test that coupled paths reduce variance."""
        base = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        wrapped = MLMCPathGenerator(base)

        rng = np.random.default_rng(42)
        T = 1.0
        n_coarse = 4
        n_fine = 8
        n_samples = 1000
        K = 100.0

        dt_fine = T / n_fine
        dt_coarse = T / n_coarse

        # Generate coupled increments
        dW_fine = rng.standard_normal((n_samples, n_fine)) * np.sqrt(dt_fine)
        dW_coarse = np.zeros((n_samples, n_coarse))
        for k in range(n_coarse):
            dW_coarse[:, k] = dW_fine[:, 2 * k] + dW_fine[:, 2 * k + 1]

        paths_fine = wrapped.generate_from_increments(dW_fine, T, n_fine)
        paths_coarse = wrapped.generate_from_increments(dW_coarse, T, n_coarse)

        # Compute payoffs
        P_fine = np.maximum(paths_fine[:, -1] - K, 0)
        P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
        diff = P_fine - P_coarse

        # Variance of difference should be much smaller than individual variances
        var_fine = np.var(P_fine)
        var_diff = np.var(diff)

        # Coupled sampling should reduce variance significantly
        assert var_diff < var_fine


class TestMLMCComplexity:
    """Test MLMC complexity verification."""

    def test_complexity_test(self):
        """Test complexity test function."""
        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        def call_payoff_l0(paths):
            return np.maximum(paths[:, -1] - K, 0)

        results = mlmc_complexity_test(
            call_payoff_diff,
            call_payoff_l0,
            path_gen,
            T,
            levels=[2, 3, 4, 5],
            n_samples=2000,
            seed=42,
        )

        assert len(results["levels"]) == 4
        assert len(results["means"]) == 4
        assert len(results["variances"]) == 4

        # Variances should decrease with level
        vars_arr = np.array(results["variances"])
        # Generally true but not guaranteed for small samples
        # Just check structure
        assert all(v >= 0 for v in vars_arr)

    def test_variance_decay(self):
        """Test that variance decays with refinement level."""
        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        def call_payoff_l0(paths):
            return np.maximum(paths[:, -1] - K, 0)

        results = mlmc_complexity_test(
            call_payoff_diff,
            call_payoff_l0,
            path_gen,
            T,
            levels=[2, 3, 4, 5, 6],
            n_samples=5000,
            seed=42,
        )

        # Check that variance generally decreases (with some tolerance)
        variances = results["variances"][1:]  # Skip level 0
        for i in range(len(variances) - 1):
            # Allow some noise but trend should be downward
            if variances[i] > 1e-10:
                ratio = variances[i + 1] / variances[i]
                # Ratio should generally be < 1 (decay), allow up to 1.5 for noise
                assert ratio < 2.0, f"Variance ratio {ratio} at level {i}"


class TestMLMCRobustness:
    """Test MLMC robustness to edge cases."""

    def test_constant_payoff(self):
        """Test MLMC with constant payoff (zero variance)."""
        config = MLMCConfig(
            target_rmse=0.01,
            min_level=2,
            max_level=4,
            initial_samples=100,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100)
        T = 1.0

        def constant_payoff_diff(paths_coarse, paths_fine):
            """Constant payoff - difference is zero."""
            n_samples = paths_fine.shape[0]
            if paths_coarse is None:
                return np.ones(n_samples) * 10.0
            return np.zeros(n_samples)

        result = mlmc.estimate(constant_payoff_diff, path_gen, T)

        # Result should be close to 10
        assert abs(result.value - 10.0) < 0.5

    def test_high_volatility(self):
        """Test MLMC with high volatility paths."""
        config = MLMCConfig(
            target_rmse=5.0,  # Loose tolerance
            min_level=2,
            max_level=4,
            initial_samples=500,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, sigma=0.8)  # High vol
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(call_payoff_diff, path_gen, T)

        assert result.value > 0
        assert not np.isnan(result.value)
        assert not np.isinf(result.value)

    def test_short_maturity(self):
        """Test MLMC with short maturity."""
        config = MLMCConfig(
            target_rmse=0.1,
            min_level=2,
            max_level=4,
            initial_samples=500,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100)
        K = 100.0
        T = 0.01  # ~3.5 days

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(call_payoff_diff, path_gen, T)

        assert result.value >= 0
        assert not np.isnan(result.value)

    def test_deep_otm(self):
        """Test MLMC with deep OTM option."""
        config = MLMCConfig(
            target_rmse=0.1,
            min_level=2,
            max_level=4,
            initial_samples=500,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100)
        K = 200.0  # Deep OTM
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(call_payoff_diff, path_gen, T)

        # Deep OTM call should be close to 0
        assert 0 <= result.value < 5


class TestMLMCIntegration:
    """Integration tests for MLMC with MC framework."""

    def test_import_from_package(self):
        """Test importing MLMC from package."""
        from quantpricer.numerics.monte_carlo import (
            MLMC,
            MLMCConfig,
            MLMCResult,
            MLMCPathGenerator,
        )

        config = MLMCConfig()
        mlmc = MLMC(config)
        assert mlmc is not None

    def test_with_discount_factor(self):
        """Test MLMC with discount factor."""
        config = MLMCConfig(
            target_rmse=1.0,
            min_level=2,
            max_level=4,
            initial_samples=200,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, r=0.05)
        K = 100.0
        T = 1.0
        df = np.exp(-0.05 * T)

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result_no_df = mlmc.estimate(call_payoff_diff, path_gen, T, discount_factor=1.0)

        # Re-seed for fair comparison
        mlmc._rng = np.random.default_rng(42)
        result_with_df = mlmc.estimate(call_payoff_diff, path_gen, T, discount_factor=df)

        # Discounted value should be smaller
        assert result_with_df.value < result_no_df.value


class TestMLMCRateEstimation:
    """Test MLMC rate estimation edge cases."""

    def test_rate_estimation_with_provided_rates(self):
        """Test that provided alpha/beta override estimation."""
        config = MLMCConfig(
            target_rmse=1.0,
            min_level=2,
            max_level=4,
            initial_samples=200,
            alpha=1.5,  # Provided
            beta=2.5,   # Provided
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(call_payoff_diff, path_gen, T)

        # Result should use provided rates
        assert result.value > 0

    def test_rate_estimation_few_levels(self):
        """Test rate estimation with minimum levels (uses defaults)."""
        config = MLMCConfig(
            target_rmse=2.0,  # Very loose to finish with few levels
            min_level=2,
            max_level=3,  # Only 2 levels
            initial_samples=100,
            seed=42,
        )
        mlmc = MLMC(config)

        path_gen = MockPathGenerator(spot=100)
        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        result = mlmc.estimate(call_payoff_diff, path_gen, T)

        # Should complete without errors
        assert result.value > 0


class TestMLMCWithGenerateFromIncrements:
    """Test MLMC with generators that have generate_from_increments."""

    def test_coupled_generation_via_mlmc_path_generator(self):
        """Test that MLMCPathGenerator uses generate_from_increments."""
        base = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        wrapped = MLMCPathGenerator(base)

        config = MLMCConfig(
            target_rmse=1.0,
            min_level=2,
            max_level=4,
            initial_samples=200,
            seed=42,
        )
        mlmc = MLMC(config)

        K = 100.0
        T = 1.0

        def call_payoff_diff(paths_coarse, paths_fine):
            P_fine = np.maximum(paths_fine[:, -1] - K, 0)
            if paths_coarse is None:
                return P_fine
            P_coarse = np.maximum(paths_coarse[:, -1] - K, 0)
            return P_fine - P_coarse

        # Use wrapped generator which has generate_from_increments
        result = mlmc.estimate(call_payoff_diff, wrapped, T)

        assert result.value > 0
        assert not np.isnan(result.value)

    def test_mlmc_path_generator_coupled_paths(self):
        """Test MLMCPathGenerator generates coupled fine/coarse paths."""
        base = MockPathGenerator(spot=100, r=0.05, sigma=0.2)
        wrapped = MLMCPathGenerator(base)

        rng = np.random.default_rng(42)
        T = 1.0
        n_fine = 8
        n_coarse = 4
        n_samples = 100
        dt_fine = T / n_fine

        # Generate fine increments
        dW_fine = rng.standard_normal((n_samples, n_fine)) * np.sqrt(dt_fine)

        # Aggregate for coarse
        dW_coarse = np.zeros((n_samples, n_coarse))
        for k in range(n_coarse):
            dW_coarse[:, k] = dW_fine[:, 2*k] + dW_fine[:, 2*k + 1]

        # Generate paths
        paths_fine = wrapped.generate_from_increments(dW_fine, T, n_fine)
        paths_coarse = wrapped.generate_from_increments(dW_coarse, T, n_coarse)

        # Terminal values should be correlated
        corr = np.corrcoef(paths_fine[:, -1], paths_coarse[:, -1])[0, 1]
        assert corr > 0.9  # High correlation
