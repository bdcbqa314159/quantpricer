"""
Tests for rate simulator module.

Tests:
- RateSimulator (high-level rate simulation interface)
- RateSimulationResult (results container with statistical analysis)
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose
from dataclasses import dataclass
from typing import Optional

from quantpricer.numerics.monte_carlo.rate_simulator import (
    RateSimulator,
    RateSimulationResult,
)


# =============================================================================
# Mock Rate Models for Testing
# =============================================================================


@dataclass
class MockVasicekModel:
    """Simple Vasicek model for testing."""
    kappa: float = 0.15
    theta: float = 0.04
    sigma: float = 0.01
    r0: float = 0.03

    def simulate_paths(
        self,
        horizon: float,
        dt: float,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Simulate Vasicek rate paths."""
        rng = np.random.default_rng(seed)
        n_steps = int(horizon / dt) + 1
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = self.r0

        for i in range(1, n_steps):
            dr = self.kappa * (self.theta - paths[:, i - 1]) * dt
            dr += self.sigma * np.sqrt(dt) * rng.normal(size=n_paths)
            paths[:, i] = paths[:, i - 1] + dr

        return paths


@dataclass
class MockCIRModel:
    """Simple CIR model for testing."""
    kappa: float = 0.15
    theta: float = 0.04
    sigma: float = 0.05
    r0: float = 0.03

    def simulate_paths(
        self,
        horizon: float,
        dt: float,
        n_paths: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Simulate CIR rate paths (Euler discretization)."""
        rng = np.random.default_rng(seed)
        n_steps = int(horizon / dt) + 1
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = self.r0

        for i in range(1, n_steps):
            r = paths[:, i - 1]
            dr = self.kappa * (self.theta - r) * dt
            dr += self.sigma * np.sqrt(np.maximum(r, 0) * dt) * rng.normal(size=n_paths)
            paths[:, i] = np.maximum(r + dr, 0)  # Keep rates non-negative

        return paths


# =============================================================================
# RateSimulator Tests
# =============================================================================


class TestRateSimulator:
    """Tests for RateSimulator class."""

    @pytest.fixture
    def vasicek_simulator(self):
        model = MockVasicekModel()
        return RateSimulator(model=model)

    @pytest.fixture
    def cir_simulator(self):
        model = MockCIRModel()
        return RateSimulator(model=model)

    def test_simulate_returns_result(self, vasicek_simulator):
        result = vasicek_simulator.simulate(horizon_years=1.0, n_paths=100, seed=42)
        assert isinstance(result, RateSimulationResult)

    def test_simulate_paths_shape(self, vasicek_simulator):
        result = vasicek_simulator.simulate(
            horizon_years=2.0,
            dt=1 / 252,
            n_paths=500,
            seed=42,
        )
        assert result.paths.shape[0] == 500
        # Steps should be approximately 2 * 252
        assert 500 <= result.paths.shape[1] <= 510

    def test_simulate_times_correct(self, vasicek_simulator):
        result = vasicek_simulator.simulate(
            horizon_years=1.0,
            dt=0.1,  # 10 steps per year
            n_paths=100,
            seed=42,
        )
        # First time should be 0
        assert result.times[0] == 0
        # Last time should be close to horizon
        assert 0.9 <= result.times[-1] <= 1.1

    def test_simulate_model_type(self, vasicek_simulator):
        result = vasicek_simulator.simulate(horizon_years=1.0, n_paths=100, seed=42)
        assert result.model_type == "MockVasicekModel"

    def test_simulate_params_extracted(self, vasicek_simulator):
        result = vasicek_simulator.simulate(horizon_years=1.0, n_paths=100, seed=42)
        assert "kappa" in result.params
        assert "theta" in result.params
        assert "sigma" in result.params
        assert "r0" in result.params

    def test_simulate_reproducible(self, vasicek_simulator):
        result1 = vasicek_simulator.simulate(horizon_years=1.0, n_paths=100, seed=42)
        result2 = vasicek_simulator.simulate(horizon_years=1.0, n_paths=100, seed=42)
        assert_allclose(result1.paths, result2.paths)

    def test_price_zero_bond_mc(self, vasicek_simulator):
        price, std_error = vasicek_simulator.price_zero_bond_mc(
            T=1.0,
            n_paths=10000,
            dt=1 / 252,
            seed=42,
        )
        # Price should be between 0 and 1 for positive rates
        assert 0 < price < 1
        assert std_error > 0

    def test_price_zero_bond_mc_longer_maturity(self, vasicek_simulator):
        price_1y, _ = vasicek_simulator.price_zero_bond_mc(T=1.0, n_paths=5000, seed=42)
        price_5y, _ = vasicek_simulator.price_zero_bond_mc(T=5.0, n_paths=5000, seed=42)
        # Longer maturity should have lower price (higher discount)
        assert price_5y < price_1y

    def test_price_caplet(self, vasicek_simulator):
        price = vasicek_simulator.price_caplet(
            T_start=0.5,
            T_end=1.0,
            strike=0.04,
            notional=1_000_000,
            n_paths=10000,
            seed=42,
        )
        # Caplet price should be non-negative
        assert price >= 0

    def test_price_floorlet(self, vasicek_simulator):
        price = vasicek_simulator.price_floorlet(
            T_start=0.5,
            T_end=1.0,
            strike=0.04,
            notional=1_000_000,
            n_paths=10000,
            seed=42,
        )
        # Floorlet price should be non-negative
        assert price >= 0

    def test_caplet_higher_strike_lower_price(self, vasicek_simulator):
        """Higher strike caplet should have lower value."""
        price_low = vasicek_simulator.price_caplet(
            T_start=0.5, T_end=1.0, strike=0.02, notional=1_000_000, n_paths=5000, seed=42
        )
        price_high = vasicek_simulator.price_caplet(
            T_start=0.5, T_end=1.0, strike=0.06, notional=1_000_000, n_paths=5000, seed=42
        )
        assert price_high < price_low

    def test_floorlet_higher_strike_higher_price(self, vasicek_simulator):
        """Higher strike floorlet should have higher value."""
        price_low = vasicek_simulator.price_floorlet(
            T_start=0.5, T_end=1.0, strike=0.02, notional=1_000_000, n_paths=5000, seed=42
        )
        price_high = vasicek_simulator.price_floorlet(
            T_start=0.5, T_end=1.0, strike=0.06, notional=1_000_000, n_paths=5000, seed=42
        )
        assert price_high > price_low

    def test_cir_rates_nonnegative(self, cir_simulator):
        """CIR model should produce non-negative rates."""
        result = cir_simulator.simulate(horizon_years=5.0, n_paths=1000, seed=42)
        assert np.all(result.paths >= 0)


# =============================================================================
# RateSimulationResult Tests
# =============================================================================


class TestRateSimulationResult:
    """Tests for RateSimulationResult class."""

    @pytest.fixture
    def simulation_result(self):
        model = MockVasicekModel()
        simulator = RateSimulator(model=model)
        return simulator.simulate(horizon_years=2.0, dt=0.01, n_paths=1000, seed=42)

    def test_n_paths(self, simulation_result):
        assert simulation_result.n_paths == 1000

    def test_n_steps(self, simulation_result):
        assert simulation_result.n_steps > 0

    def test_terminal_rates(self, simulation_result):
        terminal = simulation_result.terminal_rates
        assert len(terminal) == 1000
        assert all(np.isfinite(terminal))

    def test_mean_path(self, simulation_result):
        mean_path = simulation_result.mean_path()
        assert len(mean_path) == simulation_result.n_steps
        # Mean path should start at r0
        assert_allclose(mean_path[0], 0.03, rtol=0.01)

    def test_std_path(self, simulation_result):
        std_path = simulation_result.std_path()
        assert len(std_path) == simulation_result.n_steps
        # Std should start at 0 (all paths start at same r0)
        assert std_path[0] < 0.001
        # Std should increase over time
        assert std_path[-1] > std_path[0]

    def test_percentile_path(self, simulation_result):
        p5 = simulation_result.percentile_path(5)
        p95 = simulation_result.percentile_path(95)
        mean = simulation_result.mean_path()
        # Percentiles should bracket the mean (skip t=0 where all paths are equal)
        assert all(p5[1:] <= mean[1:])
        assert all(mean[1:] <= p95[1:])

    def test_confidence_interval(self, simulation_result):
        lower, upper = simulation_result.confidence_interval(level=0.95)
        assert len(lower) == simulation_result.n_steps
        assert len(upper) == simulation_result.n_steps
        # Use <= because at t=0 all paths start at same value (std=0)
        assert all(lower <= upper)
        # After t=0, lower should be strictly less than upper
        assert all(lower[1:] < upper[1:])

    def test_rate_at_time(self, simulation_result):
        rates = simulation_result.rate_at_time(t=1.0)
        assert len(rates) == 1000  # One rate per path

    def test_rate_at_time_zero(self, simulation_result):
        rates = simulation_result.rate_at_time(t=0.0)
        # All paths start at r0
        assert_allclose(rates, 0.03, rtol=0.01)

    def test_probability_below(self, simulation_result):
        prob = simulation_result.probability_below(0.05)
        assert 0 <= prob <= 1

    def test_probability_above(self, simulation_result):
        prob = simulation_result.probability_above(0.05)
        assert 0 <= prob <= 1
        # Should be 1 - probability_below
        prob_below = simulation_result.probability_below(0.05)
        assert_allclose(prob + prob_below, 1.0, rtol=1e-10)

    def test_probability_at_specific_time(self, simulation_result):
        prob = simulation_result.probability_below(0.04, t=1.0)
        assert 0 <= prob <= 1

    def test_statistics(self, simulation_result):
        stats = simulation_result.statistics()
        assert "mean" in stats
        assert "std" in stats
        assert "min" in stats
        assert "max" in stats
        assert "median" in stats
        assert "skewness" in stats
        assert "p5" in stats
        assert "p95" in stats

    def test_statistics_values_reasonable(self, simulation_result):
        stats = simulation_result.statistics()
        # Mean should be close to theta (long-run mean)
        assert 0 < stats["mean"] < 0.1
        # Min should be less than max
        assert stats["min"] < stats["max"]
        # p5 < median < p95
        assert stats["p5"] < stats["median"] < stats["p95"]

    def test_discount_factors(self, simulation_result):
        df = simulation_result.discount_factors()
        assert len(df) == 1000  # One per path
        # Discount factors should be between 0 and 1 for positive rates
        assert all(0 < df) and all(df <= 1)

    def test_expected_discount_factor(self, simulation_result):
        edf = simulation_result.expected_discount_factor()
        assert 0 < edf <= 1


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests for rate simulation workflow."""

    def test_full_workflow(self):
        """Test complete simulation and analysis workflow."""
        # Create model and simulator
        model = MockVasicekModel(kappa=0.15, theta=0.04, sigma=0.01, r0=0.03)
        simulator = RateSimulator(model=model)

        # Run simulation
        result = simulator.simulate(
            horizon_years=5.0,
            dt=1 / 252,
            n_paths=5000,
            seed=42,
        )

        # Analyze results
        stats = result.statistics()
        assert np.isfinite(stats["mean"])

        # Confidence intervals
        ci_lower, ci_upper = result.confidence_interval(level=0.95)
        assert all(np.isfinite(ci_lower))
        assert all(np.isfinite(ci_upper))

        # Discount factors
        df = result.discount_factors()
        assert all(np.isfinite(df))

    def test_mean_reversion(self):
        """Test that rates mean-revert to theta."""
        model = MockVasicekModel(kappa=0.5, theta=0.05, sigma=0.01, r0=0.02)
        simulator = RateSimulator(model=model)
        result = simulator.simulate(horizon_years=10.0, dt=0.01, n_paths=1000, seed=42)

        # Terminal mean should be close to theta
        stats = result.statistics()
        assert_allclose(stats["mean"], 0.05, rtol=0.1)

    def test_variance_increases_then_stabilizes(self):
        """Test variance dynamics."""
        model = MockVasicekModel(kappa=0.5, theta=0.05, sigma=0.02, r0=0.05)
        simulator = RateSimulator(model=model)
        result = simulator.simulate(horizon_years=10.0, dt=0.1, n_paths=5000, seed=42)

        std_path = result.std_path()
        # Variance should increase initially and then stabilize
        # Check that late variance is relatively stable
        late_std = std_path[-10:]
        assert np.std(late_std) / np.mean(late_std) < 0.2
