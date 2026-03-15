"""Tests for quantpricer.core.types module."""

import numpy as np
import pytest

from quantpricer.core.types import (
    VarianceReductionMethod,
    SimulationConfig,
    SimulationPaths,
)


class TestVarianceReductionMethod:
    """Tests for VarianceReductionMethod enum."""

    def test_values(self):
        """Test enum values."""
        assert VarianceReductionMethod.NONE.value == "none"
        assert VarianceReductionMethod.ANTITHETIC.value == "antithetic"
        assert VarianceReductionMethod.CONTROL_VARIATE.value == "control_variate"
        assert VarianceReductionMethod.IMPORTANCE_SAMPLING.value == "importance_sampling"
        assert VarianceReductionMethod.STRATIFIED.value == "stratified"


class TestSimulationConfig:
    """Tests for SimulationConfig dataclass."""

    def test_defaults(self):
        """Test default values."""
        config = SimulationConfig()
        assert config.n_paths == 10000
        assert config.n_steps == 252
        assert config.seed is None
        assert config.variance_reduction == VarianceReductionMethod.NONE
        assert config.antithetic is False

    def test_custom_values(self):
        """Test custom values."""
        config = SimulationConfig(n_paths=5000, n_steps=100, seed=42)
        assert config.n_paths == 5000
        assert config.n_steps == 100
        assert config.seed == 42

    def test_antithetic_sets_variance_reduction(self):
        """Test that antithetic=True sets variance_reduction."""
        config = SimulationConfig(antithetic=True)
        assert config.variance_reduction == VarianceReductionMethod.ANTITHETIC

    def test_explicit_variance_reduction(self):
        """Test explicit variance reduction method."""
        config = SimulationConfig(variance_reduction=VarianceReductionMethod.CONTROL_VARIATE)
        assert config.variance_reduction == VarianceReductionMethod.CONTROL_VARIATE


class TestSimulationPaths:
    """Tests for SimulationPaths dataclass."""

    @pytest.fixture
    def sample_paths(self):
        """Create sample simulation paths."""
        np.random.seed(42)
        n_paths = 100
        n_steps = 50
        spot = 100.0

        # Generate GBM-like paths
        dt = 1.0 / 252
        times = np.linspace(0, n_steps * dt, n_steps)
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = spot

        for i in range(1, n_steps):
            z = np.random.standard_normal(n_paths)
            paths[:, i] = paths[:, i-1] * np.exp(0.05 * dt + 0.2 * np.sqrt(dt) * z)

        return SimulationPaths(
            paths=paths,
            times=times,
            spot=spot,
            model_name="GBM",
            config=SimulationConfig(n_paths=n_paths, n_steps=n_steps),
        )

    @pytest.fixture
    def multi_asset_paths(self):
        """Create multi-asset simulation paths."""
        np.random.seed(42)
        n_paths = 50
        n_steps = 30
        n_assets = 3
        spot = np.array([100.0, 50.0, 200.0])

        times = np.linspace(0, 0.5, n_steps)
        paths = np.zeros((n_paths, n_steps, n_assets))

        for a in range(n_assets):
            paths[:, 0, a] = spot[a]
            for i in range(1, n_steps):
                z = np.random.standard_normal(n_paths)
                dt = times[i] - times[i-1]
                paths[:, i, a] = paths[:, i-1, a] * np.exp(0.05 * dt + 0.2 * np.sqrt(dt) * z)

        return SimulationPaths(paths=paths, times=times, spot=spot)

    def test_n_paths(self, sample_paths):
        """Test n_paths property."""
        assert sample_paths.n_paths == 100

    def test_n_steps(self, sample_paths):
        """Test n_steps property."""
        assert sample_paths.n_steps == 50

    def test_n_assets_single(self, sample_paths):
        """Test n_assets property for single asset."""
        assert sample_paths.n_assets == 1

    def test_n_assets_multi(self, multi_asset_paths):
        """Test n_assets property for multi-asset."""
        assert multi_asset_paths.n_assets == 3

    def test_terminal_values(self, sample_paths):
        """Test terminal_values property."""
        terminal = sample_paths.terminal_values
        assert terminal.shape == (100,)
        assert np.all(terminal > 0)  # Prices should be positive

    def test_horizon(self, sample_paths):
        """Test horizon property."""
        horizon = sample_paths.horizon
        assert horizon > 0
        assert isinstance(horizon, float)

    def test_dt(self, sample_paths):
        """Test dt property."""
        dt = sample_paths.dt
        assert dt > 0
        assert dt == pytest.approx(sample_paths.times[1] - sample_paths.times[0])

    def test_dt_single_time(self):
        """Test dt with single time point."""
        paths = SimulationPaths(
            paths=np.array([[100.0]]),
            times=np.array([0.0]),
            spot=100.0,
        )
        assert paths.dt == 0.0

    def test_mean_path(self, sample_paths):
        """Test mean_path method."""
        mean = sample_paths.mean_path()
        assert mean.shape == (50,)
        assert mean[0] == pytest.approx(100.0, rel=0.01)

    def test_std_path(self, sample_paths):
        """Test std_path method."""
        std = sample_paths.std_path()
        assert std.shape == (50,)
        assert std[0] == pytest.approx(0.0, abs=0.01)  # No variance at t=0
        assert std[-1] > 0  # Should have variance at end

    def test_percentile_path(self, sample_paths):
        """Test percentile_path method."""
        p50 = sample_paths.percentile_path(50)
        p5 = sample_paths.percentile_path(5)
        p95 = sample_paths.percentile_path(95)

        assert p50.shape == (50,)
        assert np.all(p5 <= p50)
        assert np.all(p50 <= p95)

    def test_confidence_interval(self, sample_paths):
        """Test confidence_interval method."""
        lower, upper = sample_paths.confidence_interval(level=0.95)

        assert lower.shape == (50,)
        assert upper.shape == (50,)
        assert np.all(lower <= upper)

    def test_confidence_interval_custom_level(self, sample_paths):
        """Test confidence_interval with custom level."""
        lower_90, upper_90 = sample_paths.confidence_interval(level=0.90)
        lower_99, upper_99 = sample_paths.confidence_interval(level=0.99)

        # 99% CI should be wider than 90% CI
        assert np.all(lower_99 <= lower_90)
        assert np.all(upper_99 >= upper_90)

    def test_value_at_time(self, sample_paths):
        """Test value_at_time method."""
        # Get value at middle of simulation
        t = sample_paths.horizon / 2
        values = sample_paths.value_at_time(t)

        assert values.shape == (100,)
        assert np.all(values > 0)

    def test_value_at_time_zero(self, sample_paths):
        """Test value_at_time at t=0."""
        values = sample_paths.value_at_time(0.0)
        assert np.allclose(values, 100.0)

    def test_value_at_time_beyond_horizon(self, sample_paths):
        """Test value_at_time beyond horizon."""
        values = sample_paths.value_at_time(100.0)  # Way beyond horizon
        # Should return terminal values
        assert values.shape == (100,)

    def test_returns_log(self, sample_paths):
        """Test returns method with log returns."""
        returns = sample_paths.returns(log=True)
        assert returns.shape == (100, 49)  # n_paths x (n_steps - 1)

    def test_returns_simple(self, sample_paths):
        """Test returns method with simple returns."""
        returns = sample_paths.returns(log=False)
        assert returns.shape == (100, 49)

    def test_realized_volatility(self, sample_paths):
        """Test realized_volatility method."""
        vol = sample_paths.realized_volatility(annualize=True)
        assert vol.shape == (100,)
        assert np.all(vol > 0)
        # Annualized vol should be in reasonable range
        assert np.mean(vol) > 0.1
        assert np.mean(vol) < 0.5

    def test_realized_volatility_not_annualized(self, sample_paths):
        """Test realized_volatility without annualization."""
        vol_annual = sample_paths.realized_volatility(annualize=True)
        vol_raw = sample_paths.realized_volatility(annualize=False)

        # Raw vol should be much smaller than annualized
        assert np.mean(vol_raw) < np.mean(vol_annual)

    def test_max_drawdown(self, sample_paths):
        """Test max_drawdown method."""
        drawdown = sample_paths.max_drawdown()
        assert drawdown.shape == (100,)
        assert np.all(drawdown >= 0)
        assert np.all(drawdown <= 1)  # Max drawdown is a fraction

    def test_statistics(self, sample_paths):
        """Test statistics method."""
        stats = sample_paths.statistics()

        assert "mean" in stats
        assert "std" in stats
        assert "min" in stats
        assert "max" in stats
        assert "median" in stats
        assert "skewness" in stats
        assert "kurtosis" in stats
        assert "p1" in stats
        assert "p5" in stats
        assert "p25" in stats
        assert "p75" in stats
        assert "p95" in stats
        assert "p99" in stats

        # Sanity checks
        assert stats["min"] <= stats["p1"] <= stats["p5"] <= stats["p25"]
        assert stats["p25"] <= stats["median"] <= stats["p75"]
        assert stats["p75"] <= stats["p95"] <= stats["p99"] <= stats["max"]

    def test_statistics_multi_asset(self, multi_asset_paths):
        """Test statistics with multi-asset paths."""
        stats = multi_asset_paths.statistics()
        # Should use first asset
        assert "mean" in stats
        assert stats["mean"] > 0

    def test_metadata(self, sample_paths):
        """Test metadata field."""
        paths = SimulationPaths(
            paths=np.array([[100.0, 101.0]]),
            times=np.array([0.0, 0.01]),
            spot=100.0,
            metadata={"custom_key": "custom_value"},
        )
        assert paths.metadata["custom_key"] == "custom_value"


class TestSimulationPathsWeights:
    """Tests for SimulationPaths importance sampling weights."""

    @pytest.fixture
    def weighted_paths(self):
        """Create sample paths with weights."""
        np.random.seed(42)
        n_paths = 100
        n_steps = 20
        spot = 100.0

        dt = 1.0 / 252
        times = np.linspace(0, n_steps * dt, n_steps)
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = spot

        for i in range(1, n_steps):
            z = np.random.standard_normal(n_paths)
            paths[:, i] = paths[:, i-1] * np.exp(0.05 * dt + 0.2 * np.sqrt(dt) * z)

        # Non-uniform weights: weight higher paths more
        weights = np.ones(n_paths)
        weights[:50] = 2.0  # First 50 paths have double weight

        return SimulationPaths(
            paths=paths,
            times=times,
            spot=spot,
            weights=weights,
        )

    def test_none_weights_backward_compatible(self):
        """Test that None weights (default) works as before."""
        paths = SimulationPaths(
            paths=np.array([[100.0, 101.0], [100.0, 99.0]]),
            times=np.array([0.0, 0.01]),
            spot=100.0,
        )
        assert paths.weights is None
        mean = paths.mean_path()
        assert mean.shape == (2,)

    def test_weights_length_mismatch_raises(self):
        """Test that mismatched weights length raises ValueError."""
        with pytest.raises(ValueError, match="weights"):
            SimulationPaths(
                paths=np.array([[100.0, 101.0], [100.0, 99.0]]),
                times=np.array([0.0, 0.01]),
                spot=100.0,
                weights=np.array([1.0, 1.0, 1.0]),  # 3 weights for 2 paths
            )

    def test_uniform_weights_match_no_weights(self):
        """Test that uniform weights produce same result as no weights."""
        np.random.seed(42)
        data = np.random.randn(50, 10) * 10 + 100
        times = np.linspace(0, 1, 10)

        paths_no_w = SimulationPaths(paths=data, times=times, spot=100.0)
        paths_w = SimulationPaths(
            paths=data, times=times, spot=100.0,
            weights=np.ones(50),
        )

        np.testing.assert_allclose(
            paths_no_w.mean_path(), paths_w.mean_path(), rtol=1e-10
        )

    def test_mean_path_with_weights(self, weighted_paths):
        """Test mean_path uses weights."""
        mean_w = weighted_paths.mean_path()
        assert mean_w.shape == (20,)

        # Compare against unweighted
        unweighted = SimulationPaths(
            paths=weighted_paths.paths,
            times=weighted_paths.times,
            spot=weighted_paths.spot,
        )
        mean_no_w = unweighted.mean_path()

        # Weighted mean should differ from unweighted
        assert not np.allclose(mean_w, mean_no_w)

    def test_std_path_with_weights(self, weighted_paths):
        """Test std_path uses weights."""
        std_w = weighted_paths.std_path()
        assert std_w.shape == (20,)
        assert np.all(std_w >= 0)

    def test_statistics_weighted(self, weighted_paths):
        """Test statistics uses weights for mean calculation."""
        stats_w = weighted_paths.statistics()
        assert "mean" in stats_w

        # Compare with unweighted
        unweighted = SimulationPaths(
            paths=weighted_paths.paths,
            times=weighted_paths.times,
            spot=weighted_paths.spot,
        )
        stats_no_w = unweighted.statistics()

        # Weighted and unweighted means should differ
        assert stats_w["mean"] != pytest.approx(stats_no_w["mean"], rel=1e-6)

    def test_percentile_path_with_weights(self, weighted_paths):
        """Test percentile_path with weights."""
        p50 = weighted_paths.percentile_path(50)
        assert p50.shape == (20,)
