"""
Tests for Extreme Value Theory (EVT) methods.

Tests PeaksOverThreshold, BlockMaxima, and convenience functions
for VaR/CVaR estimation.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.stats.extreme_value import (
    PeaksOverThreshold,
    BlockMaxima,
    pot_var,
    pot_cvar,
    historical_var,
    historical_cvar,
)


# =============================================================================
# Test data generation
# =============================================================================


def generate_heavy_tailed_data(n: int = 5000, seed: int = 42) -> np.ndarray:
    """Generate heavy-tailed data for testing."""
    rng = np.random.default_rng(seed)
    # Mix of normal and heavy-tailed (Pareto) for realistic loss distribution
    normal = rng.normal(0, 1, n)
    pareto = rng.pareto(2.0, n) * 0.5  # Heavy tail
    return np.abs(normal) + pareto


def generate_block_data(n_blocks: int = 20, block_size: int = 252, seed: int = 42) -> np.ndarray:
    """Generate data suitable for block maxima analysis."""
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, n_blocks * block_size)


# =============================================================================
# Tests for PeaksOverThreshold
# =============================================================================


class TestPeaksOverThreshold:
    """Tests for Peaks Over Threshold method."""

    def test_basic_fit(self):
        """Test basic GPD fitting."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold(threshold_quantile=0.95)

        result = pot.fit(data, confidence=0.99)

        # Check result structure
        assert result.var > 0
        assert result.cvar >= result.var  # CVaR >= VaR always
        assert result.threshold > 0
        assert result.n_exceedances > 0
        assert 0 < result.exceedance_rate < 1
        assert result.confidence == 0.99

    def test_explicit_threshold(self):
        """Test with explicit threshold value."""
        data = generate_heavy_tailed_data()
        explicit_threshold = np.percentile(data, 90)

        pot = PeaksOverThreshold(threshold=explicit_threshold)
        result = pot.fit(data)

        assert result.threshold == pytest.approx(explicit_threshold)

    def test_var_increases_with_confidence(self):
        """Test VaR increases with higher confidence level."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold(threshold_quantile=0.95)

        result_95 = pot.fit(data, confidence=0.95)
        result_99 = pot.fit(data, confidence=0.99)

        assert result_99.var > result_95.var

    def test_cvar_greater_than_var(self):
        """Test CVaR is always >= VaR."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold(threshold_quantile=0.95)

        for confidence in [0.90, 0.95, 0.99]:
            result = pot.fit(data, confidence=confidence)
            assert result.cvar >= result.var

    def test_too_few_exceedances(self):
        """Test error when too few exceedances."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        pot = PeaksOverThreshold(threshold_quantile=0.99)  # Too high threshold

        with pytest.raises(ValueError, match="Too few exceedances"):
            pot.fit(data)

    def test_handles_nan(self):
        """Test NaN values are handled."""
        data = generate_heavy_tailed_data()
        data_with_nan = np.concatenate([data, [np.nan, np.nan, np.nan]])

        pot = PeaksOverThreshold(threshold_quantile=0.95)
        result = pot.fit(data_with_nan)

        # Should produce valid result
        assert not np.isnan(result.var)
        assert not np.isnan(result.cvar)

    def test_info_contains_metadata(self):
        """Test result info contains useful metadata."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold(threshold_quantile=0.95)

        result = pot.fit(data)

        assert "n_total" in result.info
        assert "method" in result.info
        assert result.info["method"] == "POT"

    def test_return_level(self):
        """Test return level calculation."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold(threshold_quantile=0.95)

        return_level, result = pot.return_level(data, period=10, n_obs_per_period=252)

        # Return level should be greater than 99% VaR (10-year is more extreme)
        assert return_level > result.var
        assert result.return_level == pytest.approx(return_level)
        assert result.return_period == 10

    def test_threshold_stability_plot(self):
        """Test threshold stability plot data generation."""
        data = generate_heavy_tailed_data()
        pot = PeaksOverThreshold()

        thresholds, shapes, scales = pot.threshold_stability_plot(data, n_thresholds=20)

        assert len(thresholds) == 20
        assert len(shapes) == 20
        assert len(scales) == 20

        # Some values should be valid (not all NaN)
        assert np.sum(~np.isnan(shapes)) > 10
        assert np.sum(~np.isnan(scales)) > 10


# =============================================================================
# Tests for BlockMaxima
# =============================================================================


class TestBlockMaxima:
    """Tests for Block Maxima method."""

    def test_basic_fit(self):
        """Test basic GEV fitting."""
        data = generate_block_data(n_blocks=20, block_size=252)
        bm = BlockMaxima(block_size=252)

        result = bm.fit(data, confidence=0.99)

        # Check result structure
        assert result.var > 0
        assert result.cvar >= result.var
        assert result.n_exceedances == 20  # Number of blocks
        assert result.exceedance_rate == 1.0
        assert result.confidence == 0.99

    def test_gev_parameters(self):
        """Test GEV parameters are extracted."""
        data = generate_block_data()
        bm = BlockMaxima(block_size=252)

        result = bm.fit(data)

        # Check GEV-specific parameters
        assert result.loc is not None
        assert result.scale > 0
        # Shape can be positive, negative, or zero

    def test_too_few_blocks(self):
        """Test error with too few blocks."""
        data = np.random.randn(100)  # Less than 5 blocks of 252
        bm = BlockMaxima(block_size=252)

        with pytest.raises(ValueError, match="Too few blocks"):
            bm.fit(data)

    def test_info_contains_block_metadata(self):
        """Test result info contains block metadata."""
        data = generate_block_data()
        bm = BlockMaxima(block_size=252)

        result = bm.fit(data)

        assert "n_blocks" in result.info
        assert "block_size" in result.info
        assert result.info["method"] == "Block Maxima"

    def test_return_level(self):
        """Test return level calculation."""
        data = generate_block_data(n_blocks=20)
        bm = BlockMaxima(block_size=252)

        return_level, result = bm.return_level(data, period=10)

        # Return level for 10-block period should be large
        assert return_level > result.var
        assert result.return_level == pytest.approx(return_level)
        assert result.return_period == 10

    def test_different_block_sizes(self):
        """Test with different block sizes."""
        data = generate_block_data(n_blocks=50, block_size=100)

        # Weekly blocks
        bm_weekly = BlockMaxima(block_size=5)
        result_weekly = bm_weekly.fit(data)

        # Monthly blocks
        bm_monthly = BlockMaxima(block_size=21)
        result_monthly = bm_monthly.fit(data)

        # Monthly maxima should be larger on average
        # (VaR based on larger block maxima)
        assert result_monthly.var != result_weekly.var


# =============================================================================
# Tests for convenience functions
# =============================================================================


class TestConvenienceFunctions:
    """Tests for VaR/CVaR convenience functions."""

    def test_pot_var(self):
        """Test pot_var convenience function."""
        data = generate_heavy_tailed_data()

        var = pot_var(data, confidence=0.99, threshold_quantile=0.95)

        assert var > 0
        assert var < np.max(data)  # VaR should be less than max

    def test_pot_cvar(self):
        """Test pot_cvar convenience function."""
        data = generate_heavy_tailed_data()

        var = pot_var(data, confidence=0.99)
        cvar = pot_cvar(data, confidence=0.99)

        # CVaR >= VaR
        assert cvar >= var

    def test_historical_var(self):
        """Test historical VaR (simple percentile)."""
        data = generate_heavy_tailed_data()

        var = historical_var(data, confidence=0.99)

        # Should match 99th percentile
        expected = np.percentile(data, 99)
        assert var == pytest.approx(expected)

    def test_historical_cvar(self):
        """Test historical CVaR (expected shortfall)."""
        data = generate_heavy_tailed_data()

        var = historical_var(data, confidence=0.99)
        cvar = historical_cvar(data, confidence=0.99)

        # CVaR should be mean of values above VaR
        expected = np.mean(data[data >= var])
        assert cvar == pytest.approx(expected)

    def test_historical_vs_pot(self):
        """Test historical and POT methods give reasonable results."""
        data = generate_heavy_tailed_data()

        hist_var = historical_var(data, confidence=0.99)
        pot_var_result = pot_var(data, confidence=0.99)

        # Both should be in similar range (within 50%)
        ratio = pot_var_result / hist_var
        assert 0.5 < ratio < 2.0

    def test_handles_negative_returns(self):
        """Test with negative returns (losses)."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.02, 1000)
        losses = -returns

        # VaR on losses
        var = pot_var(losses, confidence=0.95)
        assert var > 0  # Positive loss value


# =============================================================================
# Integration tests
# =============================================================================


class TestIntegration:
    """Integration tests for EVT methods."""

    def test_pot_vs_block_maxima_consistency(self):
        """Test POT and Block Maxima give different but valid results.

        POT and Block Maxima methods can give quite different VaR estimates
        since they model different aspects of the tail distribution.
        This test verifies both produce positive, finite values.
        """
        data = generate_heavy_tailed_data(n=10000)

        pot = PeaksOverThreshold(threshold_quantile=0.95)
        pot_result = pot.fit(data, confidence=0.99)

        bm = BlockMaxima(block_size=50)  # 200 blocks
        bm_result = bm.fit(data, confidence=0.99)

        # Both should produce valid positive results
        assert pot_result.var > 0
        assert bm_result.var > 0
        assert np.isfinite(pot_result.var)
        assert np.isfinite(bm_result.var)

    def test_reproducibility(self):
        """Test results are reproducible with same data."""
        data = generate_heavy_tailed_data()

        pot = PeaksOverThreshold(threshold_quantile=0.95)
        result1 = pot.fit(data, confidence=0.99)
        result2 = pot.fit(data, confidence=0.99)

        assert result1.var == result2.var
        assert result1.cvar == result2.cvar
        assert result1.shape == result2.shape

    def test_edge_case_exponential_tail(self):
        """Test with exactly exponential tail (shape ~ 0)."""
        rng = np.random.default_rng(42)
        # Exponential has shape parameter = 0 in GPD
        data = rng.exponential(scale=1.0, size=5000)

        pot = PeaksOverThreshold(threshold_quantile=0.90)
        result = pot.fit(data)

        # Shape should be close to 0
        assert abs(result.shape) < 0.5

    def test_edge_case_heavy_tail(self):
        """Test with very heavy tail (Pareto)."""
        rng = np.random.default_rng(42)
        # Pareto with alpha=1.5 (very heavy)
        data = rng.pareto(a=1.5, size=5000) + 1

        pot = PeaksOverThreshold(threshold_quantile=0.90)
        result = pot.fit(data)

        # Shape should be positive (heavy tail)
        assert result.shape > 0

    def test_very_heavy_tail_infinite_cvar(self):
        """Test with extremely heavy tail where CVaR is infinite."""
        rng = np.random.default_rng(42)
        # Pareto with alpha < 1 has infinite mean, so shape > 1 in GPD
        # Generate very heavy-tailed data
        data = rng.pareto(a=0.8, size=10000) + 1

        pot = PeaksOverThreshold(threshold_quantile=0.90)
        result = pot.fit(data)

        # For very heavy tails (shape >= 1), CVaR is infinite
        if result.shape >= 1:
            assert result.cvar == float("inf")

    def test_exponential_tail_pot(self):
        """Test POT with pure exponential data (shape ~ 0)."""
        rng = np.random.default_rng(42)
        # Exponential distribution has GPD shape = 0
        data = rng.exponential(scale=2.0, size=10000)

        pot = PeaksOverThreshold(threshold_quantile=0.90)
        result = pot.fit(data, confidence=0.99)

        # Shape should be close to 0
        assert abs(result.shape) < 0.3

    def test_exponential_tail_return_level(self):
        """Test return level calculation with exponential tail."""
        rng = np.random.default_rng(42)
        data = rng.exponential(scale=2.0, size=10000)

        pot = PeaksOverThreshold(threshold_quantile=0.90)
        return_level, result = pot.return_level(data, period=10)

        # Should still compute a finite return level
        assert np.isfinite(return_level)
        assert return_level > result.threshold

    def test_block_maxima_exponential_return_level(self):
        """Test block maxima return level with near-exponential tail."""
        rng = np.random.default_rng(42)
        # Generate data with light tail (will have shape close to 0)
        data = rng.exponential(scale=1.0, size=5000)

        bm = BlockMaxima(block_size=50)
        return_level, result = bm.return_level(data, period=10)

        assert np.isfinite(return_level)

    def test_threshold_stability_high_thresholds(self):
        """Test stability plot handles high thresholds with few exceedances."""
        rng = np.random.default_rng(42)
        # Small dataset where high thresholds have < 10 exceedances
        data = rng.normal(0, 1, 200)

        pot = PeaksOverThreshold()
        thresholds, shapes, scales = pot.threshold_stability_plot(data, n_thresholds=30)

        # High thresholds should produce NaN (too few exceedances)
        # At least some values should be NaN
        assert np.sum(np.isnan(shapes)) > 0
        assert np.sum(np.isnan(scales)) > 0
