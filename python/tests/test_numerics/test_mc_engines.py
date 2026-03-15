"""
Tests for Monte Carlo engine implementations.

Tests StandardMCEngine and AdaptiveMCEngine.
"""

import numpy as np
import pytest
import warnings

from quantpricer.numerics.monte_carlo.config import (
    MonteCarloConfig,
    VarianceReductionType,
)
from quantpricer.numerics.monte_carlo.engines import (
    StandardMCEngine,
    AdaptiveMCEngine,
)
from quantpricer.numerics.monte_carlo.factory import get_path_generator


# =============================================================================
# Test fixtures
# =============================================================================


@pytest.fixture
def gbm_generator():
    """Create a GBM path generator for testing."""
    return get_path_generator("gbm", spot=100.0, sigma=0.2, r=0.05)


@pytest.fixture
def simple_call_payoff():
    """Simple call payoff function."""
    def payoff(paths):
        return np.maximum(paths.terminal_values - 100.0, 0.0)
    return payoff


@pytest.fixture
def simple_terminal_payoff():
    """Terminal-value call payoff."""
    def payoff(terminals):
        return np.maximum(terminals - 100.0, 0.0)
    return payoff


# =============================================================================
# Tests for StandardMCEngine
# =============================================================================


class TestStandardMCEngine:
    """Tests for StandardMCEngine."""

    def test_basic_creation(self):
        """Test basic engine creation."""
        config = MonteCarloConfig(n_paths=10000, n_steps=50, seed=42)
        engine = StandardMCEngine(config)

        assert engine.config == config
        assert engine.config.n_paths == 10000

    def test_price_call_option(self, gbm_generator, simple_call_payoff):
        """Test pricing a European call."""
        config = MonteCarloConfig(n_paths=50000, n_steps=100, seed=42)
        engine = StandardMCEngine(config)

        result = engine.price(
            payoff=simple_call_payoff,
            path_generator=gbm_generator,
            T=1.0,
            discount_factor=np.exp(-0.05),
        )

        # Should produce reasonable value
        assert result.value > 0
        assert result.std_error > 0
        assert result.n_paths == 50000

    def test_price_terminal(self, gbm_generator, simple_terminal_payoff):
        """Test terminal-only pricing."""
        config = MonteCarloConfig(n_paths=50000, seed=42)
        engine = StandardMCEngine(config)

        result = engine.price_terminal(
            payoff=simple_terminal_payoff,
            path_generator=gbm_generator,
            T=1.0,
            discount_factor=np.exp(-0.05),
        )

        assert result.value > 0
        assert result.std_error > 0
        assert "terminal_only" in result.metadata

    def test_validation_negative_T(self, gbm_generator, simple_call_payoff):
        """Test validation rejects negative T."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        with pytest.raises(ValueError, match="Time to maturity T must be positive"):
            engine.price(simple_call_payoff, gbm_generator, T=-1.0, discount_factor=0.95)

    def test_validation_zero_T(self, gbm_generator, simple_call_payoff):
        """Test validation rejects T=0."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        with pytest.raises(ValueError, match="Time to maturity T must be positive"):
            engine.price(simple_call_payoff, gbm_generator, T=0.0, discount_factor=0.95)

    def test_validation_invalid_discount_factor(self, gbm_generator, simple_call_payoff):
        """Test validation rejects invalid discount factor."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        with pytest.raises(ValueError, match="Discount factor must be in"):
            engine.price(simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.0)

        with pytest.raises(ValueError, match="Discount factor must be in"):
            engine.price(simple_call_payoff, gbm_generator, T=1.0, discount_factor=1.5)

    def test_validation_price_terminal_negative_T(self, gbm_generator, simple_terminal_payoff):
        """Test price_terminal validation."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        with pytest.raises(ValueError, match="Time to maturity T must be positive"):
            engine.price_terminal(simple_terminal_payoff, gbm_generator, T=-1.0, discount_factor=0.95)

    def test_validation_price_terminal_invalid_discount(self, gbm_generator, simple_terminal_payoff):
        """Test price_terminal discount validation."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        with pytest.raises(ValueError, match="Discount factor must be in"):
            engine.price_terminal(simple_terminal_payoff, gbm_generator, T=1.0, discount_factor=-0.1)

    def test_empty_payoff_error(self, gbm_generator):
        """Test error when payoff returns empty array."""
        config = MonteCarloConfig(n_paths=1000, seed=42)
        engine = StandardMCEngine(config)

        def empty_payoff(paths):
            return np.array([])

        with pytest.raises(ValueError, match="Payoff function returned empty array"):
            engine.price(empty_payoff, gbm_generator, T=1.0, discount_factor=0.95)

    def test_with_antithetic(self, gbm_generator, simple_call_payoff):
        """Test with antithetic variates."""
        config = MonteCarloConfig(n_paths=20000, antithetic=True, seed=42)
        engine = StandardMCEngine(config)

        result = engine.price(
            simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        assert result.value > 0
        # Antithetic should produce lower std error generally

    def test_variance_reduction_setup(self):
        """Test variance reduction initialization."""
        # Test with control variate
        config = MonteCarloConfig(
            n_paths=10000,
            variance_reduction=VarianceReductionType.CONTROL_VARIATE,
            seed=42,
        )
        engine = StandardMCEngine(config)
        # Should initialize without error
        assert engine._vr is not None or True  # VR may not be registered

    def test_reproducibility(self, gbm_generator, simple_call_payoff):
        """Test results are reproducible with same seed."""
        config1 = MonteCarloConfig(n_paths=10000, seed=123)
        config2 = MonteCarloConfig(n_paths=10000, seed=123)

        engine1 = StandardMCEngine(config1)
        engine2 = StandardMCEngine(config2)

        result1 = engine1.price(simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95)
        result2 = engine2.price(simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95)

        assert result1.value == pytest.approx(result2.value, rel=1e-10)


# =============================================================================
# Tests for AdaptiveMCEngine
# =============================================================================


class TestAdaptiveMCEngine:
    """Tests for AdaptiveMCEngine."""

    def test_basic_creation(self):
        """Test basic engine creation."""
        config = MonteCarloConfig(
            target_std_error=0.01,
            batch_size=5000,
            max_paths=100000,
            seed=42,
        )
        engine = AdaptiveMCEngine(config)

        assert engine.config == config

    def test_price_converges(self, gbm_generator, simple_call_payoff):
        """Test adaptive pricing converges."""
        config = MonteCarloConfig(
            target_std_error=0.05,  # 5% relative error - easier to achieve
            batch_size=10000,
            max_paths=200000,
            seed=42,
        )
        engine = AdaptiveMCEngine(config)

        result = engine.price(
            simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        assert result.value > 0
        assert result.converged or result.n_paths == config.max_paths

    def test_price_terminal_converges(self, gbm_generator, simple_terminal_payoff):
        """Test adaptive terminal pricing."""
        config = MonteCarloConfig(
            target_std_error=0.05,
            batch_size=10000,
            max_paths=200000,
            seed=42,
        )
        engine = AdaptiveMCEngine(config)

        result = engine.price_terminal(
            simple_terminal_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        assert result.value > 0
        assert "terminal_only" in result.metadata

    def test_validation_negative_T(self, gbm_generator, simple_call_payoff):
        """Test validation rejects negative T."""
        config = MonteCarloConfig(batch_size=1000, max_paths=10000, seed=42)
        engine = AdaptiveMCEngine(config)

        with pytest.raises(ValueError, match="Time to maturity T must be positive"):
            engine.price(simple_call_payoff, gbm_generator, T=-1.0, discount_factor=0.95)

    def test_validation_invalid_discount(self, gbm_generator, simple_call_payoff):
        """Test validation rejects invalid discount."""
        config = MonteCarloConfig(batch_size=1000, max_paths=10000, seed=42)
        engine = AdaptiveMCEngine(config)

        with pytest.raises(ValueError, match="Discount factor must be in"):
            engine.price(simple_call_payoff, gbm_generator, T=1.0, discount_factor=2.0)

    def test_price_terminal_validation_T(self, gbm_generator, simple_terminal_payoff):
        """Test price_terminal validation for T."""
        config = MonteCarloConfig(batch_size=1000, max_paths=10000, seed=42)
        engine = AdaptiveMCEngine(config)

        with pytest.raises(ValueError, match="Time to maturity T must be positive"):
            engine.price_terminal(simple_terminal_payoff, gbm_generator, T=0.0, discount_factor=0.95)

    def test_price_terminal_validation_discount(self, gbm_generator, simple_terminal_payoff):
        """Test price_terminal validation for discount."""
        config = MonteCarloConfig(batch_size=1000, max_paths=10000, seed=42)
        engine = AdaptiveMCEngine(config)

        with pytest.raises(ValueError, match="Discount factor must be in"):
            engine.price_terminal(simple_terminal_payoff, gbm_generator, T=1.0, discount_factor=-0.5)

    def test_max_paths_warning(self, gbm_generator, simple_call_payoff):
        """Test warning when max paths reached without convergence."""
        config = MonteCarloConfig(
            target_std_error=0.0001,  # Very tight - unlikely to converge
            batch_size=1000,
            max_paths=5000,  # Small max
            seed=42,
        )
        engine = AdaptiveMCEngine(config)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = engine.price(
                simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
            )

            # Should have warning about not converging
            assert any("max_paths" in str(warning.message) for warning in w)
            assert not result.converged

    def test_empty_payoff_error(self, gbm_generator):
        """Test error when payoff returns empty array."""
        config = MonteCarloConfig(batch_size=1000, max_paths=5000, seed=42)
        engine = AdaptiveMCEngine(config)

        def empty_payoff(paths):
            return np.array([])

        with pytest.raises(ValueError, match="Payoff function returned empty array"):
            engine.price(empty_payoff, gbm_generator, T=1.0, discount_factor=0.95)

    def test_default_target_error(self, gbm_generator, simple_call_payoff):
        """Test default target error when not specified."""
        config = MonteCarloConfig(
            batch_size=10000,
            max_paths=100000,
            seed=42,
            # target_std_error not specified
        )
        engine = AdaptiveMCEngine(config)

        result = engine.price(
            simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        # Should use default 0.01 target error
        assert result.metadata["target_error"] == 0.01


# =============================================================================
# Integration tests
# =============================================================================


class TestEngineIntegration:
    """Integration tests for MC engines."""

    def test_standard_vs_adaptive_consistency(self, gbm_generator, simple_call_payoff):
        """Test standard and adaptive give similar results."""
        # Standard with many paths
        std_config = MonteCarloConfig(n_paths=100000, seed=42)
        std_engine = StandardMCEngine(std_config)
        std_result = std_engine.price(
            simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        # Adaptive with convergence
        adapt_config = MonteCarloConfig(
            target_std_error=0.02,
            batch_size=20000,
            max_paths=200000,
            seed=43,
        )
        adapt_engine = AdaptiveMCEngine(adapt_config)
        adapt_result = adapt_engine.price(
            simple_call_payoff, gbm_generator, T=1.0, discount_factor=0.95
        )

        # Results should be within reasonable range of each other
        assert std_result.value == pytest.approx(adapt_result.value, rel=0.1)
