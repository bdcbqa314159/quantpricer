"""
Tests for Monte Carlo results module.

Tests for:
- MonteCarloResult dataclass
- GreeksResult dataclass
- AmericanMCResult dataclass
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.monte_carlo.results import (
    MonteCarloResult,
    GreeksResult,
    AmericanMCResult,
)


# =============================================================================
# Tests for MonteCarloResult
# =============================================================================


class TestMonteCarloResult:
    """Tests for MonteCarloResult dataclass."""

    def test_creation_basic(self):
        """Test basic result creation."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
        )
        assert result.value == 10.5
        assert result.std_error == 0.1
        assert result.n_paths == 10000

    def test_default_values(self):
        """Test default values."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=1000,
        )
        assert result.elapsed_time == 0.0
        assert result.converged is True
        assert result.variance_reduction_factor == 1.0
        assert result.raw_std_error is None
        assert result.metadata == {}

    def test_confidence_interval_auto_computed(self):
        """Test that confidence interval is computed automatically."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=1000,
        )
        assert result.confidence_interval is not None
        lower, upper = result.confidence_interval
        assert_allclose(lower, 10.0 - 1.96 * 0.1, rtol=1e-10)
        assert_allclose(upper, 10.0 + 1.96 * 0.1, rtol=1e-10)

    def test_confidence_interval_provided(self):
        """Test that provided confidence interval is used."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=1000,
            confidence_interval=(9.5, 10.5),
        )
        assert result.confidence_interval == (9.5, 10.5)

    def test_confidence_interval_zero_std_error(self):
        """Test confidence interval with zero std error."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.0,
            n_paths=1000,
        )
        # Should not compute CI when std_error is 0
        assert result.confidence_interval is None

    def test_relative_error(self):
        """Test relative error calculation."""
        result = MonteCarloResult(
            value=100.0,
            std_error=1.0,
            n_paths=1000,
        )
        assert_allclose(result.relative_error, 0.01, rtol=1e-10)

    def test_relative_error_zero_value(self):
        """Test relative error with zero value."""
        result = MonteCarloResult(
            value=0.0,
            std_error=0.1,
            n_paths=1000,
        )
        assert result.relative_error == float("inf")

    def test_relative_error_small_value(self):
        """Test relative error with very small value."""
        result = MonteCarloResult(
            value=1e-20,
            std_error=0.1,
            n_paths=1000,
        )
        assert result.relative_error == float("inf")

    def test_paths_per_second(self):
        """Test throughput calculation."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=2.0,
        )
        assert_allclose(result.paths_per_second, 50000.0, rtol=1e-10)

    def test_paths_per_second_zero_time(self):
        """Test throughput with zero elapsed time."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=1000,
            elapsed_time=0.0,
        )
        assert result.paths_per_second == float("inf")

    def test_summary(self):
        """Test summary output."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=1.5,
        )
        summary = result.summary()
        assert "10.5" in summary
        assert "0.1" in summary
        assert "100,000" in summary

    def test_summary_variance_reduction(self):
        """Test summary with variance reduction."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=1.5,
            variance_reduction_factor=5.0,
        )
        summary = result.summary()
        assert "VR Factor" in summary
        assert "5.00" in summary

    def test_summary_not_converged(self):
        """Test summary when not converged."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=100000,
            converged=False,
        )
        summary = result.summary()
        assert "WARNING" in summary
        assert "converge" in summary.lower()

    def test_to_dict(self):
        """Test conversion to dictionary."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=1.5,
            metadata={"model": "GBM"},
        )
        d = result.to_dict()
        assert d["value"] == 10.5
        assert d["std_error"] == 0.1
        assert d["n_paths"] == 100000
        assert d["elapsed_time"] == 1.5
        assert d["model"] == "GBM"
        assert "relative_error" in d

    def test_metadata(self):
        """Test metadata handling."""
        result = MonteCarloResult(
            value=10.0,
            std_error=0.1,
            n_paths=1000,
            metadata={"method": "antithetic", "seed": 42},
        )
        assert result.metadata["method"] == "antithetic"
        assert result.metadata["seed"] == 42

    def test_full_creation(self):
        """Test creation with all fields."""
        result = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=2.5,
            converged=True,
            confidence_interval=(10.3, 10.7),
            variance_reduction_factor=3.5,
            raw_std_error=0.35,
            metadata={"algo": "quasi"},
        )
        assert result.value == 10.5
        assert result.variance_reduction_factor == 3.5
        assert result.raw_std_error == 0.35
        assert result.confidence_interval == (10.3, 10.7)


# =============================================================================
# Tests for GreeksResult
# =============================================================================


class TestGreeksResult:
    """Tests for GreeksResult dataclass."""

    def test_creation_basic(self):
        """Test basic creation."""
        greeks = GreeksResult()
        assert greeks.delta == 0.0
        assert greeks.gamma == 0.0
        assert greeks.vega == 0.0
        assert greeks.theta == 0.0
        assert greeks.rho == 0.0

    def test_creation_with_values(self):
        """Test creation with values."""
        greeks = GreeksResult(
            delta=0.55,
            gamma=0.02,
            vega=25.0,
            theta=-5.0,
            rho=10.0,
        )
        assert greeks.delta == 0.55
        assert greeks.gamma == 0.02
        assert greeks.vega == 25.0
        assert greeks.theta == -5.0
        assert greeks.rho == 10.0

    def test_std_errors(self):
        """Test standard errors handling."""
        greeks = GreeksResult(
            delta=0.55,
            std_errors={"delta": 0.01, "gamma": 0.001},
        )
        assert greeks.std_errors["delta"] == 0.01
        assert greeks.std_errors["gamma"] == 0.001

    def test_to_dict(self):
        """Test conversion to dictionary."""
        greeks = GreeksResult(
            delta=0.55,
            gamma=0.02,
            vega=25.0,
            theta=-5.0,
            rho=10.0,
        )
        d = greeks.to_dict()
        assert d["delta"] == 0.55
        assert d["gamma"] == 0.02
        assert d["vega"] == 25.0
        assert d["theta"] == -5.0
        assert d["rho"] == 10.0


# =============================================================================
# Tests for AmericanMCResult
# =============================================================================


class TestAmericanMCResult:
    """Tests for AmericanMCResult dataclass."""

    def test_creation_basic(self):
        """Test basic creation (inherits from MonteCarloResult)."""
        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
        )
        assert result.value == 10.5
        assert result.std_error == 0.1
        assert result.n_paths == 10000

    def test_inherited_properties(self):
        """Test that inherited properties work."""
        result = AmericanMCResult(
            value=100.0,
            std_error=1.0,
            n_paths=10000,
            elapsed_time=5.0,
        )
        assert_allclose(result.relative_error, 0.01)
        assert_allclose(result.paths_per_second, 2000.0)

    def test_american_specific_fields(self):
        """Test American-specific fields."""
        exercise_boundary = np.array([95.0, 90.0, 85.0])
        continuation_values = np.array([5.0, 6.0, 7.0])
        exercise_probs = np.array([0.1, 0.2, 0.3])

        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
            exercise_boundary=exercise_boundary,
            continuation_values=continuation_values,
            exercise_probabilities=exercise_probs,
            optimal_exercise_date=0.5,
        )

        assert result.optimal_exercise_date == 0.5
        np.testing.assert_array_equal(result.exercise_boundary, exercise_boundary)
        np.testing.assert_array_equal(result.continuation_values, continuation_values)
        np.testing.assert_array_equal(result.exercise_probabilities, exercise_probs)

    def test_early_exercise_premium(self):
        """Test early exercise premium calculation."""
        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
        )
        european_value = 9.5
        premium = result.early_exercise_premium(european_value)
        assert_allclose(premium, 1.0, rtol=1e-10)

    def test_early_exercise_premium_negative(self):
        """Test early exercise premium when American < European (shouldn't happen in theory)."""
        result = AmericanMCResult(
            value=9.0,
            std_error=0.1,
            n_paths=10000,
        )
        european_value = 9.5
        premium = result.early_exercise_premium(european_value)
        assert_allclose(premium, -0.5, rtol=1e-10)

    def test_inherited_summary(self):
        """Test that inherited summary method works."""
        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
            elapsed_time=1.0,
        )
        summary = result.summary()
        assert "10.5" in summary
        assert "10,000" in summary

    def test_inherited_to_dict(self):
        """Test that inherited to_dict works."""
        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
        )
        d = result.to_dict()
        assert d["value"] == 10.5
        assert d["n_paths"] == 10000

    def test_default_american_fields(self):
        """Test default values for American-specific fields."""
        result = AmericanMCResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
        )
        assert result.exercise_boundary is None
        assert result.continuation_values is None
        assert result.exercise_probabilities is None
        assert result.optimal_exercise_date is None


# =============================================================================
# Integration tests
# =============================================================================


class TestResultsIntegration:
    """Integration tests for results classes."""

    def test_result_comparison(self):
        """Test comparing multiple results."""
        result1 = MonteCarloResult(
            value=10.5,
            std_error=0.2,
            n_paths=10000,
            elapsed_time=0.5,  # Fast but imprecise
        )
        result2 = MonteCarloResult(
            value=10.4,
            std_error=0.1,
            n_paths=100000,
            elapsed_time=10.0,  # Slow but precise
        )

        # Second result is more precise
        assert result2.std_error < result1.std_error
        assert result2.relative_error < result1.relative_error

        # First result has better throughput (20000 vs 10000 paths/sec)
        assert result1.paths_per_second > result2.paths_per_second

    def test_variance_reduction_effectiveness(self):
        """Test assessing variance reduction effectiveness."""
        # With variance reduction
        result_vr = MonteCarloResult(
            value=10.5,
            std_error=0.1,
            n_paths=10000,
            variance_reduction_factor=4.0,
            raw_std_error=0.4,
        )

        # VR reduced std error by factor of 4
        assert_allclose(result_vr.raw_std_error / result_vr.std_error, 4.0, rtol=1e-10)

    def test_american_vs_european(self):
        """Test comparing American and European results."""
        european = MonteCarloResult(
            value=9.5,
            std_error=0.1,
            n_paths=10000,
        )
        american = AmericanMCResult(
            value=10.5,
            std_error=0.15,
            n_paths=10000,
        )

        premium = american.early_exercise_premium(european.value)
        assert premium > 0  # American should be worth more
