"""
Tests for PDE results module.

Tests for:
- PDESolution dataclass
- OptionPDEResult dataclass
- ConvergenceResult dataclass
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from quantpricer.numerics.pde.results import (
    PDESolution,
    OptionPDEResult,
    ConvergenceResult,
)


# =============================================================================
# Tests for PDESolution
# =============================================================================


class TestPDESolution:
    """Tests for PDESolution dataclass."""

    def test_creation_basic(self):
        """Test basic creation."""
        values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        grid_points = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

        result = PDESolution(
            values=values,
            grid_points=grid_points,
            n_spatial_points=5,
            n_time_steps=100,
            final_time=1.0,
            dt=0.01,
        )

        assert_array_equal(result.values, values)
        assert_array_equal(result.grid_points, grid_points)
        assert result.n_spatial_points == 5
        assert result.n_time_steps == 100
        assert result.final_time == 1.0
        assert result.dt == 0.01

    def test_default_values(self):
        """Test default values."""
        result = PDESolution(
            values=np.array([1.0, 2.0]),
            grid_points=np.array([0.0, 1.0]),
            n_spatial_points=2,
            n_time_steps=10,
            final_time=1.0,
            dt=0.1,
        )

        assert result.time_levels is None
        assert result.value_history is None
        assert result.max_change_final_step == 0.0
        assert result.converged is True
        assert result.warnings == ()

    def test_with_time_history(self):
        """Test with time evolution data."""
        values = np.array([0.0, 1.0, 2.0])
        grid_points = np.array([0.0, 0.5, 1.0])
        time_levels = np.array([0.0, 0.5, 1.0])
        value_history = np.array([
            [0.0, 0.5, 1.0],
            [0.0, 0.75, 1.5],
            [0.0, 1.0, 2.0],
        ])

        result = PDESolution(
            values=values,
            grid_points=grid_points,
            n_spatial_points=3,
            n_time_steps=2,
            final_time=1.0,
            dt=0.5,
            time_levels=time_levels,
            value_history=value_history,
        )

        assert_array_equal(result.time_levels, time_levels)
        assert_array_equal(result.value_history, value_history)

    def test_with_convergence_info(self):
        """Test with convergence diagnostics."""
        result = PDESolution(
            values=np.array([1.0, 2.0]),
            grid_points=np.array([0.0, 1.0]),
            n_spatial_points=2,
            n_time_steps=10,
            final_time=1.0,
            dt=0.1,
            max_change_final_step=0.001,
            converged=True,
            warnings=("Small time step used",),
        )

        assert result.max_change_final_step == 0.001
        assert result.converged is True
        assert result.warnings == ("Small time step used",)

    def test_not_converged(self):
        """Test with not converged flag."""
        result = PDESolution(
            values=np.array([1.0, 2.0]),
            grid_points=np.array([0.0, 1.0]),
            n_spatial_points=2,
            n_time_steps=10,
            final_time=1.0,
            dt=0.1,
            converged=False,
            warnings=("Did not converge", "Max iterations reached"),
        )

        assert result.converged is False
        assert len(result.warnings) == 2

    def test_interpolate(self):
        """Test interpolation at given point."""
        values = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
        grid_points = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

        result = PDESolution(
            values=values,
            grid_points=grid_points,
            n_spatial_points=5,
            n_time_steps=100,
            final_time=1.0,
            dt=0.01,
        )

        # Interpolate at grid point
        assert_allclose(result.interpolate(2.0), 4.0, rtol=1e-10)

        # Interpolate between grid points
        interp_val = result.interpolate(1.5)
        assert 1.0 < interp_val < 4.0

    def test_interpolate_at_boundary(self):
        """Test interpolation at boundaries."""
        values = np.array([0.0, 5.0, 10.0])
        grid_points = np.array([0.0, 0.5, 1.0])

        result = PDESolution(
            values=values,
            grid_points=grid_points,
            n_spatial_points=3,
            n_time_steps=10,
            final_time=1.0,
            dt=0.1,
        )

        assert_allclose(result.interpolate(0.0), 0.0, rtol=1e-10)
        assert_allclose(result.interpolate(1.0), 10.0, rtol=1e-10)

    def test_frozen(self):
        """Test that dataclass is frozen (immutable)."""
        result = PDESolution(
            values=np.array([1.0, 2.0]),
            grid_points=np.array([0.0, 1.0]),
            n_spatial_points=2,
            n_time_steps=10,
            final_time=1.0,
            dt=0.1,
        )

        with pytest.raises(AttributeError):
            result.final_time = 2.0


# =============================================================================
# Tests for OptionPDEResult
# =============================================================================


class TestOptionPDEResult:
    """Tests for OptionPDEResult dataclass."""

    def test_creation_basic(self):
        """Test basic creation."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
        )

        assert result.price == 10.5
        assert result.delta == 0.55
        assert result.gamma == 0.02
        assert result.theta == -5.0

    def test_default_values(self):
        """Test default values."""
        result = OptionPDEResult(
            price=10.0,
            delta=0.5,
            gamma=0.01,
            theta=-3.0,
        )

        assert result.vega is None
        assert result.rho is None
        assert result.exercise_boundary is None
        assert result.exercise_times is None
        assert result.solution is None
        assert result.converged is True
        assert result.n_spatial_points == 0
        assert result.n_time_steps == 0
        assert result.price_std_error is None

    def test_with_all_greeks(self):
        """Test with all Greeks."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
            vega=25.0,
            rho=10.0,
        )

        assert result.vega == 25.0
        assert result.rho == 10.0

    def test_american_option_with_boundary(self):
        """Test American option with exercise boundary."""
        exercise_boundary = np.array([95.0, 90.0, 85.0])
        exercise_times = np.array([0.25, 0.5, 0.75])

        result = OptionPDEResult(
            price=12.5,
            delta=0.6,
            gamma=0.03,
            theta=-4.0,
            exercise_boundary=exercise_boundary,
            exercise_times=exercise_times,
        )

        assert_array_equal(result.exercise_boundary, exercise_boundary)
        assert_array_equal(result.exercise_times, exercise_times)

    def test_with_solution(self):
        """Test with full solution attached."""
        solution = PDESolution(
            values=np.array([0.0, 5.0, 10.0]),
            grid_points=np.array([80.0, 100.0, 120.0]),
            n_spatial_points=3,
            n_time_steps=100,
            final_time=1.0,
            dt=0.01,
        )

        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
            solution=solution,
            n_spatial_points=3,
            n_time_steps=100,
        )

        assert result.solution is not None
        assert result.n_spatial_points == 3
        assert result.n_time_steps == 100

    def test_with_error_estimate(self):
        """Test with price error estimate."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
            price_std_error=0.01,
        )

        assert result.price_std_error == 0.01

    def test_npv_property(self):
        """Test npv property (alias for price)."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
        )

        assert result.npv == result.price
        assert result.npv == 10.5

    def test_to_dict_basic(self):
        """Test to_dict with basic Greeks."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
        )

        d = result.to_dict()

        assert d["price"] == 10.5
        assert d["delta"] == 0.55
        assert d["gamma"] == 0.02
        assert d["theta"] == -5.0
        assert d["converged"] is True
        assert "vega" not in d
        assert "rho" not in d

    def test_to_dict_with_optional_fields(self):
        """Test to_dict with optional fields."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
            vega=25.0,
            rho=10.0,
            price_std_error=0.01,
        )

        d = result.to_dict()

        assert d["vega"] == 25.0
        assert d["rho"] == 10.0
        assert d["price_std_error"] == 0.01

    def test_repr(self):
        """Test string representation."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
        )

        repr_str = repr(result)

        assert "OptionPDEResult" in repr_str
        assert "10.5" in repr_str
        assert "0.55" in repr_str or "delta" in repr_str

    def test_frozen(self):
        """Test that dataclass is frozen."""
        result = OptionPDEResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            theta=-5.0,
        )

        with pytest.raises(AttributeError):
            result.price = 11.0


# =============================================================================
# Tests for ConvergenceResult
# =============================================================================


class TestConvergenceResult:
    """Tests for ConvergenceResult dataclass."""

    def test_creation_basic(self):
        """Test basic creation."""
        result = ConvergenceResult(
            grid_sizes=(50, 100, 200, 400),
            prices=(10.45, 10.48, 10.495, 10.505),
            errors=(0.055, 0.025, 0.01, 0.0),
            convergence_order=2.0,
            extrapolated_price=10.51,
            error_estimate=0.005,
        )

        assert result.grid_sizes == (50, 100, 200, 400)
        assert result.prices == (10.45, 10.48, 10.495, 10.505)
        assert result.errors == (0.055, 0.025, 0.01, 0.0)
        assert result.convergence_order == 2.0
        assert result.extrapolated_price == 10.51
        assert result.error_estimate == 0.005

    def test_repr(self):
        """Test string representation."""
        result = ConvergenceResult(
            grid_sizes=(100, 200),
            prices=(10.0, 10.5),
            errors=(0.5, 0.0),
            convergence_order=2.0,
            extrapolated_price=10.51,
            error_estimate=0.01,
        )

        repr_str = repr(result)

        assert "ConvergenceResult" in repr_str
        assert "order" in repr_str
        assert "2.00" in repr_str
        assert "extrapolated" in repr_str

    def test_frozen(self):
        """Test that dataclass is frozen."""
        result = ConvergenceResult(
            grid_sizes=(100,),
            prices=(10.0,),
            errors=(0.1,),
            convergence_order=2.0,
            extrapolated_price=10.1,
            error_estimate=0.01,
        )

        with pytest.raises(AttributeError):
            result.convergence_order = 3.0

    def test_convergence_analysis_values(self):
        """Test typical convergence analysis values."""
        # Simulated O(h^2) convergence
        h_values = [0.1, 0.05, 0.025, 0.0125]
        grid_sizes = tuple(int(1.0 / h) for h in h_values)

        # True value = 10.0, with O(h^2) error
        true_value = 10.0
        prices = tuple(true_value + 0.1 * h**2 for h in h_values)
        errors = tuple(abs(p - true_value) for p in prices)

        result = ConvergenceResult(
            grid_sizes=grid_sizes,
            prices=prices,
            errors=errors,
            convergence_order=2.0,
            extrapolated_price=true_value,
            error_estimate=errors[-1],
        )

        # Verify structure
        assert len(result.grid_sizes) == 4
        assert len(result.prices) == 4
        assert len(result.errors) == 4

        # Errors should decrease
        for i in range(len(errors) - 1):
            assert result.errors[i] > result.errors[i + 1]


# =============================================================================
# Integration Tests
# =============================================================================


class TestPDEResultsIntegration:
    """Integration tests for PDE results."""

    def test_option_result_with_full_solution(self):
        """Test OptionPDEResult with embedded PDESolution."""
        # Create full solution
        n_points = 101
        grid = np.linspace(50, 150, n_points)
        values = np.maximum(100 - grid, 0)  # Put payoff

        solution = PDESolution(
            values=values,
            grid_points=grid,
            n_spatial_points=n_points,
            n_time_steps=200,
            final_time=1.0,
            dt=0.005,
            converged=True,
        )

        # Create option result
        result = OptionPDEResult(
            price=solution.interpolate(100.0),
            delta=-0.5,
            gamma=0.02,
            theta=-5.0,
            solution=solution,
            n_spatial_points=n_points,
            n_time_steps=200,
        )

        # Verify we can access solution through result
        assert result.solution is not None
        assert result.solution.n_spatial_points == n_points

        # Verify price matches interpolated value
        assert_allclose(result.price, solution.interpolate(100.0), rtol=1e-10)

    def test_convergence_result_consistency(self):
        """Test ConvergenceResult values are consistent."""
        # Create convergence data
        grid_sizes = (50, 100, 200, 400)
        prices = (10.45, 10.48, 10.495, 10.505)

        # Errors computed relative to finest grid
        errors = tuple(abs(p - prices[-1]) for p in prices)

        # Estimate convergence order from error ratios
        # For O(h^p): error ratio = 2^p when grid doubles
        error_ratios = [errors[i] / errors[i+1] for i in range(len(errors) - 2)]
        avg_ratio = np.mean(error_ratios) if error_ratios else 2.0
        estimated_order = np.log2(avg_ratio) if avg_ratio > 1 else 2.0

        result = ConvergenceResult(
            grid_sizes=grid_sizes,
            prices=prices,
            errors=errors,
            convergence_order=estimated_order,
            extrapolated_price=10.51,
            error_estimate=errors[-2] / 3,  # Richardson extrapolation estimate
        )

        assert result.extrapolated_price > prices[-1]
        assert result.error_estimate < errors[-2]
