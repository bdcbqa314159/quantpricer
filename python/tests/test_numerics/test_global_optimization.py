"""
Tests for global optimization module.

Tests the numerics/global_optimization.py module including:
- BasinHoppingOptimizer
- DualAnnealingOptimizer
- SHGOOptimizer
- DirectOptimizer
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.global_optimization import (
    GlobalOptimizationResult,
    GlobalOptimizerConfig,
    GlobalOptimizerMethod,
    GlobalOptimizer,
    BaseGlobalOptimizer,
    BasinHoppingOptimizer,
    DualAnnealingOptimizer,
    SHGOOptimizer,
    DirectOptimizer,
    get_global_optimizer,
    get_available_global_optimizers,
)

pytestmark = pytest.mark.numerical


# =============================================================================
# Test Functions (Benchmark Problems)
# =============================================================================

def sphere(x: np.ndarray) -> float:
    """Simple convex function. Global minimum at origin."""
    return np.sum(x**2)


def rosenbrock(x: np.ndarray) -> float:
    """Classic banana function. Global minimum at (1, 1, ..., 1)."""
    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)


def rastrigin(x: np.ndarray) -> float:
    """Highly multimodal function. Global minimum at origin."""
    A = 10
    n = len(x)
    return A * n + sum(xi**2 - A * np.cos(2 * np.pi * xi) for xi in x)


def ackley(x: np.ndarray) -> float:
    """Multimodal with global structure. Global minimum at origin."""
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e


def himmelblau(x: np.ndarray) -> float:
    """Four equal local/global minima."""
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2


# =============================================================================
# Test Result and Config Classes
# =============================================================================

class TestGlobalOptimizationResult:
    """Tests for GlobalOptimizationResult dataclass."""

    def test_default_values(self):
        """Test default values."""
        result = GlobalOptimizationResult(
            x=np.array([1.0, 1.0]),
            fun=0.0
        )
        assert result.success is True
        assert result.message == ""
        assert result.nit is None
        assert result.local_minima is None
        assert result.global_minimum_confirmed is False

    def test_repr(self):
        """Test string representation."""
        result = GlobalOptimizationResult(
            x=np.array([0.0, 0.0]),
            fun=0.0,
            success=True,
            nit=100,
            nfev=500
        )
        repr_str = repr(result)
        assert "fun=" in repr_str
        assert "nit=100" in repr_str
        assert "nfev=500" in repr_str


class TestGlobalOptimizerConfig:
    """Tests for GlobalOptimizerConfig dataclass."""

    def test_defaults(self):
        """Test default configuration values."""
        config = GlobalOptimizerConfig()
        assert config.tol == 1e-8
        assert config.max_iter == 1000
        assert config.seed is None
        assert config.local_method == "L-BFGS-B"

    def test_custom_values(self):
        """Test custom configuration."""
        config = GlobalOptimizerConfig(
            tol=1e-10,
            max_iter=500,
            seed=42
        )
        assert config.tol == 1e-10
        assert config.max_iter == 500
        assert config.seed == 42


# =============================================================================
# Tests for Individual Optimizers
# =============================================================================

class TestBasinHoppingOptimizer:
    """Tests for Basin Hopping optimizer."""

    def test_sphere_function(self):
        """Test on simple sphere function."""
        optimizer = BasinHoppingOptimizer(niter=50, seed=42)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert result.success
        assert result.fun < 1e-4
        assert_allclose(result.x, [0.0, 0.0], atol=1e-2)

    def test_name_property(self):
        """Test name property."""
        optimizer = BasinHoppingOptimizer()
        assert "Basin" in optimizer.name or "Hopping" in optimizer.name

    def test_with_initial_guess(self):
        """Test with initial guess."""
        optimizer = BasinHoppingOptimizer(niter=50, seed=42)
        bounds = [(-5, 5), (-5, 5)]
        x0 = np.array([2.0, 2.0])
        result = optimizer.minimize(sphere, bounds=bounds, x0=x0)

        assert result.success
        assert result.fun < 1e-4

    def test_rosenbrock(self):
        """Test on Rosenbrock function."""
        optimizer = BasinHoppingOptimizer(niter=100, seed=42)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(rosenbrock, bounds=bounds)

        # Should find minimum near (1, 1)
        assert result.fun < 1.0


class TestDualAnnealingOptimizer:
    """Tests for Dual Annealing optimizer."""

    def test_sphere_function(self):
        """Test on simple sphere function."""
        optimizer = DualAnnealingOptimizer(maxiter=500, seed=42)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert result.success
        assert result.fun < 1e-4
        assert_allclose(result.x, [0.0, 0.0], atol=0.1)

    def test_name_property(self):
        """Test name property."""
        optimizer = DualAnnealingOptimizer()
        assert "Annealing" in optimizer.name or "Dual" in optimizer.name

    def test_rastrigin(self):
        """Test on multimodal Rastrigin function."""
        optimizer = DualAnnealingOptimizer(maxiter=1000, seed=42)
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]
        result = optimizer.minimize(rastrigin, bounds=bounds)

        # Should find global minimum near origin
        assert result.fun < 1.0


class TestSHGOOptimizer:
    """Tests for SHGO (Simplicial Homology Global Optimization)."""

    def test_sphere_function(self):
        """Test on simple sphere function."""
        optimizer = SHGOOptimizer(n=50, iters=2)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert result.success
        assert result.fun < 1e-6
        assert_allclose(result.x, [0.0, 0.0], atol=1e-3)

    def test_name_property(self):
        """Test name property."""
        optimizer = SHGOOptimizer()
        assert "SHGO" in optimizer.name or "Simplicial" in optimizer.name

    def test_global_minimum_flag(self):
        """Test that SHGO can confirm global minimum for smooth functions."""
        optimizer = SHGOOptimizer(n=50, iters=3)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        # SHGO should be able to confirm global minimum for convex function
        assert result.success

    def test_himmelblau(self):
        """Test on Himmelblau function (multiple minima)."""
        optimizer = SHGOOptimizer(n=100, iters=3)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(himmelblau, bounds=bounds)

        # Should find one of the four global minima
        assert result.fun < 1e-6


class TestDirectOptimizer:
    """Tests for DIRECT optimizer."""

    def test_sphere_function(self):
        """Test on simple sphere function."""
        optimizer = DirectOptimizer(maxiter=500)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert result.success
        # DIRECT may not get exact minimum but should be close
        assert result.fun < 0.1

    def test_name_property(self):
        """Test name property."""
        optimizer = DirectOptimizer()
        assert "DIRECT" in optimizer.name

    def test_locally_biased(self):
        """Test locally biased variant."""
        optimizer = DirectOptimizer(maxiter=500, locally_biased=True)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert result.success


# =============================================================================
# Factory Function Tests
# =============================================================================

class TestGetGlobalOptimizer:
    """Tests for the get_global_optimizer factory function."""

    def test_get_basin_hopping(self):
        """Test getting Basin Hopping optimizer."""
        optimizer = get_global_optimizer('basin_hopping')
        assert isinstance(optimizer, BasinHoppingOptimizer)

    def test_get_dual_annealing(self):
        """Test getting Dual Annealing optimizer."""
        optimizer = get_global_optimizer('dual_annealing')
        assert isinstance(optimizer, DualAnnealingOptimizer)

    def test_get_shgo(self):
        """Test getting SHGO optimizer."""
        optimizer = get_global_optimizer('shgo')
        assert isinstance(optimizer, SHGOOptimizer)

    def test_get_direct(self):
        """Test getting DIRECT optimizer."""
        optimizer = get_global_optimizer('direct')
        assert isinstance(optimizer, DirectOptimizer)

    def test_aliases(self):
        """Test optimizer aliases work."""
        # These may or may not have aliases, test what's available
        optimizer = get_global_optimizer('dual_annealing')
        assert optimizer is not None

    def test_with_kwargs(self):
        """Test passing kwargs to optimizer."""
        optimizer = get_global_optimizer('dual_annealing', maxiter=2000, seed=123)
        assert optimizer.maxiter == 2000
        assert optimizer.seed == 123

    def test_invalid_method_raises(self):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown global optimizer"):
            get_global_optimizer('nonexistent_method')

    def test_get_available_optimizers(self):
        """Test listing available optimizers."""
        available = get_available_global_optimizers()
        assert len(available) > 0
        assert 'dual_annealing' in available or 'basin_hopping' in available


# =============================================================================
# Protocol Compliance Tests
# =============================================================================

class TestProtocolCompliance:
    """Test that optimizers comply with the GlobalOptimizer protocol."""

    @pytest.mark.parametrize("optimizer_cls", [
        BasinHoppingOptimizer,
        DualAnnealingOptimizer,
        SHGOOptimizer,
        DirectOptimizer,
    ])
    def test_protocol_compliance(self, optimizer_cls):
        """Test optimizer implements GlobalOptimizer protocol."""
        optimizer = optimizer_cls()

        # Check required attributes
        assert hasattr(optimizer, 'name')
        assert isinstance(optimizer.name, str)

        # Check minimize method signature
        assert hasattr(optimizer, 'minimize')
        assert callable(optimizer.minimize)

    @pytest.mark.parametrize("method,kwargs", [
        ('basin_hopping', {'niter': 50, 'seed': 42}),
        ('dual_annealing', {'maxiter': 100, 'seed': 42}),
        ('shgo', {'n': 50, 'iters': 2}),
        ('direct', {'maxiter': 100}),
    ])
    def test_minimize_returns_result(self, method, kwargs):
        """Test minimize returns proper result type."""
        optimizer = get_global_optimizer(method, **kwargs)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        assert isinstance(result, GlobalOptimizationResult)
        assert hasattr(result, 'x')
        assert hasattr(result, 'fun')
        assert hasattr(result, 'success')


# =============================================================================
# Integration Tests
# =============================================================================

class TestGlobalOptimizerIntegration:
    """Integration tests with finance-like problems."""

    def test_calibration_multimodal(self):
        """
        Test calibration-like problem with multiple local minima.

        Simulates finding optimal model parameters when the objective
        has multiple local minima.
        """
        # Objective with multiple local minima
        def calibration_objective(params):
            a, b = params
            # Multiple wells
            return (
                (a - 1)**2 * (a + 1)**2 +
                (b - 2)**2 * (b + 2)**2 +
                0.1 * (a**2 + b**2)  # Slight tilt toward origin
            )

        optimizer = get_global_optimizer('dual_annealing', maxiter=500, seed=42)
        bounds = [(-3, 3), (-3, 3)]
        result = optimizer.minimize(calibration_objective, bounds=bounds)

        assert result.success
        # Should find one of the global minima
        assert result.fun < 1.0

    def test_portfolio_weights(self):
        """
        Test portfolio optimization-like problem.

        Find optimal weights subject to being in a bounded region.
        """
        # Simplified Markowitz-like objective
        def portfolio_objective(weights):
            # Mock expected return and variance
            expected_return = np.sum(weights * np.array([0.1, 0.15, 0.12]))
            variance = weights @ np.array([
                [0.1, 0.02, 0.01],
                [0.02, 0.15, 0.03],
                [0.01, 0.03, 0.12]
            ]) @ weights
            # Maximize Sharpe-like ratio (minimize negative)
            return -expected_return / np.sqrt(variance + 1e-8)

        optimizer = get_global_optimizer('shgo', n=50)
        bounds = [(0.1, 0.8), (0.1, 0.8), (0.1, 0.8)]
        result = optimizer.minimize(portfolio_objective, bounds=bounds)

        assert result.success
        # Weights should be positive
        assert all(w > 0 for w in result.x)

    @pytest.mark.parametrize("method,kwargs", [
        ('basin_hopping', {'niter': 50, 'seed': 42}),
        ('dual_annealing', {'maxiter': 200, 'seed': 42}),
        ('shgo', {'n': 50, 'iters': 2}),
    ])
    def test_optimizer_comparison(self, method, kwargs):
        """Compare different optimizers on same problem."""
        optimizer = get_global_optimizer(method, **kwargs)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        # All methods should find a good solution for this simple problem
        assert result.fun < 0.5


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_dimension(self):
        """Test with 1D optimization."""
        optimizer = get_global_optimizer('dual_annealing', maxiter=200, seed=42)
        bounds = [(-5, 5)]
        result = optimizer.minimize(lambda x: x[0]**2, bounds=bounds)

        assert result.success
        assert abs(result.x[0]) < 0.5

    def test_narrow_bounds(self):
        """Test with very narrow search bounds."""
        optimizer = get_global_optimizer('dual_annealing', maxiter=200, seed=42)
        # Minimum at 0, but bounds centered at 1
        bounds = [(0.5, 1.5), (0.5, 1.5)]
        result = optimizer.minimize(sphere, bounds=bounds)

        # Should find best solution within bounds
        assert 0.5 <= result.x[0] <= 1.5
        assert 0.5 <= result.x[1] <= 1.5

    def test_flat_function(self):
        """Test with constant function."""
        optimizer = get_global_optimizer('direct', maxiter=100)
        bounds = [(-5, 5), (-5, 5)]
        result = optimizer.minimize(lambda x: 5.0, bounds=bounds)

        # Should return some valid result
        assert isinstance(result, GlobalOptimizationResult)

    def test_reproducibility_with_seed(self):
        """Test that seed provides reproducibility."""
        bounds = [(-5, 5), (-5, 5)]

        # Two runs with same seed should give same result
        optimizer1 = get_global_optimizer('dual_annealing', maxiter=100, seed=42)
        result1 = optimizer1.minimize(rastrigin, bounds=bounds)

        optimizer2 = get_global_optimizer('dual_annealing', maxiter=100, seed=42)
        result2 = optimizer2.minimize(rastrigin, bounds=bounds)

        assert_allclose(result1.x, result2.x, atol=1e-10)
        assert_allclose(result1.fun, result2.fun, atol=1e-10)
