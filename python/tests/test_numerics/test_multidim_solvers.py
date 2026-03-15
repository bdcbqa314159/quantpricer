"""
Tests for multi-dimensional root-finding solvers.

Tests the numerics/multidim_solvers.py module including:
- NewtonKrylovSolver
- Broyden1Solver (Good Broyden)
- Broyden2Solver (Bad Broyden)
- AndersonSolver
- HybridPowellSolver
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.multidim_solvers import (
    MultiDimSolverResult,
    MultiDimSolverConfig,
    MultiDimSolverMethod,
    MultiDimSolver,
    BaseMultiDimSolver,
    NewtonKrylovSolver,
    Broyden1Solver,
    Broyden2Solver,
    AndersonSolver,
    HybridPowellSolver,
    get_multidim_solver,
    get_available_multidim_solvers,
)

pytestmark = pytest.mark.numerical


# =============================================================================
# Test Problem Definitions
# =============================================================================

def simple_2d_system(x: np.ndarray) -> np.ndarray:
    """
    Simple 2D system with known solution at (1, 1).

    F(x) = [x[0]^2 + x[1] - 2, x[0] + x[1]^2 - 2]
    Solution: x = (1, 1)
    """
    return np.array([
        x[0]**2 + x[1] - 2,
        x[0] + x[1]**2 - 2
    ])


def simple_2d_jacobian(x: np.ndarray) -> np.ndarray:
    """Jacobian of simple_2d_system."""
    return np.array([
        [2 * x[0], 1],
        [1, 2 * x[1]]
    ])


def rosenbrock_gradient(x: np.ndarray) -> np.ndarray:
    """
    Gradient of Rosenbrock function (find minimum by solving grad = 0).

    Rosenbrock: f(x,y) = (1-x)^2 + 100*(y-x^2)^2
    Solution: x = (1, 1)
    """
    return np.array([
        -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2),
        200 * (x[1] - x[0]**2)
    ])


def cubic_system(x: np.ndarray) -> np.ndarray:
    """
    Cubic 2D system.

    F(x) = [x[0]^3 - 3*x[0]*x[1]^2 - 1, 3*x[0]^2*x[1] - x[1]^3]
    Solution: x = (1, 0) among others
    """
    return np.array([
        x[0]**3 - 3 * x[0] * x[1]**2 - 1,
        3 * x[0]**2 * x[1] - x[1]**3
    ])


def linear_system(x: np.ndarray) -> np.ndarray:
    """
    Linear system (trivial for testing).

    F(x) = [2*x[0] + x[1] - 3, x[0] + 2*x[1] - 3]
    Solution: x = (1, 1)
    """
    return np.array([
        2 * x[0] + x[1] - 3,
        x[0] + 2 * x[1] - 3
    ])


def larger_system(x: np.ndarray) -> np.ndarray:
    """
    Larger system (5D) for testing scalability.

    F(x) = x^2 - arange(1, 6)
    Solution: x = sqrt(1), sqrt(2), ..., sqrt(5)
    """
    return x**2 - np.arange(1, 6)


# =============================================================================
# Test Result and Config Classes
# =============================================================================

class TestMultiDimSolverResult:
    """Tests for MultiDimSolverResult dataclass."""

    def test_residual_norm(self):
        """Test residual_norm property."""
        result = MultiDimSolverResult(
            x=np.array([1.0, 1.0]),
            residual=np.array([0.3, 0.4])  # 3-4-5 triangle
        )
        assert abs(result.residual_norm - 0.5) < 1e-10

    def test_repr(self):
        """Test string representation."""
        result = MultiDimSolverResult(
            x=np.array([1.0, 1.0]),
            residual=np.array([1e-10, 1e-10]),
            converged=True,
            iterations=5
        )
        repr_str = repr(result)
        assert "x=" in repr_str
        assert "iterations=5" in repr_str

    def test_default_values(self):
        """Test default values are reasonable."""
        result = MultiDimSolverResult(
            x=np.array([1.0]),
            residual=np.array([0.0])
        )
        assert result.converged is True
        assert result.iterations is None
        assert result.message == ""


class TestMultiDimSolverConfig:
    """Tests for MultiDimSolverConfig dataclass."""

    def test_defaults(self):
        """Test default configuration values."""
        config = MultiDimSolverConfig()
        assert config.tol == 1e-8
        assert config.max_iter == 100
        assert config.verbose is False

    def test_custom_values(self):
        """Test custom configuration values."""
        config = MultiDimSolverConfig(tol=1e-12, max_iter=500)
        assert config.tol == 1e-12
        assert config.max_iter == 500


# =============================================================================
# Tests for Individual Solvers
# =============================================================================

class TestNewtonKrylovSolver:
    """Tests for Newton-Krylov solver."""

    def test_simple_system(self):
        """Test solving simple 2D system."""
        solver = NewtonKrylovSolver(tol=1e-8)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-6)
        assert result.residual_norm < 1e-6

    def test_name_property(self):
        """Test name property."""
        solver = NewtonKrylovSolver()
        assert solver.name == "Newton-Krylov"

    def test_tolerance_respected(self):
        """Test that tolerance is respected."""
        solver = NewtonKrylovSolver(tol=1e-10)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert result.residual_norm < 1e-8

    def test_larger_system(self):
        """Test with larger system."""
        solver = NewtonKrylovSolver(tol=1e-6, max_iter=200)
        result = solver.solve(larger_system, np.ones(5) * 2)

        expected = np.sqrt(np.arange(1, 6))
        assert result.converged
        assert_allclose(result.x, expected, atol=1e-4)


class TestBroyden1Solver:
    """Tests for Broyden's first method (good Broyden)."""

    def test_simple_system(self):
        """Test solving simple 2D system."""
        solver = Broyden1Solver(tol=1e-8)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-6)

    def test_name_property(self):
        """Test name property."""
        solver = Broyden1Solver()
        assert "Broyden" in solver.name

    def test_is_quasi_newton(self):
        """Test quasi-Newton flag."""
        solver = Broyden1Solver()
        assert solver.is_quasi_newton is True

    def test_linear_system(self):
        """Test with linear system (should converge quickly)."""
        solver = Broyden1Solver(tol=1e-10)
        result = solver.solve(linear_system, np.array([0.0, 0.0]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-8)


class TestBroyden2Solver:
    """Tests for Broyden's second method (bad Broyden)."""

    def test_simple_system(self):
        """Test solving simple 2D system."""
        solver = Broyden2Solver(tol=1e-8)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-6)

    def test_name_property(self):
        """Test name property."""
        solver = Broyden2Solver()
        assert "Broyden" in solver.name

    def test_is_quasi_newton(self):
        """Test quasi-Newton flag."""
        solver = Broyden2Solver()
        assert solver.is_quasi_newton is True


class TestAndersonSolver:
    """Tests for Anderson acceleration."""

    def test_simple_system(self):
        """Test solving simple 2D system."""
        solver = AndersonSolver(tol=1e-8, max_iter=200)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-5)

    def test_name_property(self):
        """Test name property."""
        solver = AndersonSolver()
        assert "Anderson" in solver.name

    def test_custom_mixing(self):
        """Test with custom mixing parameter."""
        solver = AndersonSolver(tol=1e-8, m=3)  # Use 3 previous iterates
        result = solver.solve(linear_system, np.array([0.0, 0.0]))

        # Anderson should work well on linear systems
        assert result.converged or result.residual_norm < 1e-4


class TestHybridPowellSolver:
    """Tests for Powell's hybrid method (most robust general solver)."""

    def test_simple_system(self):
        """Test solving simple 2D system."""
        solver = HybridPowellSolver(tol=1e-10)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-8)

    def test_name_property(self):
        """Test name property."""
        solver = HybridPowellSolver()
        assert "Powell" in solver.name or "Hybrid" in solver.name

    def test_with_jacobian(self):
        """Test with analytical Jacobian."""
        solver = HybridPowellSolver(tol=1e-10)
        result = solver.solve(
            simple_2d_system,
            np.array([0.5, 0.5]),
            jac=simple_2d_jacobian
        )

        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-8)

    def test_cubic_system(self):
        """Test with cubic system."""
        solver = HybridPowellSolver(tol=1e-8)
        result = solver.solve(cubic_system, np.array([0.8, 0.1]))

        # Should find root at (1, 0)
        assert result.converged
        assert result.residual_norm < 1e-6

    def test_function_call_count(self):
        """Test that function calls are tracked."""
        solver = HybridPowellSolver()
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert result.function_calls is not None
        assert result.function_calls > 0

    def test_larger_system(self):
        """Test with 5D system."""
        solver = HybridPowellSolver(tol=1e-8)
        result = solver.solve(larger_system, np.ones(5) * 2)

        expected = np.sqrt(np.arange(1, 6))
        assert result.converged
        assert_allclose(result.x, expected, atol=1e-6)


# =============================================================================
# Factory Function Tests
# =============================================================================

class TestGetMultidimSolver:
    """Tests for the get_multidim_solver factory function."""

    def test_get_hybr(self):
        """Test getting Powell hybrid solver."""
        solver = get_multidim_solver('hybr')
        assert isinstance(solver, HybridPowellSolver)

    def test_get_newton_krylov(self):
        """Test getting Newton-Krylov solver."""
        solver = get_multidim_solver('newton_krylov')
        assert isinstance(solver, NewtonKrylovSolver)

    def test_get_broyden1(self):
        """Test getting Broyden1 solver."""
        solver = get_multidim_solver('broyden1')
        assert isinstance(solver, Broyden1Solver)

    def test_get_broyden2(self):
        """Test getting Broyden2 solver."""
        solver = get_multidim_solver('broyden2')
        assert isinstance(solver, Broyden2Solver)

    def test_get_anderson(self):
        """Test getting Anderson solver."""
        solver = get_multidim_solver('anderson')
        assert isinstance(solver, AndersonSolver)

    def test_aliases(self):
        """Test solver aliases work."""
        assert isinstance(get_multidim_solver('nk'), NewtonKrylovSolver)
        assert isinstance(get_multidim_solver('krylov'), NewtonKrylovSolver)
        assert isinstance(get_multidim_solver('broyden'), Broyden1Solver)
        assert isinstance(get_multidim_solver('powell'), HybridPowellSolver)
        assert isinstance(get_multidim_solver('fsolve'), HybridPowellSolver)

    def test_with_kwargs(self):
        """Test passing kwargs to solver."""
        solver = get_multidim_solver('hybr', tol=1e-12, max_iter=500)
        assert solver.tol == 1e-12
        assert solver.max_iter == 500

    def test_invalid_method_raises(self):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown multi-dim solver"):
            get_multidim_solver('nonexistent_method')

    def test_get_available_solvers(self):
        """Test listing available solvers."""
        available = get_available_multidim_solvers()
        assert len(available) > 0
        assert 'hybr' in available or 'newton_krylov' in available


# =============================================================================
# Protocol Compliance Tests
# =============================================================================

class TestProtocolCompliance:
    """Test that solvers comply with the MultiDimSolver protocol."""

    @pytest.mark.parametrize("solver_cls", [
        NewtonKrylovSolver,
        Broyden1Solver,
        Broyden2Solver,
        AndersonSolver,
        HybridPowellSolver,
    ])
    def test_protocol_compliance(self, solver_cls):
        """Test solver implements MultiDimSolver protocol."""
        solver = solver_cls()

        # Check required attributes
        assert hasattr(solver, 'name')
        assert isinstance(solver.name, str)

        # Check solve method signature
        assert hasattr(solver, 'solve')
        assert callable(solver.solve)

    @pytest.mark.parametrize("method", ['hybr', 'newton_krylov', 'broyden1', 'broyden2', 'anderson'])
    def test_solve_returns_result(self, method):
        """Test solve returns proper result type."""
        solver = get_multidim_solver(method)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        assert isinstance(result, MultiDimSolverResult)
        assert hasattr(result, 'x')
        assert hasattr(result, 'residual')
        assert hasattr(result, 'converged')


# =============================================================================
# Integration Tests
# =============================================================================

class TestMultidimSolverIntegration:
    """Integration tests with finance-like problems."""

    def test_implied_parameters_system(self):
        """
        Test solving for implied parameters.

        Common finance problem: given observed prices, find model parameters
        that reproduce those prices.
        """
        # Target prices (what we observe)
        target_prices = np.array([10.0, 15.0])

        # Model: price = a * sqrt(T) + b * T
        # For T = [1, 4]: prices should be [a + b, 2a + 4b]
        def pricing_error(params):
            a, b = params
            model_prices = np.array([a + b, 2*a + 4*b])
            return model_prices - target_prices

        solver = get_multidim_solver('hybr', tol=1e-10)
        result = solver.solve(pricing_error, np.array([5.0, 5.0]))

        assert result.converged

        # Verify: a + b = 10, 2a + 4b = 15
        # Solution: a = 12.5, b = -2.5
        a, b = result.x
        assert abs(a + b - 10) < 1e-8
        assert abs(2*a + 4*b - 15) < 1e-8

    def test_multi_curve_calibration(self):
        """
        Test calibration-like problem with multiple curves.

        Simplified version of calibrating discount factors to match
        swap rates.
        """
        # Target swap rates
        target_rates = np.array([0.02, 0.025, 0.03])

        # Simplified model: rate = params weighted by tenors
        def rate_error(params):
            # Simplified rate model
            tenors = np.array([1, 2, 3])
            model_rates = params[0] + params[1] * tenors + params[2] * tenors**2
            return model_rates - target_rates

        solver = get_multidim_solver('hybr', tol=1e-10)
        result = solver.solve(rate_error, np.array([0.01, 0.005, 0.001]))

        assert result.converged
        assert result.residual_norm < 1e-8

    @pytest.mark.parametrize("method", ['hybr', 'broyden1', 'newton_krylov'])
    def test_solver_comparison(self, method):
        """Compare different solvers on same problem."""
        solver = get_multidim_solver(method, tol=1e-6, max_iter=200)
        result = solver.solve(simple_2d_system, np.array([0.5, 0.5]))

        # All methods should converge for this simple problem
        assert result.converged or result.residual_norm < 1e-4
        assert_allclose(result.x, [1.0, 1.0], atol=1e-3)


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_already_at_solution(self):
        """Test when starting at the solution."""
        solver = get_multidim_solver('hybr')
        result = solver.solve(simple_2d_system, np.array([1.0, 1.0]))

        assert result.converged
        assert result.residual_norm < 1e-10

    def test_poor_initial_guess(self):
        """Test with poor initial guess."""
        solver = get_multidim_solver('hybr', max_iter=500)
        # Start far from solution
        result = solver.solve(simple_2d_system, np.array([10.0, 10.0]))

        # Should still converge for this well-behaved problem
        assert result.converged
        assert_allclose(result.x, [1.0, 1.0], atol=1e-4)

    def test_singular_jacobian_handling(self):
        """Test handling when Jacobian may be singular."""
        # System with potential issues at origin
        def tricky_system(x):
            return np.array([x[0]**3, x[1]**3])

        solver = get_multidim_solver('hybr', tol=1e-8)
        result = solver.solve(tricky_system, np.array([0.1, 0.1]))

        # Should converge to (0, 0)
        assert result.residual_norm < 1e-6

    def test_non_convergence_handling(self):
        """Test that non-convergence is handled gracefully."""
        # System with no real solution in the search domain
        def no_solution(x):
            return np.array([x[0]**2 + 1, x[1]**2 + 1])

        solver = get_multidim_solver('hybr', max_iter=10)
        result = solver.solve(no_solution, np.array([0.5, 0.5]))

        # Should return result (possibly not converged) without raising
        assert isinstance(result, MultiDimSolverResult)
        # Note: converged may be False, but we shouldn't crash
