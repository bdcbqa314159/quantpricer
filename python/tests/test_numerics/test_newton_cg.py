"""
Tests for Newton-CG and Conjugate Gradient optimizers.
"""

import pytest
import numpy as np

from quantpricer.numerics.optimization import (
    get_optimizer,
    NewtonCGOptimizer,
    ConjugateGradientOptimizer,
)


def rosenbrock(x):
    """Rosenbrock function: f(x, y) = (1-x)^2 + 100*(y-x^2)^2"""
    return (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2


def rosenbrock_grad(x):
    """Gradient of Rosenbrock function."""
    return np.array([
        -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2),
        200 * (x[1] - x[0] ** 2)
    ])


def rosenbrock_hess(x):
    """Hessian of Rosenbrock function."""
    return np.array([
        [2 - 400 * (x[1] - 3 * x[0] ** 2), -400 * x[0]],
        [-400 * x[0], 200]
    ])


def quadratic(x):
    """Simple quadratic: f(x) = x^T A x + b^T x"""
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, -1.0])
    return 0.5 * x @ A @ x + b @ x


def quadratic_grad(x):
    """Gradient of quadratic."""
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    b = np.array([1.0, -1.0])
    return A @ x + b


def quadratic_hess(x):
    """Hessian of quadratic (constant)."""
    return np.array([[2.0, 0.5], [0.5, 1.0]])


class TestNewtonCGOptimizer:
    """Tests for Newton-CG optimizer."""

    def test_quadratic_with_hessian(self):
        """Test on quadratic function with Hessian."""
        optimizer = NewtonCGOptimizer(tol=1e-10)

        result = optimizer.minimize(
            quadratic,
            x0=np.array([5.0, 5.0]),
            jac=quadratic_grad,
            hess=quadratic_hess,
        )

        assert result.success
        # Optimal point of quadratic
        A = np.array([[2.0, 0.5], [0.5, 1.0]])
        b = np.array([1.0, -1.0])
        x_opt = np.linalg.solve(A, -b)

        np.testing.assert_allclose(result.x, x_opt, rtol=1e-5)

    def test_quadratic_without_hessian(self):
        """Test on quadratic function without Hessian (uses finite differences)."""
        optimizer = NewtonCGOptimizer(tol=1e-8)

        result = optimizer.minimize(
            quadratic,
            x0=np.array([5.0, 5.0]),
            jac=quadratic_grad,
        )

        assert result.success

        # Should still find optimum
        A = np.array([[2.0, 0.5], [0.5, 1.0]])
        b = np.array([1.0, -1.0])
        x_opt = np.linalg.solve(A, -b)

        np.testing.assert_allclose(result.x, x_opt, rtol=1e-3)

    def test_rosenbrock(self):
        """Test on Rosenbrock function."""
        optimizer = NewtonCGOptimizer(tol=1e-8, max_iter=500)

        result = optimizer.minimize(
            rosenbrock,
            x0=np.array([0.0, 0.0]),
            jac=rosenbrock_grad,
            hess=rosenbrock_hess,
        )

        # Should converge to (1, 1)
        np.testing.assert_allclose(result.x, [1.0, 1.0], rtol=1e-3)

    def test_factory_function(self):
        """Test getting optimizer via factory."""
        optimizer = get_optimizer("newton_cg", tol=1e-6)
        assert isinstance(optimizer, NewtonCGOptimizer)

        # Test alias
        optimizer = get_optimizer("ncg", tol=1e-6)
        assert isinstance(optimizer, NewtonCGOptimizer)

    def test_properties(self):
        """Test optimizer properties."""
        optimizer = NewtonCGOptimizer()

        assert optimizer.name == "Newton-CG"
        assert optimizer.requires_gradient is True


class TestConjugateGradientOptimizer:
    """Tests for Conjugate Gradient optimizer."""

    def test_quadratic(self):
        """Test on quadratic function."""
        optimizer = ConjugateGradientOptimizer(tol=1e-8)

        result = optimizer.minimize(
            quadratic,
            x0=np.array([5.0, 5.0]),
            jac=quadratic_grad,
        )

        assert result.success

        # Optimal point
        A = np.array([[2.0, 0.5], [0.5, 1.0]])
        b = np.array([1.0, -1.0])
        x_opt = np.linalg.solve(A, -b)

        np.testing.assert_allclose(result.x, x_opt, rtol=1e-4)

    def test_rosenbrock(self):
        """Test on Rosenbrock function."""
        optimizer = ConjugateGradientOptimizer(tol=1e-6, max_iter=1000)

        result = optimizer.minimize(
            rosenbrock,
            x0=np.array([0.0, 0.0]),
            jac=rosenbrock_grad,
        )

        # CG may need more iterations for non-convex functions
        # but should get reasonably close
        np.testing.assert_allclose(result.x, [1.0, 1.0], rtol=0.1)

    def test_high_dimensional(self):
        """Test on high-dimensional problem."""
        n = 100

        # Separable quadratic: sum of x_i^2
        def func(x):
            return np.sum(x ** 2)

        def grad(x):
            return 2 * x

        optimizer = ConjugateGradientOptimizer(tol=1e-8)

        x0 = np.ones(n)
        result = optimizer.minimize(func, x0, jac=grad)

        assert result.success
        np.testing.assert_allclose(result.x, np.zeros(n), atol=1e-5)

    def test_factory_function(self):
        """Test getting optimizer via factory."""
        optimizer = get_optimizer("cg", tol=1e-6)
        assert isinstance(optimizer, ConjugateGradientOptimizer)

        # Test alias
        optimizer = get_optimizer("conjugate_gradient", tol=1e-6)
        assert isinstance(optimizer, ConjugateGradientOptimizer)

    def test_properties(self):
        """Test optimizer properties."""
        optimizer = ConjugateGradientOptimizer()

        assert optimizer.name == "Conjugate Gradient"
        assert optimizer.requires_gradient is True


class TestOptimizerComparison:
    """Compare different optimizers on same problem."""

    def test_all_find_optimum(self):
        """Test that all gradient-based optimizers find the optimum."""
        # Simple quadratic - all should solve this
        def func(x):
            return (x[0] - 1) ** 2 + (x[1] - 2) ** 2

        def grad(x):
            return np.array([2 * (x[0] - 1), 2 * (x[1] - 2)])

        x0 = np.array([0.0, 0.0])
        expected = np.array([1.0, 2.0])

        methods = ["newton_cg", "cg", "bfgs", "l_bfgs_b"]

        for method in methods:
            optimizer = get_optimizer(method, tol=1e-8)
            result = optimizer.minimize(func, x0, jac=grad)

            np.testing.assert_allclose(
                result.x, expected, rtol=1e-4,
                err_msg=f"Method {method} failed"
            )
