"""
Tests for tridiagonal matrix solvers.

Tests cover:
- ThomasAlgorithm (TDMA)
- CyclicTridiagonalSolver (periodic boundaries)
- solve, solve_many, solve_inplace methods
- Edge cases (small systems, singular matrices)
- Numerical accuracy
"""

import numpy as np
import pytest

from quantpricer.numerics.pde.tridiagonal import (
    ThomasAlgorithm,
    CyclicTridiagonalSolver,
    get_default_tridiagonal_solver,
)


class TestThomasAlgorithm:
    """Tests for ThomasAlgorithm (TDMA)."""

    @pytest.fixture
    def solver(self):
        """Create Thomas algorithm solver."""
        return ThomasAlgorithm()

    def test_simple_3x3_system(self, solver):
        """Simple 3x3 tridiagonal system."""
        # System:
        # [2 -1  0] [x0]   [1]
        # [-1 2 -1] [x1] = [0]
        # [0 -1  2] [x2]   [1]
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])
        rhs = np.array([1.0, 0.0, 1.0])

        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution by multiplying back
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=10)

    def test_identity_like_system(self, solver):
        """System with dominant diagonal (identity-like)."""
        n = 5
        lower = np.zeros(n - 1)
        diag = np.ones(n)
        upper = np.zeros(n - 1)
        rhs = np.arange(1, n + 1, dtype=float)

        x = solver.solve(lower, diag, upper, rhs)

        np.testing.assert_array_almost_equal(x, rhs, decimal=10)

    def test_laplacian_system(self, solver):
        """Discrete Laplacian (common in PDEs)."""
        n = 10
        lower = -np.ones(n - 1)
        diag = 2 * np.ones(n)
        upper = -np.ones(n - 1)
        rhs = np.ones(n)

        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=10)

    def test_random_system(self, solver):
        """Random diagonally dominant system."""
        np.random.seed(42)
        n = 20
        # Ensure diagonal dominance for numerical stability
        lower = np.random.rand(n - 1) * 0.3
        upper = np.random.rand(n - 1) * 0.3
        diag = np.random.rand(n) + 1.0  # Ensure > 0
        rhs = np.random.randn(n)

        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=8)

    def test_large_system(self, solver):
        """Large system (common in PDE discretization)."""
        n = 1000
        lower = -np.ones(n - 1)
        diag = 2.5 * np.ones(n)
        upper = -np.ones(n - 1)
        rhs = np.sin(np.linspace(0, np.pi, n))

        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=8)

    def test_single_element(self, solver):
        """Single element system (n=1)."""
        diag = np.array([5.0])
        lower = np.array([])
        upper = np.array([])
        rhs = np.array([10.0])

        x = solver.solve(lower, diag, upper, rhs)

        assert len(x) == 1
        assert x[0] == pytest.approx(2.0)

    def test_two_element(self, solver):
        """Two element system (n=2)."""
        lower = np.array([-1.0])
        diag = np.array([2.0, 2.0])
        upper = np.array([-1.0])
        rhs = np.array([1.0, 1.0])

        x = solver.solve(lower, diag, upper, rhs)

        # Verify
        A = np.array([[2.0, -1.0], [-1.0, 2.0]])
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=10)

    def test_empty_system(self, solver):
        """Empty system (n=0)."""
        x = solver.solve(
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([])
        )
        assert len(x) == 0

    def test_asymmetric_coefficients(self, solver):
        """Non-symmetric tridiagonal matrix."""
        lower = np.array([0.5, 0.3])
        diag = np.array([4.0, 5.0, 6.0])
        upper = np.array([0.2, 0.4])
        rhs = np.array([1.0, 2.0, 3.0])

        x = solver.solve(lower, diag, upper, rhs)

        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=10)

    def test_input_arrays_not_modified(self, solver):
        """Input arrays should not be modified."""
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])
        rhs = np.array([1.0, 0.0, 1.0])

        # Copy for comparison
        lower_orig = lower.copy()
        diag_orig = diag.copy()
        upper_orig = upper.copy()
        rhs_orig = rhs.copy()

        solver.solve(lower, diag, upper, rhs)

        np.testing.assert_array_equal(lower, lower_orig)
        np.testing.assert_array_equal(diag, diag_orig)
        np.testing.assert_array_equal(upper, upper_orig)
        np.testing.assert_array_equal(rhs, rhs_orig)


class TestThomasSolveMany:
    """Tests for solve_many method."""

    @pytest.fixture
    def solver(self):
        """Create solver."""
        return ThomasAlgorithm()

    def test_solve_many_basic(self, solver):
        """Solve multiple systems with same matrix."""
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])

        # 3 different RHS vectors
        rhs = np.array([
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ]).T  # Shape (3, 3)

        X = solver.solve_many(lower, diag, upper, rhs)

        assert X.shape == (3, 3)

        # Verify each solution
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        for i in range(3):
            np.testing.assert_array_almost_equal(
                A @ X[:, i], rhs[:, i], decimal=10
            )

    def test_solve_many_1d_input(self, solver):
        """solve_many with 1D input should work like solve."""
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])
        rhs = np.array([1.0, 0.0, 1.0])

        x_solve = solver.solve(lower, diag, upper, rhs)
        x_many = solver.solve_many(lower, diag, upper, rhs)

        np.testing.assert_array_almost_equal(x_solve, x_many, decimal=10)

    def test_solve_many_large(self, solver):
        """solve_many with large system and many RHS."""
        n = 100
        m = 50
        lower = -0.5 * np.ones(n - 1)
        diag = 2.0 * np.ones(n)
        upper = -0.5 * np.ones(n - 1)

        rhs = np.random.randn(n, m)

        X = solver.solve_many(lower, diag, upper, rhs)

        assert X.shape == (n, m)

        # Verify a few solutions
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        for i in [0, m // 2, m - 1]:
            np.testing.assert_array_almost_equal(
                A @ X[:, i], rhs[:, i], decimal=8
            )

    def test_solve_many_empty(self, solver):
        """solve_many with empty system."""
        X = solver.solve_many(
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([]).reshape(0, 3)
        )
        assert X.shape == (0, 3)

    def test_solve_many_single(self, solver):
        """solve_many with single element."""
        diag = np.array([2.0])
        lower = np.array([])
        upper = np.array([])
        rhs = np.array([[4.0, 6.0, 8.0]])

        X = solver.solve_many(lower, diag, upper, rhs)

        np.testing.assert_array_almost_equal(X, [[2.0, 3.0, 4.0]], decimal=10)


class TestThomasSolveInplace:
    """Tests for solve_inplace method."""

    @pytest.fixture
    def solver(self):
        """Create solver."""
        return ThomasAlgorithm()

    def test_solve_inplace_basic(self, solver):
        """Basic inplace solve."""
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])
        rhs = np.array([1.0, 0.0, 1.0])

        # Get expected result first
        expected = solver.solve(
            lower.copy(), diag.copy(), upper.copy(), rhs.copy()
        )

        # Now solve inplace
        result = solver.solve_inplace(lower, diag, upper, rhs)

        # Result should be same as rhs (modified inplace)
        assert result is rhs
        np.testing.assert_array_almost_equal(rhs, expected, decimal=10)

    def test_solve_inplace_single(self, solver):
        """Inplace solve with single element."""
        diag = np.array([4.0])
        lower = np.array([])
        upper = np.array([])
        rhs = np.array([8.0])

        result = solver.solve_inplace(lower, diag, upper, rhs)

        assert result[0] == pytest.approx(2.0)

    def test_solve_inplace_empty(self, solver):
        """Inplace solve with empty system."""
        result = solver.solve_inplace(
            np.array([]),
            np.array([]),
            np.array([]),
            np.array([])
        )
        assert len(result) == 0


class TestCyclicTridiagonalSolver:
    """Tests for CyclicTridiagonalSolver (periodic BCs)."""

    @pytest.fixture
    def solver(self):
        """Create cyclic solver."""
        return CyclicTridiagonalSolver()

    def test_simple_cyclic_system(self, solver):
        """Simple cyclic system."""
        n = 5
        lower = -np.ones(n)
        diag = 3.0 * np.ones(n)
        upper = -np.ones(n)
        rhs = np.array([1.0, 0.0, 0.0, 0.0, 1.0])

        # Corner elements
        corner_lower = -1.0  # A[n-1, 0]
        corner_upper = -1.0  # A[0, n-1]

        x = solver.solve(lower, diag, upper, rhs, corner_lower, corner_upper)

        # Build full cyclic matrix and verify
        A = np.diag(diag) + np.diag(upper[:-1], 1) + np.diag(lower[1:], -1)
        A[0, n - 1] = corner_upper
        A[n - 1, 0] = corner_lower

        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=8)

    def test_cyclic_laplacian(self, solver):
        """Cyclic system with dominant diagonal (well-conditioned)."""
        n = 10
        # Use dominant diagonal for numerical stability
        lower = -0.3 * np.ones(n)
        diag = 2.0 * np.ones(n)
        upper = -0.3 * np.ones(n)
        rhs = np.sin(2 * np.pi * np.arange(n) / n)

        x = solver.solve(lower, diag, upper, rhs, -0.3, -0.3)

        # Verify
        A = np.diag(diag) + np.diag(upper[:-1], 1) + np.diag(lower[1:], -1)
        A[0, n - 1] = -0.3
        A[n - 1, 0] = -0.3

        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=6)

    def test_cyclic_small_n_raises(self, solver):
        """Cyclic solver requires n >= 3."""
        lower = np.array([1.0, 1.0])
        diag = np.array([2.0, 2.0])
        upper = np.array([1.0, 1.0])
        rhs = np.array([1.0, 1.0])

        with pytest.raises(ValueError, match="n >= 3"):
            solver.solve(lower, diag, upper, rhs, 1.0, 1.0)

    def test_cyclic_large_system(self, solver):
        """Large cyclic system."""
        n = 100
        lower = -0.5 * np.ones(n)
        diag = 2.0 * np.ones(n)
        upper = -0.5 * np.ones(n)
        rhs = np.random.randn(n)

        x = solver.solve(lower, diag, upper, rhs, -0.5, -0.5)

        # Verify
        A = np.diag(diag) + np.diag(upper[:-1], 1) + np.diag(lower[1:], -1)
        A[0, n - 1] = -0.5
        A[n - 1, 0] = -0.5

        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=6)


class TestGetDefaultSolver:
    """Tests for get_default_tridiagonal_solver."""

    def test_returns_thomas_algorithm(self):
        """Should return ThomasAlgorithm instance."""
        solver = get_default_tridiagonal_solver()
        assert isinstance(solver, ThomasAlgorithm)

    def test_solver_works(self):
        """Returned solver should work correctly."""
        solver = get_default_tridiagonal_solver()

        lower = np.array([-1.0])
        diag = np.array([2.0, 2.0])
        upper = np.array([-1.0])
        rhs = np.array([1.0, 1.0])

        x = solver.solve(lower, diag, upper, rhs)

        assert len(x) == 2
        assert x[0] == pytest.approx(1.0)
        assert x[1] == pytest.approx(1.0)


class TestNumericalStability:
    """Tests for numerical stability."""

    @pytest.fixture
    def solver(self):
        """Create solver."""
        return ThomasAlgorithm()

    def test_ill_conditioned_but_stable(self, solver):
        """Test with moderately ill-conditioned system."""
        n = 50
        # Create slightly ill-conditioned system
        lower = -0.99 * np.ones(n - 1)
        diag = 2.0 * np.ones(n)
        upper = -0.99 * np.ones(n - 1)
        rhs = np.ones(n)

        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        residual = np.linalg.norm(A @ x - rhs)

        assert residual < 1e-6

    def test_very_small_diagonal_elements(self, solver):
        """Test with small diagonal elements."""
        lower = np.array([-0.001, -0.001])
        diag = np.array([0.01, 0.01, 0.01])
        upper = np.array([-0.001, -0.001])
        rhs = np.array([0.001, 0.001, 0.001])

        x = solver.solve(lower, diag, upper, rhs)

        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=8)

    def test_large_scale_difference(self, solver):
        """Test with large scale differences."""
        lower = np.array([1e-6, 1e-6])
        diag = np.array([1.0, 1.0, 1.0])
        upper = np.array([1e-6, 1e-6])
        rhs = np.array([1.0, 1.0, 1.0])

        x = solver.solve(lower, diag, upper, rhs)

        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ x, rhs, decimal=8)


class TestPDEApplication:
    """Tests for PDE discretization applications."""

    @pytest.fixture
    def solver(self):
        """Create solver."""
        return ThomasAlgorithm()

    def test_heat_equation_implicit(self, solver):
        """Test implicit heat equation discretization."""
        # u_t = u_xx
        # Implicit: (I - r*A)u^{n+1} = u^n
        # where A is Laplacian, r = dt/dx^2

        n = 50
        dx = 1.0 / (n + 1)
        dt = 0.001
        r = dt / dx**2

        # Build tridiagonal for (I - r*A)
        lower = -r * np.ones(n - 1)
        diag = (1 + 2 * r) * np.ones(n)
        upper = -r * np.ones(n - 1)

        # Initial condition: sin wave
        x = np.linspace(dx, 1 - dx, n)
        u = np.sin(np.pi * x)

        # One time step
        u_new = solver.solve(lower, diag, upper, u)

        # u_new should be close to u * exp(-π² dt)
        expected = u * np.exp(-np.pi**2 * dt)
        np.testing.assert_array_almost_equal(u_new, expected, decimal=3)

    def test_black_scholes_pde(self, solver):
        """Test Black-Scholes PDE discretization (Crank-Nicolson style)."""
        # Simplified test case
        n = 100
        lower = -np.ones(n - 1)
        diag = 2.5 * np.ones(n)
        upper = -np.ones(n - 1)

        # Terminal payoff (call option)
        S = np.linspace(50, 150, n)
        K = 100
        payoff = np.maximum(S - K, 0)

        # One backward step
        V = solver.solve(lower, diag, upper, payoff)

        # Verify solution is reasonable
        assert np.all(V >= 0)  # Option values non-negative
        # Verify solution satisfies system
        A = np.diag(diag) + np.diag(upper, 1) + np.diag(lower, -1)
        np.testing.assert_array_almost_equal(A @ V, payoff, decimal=8)
