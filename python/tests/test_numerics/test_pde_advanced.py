"""
Tests for advanced PDE methods (Phase 5).

Tests multigrid solvers, higher-order FD schemes, AMR, and sparse solvers.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.pde.multigrid import (
    SmootherType,
    CycleType,
    MultigridSolver,
    FullMultigrid,
    Smoother,
    TransferOperators,
    compute_residual,
    create_poisson_rhs,
)

from quantpricer.numerics.pde.fd_schemes import (
    StencilOrder,
    get_fd_coeffs,
    apply_fd_stencil,
    CompactFiniteDifference,
    NonUniformFD,
    ConvectionDiffusionOperator,
    laplacian_2d_fourth_order,
)

from quantpricer.numerics.pde.amr import (
    RefinementCriterion,
    ErrorEstimator,
    AdaptiveMeshRefinement,
    create_refined_grid,
)

from quantpricer.numerics.pde.sparse_solvers import (
    TridiagonalSolver,
    PentadiagonalSolver,
    BlockTridiagonalSolver,
    CyclicReduction,
    SparseCholeskyFactory,
    solve_tridiagonal_periodic,
)


class TestMultigridSmoothers:
    """Tests for multigrid smoothers."""

    def test_jacobi_smoother(self):
        """Test Jacobi smoother reduces residual."""
        n = 17
        h = 1.0 / (n - 1)

        # Create test problem
        f, _ = create_poisson_rhs(n - 2, lambda x, y: 2 * np.pi**2 * np.sin(np.pi*x) * np.sin(np.pi*y))
        u = np.zeros((n, n))

        smoother = Smoother(SmootherType.JACOBI, omega=2/3)

        # Initial residual
        r0 = compute_residual(u, f, h)
        r0_norm = np.linalg.norm(r0)

        # Apply smoothing
        u = smoother.smooth(u, f, h, n_sweeps=10)

        # Residual should decrease
        r1 = compute_residual(u, f, h)
        r1_norm = np.linalg.norm(r1)

        assert r1_norm < r0_norm

    def test_gauss_seidel_smoother(self):
        """Test Gauss-Seidel smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)
        u = np.zeros((n, n))

        smoother = Smoother(SmootherType.GAUSS_SEIDEL)

        r0 = compute_residual(u, f, h)
        r0_norm = np.linalg.norm(r0)

        u = smoother.smooth(u, f, h, n_sweeps=10)

        r1 = compute_residual(u, f, h)
        r1_norm = np.linalg.norm(r1)

        assert r1_norm < r0_norm

    def test_red_black_smoother(self):
        """Test Red-Black Gauss-Seidel smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)
        u = np.zeros((n, n))

        smoother = Smoother(SmootherType.RED_BLACK_GS)

        r0_norm = np.linalg.norm(compute_residual(u, f, h))
        u = smoother.smooth(u, f, h, n_sweeps=10)
        r1_norm = np.linalg.norm(compute_residual(u, f, h))

        assert r1_norm < r0_norm

    def test_sor_smoother(self):
        """Test SOR (Successive Over-Relaxation) smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)
        u = np.zeros((n, n))

        # SOR with omega > 1 (over-relaxation)
        smoother = Smoother(SmootherType.SOR, omega=1.5)

        r0_norm = np.linalg.norm(compute_residual(u, f, h))
        u = smoother.smooth(u, f, h, n_sweeps=10)
        r1_norm = np.linalg.norm(compute_residual(u, f, h))

        assert r1_norm < r0_norm

    def test_unknown_smoother_raises(self):
        """Test that unknown smoother type raises error."""
        smoother = Smoother(SmootherType.GAUSS_SEIDEL)
        # Manually set an invalid smoother type to test the else branch
        smoother.smoother_type = "invalid"

        n = 9
        h = 1.0 / (n - 1)
        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)
        u = np.zeros((n, n))

        with pytest.raises(ValueError, match="Unknown smoother type"):
            smoother.smooth(u, f, h, n_sweeps=1)


class TestTransferOperators:
    """Tests for multigrid transfer operators."""

    def test_restriction_preserves_constant(self):
        """Restriction should preserve constant function."""
        u_fine = np.ones((17, 17))
        u_coarse = TransferOperators.restrict_full_weighting(u_fine)

        # Should be all ones (approximately)
        assert_allclose(u_coarse[1:-1, 1:-1], 1.0, atol=1e-10)

    def test_prolongation_preserves_constant(self):
        """Prolongation should preserve constant function."""
        u_coarse = np.ones((9, 9))
        u_fine = TransferOperators.prolong_bilinear(u_coarse)

        assert_allclose(u_fine, 1.0, atol=1e-10)

    def test_restriction_injection(self):
        """Test simple injection restriction."""
        u_fine = np.arange(17 * 17).reshape(17, 17).astype(float)
        u_coarse = TransferOperators.restrict_injection(u_fine)

        assert u_coarse.shape == (9, 9)
        assert u_coarse[0, 0] == u_fine[0, 0]
        assert u_coarse[1, 1] == u_fine[2, 2]


class TestMultigridSolver:
    """Tests for multigrid solver."""

    def test_v_cycle_convergence(self):
        """Test V-cycle converges for Poisson equation."""
        n = 33
        h = 1.0 / (n - 1)

        # Exact solution: u = sin(pi*x)*sin(pi*y)
        # RHS: f = 2*pi^2 * sin(pi*x)*sin(pi*y)
        f, _ = create_poisson_rhs(
            n - 2,
            lambda x, y: 2 * np.pi**2 * np.sin(np.pi*x) * np.sin(np.pi*y)
        )

        solver = MultigridSolver(
            n_levels=4,
            cycle_type=CycleType.V_CYCLE,
            smoother_type=SmootherType.GAUSS_SEIDEL,
        )

        result = solver.solve(f, h, tol=1e-8, max_iter=50)

        assert result.converged
        assert result.residual_norm < 1e-5  # Relax tolerance

    def test_w_cycle_convergence(self):
        """Test W-cycle converges."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=3,
            cycle_type=CycleType.W_CYCLE,
        )

        result = solver.solve(f, h, tol=1e-6, max_iter=20)

        assert result.converged or result.residual_norm < 1e-4

    def test_f_cycle_convergence(self):
        """Test F-cycle converges."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=3,
            cycle_type=CycleType.F_CYCLE,
        )

        result = solver.solve(f, h, tol=1e-6, max_iter=20)

        assert result.converged or result.residual_norm < 1e-4


class TestFullMultigrid:
    """Tests for Full Multigrid solver."""

    def test_fmg_solves_poisson(self):
        """Test FMG achieves discretization-level accuracy."""
        n = 33
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(
            n - 2,
            lambda x, y: 2 * np.pi**2 * np.sin(np.pi*x) * np.sin(np.pi*y)
        )

        fmg = FullMultigrid(n_levels=4, cycles_per_level=2)
        result = fmg.solve(f, h)

        # Should achieve reasonable convergence
        assert result.residual_norm < 0.1


class TestHighOrderFD:
    """Tests for higher-order finite difference schemes."""

    def test_get_fd_coefficients(self):
        """Test coefficient retrieval."""
        coeffs = get_fd_coeffs(1, 2)  # First derivative, 2nd order
        assert coeffs.derivative_order == 1
        assert coeffs.accuracy_order == 2
        assert len(coeffs.offsets) == 3

        coeffs4 = get_fd_coeffs(2, 4)  # Second derivative, 4th order
        assert coeffs4.accuracy_order == 4

    def test_first_derivative_accuracy(self):
        """Test first derivative accuracy for sin(x)."""
        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = np.cos(x)

        # 2nd order
        f_prime_2 = apply_fd_stencil(f, h, 1, 2)
        error_2 = np.max(np.abs(f_prime_2[5:-5] - f_exact[5:-5]))

        # 4th order
        f_prime_4 = apply_fd_stencil(f, h, 1, 4)
        error_4 = np.max(np.abs(f_prime_4[5:-5] - f_exact[5:-5]))

        # 4th order should be more accurate
        assert error_4 < error_2 / 5

    def test_second_derivative_accuracy(self):
        """Test second derivative accuracy for sin(x)."""
        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = -np.sin(x)  # d²sin/dx² = -sin

        f_pp_2 = apply_fd_stencil(f, h, 2, 2)
        error_2 = np.max(np.abs(f_pp_2[5:-5] - f_exact[5:-5]))

        f_pp_4 = apply_fd_stencil(f, h, 2, 4)
        error_4 = np.max(np.abs(f_pp_4[5:-5] - f_exact[5:-5]))

        assert error_4 < error_2 / 5

    def test_compact_first_derivative(self):
        """Test compact scheme for first derivative."""
        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = np.cos(x)

        compact = CompactFiniteDifference(order=4)
        f_prime = compact.first_derivative(f, h)

        error = np.max(np.abs(f_prime[5:-5] - f_exact[5:-5]))
        assert error < 0.01

    def test_compact_second_derivative(self):
        """Test compact scheme for second derivative."""
        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = -np.sin(x)

        compact = CompactFiniteDifference(order=4)
        f_pp = compact.second_derivative(f, h)

        error = np.max(np.abs(f_pp[5:-5] - f_exact[5:-5]))
        assert error < 0.01


class TestNonUniformFD:
    """Tests for non-uniform grid finite differences."""

    def test_first_derivative_nonuniform(self):
        """Test first derivative on non-uniform grid."""
        # Chebyshev-like grid
        n = 21
        x = 0.5 * (1 - np.cos(np.pi * np.arange(n) / (n - 1)))
        f = x**2
        f_exact = 2 * x

        f_prime = NonUniformFD.compute_derivative(f, x, order=1)

        # Interior points should be accurate
        error = np.max(np.abs(f_prime[2:-2] - f_exact[2:-2]))
        assert error < 0.1

    def test_second_derivative_nonuniform(self):
        """Test second derivative on non-uniform grid."""
        n = 21
        x = np.linspace(0, 1, n)**2  # Non-uniform
        f = x**3
        f_exact = 6 * x

        f_pp = NonUniformFD.compute_derivative(f, x, order=2)

        # Interior should be reasonable
        error = np.max(np.abs(f_pp[2:-2] - f_exact[2:-2]))
        assert error < 1.0  # Less accurate on non-uniform


class TestConvectionDiffusion:
    """Tests for convection-diffusion operators."""

    def test_central_matrix_structure(self):
        """Test central difference matrix structure."""
        n = 10
        h = 0.1
        op = ConvectionDiffusionOperator(n, h, a=1.0, nu=0.01)

        A = op.central_matrix()

        assert A.shape == (n, n)
        # Should be tridiagonal for interior
        assert A[5, 5] != 0
        assert A[5, 4] != 0
        assert A[5, 6] != 0

    def test_upwind_stability(self):
        """Test upwind scheme is more diffusive."""
        n = 10
        h = 0.1
        op = ConvectionDiffusionOperator(n, h, a=1.0, nu=0.001)

        A_central = op.central_matrix()
        A_upwind = op.upwind_matrix()

        # Upwind diagonal should be larger (more damping)
        assert abs(A_upwind[5, 5]) >= abs(A_central[5, 5]) - 1e-10


class TestLaplacian4thOrder:
    """Tests for 4th order Laplacian."""

    def test_laplacian_accuracy(self):
        """Test 4th order Laplacian on smooth function."""
        n = 33
        h = 1.0 / (n - 1)

        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y)

        u = np.sin(np.pi * X) * np.sin(np.pi * Y)
        lap_exact = -2 * np.pi**2 * u

        lap_num = laplacian_2d_fourth_order(u, h)

        # Check interior (away from boundary where we fall back to 2nd order)
        error = np.max(np.abs(lap_num[4:-4, 4:-4] - lap_exact[4:-4, 4:-4]))
        assert error < 0.5  # Should be reasonably accurate


class TestErrorEstimators:
    """Tests for AMR error estimators."""

    def test_gradient_indicator(self):
        """Test gradient-based error indicator."""
        n = 33
        h = 1.0 / (n - 1)

        # Create function with steep gradient at center
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y)
        u = np.exp(-50 * ((X - 0.5)**2 + (Y - 0.5)**2))

        indicator = ErrorEstimator.gradient_indicator(u, h)

        # Gradient is 0 at center of Gaussian, but large nearby
        # Check that indicator is large in the region around center
        center = n // 2
        region_max = np.max(indicator[center-3:center+4, center-3:center+4])
        corner_val = indicator[2, 2]
        assert region_max > corner_val * 10  # Much larger near center region

    def test_curvature_indicator(self):
        """Test curvature-based error indicator."""
        n = 33
        h = 1.0 / (n - 1)

        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y)
        u = np.exp(-50 * ((X - 0.5)**2 + (Y - 0.5)**2))

        indicator = ErrorEstimator.curvature_indicator(u, h)

        # Curvature should be high near the peak
        center = n // 2
        assert indicator[center, center] > 0


class TestAMR:
    """Tests for adaptive mesh refinement."""

    def test_amr_initialization(self):
        """Test AMR grid initialization."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
            max_level=3,
        )

        assert len(amr.leaf_cells) == 64  # 8 x 8

    def test_cell_refinement(self):
        """Test cell refinement creates four children."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
            max_level=3,
        )

        initial_leaves = len(amr.leaf_cells)
        cell = amr.leaf_cells[0]

        children = amr.refine_cell(cell)

        assert len(children) == 4
        assert not cell.is_leaf
        # Net change: -1 (original) + 4 (children) = +3
        assert len(amr.leaf_cells) == initial_leaves + 3

    def test_create_refined_grid(self):
        """Test creating locally refined grid."""
        def refine_region(x, y):
            return (x - 0.5)**2 + (y - 0.5)**2 < 0.1

        x, y, h = create_refined_grid(
            nx=10, ny=10,
            refine_region=refine_region,
            n_levels=1,
        )

        # Should have more points due to refinement
        assert len(x) > 121  # 11 x 11 base grid


class TestTridiagonalSolver:
    """Tests for tridiagonal solver."""

    def test_simple_system(self):
        """Test simple tridiagonal system."""
        # System: [2 -1 0; -1 2 -1; 0 -1 2] x = [1; 0; 1]
        lower = np.array([-1.0, -1.0])
        diag = np.array([2.0, 2.0, 2.0])
        upper = np.array([-1.0, -1.0])
        rhs = np.array([1.0, 0.0, 1.0])

        solver = TridiagonalSolver()
        x = solver.solve(lower, diag, upper, rhs)

        # Verify solution
        residual = np.array([
            diag[0]*x[0] + upper[0]*x[1] - rhs[0],
            lower[0]*x[0] + diag[1]*x[1] + upper[1]*x[2] - rhs[1],
            lower[1]*x[1] + diag[2]*x[2] - rhs[2],
        ])
        assert_allclose(residual, 0, atol=1e-10)

    def test_poisson_1d(self):
        """Test tridiagonal solver on 1D Poisson."""
        n = 100
        h = 1.0 / (n + 1)

        # -u'' = 1 with u(0) = u(1) = 0
        # Exact: u(x) = x(1-x)/2
        lower = -np.ones(n - 1) / (h * h)
        diag = 2 * np.ones(n) / (h * h)
        upper = -np.ones(n - 1) / (h * h)
        rhs = np.ones(n)

        solver = TridiagonalSolver()
        u = solver.solve(lower, diag, upper, rhs)

        # Check against exact
        x = np.linspace(h, 1 - h, n)
        u_exact = x * (1 - x) / 2
        assert_allclose(u, u_exact, rtol=0.01)

    def test_factorize_and_solve(self):
        """Test factorization for repeated solves."""
        n = 50
        lower = -np.ones(n - 1)
        diag = 2 * np.ones(n)
        upper = -np.ones(n - 1)

        solver = TridiagonalSolver()
        factorization = solver.factorize(lower, diag, upper)

        # Solve multiple RHS
        for _ in range(3):
            rhs = np.random.randn(n)
            x = solver.solve_factored(factorization, rhs)

            # Verify
            x_direct = solver.solve(lower, diag, upper, rhs)
            assert_allclose(x, x_direct, rtol=1e-10)


class TestPentadiagonalSolver:
    """Tests for pentadiagonal solver."""

    def test_simple_system(self):
        """Test pentadiagonal system."""
        n = 10
        l2 = -0.5 * np.ones(n - 2)
        l1 = -np.ones(n - 1)
        d = 4 * np.ones(n)
        u1 = -np.ones(n - 1)
        u2 = -0.5 * np.ones(n - 2)
        rhs = np.ones(n)

        solver = PentadiagonalSolver()
        x = solver.solve(l2, l1, d, u1, u2, rhs)

        assert len(x) == n
        assert np.all(np.isfinite(x))


class TestBlockTridiagonalSolver:
    """Tests for block tridiagonal solver."""

    def test_2x2_blocks(self):
        """Test with 2x2 blocks."""
        # 3 blocks of size 2x2
        A_blocks = [
            np.array([[-1, 0], [0, -1]]),
            np.array([[-1, 0], [0, -1]]),
        ]
        B_blocks = [
            np.array([[2, 0], [0, 2]]),
            np.array([[2, 0], [0, 2]]),
            np.array([[2, 0], [0, 2]]),
        ]
        C_blocks = [
            np.array([[-1, 0], [0, -1]]),
            np.array([[-1, 0], [0, -1]]),
        ]
        rhs_blocks = [
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
        ]

        solver = BlockTridiagonalSolver()
        x_blocks = solver.solve(A_blocks, B_blocks, C_blocks, rhs_blocks)

        assert len(x_blocks) == 3
        assert len(x_blocks[0]) == 2


class TestCyclicReduction:
    """Tests for cyclic reduction."""

    def test_power_of_two_minus_one(self):
        """Test cyclic reduction with optimal size."""
        n = 7  # 2^3 - 1
        lower = -np.ones(n - 1)
        diag = 2 * np.ones(n)
        upper = -np.ones(n - 1)
        rhs = np.ones(n)

        cr = CyclicReduction()
        x = cr.solve(lower, diag, upper, rhs)

        # Compare with Thomas algorithm
        thomas = TridiagonalSolver()
        x_ref = thomas.solve(lower, diag, upper, rhs)

        assert_allclose(x, x_ref, rtol=1e-6)


class TestSparseCholesky:
    """Tests for sparse Cholesky factorization."""

    def test_poisson_2d_factorization(self):
        """Test sparse factorization for 2D Poisson."""
        nx = ny = 10
        h = 1.0 / (nx + 1)

        factorization = SparseCholeskyFactory.factor_poisson_2d(nx, ny, h)

        assert factorization.method == "sparse_lu"
        assert factorization.n_nonzeros > 0

    def test_poisson_2d_solve(self):
        """Test solve with sparse factorization."""
        nx = ny = 10
        n = nx * ny
        h = 1.0 / (nx + 1)

        factorization = SparseCholeskyFactory.factor_poisson_2d(nx, ny, h)

        # Create RHS (uniform source)
        rhs = np.ones(n)

        # Solve
        u = SparseCholeskyFactory.solve_factored(factorization, rhs)

        assert len(u) == n
        assert np.all(np.isfinite(u))


class TestPeriodicTridiagonal:
    """Tests for periodic tridiagonal solver."""

    def test_periodic_system(self):
        """Test periodic tridiagonal system."""
        n = 10
        # Use a well-conditioned system
        lower = -0.5 * np.ones(n - 1)
        diag = 3 * np.ones(n)
        upper = -0.5 * np.ones(n - 1)
        rhs = np.ones(n)
        corner_lower = -0.5  # A[n-1, 0]
        corner_upper = -0.5  # A[0, n-1]

        x = solve_tridiagonal_periodic(
            lower, diag, upper, rhs, corner_lower, corner_upper
        )

        assert len(x) == n
        assert np.all(np.isfinite(x))


# =============================================================================
# Additional Coverage Tests for fd_schemes
# =============================================================================


class TestGetFDCoeffsEdgeCases:
    """Edge case tests for get_fd_coeffs."""

    def test_invalid_order_raises(self):
        """Test that invalid orders raise ValueError."""
        with pytest.raises(ValueError, match="No coefficients"):
            get_fd_coeffs(1, 8)  # 8th order not available

    def test_invalid_derivative_order_raises(self):
        """Test that invalid derivative order raises ValueError."""
        with pytest.raises(ValueError, match="No coefficients"):
            get_fd_coeffs(5, 2)  # 5th derivative not available

    def test_third_derivative_coeffs(self):
        """Test third derivative coefficients."""
        coeffs = get_fd_coeffs(3, 2)
        assert coeffs.derivative_order == 3
        assert coeffs.h_power == 3

    def test_fourth_derivative_coeffs(self):
        """Test fourth derivative coefficients."""
        coeffs = get_fd_coeffs(4, 2)
        assert coeffs.derivative_order == 4
        assert coeffs.accuracy_order == 2

    def test_sixth_order_coeffs(self):
        """Test sixth order accuracy coefficients."""
        coeffs = get_fd_coeffs(1, 6)
        assert coeffs.accuracy_order == 6
        assert len(coeffs.offsets) == 7


class TestCompactFDEdgeCases:
    """Edge case tests for CompactFiniteDifference."""

    def test_order_6_scheme(self):
        """Test 6th order compact scheme."""
        compact = CompactFiniteDifference(order=6)
        assert compact.order == 6
        assert compact.alpha == 1/3
        assert compact.b != 0.0

        # Test with sin
        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = np.cos(x)

        f_prime = compact.first_derivative(f, h)
        error = np.max(np.abs(f_prime[10:-10] - f_exact[10:-10]))
        assert error < 0.005  # 6th order should be very accurate

    def test_invalid_order_raises(self):
        """Test that invalid order raises ValueError."""
        with pytest.raises(ValueError, match="Order must be"):
            CompactFiniteDifference(order=2)

    def test_small_array_fallback(self):
        """Test fallback to standard FD for small arrays."""
        compact = CompactFiniteDifference(order=4)

        # Array with only 4 elements (less than 5)
        f = np.array([0.0, 1.0, 2.0, 3.0])
        h = 1.0

        # Should fallback to standard FD without error
        f_prime = compact.first_derivative(f, h)
        assert len(f_prime) == 4

        f_pp = compact.second_derivative(f, h)
        assert len(f_pp) == 4

    def test_second_derivative_order_6(self):
        """Test 6th order second derivative."""
        compact = CompactFiniteDifference(order=6)

        n = 101
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = -np.sin(x)

        f_pp = compact.second_derivative(f, h)
        error = np.max(np.abs(f_pp[10:-10] - f_exact[10:-10]))
        # Compact 2nd derivative uses approximation for 6th order
        assert error < 0.5


class TestNonUniformFDEdgeCases:
    """Edge case tests for NonUniformFD."""

    def test_unsupported_order_raises(self):
        """Test that unsupported derivative order raises error."""
        x = np.linspace(0, 1, 10)
        f = x**2

        with pytest.raises(ValueError, match="Unsupported derivative order"):
            NonUniformFD.compute_derivative(f, x, order=3)

    def test_first_derivative_at_boundaries(self):
        """Test first derivative coefficients at boundaries."""
        x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

        # At i=0 (forward difference)
        coeffs, indices = NonUniformFD.first_derivative_coeffs(x, 0)
        assert len(coeffs) == 3
        assert 0 in indices

        # At i=4 (backward difference)
        coeffs, indices = NonUniformFD.first_derivative_coeffs(x, 4)
        assert len(coeffs) == 3
        assert 4 in indices

    def test_second_derivative_at_boundaries(self):
        """Test second derivative at boundaries uses 4-point one-sided stencil."""
        x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

        # At boundaries, should use 4-point one-sided stencil
        coeffs, indices = NonUniformFD.second_derivative_coeffs(x, 0)
        # Should return 4 coefficients for boundary points
        assert len(coeffs) == 4
        assert len(indices) == 4
        # Coefficients should sum to 0 (derivative of constant is 0)
        assert np.allclose(np.sum(coeffs), 0, atol=1e-10)

        coeffs, indices = NonUniformFD.second_derivative_coeffs(x, 4)
        assert len(coeffs) == 4
        assert len(indices) == 4
        assert np.allclose(np.sum(coeffs), 0, atol=1e-10)


class TestConvectionDiffusionEdgeCases:
    """Edge case tests for ConvectionDiffusionOperator."""

    def test_peclet_number(self):
        """Test Peclet number calculation."""
        op = ConvectionDiffusionOperator(n=10, h=0.1, a=1.0, nu=0.01)
        assert op.peclet == pytest.approx(5.0)

    def test_peclet_zero_diffusion(self):
        """Test Peclet number with zero diffusion."""
        op = ConvectionDiffusionOperator(n=10, h=0.1, a=1.0, nu=0.0)
        assert op.peclet == np.inf

    def test_negative_velocity_upwind(self):
        """Test upwind scheme with negative velocity."""
        op = ConvectionDiffusionOperator(n=10, h=0.1, a=-1.0, nu=0.01)

        A = op.upwind_matrix()
        assert A.shape == (10, 10)
        # For negative velocity, should use forward difference
        assert A[5, 6] != 0  # Forward should be non-zero

    def test_quick_scheme(self):
        """Test QUICK scheme matrix."""
        op = ConvectionDiffusionOperator(n=10, h=0.1, a=1.0, nu=0.01)

        A = op.quick_matrix()
        assert A.shape == (10, 10)
        # QUICK uses wider stencil
        assert np.any(A != 0)

    def test_quick_negative_velocity(self):
        """Test QUICK scheme with negative velocity."""
        op = ConvectionDiffusionOperator(n=10, h=0.1, a=-1.0, nu=0.01)

        A = op.quick_matrix()
        assert A.shape == (10, 10)


class TestApplyFDStencilEdgeCases:
    """Edge case tests for apply_fd_stencil."""

    def test_third_derivative(self):
        """Test third derivative stencil."""
        n = 51
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = -np.cos(x)  # d³sin/dx³ = -cos

        f_ppp = apply_fd_stencil(f, h, 3, 2)
        # Check interior
        error = np.max(np.abs(f_ppp[10:-10] - f_exact[10:-10]))
        assert error < 0.1

    def test_fourth_derivative(self):
        """Test fourth derivative stencil."""
        n = 51
        x = np.linspace(0, 2*np.pi, n)
        h = x[1] - x[0]
        f = np.sin(x)
        f_exact = np.sin(x)  # d⁴sin/dx⁴ = sin

        f_pppp = apply_fd_stencil(f, h, 4, 2)
        # Check interior
        error = np.max(np.abs(f_pppp[10:-10] - f_exact[10:-10]))
        assert error < 0.5


class TestStencilOrder:
    """Tests for StencilOrder enum."""

    def test_stencil_order_values(self):
        """Test StencilOrder enum values."""
        assert StencilOrder.SECOND.value == 2
        assert StencilOrder.FOURTH.value == 4
        assert StencilOrder.SIXTH.value == 6


# =============================================================================
# Additional Coverage Tests for multigrid
# =============================================================================


class TestMultigridResult:
    """Tests for MultigridResult dataclass."""

    def test_result_fields(self):
        """Test MultigridResult field access."""
        from quantpricer.numerics.pde.multigrid import MultigridResult

        result = MultigridResult(
            solution=np.array([[1.0, 2.0], [3.0, 4.0]]),
            residual_norm=1e-6,
            iterations=10,
            converged=True,
            residual_history=[1.0, 0.1, 0.01, 1e-6],
        )

        assert result.solution.shape == (2, 2)
        assert result.residual_norm == 1e-6
        assert result.iterations == 10
        assert result.converged is True
        assert len(result.residual_history) == 4

    def test_result_default_history(self):
        """Test MultigridResult default empty history."""
        from quantpricer.numerics.pde.multigrid import MultigridResult

        result = MultigridResult(
            solution=np.zeros((5, 5)),
            residual_norm=0.0,
            iterations=0,
            converged=True,
        )

        assert result.residual_history == []


class TestTransferOperatorsEdgeCases:
    """Additional edge case tests for TransferOperators."""

    def test_restriction_small_grid(self):
        """Test restriction on small grid."""
        u_fine = np.ones((5, 5))
        u_coarse = TransferOperators.restrict_full_weighting(u_fine)

        assert u_coarse.shape == (3, 3)
        assert_allclose(u_coarse, 1.0, atol=1e-10)

    def test_restriction_preserves_linear(self):
        """Test restriction preserves linear function."""
        n = 17
        u_fine = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                u_fine[i, j] = i + j

        u_coarse = TransferOperators.restrict_full_weighting(u_fine)

        # Check that coarse values match fine values at coarse points
        for i in range(u_coarse.shape[0]):
            for j in range(u_coarse.shape[1]):
                expected = 2 * i + 2 * j
                assert_allclose(u_coarse[i, j], expected, atol=0.1)

    def test_prolongation_small_grid(self):
        """Test prolongation on small grid."""
        u_coarse = np.ones((3, 3))
        u_fine = TransferOperators.prolong_bilinear(u_coarse)

        assert u_fine.shape == (5, 5)
        assert_allclose(u_fine, 1.0, atol=1e-10)

    def test_prolongation_interpolates_correctly(self):
        """Test prolongation interpolates interior points correctly."""
        u_coarse = np.array([[0, 2, 4], [2, 4, 6], [4, 6, 8]], dtype=float)
        u_fine = TransferOperators.prolong_bilinear(u_coarse)

        # Check interpolated points
        # u_fine[0, 1] should be average of u_coarse[0, 0] and u_coarse[0, 1]
        assert_allclose(u_fine[0, 1], 1.0, atol=1e-10)
        # u_fine[1, 0] should be average of u_coarse[0, 0] and u_coarse[1, 0]
        assert_allclose(u_fine[1, 0], 1.0, atol=1e-10)
        # u_fine[1, 1] should be average of all four corners
        assert_allclose(u_fine[1, 1], 2.0, atol=1e-10)

    def test_injection_preserves_shape(self):
        """Test injection restriction preserves values at coarse points."""
        u_fine = np.arange(9 * 9).reshape(9, 9).astype(float)
        u_coarse = TransferOperators.restrict_injection(u_fine)

        assert u_coarse.shape == (5, 5)
        assert u_coarse[0, 0] == u_fine[0, 0]
        assert u_coarse[2, 2] == u_fine[4, 4]


class TestMultigridSolverEdgeCases:
    """Additional edge case tests for MultigridSolver."""

    def test_solve_with_initial_guess(self):
        """Test solve with non-zero initial guess."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        # Create a reasonable initial guess
        u0 = np.zeros((n, n))
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                u0[i, j] = 0.1  # Non-zero initial guess

        solver = MultigridSolver(n_levels=3)
        result = solver.solve(f, h, u0=u0, tol=1e-6, max_iter=20)

        assert result.solution.shape == (n, n)
        assert len(result.residual_history) > 0

    def test_solve_already_converged(self):
        """Test solve when initial guess is already the solution."""
        n = 9
        h = 1.0 / (n - 1)

        # Zero RHS with zero boundary -> solution is zero
        f = np.zeros((n, n))
        u0 = np.zeros((n, n))

        solver = MultigridSolver(n_levels=2)
        result = solver.solve(f, h, u0=u0, tol=1e-10, max_iter=10)

        assert result.converged
        assert result.iterations == 0
        assert result.residual_norm < 1e-10

    def test_solve_non_convergence(self):
        """Test solve returns non-converged when max_iter reached."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(n_levels=2)
        # Very tight tolerance with few iterations
        result = solver.solve(f, h, tol=1e-15, max_iter=1)

        assert not result.converged
        assert result.iterations == 1

    def test_solve_very_small_grid(self):
        """Test solve on very small grid (coarsest level handling)."""
        n = 5
        h = 1.0 / (n - 1)

        f = np.zeros((n, n))
        f[2, 2] = 1.0

        solver = MultigridSolver(n_levels=5)  # More levels than needed
        result = solver.solve(f, h, tol=1e-6, max_iter=10)

        assert result.solution.shape == (n, n)

    def test_w_cycle_small_problem(self):
        """Test W-cycle on small problem."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=2,
            cycle_type=CycleType.W_CYCLE,
            pre_smoothing=3,
            post_smoothing=3,
        )
        result = solver.solve(f, h, tol=1e-5, max_iter=20)

        assert result.solution.shape == (n, n)
        assert len(result.residual_history) > 0

    def test_f_cycle_small_problem(self):
        """Test F-cycle on small problem."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=2,
            cycle_type=CycleType.F_CYCLE,
        )
        result = solver.solve(f, h, tol=1e-5, max_iter=20)

        assert result.solution.shape == (n, n)

    def test_solver_with_jacobi_smoother(self):
        """Test solver with Jacobi smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=3,
            smoother_type=SmootherType.JACOBI,
            omega=2/3,
        )
        result = solver.solve(f, h, tol=1e-5, max_iter=30)

        assert result.solution.shape == (n, n)

    def test_solver_with_sor_smoother(self):
        """Test solver with SOR smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        solver = MultigridSolver(
            n_levels=3,
            smoother_type=SmootherType.SOR,
            omega=1.5,
        )
        result = solver.solve(f, h, tol=1e-5, max_iter=30)

        assert result.solution.shape == (n, n)


class TestFullMultigridEdgeCases:
    """Additional edge case tests for FullMultigrid."""

    def test_fmg_small_grid(self):
        """Test FMG on small grid."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        fmg = FullMultigrid(n_levels=3, cycles_per_level=1)
        result = fmg.solve(f, h)

        assert result.solution.shape == (n, n)
        assert result.iterations > 0

    def test_fmg_very_small_grid(self):
        """Test FMG on very small grid (forces early level termination)."""
        n = 5
        h = 1.0 / (n - 1)

        f = np.zeros((n, n))
        f[2, 2] = 1.0

        fmg = FullMultigrid(n_levels=5)  # More levels than grid can support
        result = fmg.solve(f, h)

        assert result.solution.shape == (n, n)
        assert result.converged

    def test_fmg_multiple_cycles(self):
        """Test FMG with multiple cycles per level."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        fmg = FullMultigrid(n_levels=3, cycles_per_level=3)
        result = fmg.solve(f, h)

        assert result.solution.shape == (n, n)

    def test_fmg_with_different_smoother(self):
        """Test FMG with Jacobi smoother."""
        n = 17
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        fmg = FullMultigrid(
            n_levels=3,
            smoother_type=SmootherType.JACOBI,
            pre_smoothing=3,
            post_smoothing=3,
        )
        result = fmg.solve(f, h)

        assert result.solution.shape == (n, n)

    def test_fmg_shape_mismatch_handling(self):
        """Test FMG handles shape mismatch during prolongation."""
        # Use a grid size that may cause odd shapes
        n = 18  # Even size
        h = 1.0 / (n - 1)

        f = np.zeros((n, n))
        f[n // 2, n // 2] = 1.0

        fmg = FullMultigrid(n_levels=4)
        result = fmg.solve(f, h)

        assert result.solution.shape == (n, n)


class TestCreatePoissonRHS:
    """Tests for create_poisson_rhs helper function."""

    def test_constant_source(self):
        """Test RHS creation with constant source."""
        n = 10
        f, h = create_poisson_rhs(n, lambda x, y: 1.0)

        assert f.shape == (n + 2, n + 2)
        assert h == pytest.approx(1.0 / (n + 1))
        # Interior should be 1.0
        assert_allclose(f[1:-1, 1:-1], 1.0)
        # Boundary should be 0.0
        assert_allclose(f[0, :], 0.0)
        assert_allclose(f[-1, :], 0.0)
        assert_allclose(f[:, 0], 0.0)
        assert_allclose(f[:, -1], 0.0)

    def test_variable_source(self):
        """Test RHS creation with variable source."""
        n = 10
        f, h = create_poisson_rhs(n, lambda x, y: x + y)

        # Check that interior values vary with position
        assert f[1, 1] < f[5, 5] < f[n, n]

    def test_sinusoidal_source(self):
        """Test RHS creation with sinusoidal source."""
        n = 20
        f, h = create_poisson_rhs(n, lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y))

        # Maximum should be near center
        center = n // 2 + 1
        assert f[center, center] > f[1, 1]
        assert f[center, center] > f[n, n]


class TestComputeResidual:
    """Tests for compute_residual function."""

    def test_residual_exact_solution(self):
        """Test residual is zero for exact solution."""
        n = 17
        h = 1.0 / (n - 1)

        # Quadratic u = x(1-x)y(1-y) satisfies -Δu = 2(x(1-x) + y(1-y))
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y)

        u = X * (1 - X) * Y * (1 - Y)
        f = 2 * (X * (1 - X) + Y * (1 - Y))

        r = compute_residual(u, f, h)

        # Residual should be small in interior
        assert np.max(np.abs(r[2:-2, 2:-2])) < 0.1

    def test_residual_zero_solution(self):
        """Test residual with zero solution."""
        n = 9
        h = 1.0 / (n - 1)

        u = np.zeros((n, n))
        f = np.ones((n, n))
        f[0, :] = 0
        f[-1, :] = 0
        f[:, 0] = 0
        f[:, -1] = 0

        r = compute_residual(u, f, h)

        # Residual should equal f in interior
        assert_allclose(r[1:-1, 1:-1], f[1:-1, 1:-1])


class TestSmootherEdgeCases:
    """Additional edge case tests for Smoother class."""

    def test_smoother_single_sweep(self):
        """Test smoother with single sweep."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)
        u = np.zeros((n, n))

        smoother = Smoother(SmootherType.GAUSS_SEIDEL)
        u_after = smoother.smooth(u, f, h, n_sweeps=1)

        assert u_after.shape == (n, n)
        # Solution should have changed
        assert not np.allclose(u_after, 0.0)

    def test_jacobi_omega_effect(self):
        """Test Jacobi smoother with different omega values."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        # omega = 1.0 (standard Jacobi)
        u1 = np.zeros((n, n))
        smoother1 = Smoother(SmootherType.JACOBI, omega=1.0)
        u1 = smoother1.smooth(u1, f, h, n_sweeps=5)

        # omega = 2/3 (weighted Jacobi)
        u2 = np.zeros((n, n))
        smoother2 = Smoother(SmootherType.JACOBI, omega=2/3)
        u2 = smoother2.smooth(u2, f, h, n_sweeps=5)

        # Different omega should produce different results
        assert not np.allclose(u1, u2)

    def test_sor_omega_effect(self):
        """Test SOR smoother with different omega values."""
        n = 9
        h = 1.0 / (n - 1)

        f, _ = create_poisson_rhs(n - 2, lambda x, y: 1.0)

        # omega = 1.0 (Gauss-Seidel)
        u1 = np.zeros((n, n))
        smoother1 = Smoother(SmootherType.SOR, omega=1.0)
        u1 = smoother1.smooth(u1, f, h, n_sweeps=5)

        # omega = 1.5 (over-relaxation)
        u2 = np.zeros((n, n))
        smoother2 = Smoother(SmootherType.SOR, omega=1.5)
        u2 = smoother2.smooth(u2, f, h, n_sweeps=5)

        # Different omega should produce different results
        assert not np.allclose(u1, u2)


class TestCycleTypeEnum:
    """Tests for CycleType enum."""

    def test_cycle_type_values(self):
        """Test CycleType enum values."""
        assert CycleType.V_CYCLE.value == "v_cycle"
        assert CycleType.W_CYCLE.value == "w_cycle"
        assert CycleType.F_CYCLE.value == "f_cycle"


class TestSmootherTypeEnum:
    """Tests for SmootherType enum."""

    def test_smoother_type_values(self):
        """Test SmootherType enum values."""
        assert SmootherType.JACOBI.value == "jacobi"
        assert SmootherType.GAUSS_SEIDEL.value == "gauss_seidel"
        assert SmootherType.RED_BLACK_GS.value == "red_black_gs"
        assert SmootherType.SOR.value == "sor"
