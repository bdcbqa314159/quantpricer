"""
Benchmarks comparing local vs global optimizers.

Tests the relative performance of local (L-BFGS-B, Nelder-Mead) vs
global (differential evolution, basin hopping) optimizers on
standard test functions and finance-like calibration problems.
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics import (
    get_optimizer,
    get_global_optimizer,
    benchmark_optimizers,
)
from quantpricer.numerics.diagnostics import (
    rosenbrock,
    rastrigin,
    sphere,
    ackley,
    get_benchmark_problems,
)

pytestmark = pytest.mark.numerical


# =============================================================================
# Benchmark Test Functions
# =============================================================================

def heston_like_objective(x: np.ndarray) -> float:
    """
    Simplified Heston-like objective with multiple local minima.

    Simulates the multi-modal nature of Heston calibration:
    - 5 parameters (v0, kappa, theta, sigma, rho)
    - Non-convex landscape with ridges
    - Multiple local minima
    """
    v0, kappa, theta, sigma, rho = x

    # Feller condition penalty
    feller_penalty = 0.0
    if 2 * kappa * theta < sigma ** 2:
        feller_penalty = 100 * (sigma ** 2 - 2 * kappa * theta)

    # Multi-modal objective
    # True minimum at (0.04, 2.0, 0.04, 0.3, -0.7)
    error = (
        (v0 - 0.04) ** 2 +
        (kappa - 2.0) ** 2 +
        (theta - 0.04) ** 2 +
        (sigma - 0.3) ** 2 +
        (rho + 0.7) ** 2
    )

    # Add local minima via sinusoidal perturbation
    perturbation = 0.1 * (
        np.sin(10 * v0) ** 2 +
        np.sin(5 * kappa) ** 2 +
        np.sin(10 * theta) ** 2 +
        np.sin(8 * sigma) ** 2 +
        np.sin(3 * rho) ** 2
    )

    return error + perturbation + feller_penalty


def sabr_like_objective(x: np.ndarray) -> float:
    """
    Simplified SABR-like objective.

    4 parameters (alpha, beta, rho, nu) with constraints.
    """
    alpha, beta, rho, nu = x

    # Boundary penalties
    if alpha <= 0 or nu <= 0 or beta < 0 or beta > 1 or abs(rho) >= 1:
        return 1e10

    # True minimum at (0.3, 0.5, -0.3, 0.4)
    error = (
        (alpha - 0.3) ** 2 +
        10 * (beta - 0.5) ** 2 +
        (rho + 0.3) ** 2 +
        (nu - 0.4) ** 2
    )

    # Add local minima
    perturbation = 0.05 * (
        np.sin(15 * alpha) ** 2 +
        np.sin(10 * rho) ** 2 +
        np.sin(12 * nu) ** 2
    )

    return error + perturbation


# =============================================================================
# Benchmark Tests
# =============================================================================

class TestLocalVsGlobalComparison:
    """Compare local and global optimizers on test problems."""

    def test_sphere_local_wins(self):
        """On convex problems, local optimizers should be faster."""
        bounds = [(-5, 5), (-5, 5)]
        x0 = np.array([3.0, 3.0])

        # Local optimizer
        local_opt = get_optimizer('l_bfgs_b', tol=1e-8)
        local_result = local_opt.minimize(sphere, x0, bounds=bounds)

        # Global optimizer
        global_opt = get_global_optimizer('dual_annealing', maxiter=500, seed=42)
        global_result = global_opt.minimize(sphere, bounds=bounds)

        # Both should find minimum
        assert local_result.fun < 0.01
        assert global_result.fun < 0.01

        # Local should use fewer evaluations
        if local_result.nfev is not None and global_result.nfev is not None:
            assert local_result.nfev < global_result.nfev

    def test_rastrigin_global_wins(self):
        """On multi-modal problems, global optimizers find better solutions."""
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]

        # Multiple runs with local optimizer from different starts
        local_opt = get_optimizer('l_bfgs_b', tol=1e-6)
        local_results = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            x0 = rng.uniform(-5, 5, 2)
            result = local_opt.minimize(rastrigin, x0, bounds=bounds)
            local_results.append(result.fun)

        best_local = min(local_results)

        # Global optimizer
        global_opt = get_global_optimizer('dual_annealing', seed=42, maxiter=500)
        global_result = global_opt.minimize(rastrigin, bounds=bounds)

        # Global should find better or equal solution
        # (Rastrigin global minimum is 0 at origin)
        assert global_result.fun <= best_local + 0.1

    def test_heston_like_calibration(self):
        """Test Heston-like multi-modal calibration problem."""
        bounds = [
            (0.001, 0.5),   # v0
            (0.1, 10.0),    # kappa
            (0.001, 0.5),   # theta
            (0.01, 1.0),    # sigma
            (-0.99, 0.0),   # rho
        ]

        # Poor initial guess (far from true minimum)
        x0 = np.array([0.1, 5.0, 0.1, 0.5, -0.3])

        # Local optimizer
        local_opt = get_optimizer('l_bfgs_b', tol=1e-8)
        local_result = local_opt.minimize(heston_like_objective, x0, bounds=bounds)

        # Global optimizer
        global_opt = get_global_optimizer('dual_annealing', seed=42, maxiter=500)
        global_result = global_opt.minimize(heston_like_objective, bounds=bounds)

        # Global should find better solution on this multi-modal problem
        # Allow some tolerance since these are stochastic
        assert global_result.fun < local_result.fun + 0.5

    def test_sabr_like_calibration(self):
        """Test SABR-like calibration problem."""
        bounds = [
            (0.01, 1.0),    # alpha
            (0.0, 1.0),     # beta
            (-0.99, 0.99),  # rho
            (0.01, 1.0),    # nu
        ]

        x0 = np.array([0.5, 0.8, 0.5, 0.8])  # Poor initial guess

        # Local optimizer
        local_opt = get_optimizer('nelder_mead', tol=1e-6)
        local_result = local_opt.minimize(sabr_like_objective, x0, bounds=bounds)

        # Global optimizer
        global_opt = get_global_optimizer('dual_annealing', seed=42, maxiter=500)
        global_result = global_opt.minimize(sabr_like_objective, bounds=bounds)

        # Both should find reasonable solutions
        assert local_result.fun < 1.0
        assert global_result.fun < 1.0


class TestBenchmarkSuite:
    """Test the benchmarking infrastructure."""

    def test_benchmark_optimizers_runs(self):
        """Test that benchmark_optimizers produces valid output."""
        problems = get_benchmark_problems()
        # get_benchmark_problems returns a dict, select subset for speed
        subset = {k: problems[k] for k in list(problems.keys())[:2]}
        report = benchmark_optimizers(
            ['nelder_mead', 'powell'],
            problems=subset,
        )

        assert report is not None
        assert len(report.results) > 0

        # Check summary is generated
        summary = report.summary()
        assert 'nelder_mead' in summary.lower() or 'Nelder' in summary

    def test_compare_global_optimizers(self):
        """Compare different global optimization strategies."""
        bounds = [(-5, 5), (-5, 5)]

        results = {}
        # basin_hopping uses niter, dual_annealing uses maxiter
        for method, kwargs in [('basin_hopping', {'niter': 200}), ('dual_annealing', {'maxiter': 200})]:
            opt = get_global_optimizer(method, seed=42, **kwargs)
            result = opt.minimize(rastrigin, bounds=bounds)
            results[method] = result.fun

        # Both should find good solutions
        for method, fun_val in results.items():
            assert fun_val < 5.0, f"{method} failed to find good solution"


class TestGlobalOptimizerReproducibility:
    """Test that seeded global optimizers give reproducible results."""

    @pytest.mark.parametrize("method,iter_kwarg", [
        ('basin_hopping', {'niter': 100}),
        ('dual_annealing', {'maxiter': 100}),
    ])
    def test_reproducibility(self, method, iter_kwarg):
        """Test reproducibility with fixed seed."""
        bounds = [(-5, 5), (-5, 5)]

        # Run twice with same seed
        opt1 = get_global_optimizer(method, seed=42, **iter_kwarg)
        result1 = opt1.minimize(rastrigin, bounds=bounds)

        opt2 = get_global_optimizer(method, seed=42, **iter_kwarg)
        result2 = opt2.minimize(rastrigin, bounds=bounds)

        assert_allclose(result1.x, result2.x, rtol=1e-10)
        assert_allclose(result1.fun, result2.fun, rtol=1e-10)


class TestCalibratorIntegration:
    """Test that calibrators work with global optimization enabled."""

    def test_heston_calibrator_global_option(self):
        """Test HestonCalibrator with global optimization."""
        try:
            from quantpricer.engine.calibration.volatility.heston import HestonCalibrator
        except ImportError:
            pytest.skip("HestonCalibrator not available")

        # Just test that the option exists and doesn't crash
        cal = HestonCalibrator(
            spot=100,
            rate=0.02,
            use_global_optimization=True,
            global_optimizer_method='dual_annealing',
        )

        assert cal.use_global_optimization is True
        assert cal.global_optimizer_method == 'dual_annealing'

    def test_sabr_calibrator_global_option(self):
        """Test SABRCalibrator with global optimization."""
        try:
            from quantpricer.engine.calibration.volatility.sabr import SABRCalibrator
        except ImportError:
            pytest.skip("SABRCalibrator not available")

        # Just test that the option exists
        cal = SABRCalibrator(
            use_global_optimization=True,
            global_optimizer_method='dual_annealing',
        )

        assert cal.use_global_optimization is True
        assert cal.global_optimizer_method == 'dual_annealing'
